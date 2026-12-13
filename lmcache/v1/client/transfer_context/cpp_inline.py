# SPDX-License-Identifier: Apache-2.0
"""EngineDrivenContext over the native raw data plane.

Same paging, same page order, same "first failed page stops the store" rule and
the same return values as the Python inline path: only the encode-and-send step
moves to C++, where the frame is filled once and handed to gRPC as a static
slice. The server sees the same transfers in the same order.

If the extension is missing, the server has no raw plane, or a call raises, the
class falls back to the parent implementation for the rest of the process, so a
deployment without the compiled module behaves exactly as before.
"""

# Standard
from typing import Any, cast
import math

# Third Party
import msgspec
import torch

# First Party
from lmcache.v1.client.transfer_context.inline import (
    EngineDrivenContextInline,
    _page_count,
)
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.transfer_context import EngineDrivenContextMetadata
from lmcache.v1.transport.request_client import RequestClient

logger = init_logger(__name__)

_TORCH_DTYPE_NAMES: dict[Any, str] = {
    torch.uint8: "uint8",
    torch.int8: "int8",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}
# fp8 exists only on torch builds that ship it.
_FP8 = getattr(torch, "float8_e4m3fn", None)
if _FP8 is not None:
    _TORCH_DTYPE_NAMES[_FP8] = "fp8_e4m3"


def load_native() -> Any | None:
    """Return the compiled extension, or ``None`` when it is not installed."""
    try:
        # First Party
        from lmcache.v1.transport import _lmcache_transfer as native
    except ImportError:
        return None
    return native


class EngineDrivenContextCppInline(EngineDrivenContextInline):
    """Inline transport backed by the native raw frame.

    Args:
        metadata: Layout metadata for the non-GPU context.
        req_client: Transport client that owns the control-plane channel.
        mq_timeout: Timeout in seconds for a single call.
        native: The loaded extension module.
    """

    def __init__(
        self,
        metadata: EngineDrivenContextMetadata,
        req_client: RequestClient,
        mq_timeout: float,
        native: Any,
    ) -> None:
        super().__init__(metadata, req_client, mq_timeout)
        self._native = native
        self._dtype_ids: dict[str, int] = native.DTYPE_IDS
        self._client = native.TransferClient(
            req_client.grpc_target,  # type: ignore[attr-defined]
            req_client.affinity_client_id,  # type: ignore[attr-defined]
            max(1, int(mq_timeout * 1000)),
        )
        # Set once if the native path cannot serve this server; every later call
        # then uses the parent's implementation.
        self._native_disabled = False
        logger.info(
            "Native raw data plane engaged (target=%s)",
            req_client.grpc_target,  # type: ignore[attr-defined]
        )

    # -- store ---------------------------------------------------------

    def _send_store_page(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        chunk_start: int,
        chunk_count: int,
        page_chunks: list[torch.Tensor],
    ) -> bool:
        """Encode one page natively and commit it; ``False`` stops the store."""
        if self._native_disabled:
            return super()._send_store_page(
                key, instance_id, chunk_start, chunk_count, page_chunks
            )
        args = [self._tensor_arg(tensor) for tensor in page_chunks]
        try:
            return bool(
                self._client.commit_store(
                    msgspec.msgpack.encode(key),
                    instance_id,
                    chunk_start,
                    chunk_count,
                    args,
                )
            )
        except NotImplementedError:
            self._disable("the server has no raw data plane")
            return super()._send_store_page(
                key, instance_id, chunk_start, chunk_count, page_chunks
            )
        except Exception:
            # A transport failure keeps the parent's contract: the page failed,
            # so the store stops. The next call still uses the native path.
            logger.warning("Native store page failed", exc_info=True)
            return False

    # -- retrieve ------------------------------------------------------

    def _retrieve_page(
        self, key: IPCCacheServerKey, instance_id: int, start: int, count: int
    ) -> bytes | None:
        """Fetch one page natively; ``None`` on a miss or timeout."""
        if self._native_disabled:
            return super()._retrieve_page(key, instance_id, start, count)
        try:
            payload = self._client.retrieve(
                msgspec.msgpack.encode(key), instance_id, start, count
            )
        except NotImplementedError:
            self._disable("the server has no raw data plane")
            return super()._retrieve_page(key, instance_id, start, count)
        except Exception:
            logger.warning("Native retrieve page failed", exc_info=True)
            return None
        return cast("bytes | None", payload)

    def _decode_retrieved_page(
        self,
        data: bytes,
        shape: torch.Size,
        dtype: torch.dtype,
        count: int,
    ) -> list[torch.Tensor]:
        """Turn a raw payload into zero-copy tensors.

        The native plane sends the tensors back to back without a msgpack
        envelope, so each chunk is a view onto the received buffer rather than a
        decoded copy.
        """
        if self._native_disabled:
            return super()._decode_retrieved_page(data, shape, dtype, count)
        per_chunk = math.prod(shape) * dtype.itemsize
        if per_chunk == 0 or len(data) != per_chunk * count:
            raise ValueError(
                f"raw retrieve returned {len(data)} B for {count} chunks of "
                f"{per_chunk} B"
            )
        buffer = memoryview(data)
        chunks: list[torch.Tensor] = []
        for index in range(count):
            view = buffer[index * per_chunk : (index + 1) * per_chunk]
            tensor = torch.frombuffer(view, dtype=dtype)
            chunks.append(tensor.reshape(shape))
        return chunks

    # -- helpers -------------------------------------------------------

    def _tensor_arg(self, tensor: torch.Tensor) -> Any:
        """Describe one tensor by pointer; the caller keeps it alive."""
        name = _TORCH_DTYPE_NAMES.get(tensor.dtype)
        if name is None:
            raise TypeError(f"the raw data plane cannot carry {tensor.dtype}")
        return self._native.TensorArg(
            tensor.data_ptr(),
            tensor.numel() * tensor.element_size(),
            self._dtype_ids[name],
            [int(dim) for dim in tensor.shape],
        )

    def _disable(self, reason: str) -> None:
        """Switch to the Python path for the rest of this process."""
        if not self._native_disabled:
            self._native_disabled = True
            logger.warning("Falling back to the Python inline path: %s", reason)
