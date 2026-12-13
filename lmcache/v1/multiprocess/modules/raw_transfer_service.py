# SPDX-License-Identifier: Apache-2.0
"""Raw data plane as an out-of-tree gRPC service.

The methods here use an identity codec, so a request or response body is the
frame from :mod:`lmcache.v1.transport.raw_frame` and nothing in between:
no protobuf, no msgpack, one copy per tensor on each side. They sit beside the
generated services instead of changing the ``.proto`` schema, so an older
client is unaffected and a newer one can fall back on ``UNIMPLEMENTED``.

Handlers are plain functions: ``grpc.aio`` runs them on the server's migration
pool, and the sync server runs them on its own workers, so a batch does not
serialize against other clients' batches.
"""

# Standard
from typing import Any

# Third Party
import grpc
import numpy as np
import torch

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.transport.raw_frame import (
    DTYPE_BY_ID,
    DTYPE_IDS,
    KIND_RESPONSE,
    KIND_RETRIEVE,
    KIND_STORE,
    FrameEntry,
    FrameError,
    TensorSpec,
    build_frame,
    decode_frame,
)

logger = init_logger(__name__)

SERVICE = "lmcache.mp.RawTransfer"
COMMIT_BATCH = "CommitStoreBatch"
RETRIEVE_BATCH = "RetrieveBatch"

_FULL_NAMES = {
    COMMIT_BATCH: f"/{SERVICE}/{COMMIT_BATCH}",
    RETRIEVE_BATCH: f"/{SERVICE}/{RETRIEVE_BATCH}",
}

_OK = b"\x01"
_FAIL = b"\x00"

_TORCH_DTYPES = {
    "uint8": torch.uint8,
    "int8": torch.int8,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "fp8_e4m3": torch.float8_e4m3fn,
}


def _raw_bytes(tensor: torch.Tensor) -> np.ndarray:
    """A tensor's bytes as a uint8 view (fp8 has no numpy dtype)."""
    flat = tensor.reshape(-1)
    return flat.view(torch.uint8).numpy()


def _identity(value: Any) -> Any:
    """Identity codec: the body is already the frame."""
    return value


def _views_to_tensors(frame, entry_index: int, views, offset: int) -> "tuple[list[torch.Tensor], int]":
    """Turn one entry's payload views into tensors without copying."""
    entry = frame.entries[entry_index]
    tensors: list[torch.Tensor] = []
    for spec in entry.tensors:
        view = views[offset]
        offset += 1
        name = DTYPE_BY_ID[spec.dtype]
        dtype = _TORCH_DTYPES[name]
        tensor = torch.frombuffer(view, dtype=dtype)
        if tuple(tensor.shape) != spec.shape:
            tensor = tensor.reshape(spec.shape)
        tensors.append(tensor)
    return tensors, offset


def _dtype_id(tensor: torch.Tensor) -> int:
    """Map a torch dtype to the frame's fixed dtype id."""
    for name, dtype in _TORCH_DTYPES.items():
        if tensor.dtype is dtype:
            return DTYPE_IDS[name]
    raise FrameError(f"unsupported tensor dtype {tensor.dtype}")


class RawTransferService(grpc.GenericRpcHandler):
    """Serve the two raw methods for one engine-driven module."""

    def __init__(self, module: Any) -> None:
        self._module = module

    def service(self, handler_call_details: grpc.HandlerCallDetails):
        method = handler_call_details.method
        if method not in _FULL_NAMES.values():
            return None
        handler = self._commit if method == _FULL_NAMES[COMMIT_BATCH] else self._retrieve
        return grpc.unary_unary_rpc_method_handler(
            handler,
            request_deserializer=_identity,
            response_serializer=_identity,
        )

    def _commit(self, frame: bytes, context: grpc.ServicerContext) -> bytes:
        try:
            decoded = decode_frame(frame)
        except FrameError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"bad frame: {exc}")
            raise
        if decoded.kind != KIND_STORE:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "expected a store frame")
            raise RuntimeError("unreachable")

        entries = []
        offset = 0
        for index in range(len(decoded.entries)):
            tensors, offset = _views_to_tensors(decoded, index, decoded.views, offset)
            entry = decoded.entries[index]
            entries.append(
                (
                    entry.key,
                    entry.instance_id,
                    entry.chunk_start,
                    entry.chunk_count,
                    tensors,
                )
            )
        try:
            self._module.commit_store_batch_raw(entries)
        except ValueError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
            raise
        return _OK

    def _retrieve(self, frame: bytes, context: grpc.ServicerContext) -> bytes:
        try:
            decoded = decode_frame(frame)
        except FrameError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"bad frame: {exc}")
            raise
        if decoded.kind != KIND_RETRIEVE:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "expected a retrieve frame")
            raise RuntimeError("unreachable")

        requests = [
            (e.key, e.instance_id, e.chunk_start, e.chunk_count) for e in decoded.entries
        ]
        try:
            results = self._module.retrieve_batch_raw(requests)
        except ValueError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
            raise

        out_entries: list[FrameEntry] = []
        sources: list[np.ndarray] = []
        for request, chunks in zip(decoded.entries, results, strict=True):
            specs: list[TensorSpec] = []
            if chunks is not None:
                for tensor in chunks:
                    specs.append(
                        TensorSpec(
                            dtype=_dtype_id(tensor),
                            shape=tuple(tensor.shape),
                            nbytes=tensor.numel() * tensor.element_size(),
                        )
                    )
                    sources.append(_raw_bytes(tensor))
            out_entries.append(
                FrameEntry(
                    key=request.key,
                    instance_id=request.instance_id,
                    chunk_start=request.chunk_start,
                    chunk_count=request.chunk_count,
                    tensors=specs,
                )
            )
        # gRPC requires an exact ``bytes`` body; a C++ peer can hand its own
        # buffer to the transport and skip this conversion.
        return bytes(build_frame(KIND_RESPONSE, out_entries, sources))


def register_raw_transfer_service(server: Any, module: Any) -> None:
    """Attach the raw service to a gRPC server (sync or aio)."""
    server.add_generic_rpc_handlers((RawTransferService(module),))
    logger.info("Raw data plane registered: %s", ", ".join(_FULL_NAMES.values()))


__all__ = [
    "COMMIT_BATCH",
    "RETRIEVE_BATCH",
    "SERVICE",
    "register_raw_transfer_service",
]
