# SPDX-License-Identifier: Apache-2.0
"""Method-oriented client built directly from generated gRPC descriptors."""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
from typing import Any, Callable
import functools
import socket
import threading
import time
import uuid

# Third Party
import grpc

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.transport.futures import MessagingFuture, MessagingStream
from lmcache.v1.transport.grpc.auth import (
    GrpcClientAuthenticationInterceptor,
)
from lmcache.v1.transport.grpc.descriptors import (
    client_method_name,
    iter_methods,
)
from lmcache.v1.transport.grpc.endpoint import (
    CLIENT_ID_METADATA_KEY,
    parse_grpc_target,
)
from lmcache.v1.transport.grpc.method_registry import (
    GrpcMethodCodec,
    get_method_codec_registry,
)
from lmcache.v1.transport.grpc.utils import GRPC_CHANNEL_OPTIONS, request_error
from lmcache.v1.transport.request_client import RequestClient

# A ZMQ socket greets every new connection with this 10-byte ZMTP signature.
_ZMTP_SIGNATURE_LEN = 10
_PEER_PROBE_TIMEOUT_S = 1.0
_PEER_PROBE_INTERVAL_S = 5.0

logger = init_logger(__name__)


def _peer_speaks_zmtp(host: str, port: int) -> bool:
    """Return whether the server at ``host:port`` greets like a ZMQ socket.

    Args:
        host: Server host.
        port: Server TCP port.

    Returns:
        True if the first bytes the server sends are a ZMTP signature. False if
        it sends anything else, nothing in time, or refuses the connection
        (for example while it is still starting).
    """
    greeting = b""
    try:
        with socket.create_connection((host, port), _PEER_PROBE_TIMEOUT_S) as sock:
            sock.settimeout(_PEER_PROBE_TIMEOUT_S)
            while len(greeting) < _ZMTP_SIGNATURE_LEN:
                chunk = sock.recv(_ZMTP_SIGNATURE_LEN - len(greeting))
                if not chunk:
                    break
                greeting += chunk
    except OSError:
        return False
    return (
        len(greeting) == _ZMTP_SIGNATURE_LEN
        and greeting[0] == 0xFF
        and greeting[-1] == 0x7F
    )


def _tcp_host_port(target: str) -> tuple[str, int] | None:
    """Return ``(host, port)`` for a TCP gRPC target, or None for other targets."""
    if target.startswith("unix:"):
        return None
    host, sep, port = target.rpartition(":")
    if not sep or not port.isdigit():
        return None
    return host.strip("[]"), int(port)


def _identity(value: Any) -> Any:
    """Identity codec: a raw frame body is already the payload."""
    return value


@dataclass(frozen=True)
class _ClientRpc:
    stub_method: Any
    codec: GrpcMethodCodec


ClientRpcCallable = Callable[..., MessagingFuture[Any] | MessagingStream[Any]]


class GrpcMultiprocessClient(RequestClient):
    """Expose generated unary and server-streaming RPCs as client methods."""

    # Raw data plane method names (identity codec; see raw_frame.py).
    _RAW_COMMIT = "/lmcache.mp.RawTransfer/CommitStoreBatch"
    _RAW_RETRIEVE = "/lmcache.mp.RawTransfer/RetrieveBatch"

    def __init__(self, server_url: str, api_key: str | None = None) -> None:
        target = parse_grpc_target(server_url)
        self._server_url = server_url
        channel: grpc.Channel = grpc.insecure_channel(
            target, options=GRPC_CHANNEL_OPTIONS
        )
        if api_key is not None:
            channel = grpc.intercept_channel(
                channel, GrpcClientAuthenticationInterceptor(api_key)
            )
        self._channel = channel
        # Calls wait for the server to come up (wait_for_ready), so a ZMQ
        # server on the port would otherwise look like one that never starts.
        self._wrong_transport: str | None = None
        self._pending: set[grpc.Future] = set()
        self._pending_lock = threading.Lock()
        self._next_probe_at = 0.0
        self._connectivity_callback: Callable[[grpc.ChannelConnectivity], None] | None
        self._connectivity_callback = None
        peer = _tcp_host_port(target)
        if peer is not None:
            self._connectivity_callback = functools.partial(
                self._on_connectivity, *peer
            )
            self._channel.subscribe(self._connectivity_callback, try_to_connect=False)
        stubs: dict[str, Any] = {}
        self._rpc_methods: dict[str, _ClientRpc] = {}
        codec_registry = get_method_codec_registry()
        for binding, method in iter_methods():
            service_name = binding.descriptor.name
            stub = stubs.get(service_name)
            if stub is None:
                stub_class = getattr(binding.grpc_module, f"{service_name}Stub")
                stub = stub_class(self._channel)
                stubs[service_name] = stub
            name = client_method_name(method.name)
            if name in self._rpc_methods:
                raise RuntimeError(f"Duplicate gRPC client method: {name}")
            self._rpc_methods[name] = _ClientRpc(
                stub_method=getattr(stub, method.name),
                codec=codec_registry.by_full_name[method.full_name],
            )
        self._metadata = ((CLIENT_ID_METADATA_KEY, uuid.uuid4().bytes),)
        self._raw_unavailable = False

    def __getattr__(self, name: str) -> ClientRpcCallable:
        """Resolve a generated RPC as a method-oriented client call."""
        rpc = self._rpc_methods.get(name)
        if rpc is None:
            raise AttributeError(
                f"{self.__class__.__name__!r} has no attribute {name!r}"
            )

        def invoke(
            *args: Any, **kwargs: Any
        ) -> MessagingFuture[Any] | MessagingStream[Any]:
            return self._call(rpc, args, kwargs)

        return invoke

    def __dir__(self) -> list[str]:
        """Include descriptor-derived RPC methods in introspection output."""
        return sorted(set(super().__dir__()) | set(self._rpc_methods))

    def cb_register_rope_v3(self, *args: Any, **kwargs: Any) -> MessagingFuture[Any]:
        """Call the compatibility alias for ``CbRegisterRope``."""
        return self.cb_register_rope(*args, **kwargs)

    def cb_unregister_rope_v3(self, *args: Any, **kwargs: Any) -> MessagingFuture[Any]:
        """Call the compatibility alias for ``CbUnregisterRope``."""
        return self.cb_unregister_rope(*args, **kwargs)

    def cb_retrieve_pre_computed_v3(
        self, *args: Any, **kwargs: Any
    ) -> MessagingFuture[Any]:
        """Call the compatibility alias for ``CbRetrievePreComputed``."""
        return self.cb_retrieve_pre_computed(*args, **kwargs)

    # -- raw data plane -------------------------------------------------
    # The bodies are the frames from lmcache.v1.transport.raw_frame, carried by
    # an identity codec so no protobuf sits on the data path. A server that
    # predates them answers UNIMPLEMENTED; the caller then falls back to the
    # protobuf methods for the rest of the process's life.

    def commit_store_batch_raw(self, frame: Any, timeout: float) -> None:
        """Send one raw store batch; raise ``NotImplementedError`` when absent."""
        call = self._raw_method(self._RAW_COMMIT, timeout)
        try:
            call(frame)
        except grpc.RpcError as exc:
            self._translate_raw_error(exc)

    def retrieve_batch_raw(self, frame: Any, timeout: float) -> Any:
        """Send one raw retrieve batch and return the response frame."""
        call = self._raw_method(self._RAW_RETRIEVE, timeout)
        try:
            return call(frame)
        except grpc.RpcError as exc:
            self._translate_raw_error(exc)
            raise

    def _raw_method(self, full_name: str, timeout: float) -> Any:
        if self._raw_unavailable:
            raise NotImplementedError("the server has no raw data plane")
        return self._channel.unary_unary(
            full_name,
            request_serializer=_identity,
            response_deserializer=_identity,
        )

    def _translate_raw_error(self, exc: grpc.RpcError) -> None:
        if exc.code() is grpc.StatusCode.UNIMPLEMENTED:
            self._raw_unavailable = True
            logger.info(
                "The server does not implement the raw data plane; "
                "falling back to the protobuf transfer path"
            )
            raise NotImplementedError("the server has no raw data plane") from exc
        raise request_error(exc) from exc

    def close(self) -> None:
        """Close the underlying gRPC channel."""
        if self._connectivity_callback is not None:
            self._channel.unsubscribe(self._connectivity_callback)
        self._channel.close()

    def _on_connectivity(
        self, host: str, port: int, state: grpc.ChannelConnectivity
    ) -> None:
        if state is not grpc.ChannelConnectivity.TRANSIENT_FAILURE:
            return
        now = time.monotonic()
        if self._wrong_transport is not None or now < self._next_probe_at:
            return
        self._next_probe_at = now + _PEER_PROBE_INTERVAL_S
        # Runs on gRPC's polling thread, which must not block on the probe.
        threading.Thread(
            target=self._probe_peer,
            args=(host, port),
            daemon=True,
            name="grpc-peer-probe",
        ).start()

    def _probe_peer(self, host: str, port: int) -> None:
        if not _peer_speaks_zmtp(host, port):
            return
        self._wrong_transport = (
            f"The server at {self._server_url} speaks ZMQ, not gRPC. Start "
            "the server with --transport grpc, or use the deprecated "
            f"tcp://{host}:{port} until it is upgraded."
        )
        logger.error("%s", self._wrong_transport)
        with self._pending_lock:
            pending = list(self._pending)
        for call in pending:
            call.cancel()

    def _call(
        self,
        rpc: _ClientRpc,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> MessagingFuture[Any] | MessagingStream[Any]:
        request = rpc.codec.request_encoder(args, kwargs)
        if isinstance(rpc.stub_method, grpc.UnaryStreamMultiCallable):
            call = rpc.stub_method(
                request, metadata=self._metadata, wait_for_ready=True
            )
            self._track(call)

            def read(closed: threading.Event) -> Any:
                try:
                    return rpc.codec.response_decoder(next(call))
                except grpc.RpcError as exc:
                    if self._wrong_transport is not None:
                        raise ConnectionError(self._wrong_transport) from exc
                    raise request_error(exc) from exc

            return MessagingStream(read, call.cancel)
        future: MessagingFuture[Any] = MessagingFuture()
        if self._wrong_transport is not None:
            future.set_exception(ConnectionError(self._wrong_transport))
            return future
        call = rpc.stub_method.future(
            request,
            metadata=self._metadata,
            wait_for_ready=True,
        )

        def on_done(grpc_future: grpc.Future[Any]) -> None:
            if grpc_future.cancelled() and self._wrong_transport is not None:
                future.set_exception(ConnectionError(self._wrong_transport))
                return
            try:
                result = rpc.codec.response_decoder(grpc_future.result())
            except grpc.RpcError as exc:
                error = request_error(exc)
                error.__cause__ = exc
                future.set_exception(error)
            except BaseException as exc:
                future.set_exception(exc)
            else:
                future.set_result(result)

        call.add_done_callback(on_done)
        self._track(call)
        return future

    def _track(self, call: grpc.Future) -> None:
        """Keep ``call`` cancellable until it ends, so a wrong-transport
        verdict can fail it. Checked after adding, so a call cannot slip
        between the verdict and its cancel sweep."""
        with self._pending_lock:
            self._pending.add(call)
        call.add_done_callback(self._untrack)
        if self._wrong_transport is not None:
            call.cancel()

    def _untrack(self, call: grpc.Future) -> None:
        with self._pending_lock:
            self._pending.discard(call)


def _make_client_rpc_method(name: str) -> ClientRpcCallable:
    def rpc_method(
        self: GrpcMultiprocessClient,
        *args: Any,
        **kwargs: Any,
    ) -> MessagingFuture[Any] | MessagingStream[Any]:
        return self._call(self._rpc_methods[name], args, kwargs)

    rpc_method.__name__ = name
    rpc_method.__qualname__ = f"GrpcMultiprocessClient.{name}"
    return rpc_method


def _install_client_rpc_methods() -> None:
    """Install descriptor-derived RPC methods on the concrete client class."""
    for _, method in iter_methods():
        name = client_method_name(method.name)
        if name in GrpcMultiprocessClient.__dict__:
            raise RuntimeError(f"gRPC client method conflicts with {name!r}")
        setattr(GrpcMultiprocessClient, name, _make_client_rpc_method(name))


_install_client_rpc_methods()
