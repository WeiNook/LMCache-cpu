# SPDX-License-Identifier: Apache-2.0
"""Peer locality: decide whether an RPC came from the server's own host.

The SHM-backed L1 pool is only usable by clients on the same host, because a
client maps the server's POSIX segment *by name*. A remote client that receives
a pool name either fails to map it (and falls back to an inline strategy) or,
far worse, maps an unrelated segment that happens to share the name on its own
host and writes KV into a foreign pool. The server therefore advertises the
pool only to callers it can prove are local.

Locality comes from the transport:

- gRPC exposes ``context.peer()`` (``"ipv4:127.0.0.1:53246"``), which this
  module classifies against the host's own addresses.
- The ZMQ request transport exposes no peer address per request, so it reports
  ``None`` (unknown) and the server falls back to ``LMCACHE_SHM_PEERS``.

The value is delivered to handlers through a thread-local rather than a new RPC
parameter, so no request/response schema changes: every dispatch site enters
:func:`peer_locality_scope` right before it calls the handler, and handlers read
:func:`current_peer_locality`. Affinity worker threads are reused across
requests, so each dispatch must set the value explicitly, including ``None``.
"""

# Standard
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Callable, Iterator, Optional
import ipaddress
import re
import socket
import threading

# Third Party
import psutil

# First Party
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)

_state = threading.local()

_PEER_RE = re.compile(r"^(?P<kind>[a-z0-9+]+):(?P<rest>.*)$")
_IPV6_RE = re.compile(r"^\[(?P<host>[^\]]+)\](?::(?P<port>\d+))?$")


def set_peer_locality(value: Optional[bool]) -> None:
    """Record the current request's peer locality on this thread."""
    _state.value = value


def current_peer_locality() -> Optional[bool]:
    """Return ``True``/``False`` for a known peer, or ``None`` when unknown."""
    return getattr(_state, "value", None)


@contextmanager
def peer_locality_scope(value: Optional[bool]) -> Iterator[None]:
    """Run a handler call with ``value`` as the thread's peer locality."""
    previous = getattr(_state, "value", None)
    _state.value = value
    try:
        yield
    finally:
        _state.value = previous


def invoke_with_peer_locality(
    value: Optional[bool],
    handler: Callable[..., Any],
    payloads: tuple,
) -> Any:
    """Run ``handler(*payloads)`` with ``value`` as the thread's locality.

    Used by transports that submit handlers to worker pools, so a reused
    affinity thread never leaks a previous request's locality.
    """
    with peer_locality_scope(value):
        return handler(*payloads)


@lru_cache(maxsize=1)
def _local_addresses() -> frozenset:
    """Return every address that identifies this host (cached).

    Includes loopback and all interface addresses reported by ``psutil``, so a
    client connecting over the host's LAN address (a common deployment) still
    counts as local.
    """
    hosts = {"127.0.0.1", "::1"}
    try:
        for _, addrs in psutil.net_if_addrs().items():
            for addr in addrs:
                if addr.family in (socket.AF_INET, socket.AF_INET6):
                    hosts.add(addr.address.split("%", 1)[0])
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Cannot enumerate local interface addresses: %s", exc)
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None):
            hosts.add(info[4][0].split("%", 1)[0])
    except Exception:  # pragma: no cover - hostname may not resolve
        pass
    parsed = set()
    for host in hosts:
        try:
            parsed.add(ipaddress.ip_address(host))
        except ValueError:
            continue
    return frozenset(parsed)


def _peer_host(peer: str) -> Optional[str]:
    """Extract the host part of a gRPC peer string."""
    match = _PEER_RE.match(peer)
    if match is None:
        return None
    kind = match.group("kind")
    rest = match.group("rest")
    if kind in ("unix", "unix-abstract"):
        return "unix"
    bracketed = _IPV6_RE.match(rest)
    if bracketed is not None:
        return bracketed.group("host")
    # ipv4: "1.2.3.4:port"; drop the port.
    if rest.count(":") == 1:
        return rest.split(":", 1)[0]
    return rest.rsplit(":", 1)[0] if ":" in rest else rest


def is_local_peer(peer: Optional[str]) -> Optional[bool]:
    """Classify a transport peer string as local, remote, or unknown.

    Args:
        peer: gRPC peer string, or ``None`` when the transport cannot report
            one (the ZMQ request transport).

    Returns:
        ``True`` when the peer address is one of this host's own addresses,
        ``False`` when it is a different host, ``None`` when it cannot be
        determined.
    """
    if not peer:
        return None
    host = _peer_host(peer)
    if host is None:
        return None
    if host == "unix":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return None
    if address.is_loopback:
        return True
    return address in _local_addresses()
