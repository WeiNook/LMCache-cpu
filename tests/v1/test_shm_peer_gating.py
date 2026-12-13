# SPDX-License-Identifier: Apache-2.0
"""Tests for SHM pool peer gating.

The server's L1 pool is a POSIX segment on the server's host. Advertising its
name to a client on another host either fails to map (and the worker silently
degrades to inline) or maps an unrelated same-named segment on that host. These
tests pin the decision logic, which is transport-independent.
"""

import pytest

from lmcache.v1.multiprocess import peer_locality
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)


def test_loopback_and_unknown_peers() -> None:
    assert peer_locality.is_local_peer("ipv4:127.0.0.1:4000") is True
    assert peer_locality.is_local_peer("ipv6:[::1]:4000") is True
    assert peer_locality.is_local_peer("unix:/tmp/lmc.sock") is True
    assert peer_locality.is_local_peer(None) is None
    assert peer_locality.is_local_peer("ipv4:203.0.113.7:4000") is False


def test_thread_locality_scope_restores_previous() -> None:
    assert peer_locality.current_peer_locality() is None
    with peer_locality.peer_locality_scope(True):
        assert peer_locality.current_peer_locality() is True
        with peer_locality.peer_locality_scope(None):
            assert peer_locality.current_peer_locality() is None
        assert peer_locality.current_peer_locality() is True
    assert peer_locality.current_peer_locality() is None


def _bare_module(shm_name: str, pool_size: int) -> EngineDrivenTransferModule:
    """Build the module without a server context, for decision-logic tests."""
    module = object.__new__(EngineDrivenTransferModule)
    module._shm_pool_info = {"shm_name": shm_name, "pool_size": pool_size}
    return module


@pytest.mark.parametrize(
    ("mode", "locality", "expected_name"),
    [
        # Poolless server: nothing to advertise regardless of policy.
        ("auto", True, "lmc_l1"),
        ("auto", False, ""),
        ("auto", None, "lmc_l1"),
        ("local", True, "lmc_l1"),
        ("local", False, ""),
        ("local", None, ""),
        ("all", True, "lmc_l1"),
        ("all", False, "lmc_l1"),
        ("all", None, "lmc_l1"),
    ],
)
def test_advertised_pool_follows_policy(
    monkeypatch: pytest.MonkeyPatch, mode: str, locality: bool | None, expected_name: str
) -> None:
    monkeypatch.setenv("LMCACHE_SHM_PEERS", mode)
    module = _bare_module("lmc_l1", 2 * 1024**3)
    with peer_locality.peer_locality_scope(locality):
        shm_name, pool_size = module._advertised_shm_pool()
    assert shm_name == expected_name
    assert pool_size == (2 * 1024**3 if expected_name else 0)


def test_no_pool_configured() -> None:
    module = _bare_module("", 0)
    assert module._advertised_shm_pool() == ("", 0)
