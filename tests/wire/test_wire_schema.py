# SPDX-License-Identifier: Apache-2.0
"""Golden checks for the client/server wire format.

These tests exist so an internal change can never silently alter the bytes that
peer implementations parse. The expectations below are *frozen*: update them
only together with every client that speaks this protocol.

Covered:
- the inline tensor envelope (``TensorEnvelope`` / ``TensorFrame``) bytes and
  field order, which is what a worker sends in ``commit_store``;
- the ``REGISTER_KV_CACHE_ENGINE_DRIVEN_CONTEXT`` response fields and bytes,
  which carry the SHM pool advertisement;
- the legacy ZMQ operation ids, which a hand-written client may still emit.
"""

import dataclasses
import hashlib

import msgspec
import torch

from lmcache.v1.common.custom_types import RegisterEngineDrivenContextResponse
from lmcache.v1.transport.tensor_wire import (
    TensorEnvelope,
    TensorFrame,
    decode_tensors,
    encode_tensors,
)
from lmcache.v1.transport.zmq.wire import LEGACY_OPERATION_IDS

# Frozen bytes for encode_tensors([torch.arange(16, dtype=torch.float16)]).
_GOLDEN_ENVELOPE_SHA256 = "0c64124993e3a8af72916461c5a5f40c2677510ab08be7c16ee3e82440d58c8a"
_GOLDEN_ENVELOPE_LEN = 81

# Frozen bytes for a default RegisterEngineDrivenContextResponse().
_GOLDEN_REGISTER_RESPONSE_HEX = (
    "83a873686d5f6e616d65a0a9706f6f6c5f73697a6500ad6e756c6c5f626c6f636b5f696400"
)


def _sample_tensor() -> torch.Tensor:
    return torch.arange(16, dtype=torch.float16)


def test_tensor_envelope_bytes_are_frozen() -> None:
    """The inline envelope must serialize to the exact same bytes."""
    payload = encode_tensors([_sample_tensor()])
    assert len(payload) == _GOLDEN_ENVELOPE_LEN
    assert hashlib.sha256(payload).hexdigest() == _GOLDEN_ENVELOPE_SHA256


def test_tensor_envelope_field_order_is_frozen() -> None:
    """Field names and order are part of the contract for strict decoders."""
    assert TensorEnvelope.__struct_fields__ == ("version", "tensors")
    assert TensorFrame.__struct_fields__ == ("dtype", "shape", "data")


def test_tensor_envelope_round_trip_preserves_bytes() -> None:
    """Decoding returns a view with identical dtype, shape, and values."""
    tensor = _sample_tensor()
    payload = encode_tensors([tensor])
    (decoded,) = decode_tensors(
        payload,
        expected_shape=tensor.shape,
        expected_dtype=tensor.dtype,
        expected_count=1,
    )
    assert decoded.dtype == tensor.dtype
    assert tuple(decoded.shape) == tuple(tensor.shape)
    assert decoded.tolist() == tensor.tolist()


def test_register_response_fields_are_frozen() -> None:
    """The registration response must keep its field set, order, and bytes."""
    names = [field.name for field in dataclasses.fields(RegisterEngineDrivenContextResponse)]
    assert names == ["shm_name", "pool_size", "null_block_id"]
    encoded = msgspec.msgpack.encode(RegisterEngineDrivenContextResponse())
    assert encoded.hex() == _GOLDEN_REGISTER_RESPONSE_HEX


def test_legacy_operation_ids_are_frozen() -> None:
    """Hand-written clients still emit these ids; they must never be reused."""
    expected = {
        "register_kv_cache": 1,
        "unregister_kv_cache": 2,
        "register_q_cache": 3,
        "unregister_q_cache": 4,
        "store_q": 5,
        "store": 6,
        "retrieve": 7,
        "lookup": 8,
        "query_prefetch_status": 9,
        "wait_prefetch_status": 10,
        "free_lookup_locks": 12,
        "end_session": 13,
        "register_kv_cache_engine_driven_context": 14,
        "unregister_kv_cache_engine_driven_context": 15,
        "prepare_store": 16,
        "commit_store": 17,
        "prepare_retrieve": 18,
        "commit_retrieve": 19,
    }
    for operation, op_id in expected.items():
        assert LEGACY_OPERATION_IDS[operation] == op_id
