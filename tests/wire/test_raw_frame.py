# SPDX-License-Identifier: Apache-2.0
"""Frame codec tests: layout, one-copy build, zero-copy parse, rejections."""

import struct

import numpy as np
import pytest

from lmcache.v1.transport import raw_frame
from lmcache.v1.transport.raw_frame import (
    FrameEntry,
    FrameError,
    TensorSpec,
    build_frame,
    decode_frame,
    payload_size,
)


def _entries():
    a = np.arange(64, dtype=np.uint8)
    b = np.arange(128, dtype=np.float16)
    spec_a = TensorSpec(dtype=raw_frame.DTYPE_IDS["uint8"], shape=(8, 8), nbytes=a.nbytes)
    spec_b = TensorSpec(dtype=raw_frame.DTYPE_IDS["float16"], shape=(8, 16), nbytes=b.nbytes)
    entry_a = FrameEntry(key=b"key-a", instance_id=7, chunk_start=0, chunk_count=2, tensors=[spec_a])
    entry_b = FrameEntry(key=b"key-bb", instance_id=7, chunk_start=2, chunk_count=0, tensors=[spec_b])
    return [entry_a, entry_b], [a, b]


def test_header_layout_is_fixed_at_40_bytes() -> None:
    assert struct.calcsize("<IHHIIQQQ") == 40


def test_build_and_decode_round_trip() -> None:
    entries, sources = _entries()
    frame = build_frame(raw_frame.KIND_STORE, entries, sources)
    decoded = decode_frame(frame)

    assert decoded.kind == raw_frame.KIND_STORE
    assert len(decoded.entries) == 2
    first, second = decoded.entries
    assert first.key == b"key-a" and first.chunk_count == 2
    assert second.key == b"key-bb" and second.chunk_count == 0
    assert first.tensors[0].shape == (8, 8)
    assert second.tensors[0].shape == (8, 16)
    assert len(decoded.views) == 2
    assert bytes(decoded.views[0]) == sources[0].tobytes()
    assert bytes(decoded.views[1]) == sources[1].tobytes()
    assert len(decoded.payload) == payload_size(entries)


def test_decode_is_zero_copy() -> None:
    """Views must point into the frame buffer, not into a copy."""
    entries, sources = _entries()
    frame = build_frame(raw_frame.KIND_STORE, entries, sources)
    decoded = decode_frame(frame)
    view = decoded.views[0]
    assert isinstance(view.obj, memoryview) or isinstance(view.obj, bytearray)
    # Mutating the frame must be visible through the view: proof of no copy.
    offset = len(frame) - len(decoded.payload)
    frame[offset] ^= 0xFF
    assert bytes(view[0:1]) == bytes([sources[0][0] ^ 0xFF])


def test_payload_offsets_are_contiguous() -> None:
    entries, sources = _entries()
    frame = build_frame(raw_frame.KIND_STORE, entries, sources)
    table_len = struct.unpack_from("<I", frame, 12)[0]
    payload_start = 40 + table_len
    assert frame[payload_start : payload_start + sources[0].nbytes] == sources[0].tobytes()


def test_rejects_bad_magic_version_and_truncation() -> None:
    entries, sources = _entries()
    frame = build_frame(raw_frame.KIND_STORE, entries, sources)

    broken = bytearray(frame)
    broken[0] ^= 0xFF
    with pytest.raises(FrameError, match="magic"):
        decode_frame(broken)

    broken = bytearray(frame)
    struct.pack_into("<H", broken, 4, 99)
    with pytest.raises(FrameError, match="version"):
        decode_frame(broken)

    with pytest.raises(FrameError):
        decode_frame(frame[:-1])

    with pytest.raises(FrameError, match="header describes"):
        decode_frame(frame + b"\x00")


def test_rejects_tensor_size_mismatch() -> None:
    entries, _ = _entries()
    with pytest.raises(FrameError, match="fewer tensors"):
        build_frame(raw_frame.KIND_STORE, entries, [np.zeros(64, dtype=np.uint8)])
    with pytest.raises(FrameError, match="B but its spec"):
        build_frame(
            raw_frame.KIND_STORE,
            entries,
            [np.zeros(63, dtype=np.uint8), np.zeros(128, dtype=np.float16)],
        )


def test_empty_entry_list_is_valid() -> None:
    frame = build_frame(raw_frame.KIND_RESPONSE, [], [])
    decoded = decode_frame(frame)
    assert decoded.entries == ()
    assert len(decoded.payload) == 0
