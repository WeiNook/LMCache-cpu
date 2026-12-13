# SPDX-License-Identifier: Apache-2.0
"""Raw binary frame for the LMCache data plane.

The frame is the whole payload of a gRPC method that uses an identity codec, so
no protobuf or msgpack sits on the data path: the sender fills it with exactly
one copy of each tensor and the receiver parses it into memoryviews with no
copy at all. Integers are fixed-width little-endian, so parsing is O(tensors)
with no per-value tags.

Layout (see ``perf/DATA_PLANE_SPEC.md``):

    header   40 B  magic u32 | version u16 | kind u16 | entries u32 |
                   table_len u32 | payload_len u64 | flags u64 | reserved u64
    table    var   per entry: key_len u16 | key bytes | instance u64 |
                   chunk_start u32 | chunk_count u32 | tensor_count u32 |
                   per tensor: dtype u8 | ndim u8 | dims u32*n | nbytes u64
    payload  var   the tensors, in table order, back to back, no padding

``key`` keeps the existing key encoding from the control plane; this frame never
redefines it.
"""

from dataclasses import dataclass, field
import struct
from typing import Iterable, Sequence, Tuple

import numpy as np

MAGIC = 0x31434D4C  # "LMC1" little-endian
VERSION = 1

KIND_STORE = 1
KIND_RETRIEVE = 2
KIND_RESPONSE = 3

FLAG_COMPRESSED = 1 << 0
_SUPPORTED_FLAGS = 0

_HEADER = struct.Struct("<IHHIIQQQ")
assert _HEADER.size == 40

_ENTRY_PREFIX = struct.Struct("<H")
_INSTANCE = struct.Struct("<Q")
_RANGE = struct.Struct("<II")
_TENSOR_COUNT = struct.Struct("<I")
_TENSOR_HEAD = struct.Struct("<BB")
_TENSOR_TAIL = struct.Struct("<Q")

# Frame dtype ids. Fixed on purpose: a torch dtype name would drag the torch
# enum into the wire and make a C++ peer depend on our version's spelling.
DTYPE_IDS = {
    "uint8": 1,
    "float16": 2,
    "bfloat16": 3,
    "float32": 4,
    "int8": 5,
    "fp8_e4m3": 6,
}
DTYPE_BY_ID = {value: key for key, value in DTYPE_IDS.items()}

_MAX_SHAPE_DIMS = 8


class FrameError(ValueError):
    """A frame that cannot be decoded as this version describes it."""


@dataclass(frozen=True)
class TensorSpec:
    """One tensor inside a frame: dtype id, shape, byte length."""

    dtype: int
    shape: Tuple[int, ...]
    nbytes: int

    def __post_init__(self) -> None:
        if self.dtype not in DTYPE_BY_ID:
            raise FrameError(f"unknown dtype id {self.dtype}")
        if not 1 <= len(self.shape) <= _MAX_SHAPE_DIMS:
            raise FrameError(f"shape must have 1..{_MAX_SHAPE_DIMS} dims, got {self.shape}")
        if self.nbytes < 0:
            raise FrameError("nbytes must be >= 0")


@dataclass
class FrameEntry:
    """One key's page of chunks plus the tensors that belong to it."""

    key: bytes
    instance_id: int
    chunk_start: int
    chunk_count: int
    tensors: list[TensorSpec] = field(default_factory=list)


@dataclass(frozen=True)
class DecodedFrame:
    """A parsed frame: entries plus zero-copy views into the original buffer."""

    kind: int
    entries: Tuple[FrameEntry, ...]
    payload: memoryview
    # (entry index, tensor index) order matches ``payload`` slicing
    views: Tuple[memoryview, ...]


def _encode_table(entries: Sequence[FrameEntry]) -> bytes:
    chunks = []
    for entry in entries:
        chunks.append(_ENTRY_PREFIX.pack(len(entry.key)))
        chunks.append(entry.key)
        chunks.append(_INSTANCE.pack(entry.instance_id))
        chunks.append(_RANGE.pack(entry.chunk_start, entry.chunk_count))
        chunks.append(_TENSOR_COUNT.pack(len(entry.tensors)))
        for spec in entry.tensors:
            chunks.append(_TENSOR_HEAD.pack(spec.dtype, len(spec.shape)))
            for dim in spec.shape:
                chunks.append(struct.pack("<I", dim))
            chunks.append(_TENSOR_TAIL.pack(spec.nbytes))
    return b"".join(chunks)


def payload_size(entries: Sequence[FrameEntry]) -> int:
    """Bytes the payload region needs for these entries."""
    return sum(spec.nbytes for entry in entries for spec in entry.tensors)


def build_frame(
    kind: int,
    entries: Sequence[FrameEntry],
    sources: Iterable[np.ndarray],
) -> bytearray:
    """Build a frame, copying each tensor exactly once.

    Args:
        kind: ``KIND_STORE`` or ``KIND_RETRIEVE``.
        entries: Entries in payload order.
        sources: Arrays whose flattened ``uint8`` view fills the payload, in the
            same order as the entries' tensor specs.

    Returns:
        The frame. One ``np.copyto`` per tensor, nothing else.
    """
    table = _encode_table(entries)
    total_payload = payload_size(entries)
    frame = bytearray(_HEADER.size + len(table) + total_payload)
    _HEADER.pack_into(
        frame,
        0,
        MAGIC,
        VERSION,
        kind,
        len(entries),
        len(table),
        total_payload,
        0,
        0,
    )
    frame[_HEADER.size : _HEADER.size + len(table)] = table

    offset = _HEADER.size + len(table)
    expected = iter(spec.nbytes for entry in entries for spec in entry.tensors)
    for array in sources:
        flat = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
        nbytes = int(flat.nbytes)
        want = next(expected, None)
        if want is None or want != nbytes:
            raise FrameError(f"tensor is {nbytes} B but its spec says {want} B")
        if nbytes:
            np.copyto(
                np.frombuffer(frame, dtype=np.uint8, count=nbytes, offset=offset),
                flat,
            )
        offset += nbytes
    if next(expected, None) is not None:
        raise FrameError("fewer tensors than the entries describe")
    return frame


def encode_frame(
    kind: int,
    entries: Sequence[FrameEntry],
    sources: Iterable[np.ndarray],
) -> bytes:
    """Build a frame as ``bytes`` with two large contiguous copies.

    ``build_frame`` fills a ``bytearray`` in place (one copy), which suits a
    peer that can hand that buffer to the transport directly. Python's gRPC
    requires an exact ``bytes`` body, so converting the bytearray afterwards
    would cost a second, scattered copy; joining per-tensor ``tobytes()``
    results instead keeps both copies large and sequential.
    """
    table = _encode_table(entries)
    total_payload = payload_size(entries)
    parts = [
        _HEADER.pack(
            MAGIC,
            VERSION,
            kind,
            len(entries),
            len(table),
            total_payload,
            0,
            0,
        ),
        table,
    ]
    expected = iter(spec.nbytes for entry in entries for spec in entry.tensors)
    for array in sources:
        flat = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
        nbytes = int(flat.nbytes)
        want = next(expected, None)
        if want is None or want != nbytes:
            raise FrameError(f"tensor is {nbytes} B but its spec says {want} B")
        parts.append(flat.tobytes())
    if next(expected, None) is not None:
        raise FrameError("fewer tensors than the entries describe")
    return b"".join(parts)


def decode_frame(buffer: bytes | bytearray | memoryview) -> DecodedFrame:
    """Parse a frame into entries and zero-copy payload views."""
    view = memoryview(buffer)
    if len(view) < _HEADER.size:
        raise FrameError(f"frame is {len(view)} B, shorter than the header")
    magic, version, kind, entry_count, table_len, payload_len, flags, _ = _HEADER.unpack_from(view, 0)
    if magic != MAGIC:
        raise FrameError(f"bad magic {magic:#x}")
    if version != VERSION:
        raise FrameError(f"unsupported frame version {version}")
    if flags & ~_SUPPORTED_FLAGS:
        raise FrameError(f"unsupported flags {flags:#x}")
    if kind not in (KIND_STORE, KIND_RETRIEVE, KIND_RESPONSE):
        raise FrameError(f"unknown frame kind {kind}")

    table_end = _HEADER.size + table_len
    payload_end = table_end + payload_len
    if payload_end != len(view):
        raise FrameError(
            f"frame is {len(view)} B but header describes {payload_end} B"
        )

    entries: list[FrameEntry] = []
    pos = _HEADER.size
    for _ in range(entry_count):
        if pos + _ENTRY_PREFIX.size > table_end:
            raise FrameError("entry table is truncated")
        (key_len,) = _ENTRY_PREFIX.unpack_from(view, pos)
        pos += _ENTRY_PREFIX.size
        if pos + key_len > table_end:
            raise FrameError("key overruns the entry table")
        key = bytes(view[pos : pos + key_len])
        pos += key_len
        if pos + _INSTANCE.size + _RANGE.size + _TENSOR_COUNT.size > table_end:
            raise FrameError("entry header is truncated")
        (instance_id,) = _INSTANCE.unpack_from(view, pos)
        pos += _INSTANCE.size
        chunk_start, chunk_count = _RANGE.unpack_from(view, pos)
        pos += _RANGE.size
        (tensor_count,) = _TENSOR_COUNT.unpack_from(view, pos)
        pos += _TENSOR_COUNT.size

        tensors: list[TensorSpec] = []
        for _ in range(tensor_count):
            if pos + _TENSOR_HEAD.size > table_end:
                raise FrameError("tensor header is truncated")
            dtype, ndim = _TENSOR_HEAD.unpack_from(view, pos)
            pos += _TENSOR_HEAD.size
            if ndim > _MAX_SHAPE_DIMS:
                raise FrameError(f"tensor has {ndim} dims")
            need = 4 * ndim + _TENSOR_TAIL.size
            if pos + need > table_end:
                raise FrameError("tensor shape overruns the entry table")
            dims = struct.unpack_from(f"<{ndim}I", view, pos)
            pos += 4 * ndim
            (nbytes,) = _TENSOR_TAIL.unpack_from(view, pos)
            pos += _TENSOR_TAIL.size
            tensors.append(TensorSpec(dtype=dtype, shape=tuple(dims), nbytes=nbytes))
        entries.append(
            FrameEntry(
                key=key,
                instance_id=instance_id,
                chunk_start=chunk_start,
                chunk_count=chunk_count,
                tensors=tensors,
            )
        )

    payload = view[table_end:payload_end]
    views: list[memoryview] = []
    offset = 0
    for entry in entries:
        for spec in entry.tensors:
            end = offset + spec.nbytes
            if end > payload_len:
                raise FrameError("tensor overruns the payload")
            views.append(payload[offset:end])
            offset = end
    if offset != payload_len:
        raise FrameError(f"{payload_len - offset} payload bytes are not described by any tensor")

    return DecodedFrame(kind=kind, entries=tuple(entries), payload=payload, views=tuple(views))
