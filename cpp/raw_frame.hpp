// Raw data-plane frame, byte-identical to lmcache/v1/transport/raw_frame.py.
//
// The C++ side exists for one reason: a Python client must copy each tensor into
// a bytearray and then copy the whole thing again into a `bytes` body, because
// gRPC's Python binding refuses anything else. Here the frame is filled once and
// handed to gRPC as a static Slice, so the transport reads it in place.

#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace lmc {

constexpr std::uint32_t kMagic = 0x31434D4C;  // "LMC1", little-endian
constexpr std::uint16_t kVersion = 1;
constexpr std::uint16_t kKindStore = 1;
constexpr std::uint16_t kKindRetrieve = 2;
constexpr std::uint16_t kKindResponse = 3;
constexpr std::size_t kHeaderSize = 40;
constexpr std::size_t kMaxShapeDims = 8;

// Ids are part of the wire: they must equal raw_frame.py's DTYPE_IDS.
enum DTypeId : std::uint8_t {
  kDtypeUInt8 = 1,
  kDtypeFloat16 = 2,
  kDtypeBFloat16 = 3,
  kDtypeFloat32 = 4,
  kDtypeInt8 = 5,
  kDtypeFp8E4M3 = 6,
};

class FrameError : public std::runtime_error {
 public:
  explicit FrameError(const std::string& what) : std::runtime_error(what) {}
};

struct TensorSpec {
  std::uint8_t dtype = 0;
  std::vector<std::uint32_t> shape;
  std::uint64_t nbytes = 0;
  const void* data = nullptr;  // source when building, view when parsing
};

struct Entry {
  std::string key;
  std::uint64_t instance_id = 0;
  std::uint32_t chunk_start = 0;  // 0 with count 0 means "to the end"
  std::uint32_t chunk_count = 0;
  std::vector<TensorSpec> tensors;
};

struct DecodedFrame {
  std::uint16_t kind = 0;
  std::vector<Entry> entries;  // tensors[i].data points into the source buffer
};

namespace detail {

inline void PutU16(std::uint8_t* p, std::uint16_t v) {
  p[0] = static_cast<std::uint8_t>(v);
  p[1] = static_cast<std::uint8_t>(v >> 8);
}

inline void PutU32(std::uint8_t* p, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) p[i] = static_cast<std::uint8_t>(v >> (8 * i));
}

inline void PutU64(std::uint8_t* p, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) p[i] = static_cast<std::uint8_t>(v >> (8 * i));
}

inline std::uint16_t GetU16(const std::uint8_t* p) {
  return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}

inline std::uint32_t GetU32(const std::uint8_t* p) {
  std::uint32_t v = 0;
  for (int i = 3; i >= 0; --i) v = (v << 8) | p[i];
  return v;
}

inline std::uint64_t GetU64(const std::uint8_t* p) {
  std::uint64_t v = 0;
  for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
  return v;
}

inline std::size_t TableSize(const std::vector<Entry>& entries) {
  std::size_t total = 0;
  for (const auto& entry : entries) {
    total += 2 + entry.key.size() + 8 + 4 + 4 + 4;
    for (const auto& tensor : entry.tensors) {
      total += 2 + 4 * tensor.shape.size() + 8;
    }
  }
  return total;
}

inline std::uint64_t PayloadSize(const std::vector<Entry>& entries) {
  std::uint64_t total = 0;
  for (const auto& entry : entries) {
    for (const auto& tensor : entry.tensors) total += tensor.nbytes;
  }
  return total;
}

}  // namespace detail

/// Build a frame, copying each tensor exactly once into the returned buffer.
inline std::vector<std::uint8_t> BuildFrame(std::uint16_t kind,
                                            const std::vector<Entry>& entries) {
  const std::size_t table_len = detail::TableSize(entries);
  const std::uint64_t payload_len = detail::PayloadSize(entries);
  std::vector<std::uint8_t> frame(kHeaderSize + table_len + payload_len);

  std::uint8_t* p = frame.data();
  detail::PutU32(p, kMagic);
  detail::PutU16(p + 4, kVersion);
  detail::PutU16(p + 6, kind);
  detail::PutU32(p + 8, static_cast<std::uint32_t>(entries.size()));
  detail::PutU32(p + 12, static_cast<std::uint32_t>(table_len));
  detail::PutU64(p + 16, payload_len);
  detail::PutU64(p + 24, 0);
  detail::PutU64(p + 32, 0);

  std::size_t pos = kHeaderSize;
  for (const auto& entry : entries) {
    if (entry.key.size() > 0xFFFF) throw FrameError("key is too long for the table");
    if (entry.tensors.size() > 0xFFFFFFFFull) throw FrameError("too many tensors");
    detail::PutU16(p + pos, static_cast<std::uint16_t>(entry.key.size()));
    pos += 2;
    std::memcpy(p + pos, entry.key.data(), entry.key.size());
    pos += entry.key.size();
    detail::PutU64(p + pos, entry.instance_id);
    pos += 8;
    detail::PutU32(p + pos, entry.chunk_start);
    pos += 4;
    detail::PutU32(p + pos, entry.chunk_count);
    pos += 4;
    detail::PutU32(p + pos, static_cast<std::uint32_t>(entry.tensors.size()));
    pos += 4;
    for (const auto& tensor : entry.tensors) {
      if (tensor.shape.empty() || tensor.shape.size() > kMaxShapeDims) {
        throw FrameError("shape must have 1..8 dims");
      }
      p[pos] = tensor.dtype;
      p[pos + 1] = static_cast<std::uint8_t>(tensor.shape.size());
      pos += 2;
      for (std::uint32_t dim : tensor.shape) {
        detail::PutU32(p + pos, dim);
        pos += 4;
      }
      detail::PutU64(p + pos, tensor.nbytes);
      pos += 8;
    }
  }
  if (pos != kHeaderSize + table_len) throw FrameError("table size mismatch");

  const std::size_t data_start = kHeaderSize + table_len;
  std::size_t offset = data_start;
  for (const auto& entry : entries) {
    for (const auto& tensor : entry.tensors) {
      if (tensor.nbytes != 0) {
        if (tensor.data == nullptr) throw FrameError("tensor has bytes but no data");
        std::memcpy(p + offset, tensor.data, tensor.nbytes);
        offset += tensor.nbytes;
      }
    }
  }
  if (offset != frame.size()) throw FrameError("payload size mismatch");
  return frame;
}

/// Parse a frame into entries whose tensor data points into `buffer`.
inline DecodedFrame DecodeFrame(const std::uint8_t* buffer, std::size_t size) {
  if (size < kHeaderSize) throw FrameError("frame is shorter than the header");
  if (detail::GetU32(buffer) != kMagic) throw FrameError("bad magic");
  if (detail::GetU16(buffer + 4) != kVersion) throw FrameError("unsupported version");
  const std::uint16_t kind = detail::GetU16(buffer + 6);
  if (kind != kKindStore && kind != kKindRetrieve && kind != kKindResponse) {
    throw FrameError("unknown frame kind");
  }
  const std::uint32_t entry_count = detail::GetU32(buffer + 8);
  const std::uint32_t table_len = detail::GetU32(buffer + 12);
  const std::uint64_t payload_len = detail::GetU64(buffer + 16);
  if (detail::GetU64(buffer + 24) != 0) throw FrameError("unsupported flags");
  if (detail::GetU64(buffer + 32) != 0) throw FrameError("unsupported reserved bits");

  const std::size_t table_end = kHeaderSize + table_len;
  const std::size_t payload_end = table_end + payload_len;
  if (payload_end != size) throw FrameError("frame length disagrees with the header");

  DecodedFrame out;
  out.kind = kind;
  out.entries.reserve(entry_count);

  std::size_t pos = kHeaderSize;
  for (std::uint32_t i = 0; i < entry_count; ++i) {
    if (pos + 2 > table_end) throw FrameError("entry table is truncated");
    const std::uint16_t key_len = detail::GetU16(buffer + pos);
    pos += 2;
    if (pos + key_len + 8 + 8 + 4 > table_end) throw FrameError("entry header overruns");
    Entry entry;
    entry.key.assign(reinterpret_cast<const char*>(buffer + pos), key_len);
    pos += key_len;
    entry.instance_id = detail::GetU64(buffer + pos);
    pos += 8;
    entry.chunk_start = detail::GetU32(buffer + pos);
    pos += 4;
    entry.chunk_count = detail::GetU32(buffer + pos);
    pos += 4;
    const std::uint32_t tensor_count = detail::GetU32(buffer + pos);
    pos += 4;

    entry.tensors.reserve(tensor_count);
    for (std::uint32_t t = 0; t < tensor_count; ++t) {
      if (pos + 2 > table_end) throw FrameError("tensor header is truncated");
      TensorSpec spec;
      spec.dtype = buffer[pos];
      const std::uint8_t ndim = buffer[pos + 1];
      pos += 2;
      if (ndim == 0 || ndim > kMaxShapeDims) throw FrameError("bad tensor rank");
      if (pos + 4ull * ndim + 8 > table_end) throw FrameError("tensor shape overruns");
      spec.shape.resize(ndim);
      for (std::uint8_t d = 0; d < ndim; ++d) {
        spec.shape[d] = detail::GetU32(buffer + pos);
        pos += 4;
      }
      spec.nbytes = detail::GetU64(buffer + pos);
      pos += 8;
      entry.tensors.push_back(std::move(spec));
    }
    out.entries.push_back(std::move(entry));
  }
  if (pos != table_end) throw FrameError("entry table has trailing bytes");

  std::size_t offset = table_end;
  for (auto& entry : out.entries) {
    for (auto& tensor : entry.tensors) {
      const std::size_t end = offset + tensor.nbytes;
      if (end > payload_end) throw FrameError("tensor overruns the payload");
      tensor.data = buffer + offset;
      offset = end;
    }
  }
  if (offset != payload_end) throw FrameError("payload bytes are not described by tensors");
  return out;
}

}  // namespace lmc
