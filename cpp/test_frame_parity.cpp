// Byte-parity check against the Python builder.
//
// Prints the hex of a frame built from a fixed input; tests/wire/test_cpp_parity.py
// builds the same frame with raw_frame.py and asserts the bytes match. If these
// ever diverge, a C++ client and a Python server stop interoperating, so the test
// is the guard for "same functionality, not a new format".

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "raw_frame.hpp"

int main() {
  std::vector<std::uint8_t> f16 = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<std::uint8_t> u8 = {0xAA, 0xBB, 0xCC};

  lmc::Entry entry;
  entry.key = "hello-key-16byte";
  entry.instance_id = 7;
  entry.chunk_start = 0;
  entry.chunk_count = 0;

  lmc::TensorSpec a;
  a.dtype = lmc::kDtypeFloat16;
  a.shape = {4};
  a.nbytes = f16.size();
  a.data = f16.data();

  lmc::TensorSpec b;
  b.dtype = lmc::kDtypeUInt8;
  b.shape = {3};
  b.nbytes = u8.size();
  b.data = u8.data();

  entry.tensors = {a, b};

  auto frame = lmc::BuildFrame(lmc::kKindStore, {entry});

  std::printf("len=%zu\n", frame.size());
  for (std::uint8_t byte : frame) std::printf("%02x", byte);
  std::printf("\n");

  // Round-trip: decode what we just built and confirm the views land on the data.
  auto decoded = lmc::DecodeFrame(frame.data(), frame.size());
  if (decoded.entries.size() != 1 || decoded.entries[0].tensors.size() != 2) {
    std::printf("PARSE_FAIL shape\n");
    return 1;
  }
  const auto& t0 = decoded.entries[0].tensors[0];
  const auto& t1 = decoded.entries[0].tensors[1];
  const bool ok = t0.nbytes == 8 && t1.nbytes == 3 &&
                  std::memcmp(t0.data, f16.data(), 8) == 0 &&
                  std::memcmp(t1.data, u8.data(), 3) == 0 &&
                  decoded.entries[0].key == entry.key &&
                  decoded.entries[0].instance_id == 7;
  std::printf("%s\n", ok ? "ROUNDTRIP_OK" : "ROUNDTRIP_FAIL");
  return ok ? 0 : 1;
}
