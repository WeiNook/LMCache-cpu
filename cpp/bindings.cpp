// pybind11 surface for the raw data plane.
//
// Deliberately narrow: two calls, both blocking, so a tensor pointer stays
// valid for the whole transfer and no Python object outlives its use. The GIL
// is released across the gRPC call, which is what keeps inference threads
// running instead of waiting on a copy.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "transfer_client.hpp"

namespace py = pybind11;

namespace {

lmc::TensorArg MakeTensorArg(std::uint64_t ptr, std::uint64_t nbytes, int dtype,
                             std::vector<std::uint32_t> shape) {
  lmc::TensorArg arg;
  arg.data = reinterpret_cast<const void*>(ptr);
  arg.nbytes = nbytes;
  arg.dtype = static_cast<std::uint8_t>(dtype);
  arg.shape = std::move(shape);
  return arg;
}

}  // namespace

PYBIND11_MODULE(_lmcache_transfer, m) {
  m.doc() =
      "Raw LMCache data plane: one copy per tensor, no protobuf, no msgpack.\n"
      "Server-visible behaviour is identical to the Python path.";

  // The Python client maps this straight onto its own fallback.
  py::register_exception_translator([](std::exception_ptr p) {
    try {
      if (p) std::rethrow_exception(p);
    } catch (const lmc::UnimplementedError& exc) {
      PyErr_SetString(PyExc_NotImplementedError, exc.what());
    }
  });

  py::class_<lmc::TensorArg>(m, "TensorArg",
                             "Borrowed view of one tensor: pointer, length, dtype id, shape.")
      .def(py::init(&MakeTensorArg), py::arg("ptr"), py::arg("nbytes"), py::arg("dtype"),
           py::arg("shape"))
      .def_readonly("nbytes", &lmc::TensorArg::nbytes)
      .def_readonly("dtype", &lmc::TensorArg::dtype);

  py::class_<lmc::TransferClient>(m, "TransferClient", "gRPC channel for raw frames.")
      .def(py::init<const std::string&, const std::string&, int, int>(),
           py::arg("target"), py::arg("client_id"), py::arg("timeout_ms"),
           py::arg("max_message_bytes") = 512 * 1024 * 1024)
      .def(
          "commit_store",
          [](lmc::TransferClient& self, const std::string& key, std::uint64_t instance_id,
             std::uint32_t chunk_start, std::uint32_t chunk_count,
             const std::vector<lmc::TensorArg>& tensors) {
            // Pointers reference live Python tensors; releasing the GIL only
            // stops other threads from running, it cannot free them.
            py::gil_scoped_release release;
            return self.CommitStore(key, instance_id, chunk_start, chunk_count, tensors);
          },
          py::arg("key"), py::arg("instance_id"), py::arg("chunk_start"),
          py::arg("chunk_count"), py::arg("tensors"))
      .def(
          "retrieve",
          [](lmc::TransferClient& self, const std::string& key, std::uint64_t instance_id,
             std::uint32_t chunk_start, std::uint32_t chunk_count) -> py::object {
            std::optional<lmc::TransferClient::RetrievedPayload> payload;
            {
              py::gil_scoped_release release;
              payload = self.Retrieve(key, instance_id, chunk_start, chunk_count);
            }
            if (!payload) return py::none();
            // One copy, into an immutable bytes. The frame itself stays in the
            // transport's buffer, so nothing is joined or copied twice.
            return py::bytes(static_cast<const char*>(payload->data), payload->size);
          },
          py::arg("key"), py::arg("instance_id"), py::arg("chunk_start"), py::arg("chunk_count"));

  // Plain ints: the enum is a wire constant, not a Python type.
  py::dict dtypes;
  dtypes["uint8"] = static_cast<int>(lmc::kDtypeUInt8);
  dtypes["int8"] = static_cast<int>(lmc::kDtypeInt8);
  dtypes["float16"] = static_cast<int>(lmc::kDtypeFloat16);
  dtypes["bfloat16"] = static_cast<int>(lmc::kDtypeBFloat16);
  dtypes["float32"] = static_cast<int>(lmc::kDtypeFloat32);
  dtypes["fp8_e4m3"] = static_cast<int>(lmc::kDtypeFp8E4M3);
  m.attr("DTYPE_IDS") = dtypes;
}
