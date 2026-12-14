// C++ transport for the raw data plane.
//
// Replaces exactly one thing in the Python client: serialising the payload and
// pushing it over gRPC. Paging, retries, timeouts, error mapping and every
// return value stay in Python, so the server sees the same frames in the same
// order and a caller cannot tell which path ran.
//
// Why this exists: grpc's Python binding accepts only `bytes`, so a Python
// sender copies each tensor into a bytearray and then copies the whole frame
// again into the body (23 ms per 64 MiB). Here the frame is built once and
// handed over as a static Slice, which the transport reads in place.

#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <grpcpp/grpcpp.h>
#include <grpcpp/impl/client_unary_call.h>

#include "raw_frame.hpp"

namespace lmc {

inline constexpr char kCommitPath[] = "/lmcache.mp.RawTransfer/CommitStoreBatch";
inline constexpr char kRetrievePath[] = "/lmcache.mp.RawTransfer/RetrieveBatch";

// Must match endpoint.py: the server keys its affinity worker on this value, so
// a second channel that used its own id would land on a different worker and
// split a key's prepare/commit across threads.
inline constexpr char kClientIdKey[] = "lmcache-client-id-bin";

/// Raised when the server has no raw data plane, so the caller falls back.
class UnimplementedError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// One tensor to send: borrowed bytes plus the frame description.
struct TensorArg {
  const void* data = nullptr;
  std::uint64_t nbytes = 0;
  std::uint8_t dtype = 0;
  std::vector<std::uint32_t> shape;
};

class TransferClient {
 public:
  /// Create a channel to `target` (e.g. "dns:///host:5555").
  ///
  /// Args:
  ///   target: gRPC target string.
  ///   client_id: the 16 raw bytes the Python client already sends, so this
  ///     channel shares its affinity worker.
  ///   timeout_ms: per-call deadline.
  ///   max_message_bytes: send/receive limit; frames can exceed the 4 MiB default.
  TransferClient(const std::string& target, const std::string& client_id,
                 int timeout_ms, int max_message_bytes = 512 * 1024 * 1024)
      : client_id_(client_id), timeout_ms_(timeout_ms) {
    grpc::ChannelArguments args;
    args.SetMaxSendMessageSize(max_message_bytes);
    args.SetMaxReceiveMessageSize(max_message_bytes);
    channel_ = grpc::CreateCustomChannel(target, grpc::InsecureChannelCredentials(), args);
  }

  /// Send one store page. Returns false when the server rejected the write or
  /// the deadline expired; throws UnimplementedError when unsupported.
  bool CommitStore(const std::string& key, std::uint64_t instance_id,
                   std::uint32_t chunk_start, std::uint32_t chunk_count,
                   const std::vector<TensorArg>& tensors) {
    Entry entry;
    entry.key = key;
    entry.instance_id = instance_id;
    entry.chunk_start = chunk_start;
    entry.chunk_count = chunk_count;
    entry.tensors.reserve(tensors.size());
    for (const auto& tensor : tensors) {
      TensorSpec spec;
      spec.dtype = tensor.dtype;
      spec.shape = tensor.shape;
      spec.nbytes = tensor.nbytes;
      spec.data = tensor.data;
      entry.tensors.push_back(std::move(spec));
    }

    auto frame = BuildFrame(kKindStore, {entry});
    // STATIC: the transport reads `frame` in place; it stays alive until the
    // blocking call below returns.
    grpc::Slice slice(frame.data(), frame.size(), grpc::Slice::STATIC_SLICE);
    grpc::ByteBuffer request(&slice, 1);

    grpc::ClientContext context;
    grpc::ByteBuffer response;
    const grpc::Status status = Call(kCommitPath, request, &response, &context);
    if (status.error_code() == grpc::StatusCode::DEADLINE_EXCEEDED) return false;
    if (!status.ok()) ThrowFor(status);

    std::vector<grpc::Slice> slices;
    response.Dump(&slices);
    if (slices.size() != 1 || slices[0].size() != 1) {
      throw FrameError("commit response is not a one-byte status");
    }
    return *reinterpret_cast<const std::uint8_t*>(slices[0].begin()) == 1;
  }

  /// A retrieve payload plus the transport buffer it points into.
  ///
  /// ``slices``/``owned`` keep the memory alive; ``data`` and ``size`` address
  /// the tensor bytes inside it. A caller must copy them out before this goes
  /// out of scope, and must not touch ``data`` after a move of ``owned``.
  struct RetrievedPayload {
    std::vector<grpc::Slice> slices;
    std::string owned;
    const void* data = nullptr;
    std::size_t size = 0;
  };

  /// Send one retrieve page.
  ///
  /// Returns the payload bytes (every tensor back to back) on a hit, an empty
  /// optional on a miss or deadline, and throws UnimplementedError when the
  /// server has no raw plane.
  std::optional<RetrievedPayload> Retrieve(const std::string& key, std::uint64_t instance_id,
                                           std::uint32_t chunk_start,
                                           std::uint32_t chunk_count) {
    Entry entry;
    entry.key = key;
    entry.instance_id = instance_id;
    entry.chunk_start = chunk_start;
    entry.chunk_count = chunk_count;

    auto frame = BuildFrame(kKindRetrieve, {entry});
    grpc::Slice slice(frame.data(), frame.size(), grpc::Slice::STATIC_SLICE);
    grpc::ByteBuffer request(&slice, 1);

    grpc::ClientContext context;
    grpc::ByteBuffer response;
    const grpc::Status status = Call(kRetrievePath, request, &response, &context);
    if (status.error_code() == grpc::StatusCode::DEADLINE_EXCEEDED) return std::nullopt;
    if (!status.ok()) ThrowFor(status);

    std::vector<grpc::Slice> slices;
    response.Dump(&slices);

    // One slice is the common case and lets the frame be parsed where gRPC put
    // it, so the payload is handed back as a view instead of a copy.
    if (slices.size() == 1) {
      const auto* base = reinterpret_cast<const std::uint8_t*>(slices[0].begin());
      const auto decoded = DecodeFrame(base, slices[0].size());
      if (decoded.kind != kKindResponse) throw FrameError("expected a response frame");
      if (decoded.entries.empty() || decoded.entries[0].tensors.empty()) return std::nullopt;

      std::size_t payload = 0;
      for (const auto& tensor : decoded.entries[0].tensors) payload += tensor.nbytes;
      RetrievedPayload out;
      out.data = decoded.entries[0].tensors.front().data;
      out.size = payload;
      out.slices = std::move(slices);
      return out;
    }

    // Split body: join once, then point into the joined buffer.
    std::string body;
    std::size_t total = 0;
    for (const auto& piece : slices) total += piece.size();
    body.reserve(total);
    for (const auto& piece : slices) {
      body.append(reinterpret_cast<const char*>(piece.begin()), piece.size());
    }

    const auto decoded =
        DecodeFrame(reinterpret_cast<const std::uint8_t*>(body.data()), body.size());
    if (decoded.kind != kKindResponse) throw FrameError("expected a response frame");
    if (decoded.entries.empty() || decoded.entries[0].tensors.empty()) return std::nullopt;

    std::size_t payload = 0;
    for (const auto& tensor : decoded.entries[0].tensors) payload += tensor.nbytes;
    const auto* start =
        static_cast<const std::uint8_t*>(decoded.entries[0].tensors.front().data);
    // Offset before the move: large strings keep their buffer, but computing
    // the offset makes that independent of the implementation's move policy.
    const std::size_t offset = static_cast<std::size_t>(start - reinterpret_cast<const std::uint8_t*>(body.data()));
    RetrievedPayload out;
    out.owned = std::move(body);
    out.data = out.owned.data() + offset;
    out.size = payload;
    return out;
  }

 private:
  grpc::Status Call(const char* path, const grpc::ByteBuffer& request,
                    grpc::ByteBuffer* response, grpc::ClientContext* context) {
    context->AddMetadata(kClientIdKey, client_id_);
    context->set_deadline(std::chrono::system_clock::now() +
                          std::chrono::milliseconds(timeout_ms_));
    // A raw method has no generated stub, so the call goes through gRPC's own
    // blocking unary helper. ByteBuffer needs no serialisation: the frame is
    // the body.
    const grpc::internal::RpcMethod method(path, grpc::internal::RpcMethod::NORMAL_RPC);
    return grpc::internal::BlockingUnaryCall(channel_.get(), method, context, request,
                                             response);
  }

  [[noreturn]] static void ThrowFor(const grpc::Status& status) {
    const std::string message =
        "raw transfer failed: " + std::to_string(status.error_code()) + " " +
        status.error_message();
    if (status.error_code() == grpc::StatusCode::UNIMPLEMENTED) {
      throw UnimplementedError(message);
    }
    throw std::runtime_error(message);
  }

  std::string client_id_;
  int timeout_ms_;
  std::shared_ptr<grpc::Channel> channel_;
};

}  // namespace lmc
