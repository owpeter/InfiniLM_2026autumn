#include "models/qwen3_next/nt_ix_phase.hpp"
#include "communication_group.hpp"
#ifdef INFINILM_NT_IX_SMALL
#include "models/qwen3_next/nt_ix_small.h"
#ifdef INFINILM_NT_IX_CODEC
#include "models/qwen3_next/nt_ix_codec.h"
#include "nt_ix_prompt_scope.hpp"
#endif
#include <cstdio>
#endif
#ifdef INFINILM_NT_IX_PEER
#include "nt_ix_peer.h"
#include <array>
#include <cstdio>
#include <shared_mutex>
#endif
#include "execution/graph/graph.hpp"
#include "runtime/runtime.hpp"
#include "tcp_rendezvous.hpp"
#include <infini/rt/device_guard.h>

#include <infini/rt.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>

namespace infinilm::engine::distributed {
namespace {

using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

infinicclDataType_t cclDataType(infinilm::runtime::DataType dtype) {
    switch (dtype) {
    case infinilm::runtime::DataType::kInt8:
        return infinicclInt8;
    case infinilm::runtime::DataType::kInt16:
        return infinicclInt16;
    case infinilm::runtime::DataType::kInt32:
        return infinicclInt32;
    case infinilm::runtime::DataType::kInt64:
        return infinicclInt64;
    case infinilm::runtime::DataType::kUInt8:
        return infinicclUInt8;
    case infinilm::runtime::DataType::kUInt16:
        return infinicclUInt16;
    case infinilm::runtime::DataType::kUInt32:
        return infinicclUInt32;
    case infinilm::runtime::DataType::kUInt64:
        return infinicclUInt64;
    case infinilm::runtime::DataType::kFloat16:
        return infinicclFloat16;
    case infinilm::runtime::DataType::kBFloat16:
        return infinicclBFloat16;
    case infinilm::runtime::DataType::kFloat32:
        return infinicclFloat32;
    case infinilm::runtime::DataType::kFloat64:
        return infinicclFloat64;
    }
    throw std::invalid_argument("unsupported data type for InfiniCCL");
}

void requireSubmissionPolicy(const Runtime &runtime) {
    runtime.assertOwnerThread();
    if (!runtime.ownerDrainFailStopEnabled()) {
        throw std::logic_error("InfiniCCL submission requires owner drain fail-stop policy");
    }
}

void validateTensor(Runtime &runtime, const Tensor &tensor, const char *operation) {
    runtime.assertOwnerThread();
    if (!tensor || !tensor->is_contiguous()) {
        throw std::invalid_argument(std::string(operation) + " requires a contiguous tensor");
    }
    if (runtime.device() != tensor->device()) {
        throw std::invalid_argument(std::string(operation) + " runtime and tensor devices differ");
    }
    (void)cclDataType(tensor->dtype());
}

void validatePair(Runtime &runtime, const Tensor &output, const Tensor &input,
                  const char *operation) {
    validateTensor(runtime, output, operation);
    validateTensor(runtime, input, operation);
    if (output->dtype() != input->dtype()) {
        throw std::invalid_argument(std::string(operation) + " tensor dtypes differ");
    }
}

void requireCommunicator(infinicclComm_t communicator) {
    if (communicator == nullptr) {
        throw std::invalid_argument("InfiniCCL submission requires a communicator");
    }
}

void validateUniformSplits(Runtime &runtime, const Tensor &output,
                           const Tensor &input, const std::vector<size_t> &splits,
                           bool gather) {
    validatePair(runtime, output, input, gather ? "AllGather" : "ReduceScatter");
    const auto &small = gather ? input : output;
    const auto &large = gather ? output : input;
    if (splits.empty() || small->ndim() == 0 || small->shape()[0] == 0
        || large->ndim() != small->ndim()) {
        throw std::invalid_argument("InfiniCCL uniform split metadata is invalid");
    }
    if (!std::all_of(splits.begin(), splits.end(), [&](size_t size) {
            return size == small->shape()[0];
        })) {
        throw std::runtime_error(gather
                                     ? "InfiniCCL does not support variable-count all-gather"
                                     : "InfiniCCL does not support variable-count reduce-scatter");
    }
    if (small->shape()[0] > std::numeric_limits<size_t>::max() / splits.size()
        || large->shape()[0] != small->shape()[0] * splits.size()
        || small->numel() > std::numeric_limits<size_t>::max() / splits.size()
        || large->numel() != small->numel() * splits.size()) {
        throw std::invalid_argument("InfiniCCL uniform split sizes do not match tensors");
    }
    for (size_t dim = 1; dim < small->ndim(); ++dim) {
        if (small->shape()[dim] != large->shape()[dim]) {
            throw std::invalid_argument("InfiniCCL uniform split tensor shapes differ");
        }
    }
}

// Native arguments are materialized before entering this fail-stop region.
// A provider error/exception may have submitted work on only some ranks;
// a host barrier, local exception unwind or stream drain cannot abort peers.
template <typename NativeCall>
void submitNow(Runtime &runtime, Tensor output, const Tensor &input,
               const NativeCall &native_call) {
    requireSubmissionPolicy(runtime);
    infini::rt::DeviceGuard guard{runtime.device().type(), runtime.device().index()};
    if (!guard.active()) {
        throw std::runtime_error("InfiniCCL could not select its worker device");
    }
    const void *input_data = input ? input->data() : nullptr;
    void *output_data = output ? output->data() : nullptr;
    void *stream = reinterpret_cast<void *>(runtime.stream());
    infinicclResult_t result;
    try {
        result = native_call(input_data, output_data, stream);
    } catch (...) {
        std::_Exit(86);
    }
    if (result != infinicclSuccess) {
        std::_Exit(86);
    }
}

#ifdef INFINILM_NT_IX_PEER
// One local TP8 set may own the optional workspace. Independent groups
// retain their original CCL submission. CommunicationGroup already drains
// its rank workers before destroying the communicators.
struct PeerPlan {
    int variant = -1, stripes = 1;
};

PeerPlan peerPlan(const char *key) {
    const char *p = std::getenv(key);
    if (!p || !*p || std::string(p) == "off") return {};
    // Exact form, e.g. 2x4 selects AOT tile 2 and four copy stripes.
    const std::string s(p);
    if (s.size() != 3 || s[0] < '0' || s[0] > '5' || s[1] != 'x'
        || (s[2] != '1' && s[2] != '2' && s[2] != '4' && s[2] != '8'))
        throw std::invalid_argument(std::string("invalid ") + key);
    return {s[0] - '0', s[2] - '0'};
}

#ifdef INFINILM_NT_IX_BAND_PROMPT
// A missing plan keeps feature-major IXCCL and skips the metadata exchange.
// Each installed plan is measured with the same linked bulk kernels.
PeerPlan bandPlan(std::size_t rows) {
    if (rows < 512 || rows >= 4096 || rows % 16) return {};
    static const auto plans = [] {
        std::array<PeerPlan, 4096 / 16> table{};
        for (std::size_t i = 512 / 16; i < table.size(); ++i) {
            const auto key = "INFINILM_IX_BANDS" + std::to_string(i * 16);
            table[i] = peerPlan(key.c_str());
        }
        return table;
    }();
    return plans[rows / 16];
}
#endif

// Wider schedules require a separate 65536-pitch NineToothed table.
// The first 128 rows retain the original 32768-pitch kernels.
#ifdef INFINILM_NT_IX_PANEL256
constexpr int maxPeerRows = 256;
#else
constexpr int maxPeerRows = 128;
#endif
using RowPlans = std::array<PeerPlan, maxPeerRows + 1>;

struct PeerState {
    std::shared_mutex mutex;
    void *context = nullptr;
    std::array<infinicclComm_t, 8> comm{};
    std::array<int, 8> device{};
    PeerPlan single, batch;
    RowPlans partial{};
};

PeerState &peerState() {
    static PeerState peers;
    return peers;
}

void registerPeers(const std::vector<int> &devices, const std::vector<infinicclComm_t> &comms) {
    if (devices.size() != 8 || comms.size() != 8) return;
    auto single = peerPlan("INFINILM_IX_SUM1");
    auto batch = peerPlan("INFINILM_IX_SUM16");
    RowPlans partial{};
    bool additional = false;
    for (int rows = 2; rows <= maxPeerRows; ++rows) {
        if (rows == 16) continue;
        const auto key = "INFINILM_IX_SUM" + std::to_string(rows);
        partial[rows] = peerPlan(key.c_str());
        additional |= partial[rows].variant >= 0;
    }
    if (single.variant < 0 && batch.variant < 0 && !additional) return;
    auto &ctx = peerState();
    std::unique_lock<std::shared_mutex> lock(ctx.mutex);
    if (ctx.context) return;
    if (int rc = ix_peer_create(devices.data(), &ctx.context)) {
        std::fprintf(stderr, "[ix-sum8] setup unavailable (%d), retaining InfiniCCL\n", rc);
        return;
    }
    std::copy(comms.begin(), comms.end(), ctx.comm.begin());
    std::copy(devices.begin(), devices.end(), ctx.device.begin());
    ctx.single = single;
    ctx.batch = batch;
    ctx.partial = partial;
    std::fprintf(stderr, "[ix-sum8] active %dx%d %dx%d\n",
                 single.variant, single.stripes, batch.variant, batch.stripes);
}

void releasePeers(const std::vector<infinicclComm_t> &comms) {
    if (comms.size() != 8) return;
    auto &ctx = peerState();
    std::unique_lock<std::shared_mutex> lock(ctx.mutex);
    if (ctx.context && std::equal(comms.begin(), comms.end(), ctx.comm.begin())) {
        ix_peer_release(ctx.context);
        ctx.context = nullptr;
        ctx.comm.fill(nullptr);
    }
}

#ifdef INFINILM_NT_IX_CODEC
bool useCompressed(infinicclComm_t comm) {
    static const bool enabled = [] {
        const auto *p = std::getenv("INFINILM_IX_CODEC");
        return p && std::string(p) == "1";
    }();
    if (!enabled) return false;
    auto &ctx = peerState();
    std::shared_lock<std::shared_mutex> lock(ctx.mutex);
    return ctx.context && std::find(ctx.comm.begin(), ctx.comm.end(), comm) != ctx.comm.end();
}

struct SumContext {
    infinicclComm_t comm;
    void *stream;
};

int reducePayload(void *ctx, const void *src, void *dst, std::uint64_t count, int flags) {
    auto *sum = static_cast<SumContext *>(ctx);
    return infinicclAllReduce(src, dst, count, flags ? infinicclInt32 : infinicclBFloat16,
                              infinicclSum, sum->comm, sum->stream) != infinicclSuccess;
}
#endif

#ifdef INFINILM_NT_IX_SCORES
int scoreStripes(const char *key) {
    const auto *value = std::getenv(key);
    if (!value || std::string(value) == "off") return 0;
    if (*value && !value[1] && (*value == '1' || *value == '2' || *value == '4' || *value == '8'))
        return *value - '0';
    throw std::invalid_argument(std::string("Invalid TP8 score plan ") + key);
}

bool submitScores(Runtime &runtime, Tensor output, const Tensor &input, infinicclComm_t comm) {
    using namespace infinilm::runtime;
    if (runtime.device().type() != Device::Type::kIluvatar || input->dtype() != DataType::kBFloat16
        || runtime.isGraphRecording()
        || runtime.graphCaptureState() != infinilm::execution::graph::GraphManager::CaptureState::kInactive
        || input->ndim() != 3 || input->size(0) != 1 || input->size(2) != 18992
        || output->ndim() != 3 || output->size(0) != 1 || output->size(2) != 151936
        || output->size(1) != input->size(1)) return false;
    const auto n = input->size(1);
    if (n != 1 && n != 16) return false;
    static const auto small = scoreStripes("INFINILM_IX_GATHER1");
    static const auto large = scoreStripes("INFINILM_IX_GATHER16");
    const auto stripes = n == 1 ? small : large;
    if (!stripes) return false;
    auto &ctx = peerState();
    std::shared_lock<std::shared_mutex> lock(ctx.mutex);
    if (!ctx.context) return false;
    const auto it = std::find(ctx.comm.begin(), ctx.comm.end(), comm);
    if (it == ctx.comm.end()) return false;
    const int rank = static_cast<int>(it - ctx.comm.begin());
    if (ctx.device[rank] != runtime.device().index())
        throw std::logic_error("BI-V150 vocabulary communicator/device mismatch");
    const auto x = reinterpret_cast<std::uintptr_t>(input->data());
    const auto y = reinterpret_cast<std::uintptr_t>(output->data());
    if (x < y + 2 * output->numel() && y < x + 2 * input->numel()) return false;
    submitNow(runtime, output, input,
              [=, context = ctx.context](const void *src, void *dst, void *stream) {
                  if (ix_peer_vocab(context, rank, stream, n, src, dst, stripes)) std::_Exit(86);
                  return infinicclSuccess;
              });
    static std::once_flag reported[2];
    std::call_once(reported[n == 16], [=] {
        std::fprintf(stderr, "[ix-scores] active %d x %d\n", static_cast<int>(n), stripes);
    });
    return true;
}
#endif

bool submitPeers(Runtime &runtime, Tensor output, const Tensor &input, infinicclComm_t communicator) {
    const auto count = input->numel();
    const auto rows = count / 2048;
#ifdef INFINILM_NT_IX_BAND_PROMPT
    const bool band = rows > maxPeerRows && PromptCodecScope::useBands(rows);
#else
    constexpr bool band = false;
#endif
    if (count < 2048 || (!band && rows > maxPeerRows) || count % 2048 != 0 || input->ndim() < 2
        || input->size(input->ndim() - 1) != 2048 || runtime.isGraphRecording()
        || runtime.graphCaptureState() != infinilm::execution::graph::GraphManager::CaptureState::kInactive)
        return false;
    auto &ctx = peerState();
    std::shared_lock<std::shared_mutex> lock(ctx.mutex);
    if (!ctx.context) return false;
    const auto plan =
#ifdef INFINILM_NT_IX_BAND_PROMPT
        band ? bandPlan(rows) :
#endif
        rows == 1 ? ctx.single : rows == 16 ? ctx.batch : ctx.partial[rows];
    if (plan.variant < 0) return false;
    const auto found = std::find(ctx.comm.begin(), ctx.comm.end(), communicator);
    if (found == ctx.comm.end()) return false;
    const int rank = static_cast<int>(found - ctx.comm.begin());
    if (ctx.device[rank] != runtime.device().index())
        throw std::logic_error("BI-V150 TP8 communicator/device mismatch");
    submitNow(runtime, output, input,
              [=, context = ctx.context](const void *src, void *dst, void *stream) {
                  if (ix_peer_sum(context, rank, stream, count, src, dst, plan.variant, plan.stripes))
                      std::_Exit(86); // Like native CCL, never retry a partially submitted operation.
                  return infinicclSuccess;
              });
#ifdef INFINILM_NT_IX_BAND_PROMPT
    if (band) {
        static std::once_flag reported_band;
        std::call_once(reported_band, [=] {
            std::fprintf(stderr, "[ix-band] active %zu rows, %dx%d\n",
                         static_cast<std::size_t>(rows), plan.variant, plan.stripes);
        });
        return true;
    }
#endif
    if (rows > 16) {
        static std::once_flag reported[2];
        std::call_once(reported[rows > 128], [=] {
            std::fprintf(stderr, "%s active %zu rows, %dx%d\n",
                         rows > 128 ? "[ix-peer-panel]" : "[ix-peer-prompt]",
                         static_cast<size_t>(rows), plan.variant, plan.stripes);
        });
    }
    return true;
}
#endif

// This only handles existing graph ownership/submission. It has no operation
// key, dispatcher, instance/cache, derived operator or computation policy.
template <typename NativeCall>
void submitCollective(Runtime &runtime, Tensor output, const Tensor &input,
                      bool capture_safe, NativeCall native_call) {
    requireSubmissionPolicy(runtime);
    if (!runtime.isGraphRecording()) {
        submitNow(runtime, output, input, native_call);
        return;
    }
    std::optional<infinilm::execution::graph::GraphTensor> recorded_output;
    std::optional<infinilm::execution::graph::GraphTensor> recorded_input;
    if (output) {
        recorded_output.emplace(runtime, output);
    }
    if (input) {
        recorded_input.emplace(runtime, input);
    }
    runtime.addGraphOperator(std::make_shared<infinilm::execution::graph::RecordedCall>(
        [runtime_owner = runtime.shared_from_this(),
         recorded_output = std::move(recorded_output),
         recorded_input = std::move(recorded_input),
         native_call = std::move(native_call)] {
            submitNow(*runtime_owner,
                      recorded_output ? static_cast<const Tensor &>(*recorded_output) : Tensor{},
                      recorded_input ? static_cast<const Tensor &>(*recorded_input) : Tensor{},
                      native_call);
        },
        capture_safe));
}

template <infini::rt::Device::Type... types>
bool backendEnabled(infini::rt::Device::Type type, infini::rt::List<types...>) {
    return ((type == types && infini::rt::DeviceEnabled<types>::value) || ...);
}

void checkInfiniccl(const char *operation, infinicclResult_t result) {
    if (result == infinicclSuccess) {
        return;
    }
    throw std::runtime_error("InfiniCCL operation `" + std::string(operation)
                             + "` failed with result " + std::to_string(static_cast<int>(result)));
}

void destroyCommunicators(infinilm::runtime::Device::Type device_type,
                          const std::vector<int> &device_ids,
                          std::vector<infinicclComm_t> &communicators) noexcept {
    for (size_t rank = 0; rank < communicators.size(); ++rank) {
        if (communicators[rank] == nullptr) {
            continue;
        }
        try {
            infini::rt::DeviceGuard device_guard(device_type, device_ids[rank], true);
            try {
                if (infinicclCommDestroy(communicators[rank]) != infinicclSuccess) {
                    std::_Exit(86);
                }
            } catch (...) {
                std::_Exit(86);
            }
            communicators[rank] = nullptr;
        } catch (...) {
            std::_Exit(86);
        }
    }
}

void initializeCommunicators(infinilm::runtime::Device::Type device_type,
                             const std::vector<int> &device_ids,
                             int world_size,
                             const infinicclUniqueId &unique_id,
                             int rank_offset,
                             std::vector<infinicclComm_t> &communicators) {
    const size_t local_size = device_ids.size();
    if (communicators.size() != local_size) {
        throw std::logic_error("communicator and device counts do not match");
    }

    std::vector<std::thread> workers;
    workers.reserve(local_size);
    std::mutex start_mutex;
    std::condition_variable start_cv;
    bool start = false;
    bool cancel = false;
    try {
        for (size_t local_rank = 0; local_rank < local_size; ++local_rank) {
            workers.emplace_back([&, local_rank] {
                {
                    std::unique_lock<std::mutex> lock(start_mutex);
                    start_cv.wait(lock, [&] { return start || cancel; });
                    if (cancel) {
                        return;
                    }
                }
                try {
                    // InfiniCCL only requires the native device to be current. Avoid creating
                    // thread-local InfiniCore runtimes in these short-lived initialization threads.
                    infini::rt::set_runtime_device_type(device_type);
                    const auto set_device_status = infini::rt::runtime::SetDevice(device_ids[local_rank]);
                    if (set_device_status != infini::rt::runtime::kSuccess) {
                        std::_Exit(86);
                    }
                    if (infinicclCommInitRank(
                            &communicators[local_rank],
                            world_size,
                            unique_id,
                            rank_offset + static_cast<int>(local_rank))
                        != infinicclSuccess) {
                        std::_Exit(86);
                    }
                } catch (...) {
                    std::_Exit(86);
                }
            });
        }
    } catch (...) {
        if (workers.empty()) {
            throw;
        }
        try {
            {
                std::lock_guard<std::mutex> lock(start_mutex);
                cancel = true;
            }
            start_cv.notify_all();
            for (auto &worker : workers) {
                worker.join();
            }
        } catch (...) {
            std::_Exit(86);
        }
        throw;
    }

    {
        std::lock_guard<std::mutex> lock(start_mutex);
        start = true;
    }
    start_cv.notify_all();
    try {
        for (auto &worker : workers) {
            worker.join();
        }
    } catch (...) {
        std::_Exit(86);
    }
}

} // namespace

#ifdef INFINILM_NT_IX_PEER_NORM
bool try_sum_norm_(infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor row,
                   infinilm::runtime::Tensor residual, const infinilm::runtime::Tensor &weight,
                   float epsilon, infinicclComm_t communicator) {
    using namespace infinilm::runtime;
    runtime.assertOwnerThread();
    if (!communicator || runtime.device().type() != Device::Type::kIluvatar ||
        runtime.isGraphRecording() ||
        runtime.graphCaptureState() != infinilm::execution::graph::GraphManager::CaptureState::kInactive)
        return false;
    for (const auto &t : {row, residual, weight}) {
        if (!t || t->device() != runtime.device() || t->dtype() != DataType::kBFloat16 ||
            t->numel() != 2048 || !t->is_contiguous() || !t->ndim() || t->size(t->ndim() - 1) != 2048)
            return false;
    }
    if (row->shape() != residual->shape() || row->data() == residual->data() ||
        row->data() == weight->data() || residual->data() == weight->data()) return false;
    auto &ctx = peerState();
    std::shared_lock<std::shared_mutex> lock(ctx.mutex);
    if (!ctx.context || ctx.single.variant < 0) return false;
    const auto found = std::find(ctx.comm.begin(), ctx.comm.end(), communicator);
    if (found == ctx.comm.end()) return false;
    const int rank = static_cast<int>(found - ctx.comm.begin());
    if (ctx.device[rank] != runtime.device().index())
        throw std::logic_error("BI-V150 sum-norm communicator/device mismatch");
    auto *skip = residual->data();
    auto *scale = weight->data();
    IX_PHASE_MARK("sum");
    submitNow(runtime, row, row,
              [=, context = ctx.context, stripes = ctx.single.stripes](const void *, void *dst, void *stream) {
                  if (ix_peer_sum_norm(context, rank, stream, dst, skip, scale, epsilon, stripes))
                      std::_Exit(86);
                  return infinicclSuccess;
              });
    static std::once_flag reported;
    std::call_once(reported, [] { std::fprintf(stderr, "[ix-sum-norm] active 2048\n"); });
    return true;
}
#endif

void allreduce_(infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor output,
                const infinilm::runtime::Tensor &input, infinicclRedOp_t op,
                infinicclComm_t communicator) {
    IX_PHASE_MARK("sum");
    validatePair(runtime, output, input, "AllReduce");
    if (output->numel() != input->numel()) {
        throw std::invalid_argument("AllReduce tensor element counts differ");
    }
    requireCommunicator(communicator);
    requireSubmissionPolicy(runtime);
    const auto dtype = cclDataType(input->dtype());
    const auto count = input->numel();
    // Measured row counts take precedence over the feature-major fallback.
    // A missing plan never submits a partial collective.
#ifdef INFINILM_NT_IX_PEER
    if (runtime.device().type() == infinilm::runtime::Device::Type::kIluvatar
        && dtype == infinicclBFloat16 && op == infinicclSum
        && submitPeers(runtime, output, input, communicator)) {
        INFINILM_TRACE_OP(NineToothedPeerSum, output);
        return;
    }
#endif
#ifdef INFINILM_NT_IX_SMALL
    // Keep 64 adjacent features of every prompt row in one CCL partition.
    // Each logical (token, feature) still participates in its own TP reduction.
    // Larger BF16 sums can otherwise use a different rank order for each row.
    static const bool feature_major = [] {
        const auto *p = std::getenv("INFINILM_IX_ORDERED");
        return p && std::string(p) == "1";
    }();
    if (feature_major && runtime.device().type() == infinilm::runtime::Device::Type::kIluvatar
        && dtype == infinicclBFloat16 && op == infinicclSum
        && count > 16 * 2048 && count <= 16384 * 2048 && count % (16 * 2048) == 0
        && input->ndim() >= 2 && input->size(input->ndim() - 1) == 2048
        && !runtime.isGraphRecording()
        && runtime.graphCaptureState() == infinilm::execution::graph::GraphManager::CaptureState::kInactive) {
        const auto rows = count / 2048;
        auto packed = Tensor::empty(runtime, {32, rows, 64}, input->dtype());
        auto *tmp = packed->data();
#ifdef INFINILM_NT_IX_CODEC
        // Medium TP8 prompts can opt in for the current forward only.
        const bool medium = PromptCodecScope::candidate(rows);
#ifdef INFINILM_NT_IX_BAND_PROMPT
        const bool measure = PromptCodecScope::probeBands(rows) && bandPlan(rows).variant >= 0;
#else
        constexpr bool measure = false;
#endif
        auto metadata = (rows >= 4096 || medium || measure) && useCompressed(communicator)
                            ? Tensor::empty(runtime, {count / 512}, infinilm::runtime::DataType::kInt32)
                            : Tensor{};
        auto *flags = metadata ? metadata->data() : nullptr;
#endif
        submitNow(runtime, output, input, [=](const void *src, void *dst, void *stream) {
#ifdef INFINILM_NT_IX_CODEC
            if (flags) {
                SumContext ctx{communicator, stream};
                std::uint64_t sent = 0;
                int status = ix_compressed_sum(stream, count, src, dst, tmp, flags,
                                               reducePayload, &ctx, &sent);
                if (status < 0) std::_Exit(86);
#ifdef INFINILM_NT_IX_BAND_PROMPT
                if (measure) {
                    PromptCodecScope::observeBands(rows, sent, count);
                    static std::once_flag reported_measure[2];
                    const bool use = PromptCodecScope::useBands(rows);
                    std::call_once(reported_measure[use], [=] {
                        std::fprintf(stderr, "[ix-band] %s %llu/%llu BF16 elements\n", use ? "select" : "skip",
                                     static_cast<unsigned long long>(sent), static_cast<unsigned long long>(count));
                    });
                }
#endif
                if (medium) {
                    PromptCodecScope::observe(rows, sent, count);
                    static std::once_flag reported_medium;
                    std::call_once(reported_medium, [=] {
                        std::fprintf(stderr, "[ix-medium-codec] active %llu/%llu BF16 elements\n",
                                     static_cast<unsigned long long>(sent),
                                     static_cast<unsigned long long>(count));
                    });
                }
                static std::once_flag reported_codec;
                std::call_once(reported_codec, [=] {
                    std::fprintf(stderr, "[ix-codec] active %llu/%llu BF16 elements\n",
                                 static_cast<unsigned long long>(sent),
                                 static_cast<unsigned long long>(count));
                });
                if (status == 0) return infinicclSuccess;
            }
#endif
            if (ix_layout(stream, rows, src, tmp, 0)) std::_Exit(86);
            const auto rc = infinicclAllReduce(tmp, tmp, count, dtype, op, communicator, stream);
            if (rc == infinicclSuccess && ix_layout(stream, rows, tmp, dst, 1)) std::_Exit(86);
            return rc;
        });
        static std::once_flag reported;
        std::call_once(reported, [] { std::fprintf(stderr, "[ix-ordered] active f64\n"); });
        INFINILM_TRACE_OP(NineToothedOrderedSum, output);
        return;
    }
#endif
    submitCollective(runtime, output, input, true,
                     [count, dtype, op, communicator](const void *src, void *dst, void *stream) {
                         return infinicclAllReduce(src, dst, count, dtype, op, communicator, stream);
                     });
    INFINILM_TRACE_OP(AllReduce, output);
}

#ifdef INFINILM_NT_IX_SCORES
void gather_model_scores_(infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor output,
                          const infinilm::runtime::Tensor &input, infinicclComm_t communicator) {
    validatePair(runtime, output, input, "GatherModelScores");
    requireCommunicator(communicator);
    if (submitScores(runtime, output, input, communicator)) {
        INFINILM_TRACE_OP(AllGather, output);
        return;
    }
    allgather_(runtime, output, input, communicator);
}
#endif

void allgather_(infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor output,
                const infinilm::runtime::Tensor &input, infinicclComm_t communicator) {
    validatePair(runtime, output, input, "AllGather");
    if (input->numel() == 0 || output->numel() == 0
        || output->numel() % input->numel() != 0) {
        throw std::invalid_argument("AllGather tensor element counts are invalid");
    }
    requireCommunicator(communicator);
    const auto dtype = cclDataType(input->dtype());
    const auto count = input->numel();
    submitCollective(runtime, output, input, false,
                     [count, dtype, communicator](const void *src, void *dst, void *stream) {
                         return infinicclAllGather(src, dst, count, dtype, communicator, stream);
                     });
    INFINILM_TRACE_OP(AllGather, output);
}

void reduce_scatter_(infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor output,
                     const infinilm::runtime::Tensor &input, infinicclRedOp_t op,
                     infinicclComm_t communicator) {
    validatePair(runtime, output, input, "ReduceScatter");
    if (input->numel() == 0 || output->numel() == 0
        || input->numel() % output->numel() != 0) {
        throw std::invalid_argument("ReduceScatter tensor element counts are invalid");
    }
    requireCommunicator(communicator);
    const auto dtype = cclDataType(input->dtype());
    const auto count = output->numel();
    submitCollective(runtime, output, input, false,
                     [count, dtype, op, communicator](const void *src, void *dst, void *stream) {
                         return infinicclReduceScatter(src, dst, count, dtype, op, communicator, stream);
                     });
    INFINILM_TRACE_OP(ReduceScatter, output);
}

void send(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &input,
          int peer, infinicclComm_t communicator) {
    validateTensor(runtime, input, "Send");
    if (input->numel() == 0) {
        throw std::invalid_argument("Send requires a nonempty tensor");
    }
    requireCommunicator(communicator);
    const auto dtype = cclDataType(input->dtype());
    const auto count = input->numel();
    submitCollective(runtime, {}, input, false,
                     [count, dtype, peer, communicator](const void *src, void *, void *stream) {
                         return infinicclSend(src, count, dtype, peer, communicator, stream);
                     });
}

void recv_(infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor output,
           int peer, infinicclComm_t communicator) {
    validateTensor(runtime, output, "Recv");
    if (output->numel() == 0) {
        throw std::invalid_argument("Recv requires a nonempty tensor");
    }
    requireCommunicator(communicator);
    const auto dtype = cclDataType(output->dtype());
    const auto count = output->numel();
    submitCollective(runtime, output, {}, false,
                     [count, dtype, peer, communicator](const void *, void *dst, void *stream) {
                         return infinicclRecv(dst, count, dtype, peer, communicator, stream);
                     });
}

void allgatherv_(infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor output,
                 const infinilm::runtime::Tensor &input, const std::vector<size_t> &split_sizes,
                 infinicclComm_t communicator) {
    validateUniformSplits(runtime, output, input, split_sizes, true);
    allgather_(runtime, output, input, communicator);
}

void allgatherv_many_(infinilm::runtime::Runtime &runtime,
                      const std::vector<infinilm::runtime::Tensor> &outputs,
                      const std::vector<infinilm::runtime::Tensor> &inputs,
                      const std::vector<size_t> &split_sizes,
                      infinicclComm_t communicator) {
    runtime.assertOwnerThread();
    if (outputs.size() != inputs.size() || split_sizes.empty()) {
        throw std::invalid_argument("AllGather batch or split metadata is invalid");
    }
    if (inputs.empty()) {
        return;
    }
    for (size_t i = 0; i < inputs.size(); ++i) {
        validateUniformSplits(runtime, outputs[i], inputs[i], split_sizes, true);
    }
    requireCommunicator(communicator);
    requireSubmissionPolicy(runtime);
    for (size_t i = 0; i < inputs.size(); ++i) {
        allgather_(runtime, outputs[i], inputs[i], communicator);
    }
}

void reduce_scatterv_(infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor output,
                      const infinilm::runtime::Tensor &input, const std::vector<size_t> &split_sizes,
                      infinicclRedOp_t op, infinicclComm_t communicator) {
    validateUniformSplits(runtime, output, input, split_sizes, false);
    reduce_scatter_(runtime, output, input, op, communicator);
}

void reduce_scatterv_many_(infinilm::runtime::Runtime &runtime,
                           const std::vector<infinilm::runtime::Tensor> &outputs,
                           const std::vector<infinilm::runtime::Tensor> &inputs,
                           const std::vector<size_t> &split_sizes,
                           infinicclRedOp_t op, infinicclComm_t communicator) {
    runtime.assertOwnerThread();
    if (outputs.size() != inputs.size() || split_sizes.empty()) {
        throw std::invalid_argument("ReduceScatter batch or split metadata is invalid");
    }
    if (inputs.empty()) {
        return;
    }
    for (size_t i = 0; i < inputs.size(); ++i) {
        validateUniformSplits(runtime, outputs[i], inputs[i], split_sizes, false);
    }
    requireCommunicator(communicator);
    requireSubmissionPolicy(runtime);
    for (size_t i = 0; i < inputs.size(); ++i) {
        reduce_scatter_(runtime, outputs[i], inputs[i], op, communicator);
    }
}

CommunicationGroup::CommunicationGroup(const DistConfig &dist_config,
                                       infinilm::runtime::Device::Type device_type)
    : dist_config_(dist_config),
      device_type_(device_type),
      topology_(dist_config.tp_device_ids.size(), dist_config.pp_size, dist_config.pp_stage),
      communicators_(dist_config.tp_device_ids.size(), nullptr),
      world_communicators_(dist_config.tp_device_ids.size(), nullptr) {
    const size_t tp_size = static_cast<size_t>(topology_.tp_size());

    if (!backendEnabled(device_type_, infini::rt::AllDeviceTypes{})) {
        throw std::invalid_argument("communication device backend is not enabled in InfiniRT");
    }
    // Bootstrap and teardown only need the native device; neither creates an LM Runtime.
    infini::rt::DeviceGuard device_guard(device_type_, 0, true);
    int device_count = 0;
    const auto count_status = infini::rt::runtime::GetDeviceCount(&device_count);
    if (count_status != infini::rt::runtime::kSuccess || device_count < 0) {
        throw std::runtime_error("InfiniRT device enumeration failed");
    }
    std::unordered_set<int> unique_device_ids;
    for (int device_id : dist_config_.tp_device_ids) {
        if (device_id < 0 || device_id >= device_count) {
            throw std::invalid_argument("tensor parallel device ID " + std::to_string(device_id)
                                        + " is outside the available range [0, "
                                        + std::to_string(device_count) + ")");
        }
        if (!unique_device_ids.insert(device_id).second) {
            throw std::invalid_argument("tensor parallel device ID " + std::to_string(device_id)
                                        + " is duplicated");
        }
    }

    try {
        if (tp_size > 1) {
            const bool use_single_node_init_all = device_type_ == infinilm::runtime::Device::Type::kCambricon;
            if (use_single_node_init_all) {
                try {
                    if (infinicclCommInitAll(
                            communicators_.data(),
                            static_cast<int>(tp_size),
                            dist_config_.tp_device_ids.data())
                        != infinicclSuccess) {
                        std::_Exit(86);
                    }
                } catch (...) {
                    std::_Exit(86);
                }
            } else {
                infinicclUniqueId unique_id{};
                checkInfiniccl("infinicclGetUniqueId", infinicclGetUniqueId(&unique_id));
                initializeCommunicators(
                    device_type_,
                    dist_config_.tp_device_ids,
                    static_cast<int>(tp_size),
                    unique_id,
                    0,
                    communicators_);
            }
            spdlog::info(
                "Intra-node TP communicator established: node_rank={}, local_ranks={}",
                dist_config_.pp_stage,
                tp_size);
        }

        if (dist_config_.pp_size > 1) {
            infinicclUniqueId unique_id{};
            if (dist_config_.pp_stage == 0) {
                checkInfiniccl("infinicclGetUniqueId", infinicclGetUniqueId(&unique_id));
            }
            broadcast_rendezvous_payload(
                TcpRendezvousConfig{
                    dist_config_.master_addr,
                    dist_config_.master_port,
                    dist_config_.pp_size,
                    dist_config_.pp_stage,
                },
                &unique_id,
                sizeof(unique_id));

            const int local_tp_size = topology_.tp_size();
            const int pp_world_size = topology_.world_size();
            initializeCommunicators(
                device_type_,
                dist_config_.tp_device_ids,
                pp_world_size,
                unique_id,
                topology_.world_rank(0),
                world_communicators_);
            spdlog::info(
                "Global InfiniCCL communicator established: role={}, node_rank={}, nodes={}, local_tp_ranks={}, world_size={}",
                dist_config_.pp_stage == 0 ? "coordinator" : "participant",
                dist_config_.pp_stage,
                dist_config_.pp_size,
                local_tp_size,
                pp_world_size);
        }
#ifdef INFINILM_NT_IX_PEER
        if (dist_config_.pp_size == 1 && tp_size == 8
            && device_type_ == infinilm::runtime::Device::Type::kIluvatar)
            registerPeers(dist_config_.tp_device_ids, communicators_);
#endif
    } catch (...) {
        destroyCommunicators(
            device_type_, dist_config_.tp_device_ids, world_communicators_);
        destroyCommunicators(
            device_type_, dist_config_.tp_device_ids, communicators_);
        throw;
    }
}

const DistConfig &CommunicationGroup::get_dist_config() const {
    return dist_config_;
}

RankInfo CommunicationGroup::get_rank_info(int rank) const {
    const int world_rank = topology_.world_rank(rank);

    RankInfo info(infinilm::runtime::Device(device_type_, dist_config_.tp_device_ids[rank]));
    info.tp_size = topology_.tp_size();
    info.tp_rank = rank;
    info.comm = communicators_[rank];
    info.pp_size = topology_.pp_size();
    info.pp_stage = topology_.pp_stage();
    info.world_size = topology_.world_size();
    info.world_rank = world_rank;
    info.world_comm = world_communicators_[rank];
    return info;
}

int CommunicationGroup::tp_size() const {
    return topology_.tp_size();
}

CommunicationGroup::~CommunicationGroup() {
#ifdef INFINILM_NT_IX_PEER
    if (device_type_ == infinilm::runtime::Device::Type::kIluvatar) releasePeers(communicators_);
#endif
    destroyCommunicators(device_type_, dist_config_.tp_device_ids, world_communicators_);
    destroyCommunicators(device_type_, dist_config_.tp_device_ids, communicators_);
}

} // namespace infinilm::engine::distributed
