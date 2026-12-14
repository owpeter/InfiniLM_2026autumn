#include "nt_ix_phase.hpp"
#ifdef INFINILM_NT_IX_DECODE_STORAGE
#include "nt_decode_workspace.hpp"
#include <cstdio>
#endif
#ifdef INFINILM_NT_IX_EQUAL_ROWS
#include "nt_prompt_ranges.h"
#endif
#include "qwen3_next_for_causal_lm.hpp"
#include "../../global_state/forward_context.hpp"
#include "../models_registry.hpp"
#include "qwen3_next_allocate_kv_cache_tensors.hpp"
#include "runtime/runtime.hpp"
#ifdef INFINILM_NT_IX_CODEC
#include "../../engine/distributed/nt_ix_prompt_scope.hpp"
#endif
#ifdef INFINILM_NT_BIV150
#include "nt_biv150.h"
#ifdef INFINILM_NT_IX_RANK_MAX
#include "nt_ix_tuned.h"
#ifdef INFINILM_NT_IX_TAILS
#include "nt_ix_heads.h"
#endif
#include <cstdio>
#include <mutex>
#endif
#include "../../engine/distributed/communication_group.hpp"
#include "../../layers/linear/dense.hpp"
#endif
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef INFINILM_NT_IX_STORAGE_TRIAL
#include <array>
#include <atomic>
#include <cstdint>
namespace {
struct alignas(64) WorkspaceCount {
    std::atomic<std::uint64_t> prompt{0}, decode{0}, hits{0}, arm_sum{0};
};
constexpr std::array<const char *, 9> trials{
    "off", "single", "row", "delta", "tight", "out-single", "out-row", "out-delta", "out-tight"};
std::atomic<int> trial_index{-1};
std::array<WorkspaceCount, 8> trial_counts;
} // namespace

// Diagnostic build only. The synchronous driver changes modes between
// complete generate calls, after all rank workers have returned.
extern "C" __attribute__((visibility("default"))) int ix_storage_trial(int next, std::uint64_t *out) {
    if (!out || next < -1 || next >= static_cast<int>(trials.size())) return -2;
    for (std::size_t i = 0; i < trial_counts.size(); ++i) {
        out[4 * i] = trial_counts[i].prompt.exchange(0);
        out[4 * i + 1] = trial_counts[i].decode.exchange(0);
        out[4 * i + 2] = trial_counts[i].hits.exchange(0);
        out[4 * i + 3] = trial_counts[i].arm_sum.exchange(0);
    }
    return trial_index.exchange(next);
}
#endif

namespace infinilm::models::qwen3_next {

Qwen3NextForCausalLM::Qwen3NextForCausalLM(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    model_config_ = model_config;
    const size_t tp = static_cast<size_t>(rank_info.tp_size);
    const auto layer_types = model_config->get<std::vector<std::string>>("layer_types");
    for (const auto &type : layer_types) {
        if (type == "full_attention") {
            const size_t heads = model_config->get<size_t>("num_attention_heads");
            const size_t kv = model_config->get<size_t>("num_key_value_heads");
            if (heads % tp || (kv >= tp ? kv % tp : tp % kv)) {
                throw std::invalid_argument("Qwen3Next: invalid full-attention TP geometry");
            }
        } else if (model_config->get<size_t>("linear_num_key_heads") % tp
                   || model_config->get<size_t>("linear_num_value_heads") % tp) {
            throw std::invalid_argument("Qwen3Next: invalid linear-attention TP geometry");
        }
    }
    if (model_config->get<size_t>("shared_expert_intermediate_size") % tp
        || (ep_config.backend == layers::moe::EPBackend::Disabled
            && model_config->get<size_t>("moe_intermediate_size") % tp)) {
        throw std::invalid_argument("Qwen3Next: invalid expert TP geometry");
    }
    const size_t hidden_size = model_config->get<size_t>("hidden_size");
    const size_t vocab_size = model_config->get<size_t>("vocab_size");
    const auto dtype = model_config->get_dtype();
#ifdef INFINILM_NT_BIV150
    if (tp == 8 && rank_info.comm && ep_config.backend == layers::moe::EPBackend::Disabled
        && runtime.device().type() == infinilm::runtime::Device::Type::kIluvatar
        && rank_info.tp_rank >= 0 && rank_info.tp_rank < 8 && hidden_size == 2048
        && vocab_size == 151936 && dtype == infinilm::runtime::DataType::kBFloat16) {
        head_rank_ = rank_info.tp_rank;
        head_comm_ = rank_info.comm;
    }
#endif
    try {
        model_ = std::make_shared<Qwen3NextModel>(
            runtime, model_config, rank_info, attention_backend, ep_config);
        this->bind_child("model", model_);
        lm_head_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, hidden_size, vocab_size, false, dtype);
        this->bind_child("lm_head", lm_head_);
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        std::rethrow_exception(failure);
    }
}

infinilm::InfinilmModel::Output Qwen3NextForCausalLM::forward(
    const infinilm::InfinilmModel::Input &input,
    global_state::ForwardContext &forward_context) const {
#ifdef INFINILM_NT_IX_RANK_MAX
    return forward_sampled(input, forward_context, nullptr);
}

infinilm::InfinilmModel::Output Qwen3NextForCausalLM::forward_sampled(
    const infinilm::InfinilmModel::Input &input, global_state::ForwardContext &forward_context,
    infinilm::runtime::Tensor *ids) const {
#endif
#if defined(INFINILM_NT_IX_CODEC) || defined(INFINILM_NT_IX_EQUAL_ROWS) || defined(INFINILM_NT_IX_DECODE_STORAGE)
    const auto offset_count = input.input_offsets && *input.input_offsets
                                  ? (*input.input_offsets)->numel()
                                  : 0;
#endif
#ifdef INFINILM_NT_IX_EQUAL_ROWS
    ix_grouped::RequestScope grouped_requests(offset_count ? offset_count - 1 : 0);
#endif
#ifdef INFINILM_NT_IX_CODEC
    engine::distributed::PromptCodecScope codec_scope(offset_count ? offset_count - 1 : 0);
#endif
#ifdef INFINILM_NT_IX_PHASE_CLOCK
    auto &clock_runtime = forward_context.require_runtime();
    auto offsets = input.input_offsets && *input.input_offsets ? (*input.input_offsets)->numel() : 0;
    infinilm::ix_clock::Forward timer(clock_runtime.stream(), clock_runtime.device().index(),
        offsets ? offsets - 1 : 0, forward_context.attn_metadata.max_query_length);
#endif
#ifdef INFINILM_NT_IX_DECODE_STORAGE
    auto &storage_runtime = forward_context.require_runtime();
    const std::size_t decode_rows = offset_count > 1 ? offset_count - 1 : 0;
    const auto *storage_mode = std::getenv("INFINILM_IX_DECODE_STORAGE");
#ifdef INFINILM_NT_IX_STORAGE_TRIAL
    const int arm = trial_index.load(std::memory_order_acquire);
    if (arm >= 0) storage_mode = trials.at(arm);
#endif
    const bool use_storage = ix::use_workspace(decode_rows, storage_mode)
                             && input.input_ids && *input.input_ids && (*input.input_ids)->numel() == decode_rows
                             && input.block_tables && !input.sample_all_positions && !input.target_hidden_states
                             && storage_runtime.device().type() == runtime::Device::Type::kIluvatar
                             && !storage_runtime.isGraphRecording()
                             && storage_runtime.graphCaptureState() == execution::graph::GraphManager::CaptureState::kInactive;
    const bool partials = use_storage && ix::reuse_partials(storage_mode);
    if (partials) storage_mode += 4;
    const bool both_rows = use_storage && !std::strcmp(storage_mode, "tight");
    ix::DecodeWorkspace workspace(use_storage ? &storage_runtime : nullptr, decode_rows,
                                  both_rows || (use_storage && !std::strcmp(storage_mode, "row")),
                                  both_rows || (use_storage && !std::strcmp(storage_mode, "delta")), partials);
#endif
    auto hidden_states = model_->forward(input, forward_context);
#ifdef INFINILM_NT_IX_DECODE_STORAGE
#ifdef INFINILM_NT_IX_STORAGE_TRIAL
    if (arm >= 0) {
        if (decode_rows != 1 || !input.input_ids || !*input.input_ids)
            throw std::runtime_error("workspace trial requires single-request calls");
        auto &stats = trial_counts.at(storage_runtime.device().index());
        auto &calls = (*input.input_ids)->numel() == 1 ? stats.decode : stats.prompt;
        calls.fetch_add(1, std::memory_order_relaxed);
        stats.hits.fetch_add(workspace.hits(), std::memory_order_relaxed);
        stats.arm_sum.fetch_add(static_cast<std::uint64_t>(arm + 1), std::memory_order_relaxed);
    } else
#endif
    if (workspace.hits()) {
        static thread_local bool reported[2]{};
        auto &seen = reported[decode_rows == 16];
        if (!seen) {
            std::fprintf(stderr, "[ix-storage] rows=%zu reused=%zu device=%d\n", decode_rows,
                         workspace.hits(), static_cast<int>(storage_runtime.device().index()));
            seen = true;
        }
    }
#endif
#ifdef INFINILM_NT_IX_PHASE_CLOCK
    infinilm::ix_clock::head(hidden_states->numel() / 2048);
#endif
    // The sampling path accepts one logits row per request. A rectangular
    // paged prefill needs only its last rows, while verification and MTP
    // can still request all positions. The optional ragged path is restricted
    // to last-token-only greedy calls with validated device offsets.
    auto &runtime = forward_context.require_runtime();
    if (runtime.device().type() == infinilm::runtime::Device::Type::kIluvatar
        && !input.sample_all_positions && input.block_tables && input.input_offsets
        && !input.target_hidden_states && !runtime.isGraphRecording()
        && hidden_states->ndim() == 3 && hidden_states->is_contiguous()) {
        const auto tokens = hidden_states->size(0) * hidden_states->size(1);
        const auto width = hidden_states->size(2);
        const auto rows = input.input_offsets.value()->numel();
        const auto length = forward_context.attn_metadata.max_query_length;
        bool last_only = tokens > 4096;
#ifdef INFINILM_NT_BIV150
        last_only |= head_comm_ && ix::enabled(ix::LastRows);
        bool packed_capacity = rows > 1 && rows <= 17;
#ifdef INFINILM_NT_IX_RANK_MAX
        static const bool use_max = [] {
            const char *s = std::getenv("INFINILM_IX_RANK_MAX");
            return s && std::string(s) == "1";
        }();
        // Wider batches require a linked rank-local reduction. No full-logit
        // gather or sampling path is extended beyond its existing limit.
        if (rows > 17 && rows <= 65 && ids && use_max && ix::enabled(ix::TpVocab)) {
            packed_capacity = ix_rank_size(rows - 1) != 0;
        }
#endif
#endif
        if (last_only && rows > 1 && length > 1
            && tokens % (rows - 1) == 0 && tokens / (rows - 1) == length) {
            auto last = hidden_states->view({rows - 1, length, width})
                            ->narrow({{1, length - 1, 1}});
            hidden_states = last->contiguous(runtime)->view({1, rows - 1, width});
        }
#if defined(INFINILM_NT_IX_TAILS) && defined(INFINILM_NT_IX_RANK_MAX)
        else if (ids && head_comm_ && ix::enabled(ix::LastRows) && rows > 2 && packed_capacity
                 && tokens > rows - 1 && tokens <= 16384 && length > 1 && width == 2048
                 && hidden_states->size(0) == 1 && hidden_states->dtype() == infinilm::runtime::DataType::kBFloat16) {
            const auto &offsets = *input.input_offsets;
            if (offsets->ndim() == 1 && offsets->is_contiguous() && offsets->device() == runtime.device()
                && offsets->dtype() == infinilm::runtime::DataType::kInt32) {
                const auto batch = rows - 1;
                auto tails = infinilm::runtime::Tensor::empty(runtime, {1, batch, width}, hidden_states->dtype());
                if (ix_packed_tails(runtime.stream(), tokens, batch, hidden_states->data(),
                                    offsets->data(), tails->data()))
                    throw std::runtime_error("NineToothed packed tail selection failed");
                hidden_states = std::move(tails);
                static std::once_flag reported;
                std::call_once(reported, [] { std::fprintf(stderr, "[ix-tails] active packed requests\n"); });
            }
        }
#endif
#ifdef INFINILM_NT_BIV150
        // Every TP rank owns the complete original head. Read disjoint rows,
        // then regroup every vocabulary score, including tail tokens.
        if (head_comm_ && ix::enabled(ix::TpVocab) && width == 2048
            && hidden_states->size(0) == 1 && hidden_states->size(1) > 0
            && packed_capacity && hidden_states->size(1) + 1 == rows
            && hidden_states->dtype() == infinilm::runtime::DataType::kBFloat16
            && lm_head_->weight() && lm_head_->weight()->is_contiguous()
            && lm_head_->weight()->shape() == infinilm::runtime::Shape{151936, 2048}
            && lm_head_->weight()->dtype() == hidden_states->dtype()
            && lm_head_->output_dtype() == hidden_states->dtype()
            && lm_head_->get_quantization()->get_quant_scheme() == quantization::QuantScheme::NONE
            && !lm_head_->has_bias() && lm_head_->alpha() == 1.0f) {
            using namespace infinilm::runtime;
            const auto n = hidden_states->size(1);
            auto w = lm_head_->weight()->narrow({{0, head_rank_ * 18992, 18992}});
            auto part = layers::linear::dense_projection(runtime, hidden_states, w, std::nullopt);
            IX_PHASE_MARK("head_projection");
#ifdef INFINILM_NT_IX_RANK_MAX
            if (ids && use_max && part && part->is_contiguous() && part->numel() == n * 18992
                && part->dtype() == DataType::kBFloat16) {
                const auto words = ix_rank_size(n);
                if (words) {
                    auto local = Tensor::empty(runtime, {n, words}, DataType::kFloat32);
                    auto joined = Tensor::empty(runtime, {8, n, words}, DataType::kFloat32);
                    if (ix_shard_max(runtime.stream(), n, part->data(), local->data()))
                        throw std::runtime_error("NineToothed rank-local argmax failed");
                    IX_PHASE_MARK("local_max");
                    engine::distributed::allgather_(runtime, joined, local, head_comm_);
                    IX_PHASE_MARK("gather_ids");
                    if (head_rank_ == 0) {
                        *ids = Tensor::empty(runtime, {n}, DataType::kInt64);
                        if (ix_rank_resolve(runtime.stream(), n, joined->data(), (*ids)->data()))
                            throw std::runtime_error("NineToothed global argmax failed");
                        static std::once_flag reported[65];
                        std::call_once(reported[n], [=] {
                            std::fprintf(stderr, "[ix-rank-max] active %zu x %zu\n",
                                         static_cast<size_t>(n), static_cast<size_t>(words));
                        });
                    }
                    return {};
                }
            }
#endif
            // The optional score exchange and merge only accept 1..16 rows.
            if (n > 16) return {lm_head_->forward(runtime, hidden_states)};
            auto gathered = Tensor::empty(runtime, {1, n, 151936}, hidden_states->dtype());
#ifdef INFINILM_NT_IX_SCORES
            engine::distributed::gather_model_scores_(runtime, gathered, part, head_comm_);
#else
            engine::distributed::allgather_(runtime, gathered, part, head_comm_);
#endif
            if (n == 1) return {gathered};
            auto result = Tensor::empty(runtime, gathered->shape(), gathered->dtype());
            if (ix_vocab(runtime.stream(), n, gathered->data(), result->data()))
                throw std::runtime_error("NineToothed TP8 vocabulary merge failed");
            return {result};
        }
#endif
    }
    auto logits = lm_head_->forward(*forward_context.runtime, hidden_states);
    return {logits};
}

void Qwen3NextForCausalLM::reset_cache(
    const cache::CacheConfig *cache_config,
    global_state::ForwardContext &forward_context,
    backends::AttentionBackend attention_backend,
    const engine::distributed::RankInfo &rank_info) {
    cache::validate_backend_cache_config(cache_config, attention_backend);
    if (nullptr == cache_config) {
        InfinilmModel::reset_cache(nullptr, forward_context, attention_backend, rank_info);
        return;
    }
    auto &runtime = forward_context.require_runtime();
    cache::validate_cache_runtime(runtime, rank_info);
    cache_config_ = cache_config->unique_copy();

    forward_context.kv_cache_vec.clear();
    forward_context.conv_state_vec.clear();
    forward_context.ssm_state_vec.clear();

    auto cache_vectors = qwen3_next_allocate_cache_tensors(runtime, rank_info, cache_config, model_config_, attention_backend);
    forward_context.kv_cache_vec = std::move(cache_vectors.kv_cache_tensors);
    forward_context.conv_state_vec = std::move(cache_vectors.conv_state_tensors);
    forward_context.ssm_state_vec = std::move(cache_vectors.ssm_state_tensors);
}

std::shared_ptr<infinilm::config::ModelConfig> create_qwen3_next_model_config(std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    const std::string model_type = model_config->get<std::string>("model_type");
    if ("qwen3_next" != model_type) {
        throw std::runtime_error("infinilm::models::qwen3_next::create_qwen3_next_model_config: model_type is not qwen3_next");
    }
    const auto positive = [&model_config](const char *key) {
        if (model_config->get<int64_t>(key) <= 0) {
            throw std::invalid_argument(std::string("Qwen3Next requires positive ") + key);
        }
        return model_config->get<size_t>(key);
    };
    const size_t limit = std::numeric_limits<size_t>::max();
    const auto product = [limit](size_t a, size_t b) {
        if (b && a > limit / b) {
            throw std::length_error("Qwen3Next construction size overflow");
        }
        return a * b;
    };
    const size_t hidden = positive("hidden_size");
    const size_t layers = positive("num_hidden_layers");
    (void)product(hidden, positive("vocab_size"));
    const auto dtype = model_config->get_dtype();
    if (dtype != infinilm::runtime::DataType::kFloat32 && dtype != infinilm::runtime::DataType::kFloat16
        && dtype != infinilm::runtime::DataType::kBFloat16) {
        throw std::invalid_argument("Qwen3Next requires floating model dtype");
    }
    const double eps = model_config->get<double>("rms_norm_eps");
    if (!std::isfinite(eps) || eps <= 0) {
        throw std::invalid_argument("Qwen3Next requires finite positive rms_norm_eps");
    }

    nlohmann::json &config_json = model_config->get_config_json();
    if (!config_json.contains("layer_types")) {
        const size_t interval = positive("full_attention_interval");
        std::vector<std::string> layer_types;
        layer_types.reserve(layers);
        for (size_t i = 0; i < layers; i++) {
            layer_types.push_back(bool((i + 1) % interval) ? "linear_attention" : "full_attention");
        }
        config_json["layer_types"] = std::move(layer_types);
    }
    const auto layer_types = model_config->get<std::vector<std::string>>("layer_types");
    if (layer_types.size() != layers) {
        throw std::invalid_argument("Qwen3Next layer_types must match num_hidden_layers");
    }
    for (const auto &type : layer_types) {
        if (type == "full_attention") {
            const size_t heads = positive("num_attention_heads"), kv = positive("num_key_value_heads");
            const size_t dim = positive("head_dim");
            if (heads % kv || dim < 2) {
                throw std::invalid_argument("Qwen3Next full-attention head geometry is invalid");
            }
            (void)positive("max_position_embeddings");
            (void)product(product(heads, dim), hidden);
        } else if (type == "linear_attention") {
            const size_t key_heads = positive("linear_num_key_heads"), value_heads = positive("linear_num_value_heads");
            const size_t key_dim = product(key_heads, positive("linear_key_head_dim"));
            const size_t value_dim = product(value_heads, positive("linear_value_head_dim"));
            if (value_heads % key_heads || key_dim > (limit - value_dim) / 2) {
                throw std::invalid_argument("Qwen3Next linear-attention head geometry is invalid");
            }
            const int64_t kernel = model_config->get<int64_t>("linear_conv_kernel_dim");
            if (kernel < 0) {
                throw std::invalid_argument("Qwen3Next requires nonnegative linear_conv_kernel_dim");
            }
            (void)product(key_dim * 2 + value_dim, static_cast<size_t>(kernel));
            (void)product(hidden, key_dim * 2 + value_dim);
            (void)product(hidden, value_dim);
        } else {
            throw std::invalid_argument("Qwen3Next unsupported layer_type: " + type);
        }
    }
    const size_t experts = positive("num_experts"), topk = positive("num_experts_per_tok");
    if (topk > experts) {
        throw std::invalid_argument("Qwen3Next top-k exceeds num_experts");
    }
    (void)product(product(positive("moe_intermediate_size"), 2), hidden);
    (void)product(product(positive("shared_expert_intermediate_size"), 2), hidden);
    if (!config_json.contains("attention_bias")) {
        config_json["attention_bias"] = false;
    }
    return model_config;
}

} // namespace infinilm::models::qwen3_next

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    qwen3_next,
    infinilm::models::qwen3_next::Qwen3NextForCausalLM,
    infinilm::models::qwen3_next::create_qwen3_next_model_config);
} // namespace
