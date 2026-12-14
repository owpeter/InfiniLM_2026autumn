#include "nt_ix_phase.hpp"
#ifdef INFINILM_NT_IX_DECODE_STORAGE
#include "nt_decode_workspace.hpp"
#endif
#include "nt_ix_final_norm.hpp"
#ifdef INFINILM_NT_IX_TUNED
#include "nt_ix_tuned.h"
#if defined(INFINILM_NT_IX_BLOCK) || defined(INFINILM_NT_IX_STEP) || defined(INFINILM_NT_IX_STREAM)
#include <cstdio>
#include <mutex>
#endif
#endif
#ifdef INFINILM_NT_IX_HEADS
#include "nt_ix_heads.h"
#endif
#include "qwen3_next_gated_deltanet.hpp"
#ifdef INFINILM_NT_BIV150
#include "nt_biv150.h"
#endif
#ifdef INFINILM_NT_EXPERTS
#include "nt_expert_epilogue.h"
#include "../../layers/linear/dense.hpp"
#endif
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "execution/submit.hpp"

#include "../../global_state/forward_context.hpp"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"

#include <array>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#ifdef INFINILM_NT_IX_STEP_TRIAL
#if !defined(INFINILM_NT_IX_STEP) || !defined(INFINILM_NT_IX_STREAM)
#error The step comparison requires the normal and fused DeltaNet paths
#endif
#include <atomic>
namespace {
// This build is for whole-generate comparisons only. The controller switches
// paths between synchronous generate calls, never between two layers.
struct alignas(64) Usage {
    std::atomic<std::uint64_t> normal{0}, heads{0}, fused{0};
};
std::array<Usage, 8> usage;
std::atomic<int> trial_arm{-1};
} // namespace

extern "C" __attribute__((visibility("default"))) int ix_step_trial(int next, std::uint64_t *out) {
    if (!out || next < -1 || next > 2) return -2;
#ifndef INFINILM_NT_IX_SHARED_HEADS
    // A two-path build never links or dispatches the shared-statistics kernel.
    if (next == 1) return -2;
#endif
    for (unsigned i = 0; i < usage.size(); ++i) {
        out[3*i] = usage[i].normal.exchange(0);
        out[3*i+1] = usage[i].heads.exchange(0);
        out[3*i+2] = usage[i].fused.exchange(0);
    }
    return trial_arm.exchange(next);
}
#endif

namespace infinilm::models::qwen3_next {

Qwen3NextCausalConv1D::Qwen3NextCausalConv1D(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t layer_idx, const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording() || !model_config || rank_info.device != runtime.device()
        || rank_info.tp_size <= 0 || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Next construction requires matching eager Runtime/rank");
    }
    (void)attention_backend;
    (void)ep_config;
    device_ = runtime.device();
    layer_idx_ = layer_idx;
    const auto dtype = model_config->get_dtype();
    weight_dtype_ = dtype;
    const size_t linear_num_value_heads = model_config->get<size_t>("linear_num_value_heads");
    const size_t linear_num_key_heads = model_config->get<size_t>("linear_num_key_heads");
    const size_t linear_key_head_dim = model_config->get<size_t>("linear_key_head_dim");
    const size_t linear_value_head_dim = model_config->get<size_t>("linear_value_head_dim");
    const size_t linear_conv_kernel_dim = model_config->get<size_t>("linear_conv_kernel_dim");
    const size_t key_dim = linear_key_head_dim * linear_num_key_heads;
    const size_t value_dim = linear_value_head_dim * linear_num_value_heads;
    const size_t conv_dim = key_dim * 2 + value_dim;
    tp_size_ = rank_info.tp_size;
    tp_rank_ = rank_info.tp_rank;
    conv_kernel_dim_ = linear_conv_kernel_dim;
    const auto tp_size = tp_size_;
    full_qk_dim_ = linear_num_key_heads * linear_key_head_dim;
    full_v_dim_ = linear_num_value_heads * linear_value_head_dim;
    local_qk_dim_ = (linear_num_key_heads >= tp_size ? linear_num_key_heads / tp_size : 1) * linear_key_head_dim;
    local_v_dim_ = (linear_num_value_heads >= tp_size ? linear_num_value_heads / tp_size : 1) * linear_value_head_dim;
    local_conv_dim_ = local_qk_dim_ * 2 + local_v_dim_;
    try {
        weight_ = infinilm::weights::Weight(runtime, {conv_dim, 1, linear_conv_kernel_dim}, dtype);
        this->bind_weight("weight", weight_);
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        std::rethrow_exception(failure);
    }
}

void Qwen3NextCausalConv1D::process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool /*pre_transpose*/) {
    runtime.assertOwnerThread();
    if (runtime.device() != device_ || !weight_ || weight_->device() != device_) {
        throw std::invalid_argument("Qwen3NextCausalConv1D: postload Runtime/weight device mismatch");
    }
    if (runtime.graphCaptureState() != infinilm::execution::graph::GraphManager::CaptureState::kInactive) {
        throw std::logic_error("Qwen3NextCausalConv1D: postload requires inactive graph state");
    }
    if (postload_failed_) {
        throw std::logic_error("Qwen3NextCausalConv1D: failed postload cannot be retried");
    }

    const size_t max = std::numeric_limits<size_t>::max();
    if (!tp_size_ || tp_rank_ >= tp_size_ || !conv_kernel_dim_ || !local_qk_dim_ || !local_v_dim_
        || full_qk_dim_ > (max - full_v_dim_) / 2
        || local_qk_dim_ > (max - local_v_dim_) / 2
        || full_qk_dim_ % tp_size_ || full_v_dim_ % tp_size_
        || full_qk_dim_ / tp_size_ != local_qk_dim_ || full_v_dim_ / tp_size_ != local_v_dim_
        || local_conv_dim_ != local_qk_dim_ * 2 + local_v_dim_) {
        throw std::invalid_argument("Qwen3NextCausalConv1D: unsupported TP slicing geometry");
    }

    const size_t expected_full_conv_dim = full_qk_dim_ * 2 + full_v_dim_;
    const auto &shape = weight_->shape();
    if (weight_->dtype() != weight_dtype_ || shape.size() != 3 || shape[1] != 1
        || shape[2] != conv_kernel_dim_
        || (shape[0] != expected_full_conv_dim && shape[0] != local_conv_dim_)) {
        throw std::invalid_argument("Qwen3NextCausalConv1D: expected [full/local channels,1,kernel] weight and model dtype");
    }
    auto alias = local_weights_.find("weight");
    if (alias == local_weights_.end()) {
        throw std::logic_error("Qwen3NextCausalConv1D: missing registered weight");
    }
    // Complete validation also applies to TP1 and an already-local weight.
    if (tp_size_ == 1 || shape[0] == local_conv_dim_) {
        return;
    }

    auto old_weight = weight_;
    auto old_alias = alias->second;
    auto local_weight = infinilm::runtime::Tensor::empty(runtime,
                                                         {local_conv_dim_, 1, conv_kernel_dim_}, weight_dtype_);
    infinilm::weights::Weight pending_weight(local_weight);

    const size_t src_qk0_offset = tp_rank_ * local_qk_dim_;
    const size_t src_qk1_offset = full_qk_dim_ + tp_rank_ * local_qk_dim_;
    const size_t src_v_offset = 2 * full_qk_dim_ + tp_rank_ * local_v_dim_;

    const size_t dst_qk0_offset = 0;
    const size_t dst_qk1_offset = local_qk_dim_;
    const size_t dst_v_offset = 2 * local_qk_dim_;

    // Prepare ALL source/destination views before the first possible enqueue.
    // Their owners, old aliases and pending storage outlive success/catch drains.
    const std::array<infinilm::runtime::Tensor, 3> sources{
        old_weight->narrow({{0, src_qk0_offset, local_qk_dim_}}),
        old_weight->narrow({{0, src_qk1_offset, local_qk_dim_}}),
        old_weight->narrow({{0, src_v_offset, local_v_dim_}})};
    std::array<infinilm::runtime::Tensor, 3> destinations{
        local_weight->narrow({{0, dst_qk0_offset, local_qk_dim_}}),
        local_weight->narrow({{0, dst_qk1_offset, local_qk_dim_}}),
        local_weight->narrow({{0, dst_v_offset, local_v_dim_}})};
    for (size_t i = 0; i < sources.size(); ++i) {
        if (sources[i]->shape() != destinations[i]->shape()
            || sources[i]->dtype() != destinations[i]->dtype()
            || sources[i]->device() != runtime.device() || destinations[i]->device() != runtime.device()) {
            throw std::invalid_argument("Qwen3NextCausalConv1D: invalid TP copy operands");
        }
    }
    postload_failed_ = true; // A possibly submitted failed attempt is fail-stop.
    try {
        for (size_t i = 0; i < sources.size(); ++i) {
            destinations[i]->copy_from(runtime, sources[i]);
        }
        // Outer worker completion is too late for these local view owners.
        runtime.syncStream();
        weight_ = pending_weight;
        alias->second = pending_weight;
        postload_failed_ = false;
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        std::rethrow_exception(failure);
    }
}

infinilm::runtime::Tensor Qwen3NextCausalConv1D::forward(const infinilm::runtime::Tensor &qkv,
                                                         const infinilm::global_state::ForwardContext &forward_context) const {
    if (!forward_context.runtime) {
        throw std::invalid_argument("Qwen3NextCausalConv1D forward requires its worker Runtime");
    }
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (runtime.device() != device_ || !qkv || qkv->device() != device_
        || !weight_ || weight_->device() != device_) {
        throw std::invalid_argument("Qwen3NextCausalConv1D forward Runtime/input/weight device mismatch");
    }
    const auto &mamba_metadata = forward_context.mamba_metadata;

    const auto &conv_state = forward_context.conv_state_vec[layer_idx_];
    auto conv_weight = weight_->narrow({{0, 0, local_conv_dim_}}); // narrow in case load is skipped
    const auto &conv_offsets = mamba_metadata.input_offsets.value();
    const auto &conv_initial = mamba_metadata.init_state_indices.value();
    const auto &conv_final = mamba_metadata.final_state_indices.value();
    if (!conv_state || qkv->ndim() != 3 || conv_state->ndim() != 3 || conv_weight->ndim() != 3
        || conv_state->device() != runtime.device()) {
        throw std::invalid_argument("causal conv required input shape/device mismatch");
    }
    if (!conv_offsets || conv_offsets->ndim() != 1 || conv_offsets->numel() < 2) {
        throw std::invalid_argument("causal conv cu_seqlens shape mismatch");
    }
    auto conv_out = infinilm::runtime::Tensor::empty(runtime, qkv->shape(), qkv->dtype());
    const std::optional<infinilm::runtime::Tensor> no_conv_tensor;
    infinilm::execution::submit<infini::ops::CausalConv1d>(
        runtime, infinilm::execution::RecordingPolicy::HostOnly,
        infini::ops::CausalConv1d::DefaultConfig(runtime.device().type()),
        qkv, conv_weight, conv_state, no_conv_tensor,
        std::optional<infinilm::runtime::Tensor>{conv_offsets}, std::optional<infinilm::runtime::Tensor>{conv_initial},
        std::optional<infinilm::runtime::Tensor>{conv_final}, conv_out, no_conv_tensor);
    INFINILM_TRACE_OP(CausalConv1d, conv_out);
    auto conv_qkv = infinilm::runtime::Tensor::empty(runtime, conv_out->shape(), conv_out->dtype());
    infinilm::execution::submit<infini::ops::Silu>(
        runtime, infini::ops::Silu::DefaultConfig(runtime.device().type()), conv_out, conv_qkv);
    return conv_qkv;
}

Qwen3NextGatedDeltaNet::Qwen3NextGatedDeltaNet(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t layer_idx, const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording() || !model_config || rank_info.device != runtime.device()
        || rank_info.tp_size <= 0 || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Next construction requires matching eager Runtime/rank");
    }
    device_ = runtime.device();
    layer_idx_ = layer_idx;
    const auto dtype = model_config->get_dtype();
    const size_t hidden_size = model_config->get<size_t>("hidden_size");
    const size_t linear_num_value_heads = model_config->get<size_t>("linear_num_value_heads");
    const size_t linear_num_key_heads = model_config->get<size_t>("linear_num_key_heads");
    const size_t linear_key_head_dim = model_config->get<size_t>("linear_key_head_dim");
    const size_t linear_value_head_dim = model_config->get<size_t>("linear_value_head_dim");
    const size_t tp_size = static_cast<size_t>(rank_info.tp_size);
    const auto tp_rank = rank_info.tp_rank;
    // These existing local-head expressions divide, rather than replicate.
    if (!linear_num_key_heads || !linear_num_value_heads || linear_num_key_heads % tp_size
        || linear_num_value_heads % tp_size || linear_num_value_heads % linear_num_key_heads) {
        throw std::invalid_argument("Qwen3NextGatedDeltaNet: unsupported TP head geometry");
    }
    local_num_value_heads_ = linear_num_value_heads / tp_size;
    local_num_key_heads_ = linear_num_key_heads / tp_size;
    key_head_dim_ = linear_key_head_dim;
    value_head_dim_ = linear_value_head_dim;
    const size_t value_dim = linear_value_head_dim * linear_num_value_heads;
    local_key_dim_ = key_head_dim_ * local_num_key_heads_;
    local_value_dim_ = value_head_dim_ * local_num_value_heads_;
    const double rms_norm_eps = model_config->get<double>("rms_norm_eps");
    auto quantization_method = model_config->get_quantization_method();
    try {
        conv1d_ = std::make_shared<Qwen3NextCausalConv1D>(
            runtime, model_config, layer_idx, rank_info, attention_backend, ep_config);
        this->bind_child("conv1d", conv1d_);
        auto register_fn = [this](const std::string &n, infinilm::weights::Weight p) { this->bind_weight(n, std::move(p)); };
        in_proj_qkv_ = std::make_shared<layers::linear::QKVParallelLinear>(
            runtime, hidden_size, linear_key_head_dim, linear_key_head_dim, linear_value_head_dim,
            linear_num_key_heads, linear_num_key_heads, linear_num_value_heads, false, false, false,
            "in_proj_q", "in_proj_k", "in_proj_v", register_fn, quantization_method, dtype, rank_info);
        in_proj_z_ = std::make_shared<layers::linear::ColumnParallelLinear>(
            runtime, hidden_size, value_dim, false, dtype, tp_rank, tp_size);
        this->bind_child("in_proj_z", in_proj_z_);
        in_proj_a_ = std::make_shared<layers::linear::ColumnParallelLinear>(
            runtime, hidden_size, linear_num_value_heads, false, dtype, tp_rank, tp_size);
        this->bind_child("in_proj_a", in_proj_a_);
        in_proj_b_ = std::make_shared<layers::linear::ColumnParallelLinear>(
            runtime, hidden_size, linear_num_value_heads, false, dtype, tp_rank, tp_size);
        this->bind_child("in_proj_b", in_proj_b_);
        dt_bias_ = infinilm::weights::Weight(runtime, {linear_num_value_heads}, dtype, 0, tp_rank, tp_size);
        this->bind_weight("dt_bias", dt_bias_);
        A_log_ = infinilm::weights::Weight(runtime, {linear_num_value_heads}, dtype, 0, tp_rank, tp_size);
        this->bind_weight("A_log", A_log_);
        norm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, linear_value_head_dim, rms_norm_eps, dtype);
        this->bind_child("norm", norm_);
        out_proj_ = std::make_shared<layers::linear::RowParallelLinear>(
            runtime, value_dim, hidden_size, quantization_method,
            false, dtype, rank_info.tp_rank, rank_info.tp_size, rank_info.comm);
        this->bind_child("out_proj", out_proj_);
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        std::rethrow_exception(failure);
    }
}

void Qwen3NextGatedDeltaNet::process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) {
#ifdef INFINILM_NT_EXPERTS
    using namespace infinilm::runtime;
    runtime.assertOwnerThread();
    packed_decode_weight_ = {};
    if (pre_transpose || device_.type() != Device::Type::kIluvatar || runtime.device() != device_
        || local_key_dim_ != 256 || local_value_dim_ != 512 || local_num_value_heads_ != 4
        || runtime.graphCaptureState() != infinilm::execution::graph::GraphManager::CaptureState::kInactive) {
        return;
    }
    const std::array<const nn::BaseLinear *, 4> projections{
        in_proj_qkv_.get(), in_proj_z_.get(), in_proj_a_.get(), in_proj_b_.get()};
    constexpr std::array<size_t, 4> widths{1024, 512, 4, 4};
    constexpr size_t packed_width = widths[0] + widths[1] + widths[2] + widths[3];
    std::array<Tensor, 4> weights, destinations;
    for (size_t i = 0; i < projections.size(); ++i) {
        const auto &linear = *projections[i];
        if (linear.get_quantization()->get_quant_scheme() != quantization::QuantScheme::NONE
            || linear.has_bias() || linear.alpha() != 1.0f || linear.output_dtype() != DataType::kBFloat16) {
            return;
        }
        weights[i] = linear.weight();
        if (!weights[i] || weights[i]->ndim() != 2 || weights[i]->size(0) != widths[i]
            || weights[i]->size(1) != 2048 || weights[i]->dtype() != DataType::kBFloat16
            || weights[i]->device() != device_ || !weights[i]->is_contiguous()) {
            return;
        }
    }
    auto packed = Tensor::empty(runtime, {packed_width, 2048}, DataType::kBFloat16);
    size_t offset = 0;
    for (size_t i = 0; i < widths.size(); ++i) {
        destinations[i] = packed->narrow({{0, offset, widths[i]}});
        offset += widths[i];
    }
    try {
        for (size_t i = 0; i < weights.size(); ++i) {
            destinations[i]->copy_from(runtime, weights[i]);
        }
        runtime.syncStream();
        packed_decode_weight_ = std::move(packed);
    } catch (...) {
        try { runtime.syncStream(); } catch (...) { std::terminate(); }
        throw;
    }
#endif
}

infinilm::runtime::Tensor Qwen3NextGatedDeltaNet::forward(
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::global_state::ForwardContext &forward_context,
    [[maybe_unused]] IxFinalNorm *adjacent) const {

    if (!forward_context.runtime) {
        throw std::invalid_argument("Qwen3NextGatedDeltaNet forward requires its worker Runtime");
    }
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (runtime.device() != device_ || !hidden_states || hidden_states->device() != device_) {
        throw std::invalid_argument("Qwen3NextGatedDeltaNet forward Runtime/input device mismatch");
    }
    auto hidden_states_mutable = hidden_states;
    auto shape = hidden_states->shape();
    size_t batch_size = shape[0];
    size_t seq_len = shape[1];

    const auto &mamba_metadata = forward_context.mamba_metadata;
    const bool is_decode = mamba_metadata.input_offsets.value()->shape()[0] - 1 == seq_len;
    infinilm::runtime::Tensor qkv, z, a, b;
    infinilm::runtime::Tensor conv_qkv, packed_g, packed_beta;
#ifdef INFINILM_NT_BIV150
    const auto requests = mamba_metadata.input_offsets.value()->shape()[0] - 1;
#ifdef INFINILM_NT_IX_PROMPT_DELTA
    const bool packed_prompt = !is_decode && packed_decode_weight_ && ix_has_prompt_delta(requests, seq_len)
        && runtime.graphCaptureState() == infinilm::execution::graph::GraphManager::CaptureState::kInactive;
#else
    constexpr bool packed_prompt = false;
#endif
    bool packed_step = is_decode && seq_len && seq_len <= 16;
#if defined(INFINILM_NT_IX_STEP) && defined(INFINILM_NT_IX_HEADS)
    if (is_decode && seq_len > 16 && seq_len <= 64) packed_step = ix_step_mode(seq_len) != 0;
#endif
    if (packed_decode_weight_ && batch_size == 1 && (packed_step || packed_prompt)
        && ix::enabled(ix::PackedDelta) && !runtime.isGraphRecording() && hidden_states->is_contiguous()
        && hidden_states->dtype() == infinilm::runtime::DataType::kBFloat16
        && mamba_metadata.init_state_indices && mamba_metadata.final_state_indices) {
        using namespace infinilm::runtime;
        // Keep a writable handle to the in-place history, as in CausalConv1d.
        auto state = forward_context.conv_state_vec[layer_idx_];
        const auto &cu = mamba_metadata.input_offsets.value();
        const auto &first = mamba_metadata.init_state_indices.value();
        const auto &last = mamba_metadata.final_state_indices.value();
        const auto &weight = conv1d_->weight_.tensor();
        const auto &a_log = A_log_.tensor();
        const auto &bias = dt_bias_.tensor();
        const auto valid = [&](const Tensor &t, DataType dtype, size_t count) {
            return t && t->is_contiguous() && t->device() == device_ && t->dtype() == dtype
                   && t->numel() == count;
        };
        if (state && state->ndim() == 3 && state->size(0) > 0 && state->size(1) == 1024
            && state->size(2) == 3 && valid(state, DataType::kBFloat16, state->size(0) * 3072)
            && valid(weight, DataType::kBFloat16, 4096) && weight->shape() == Shape{1024, 1, 4}
            && valid(cu, DataType::kInt32, requests + 1)
            && valid(first, DataType::kInt32, requests) && valid(last, DataType::kInt32, requests)
            && valid(a_log, DataType::kBFloat16, 4) && valid(bias, DataType::kBFloat16, 4)) {
#ifdef INFINILM_NT_IX_STREAM
#ifdef INFINILM_NT_IX_STEP_TRIAL
            const int arm = trial_arm.load(std::memory_order_acquire);
            const bool use_stream = arm == 2;
#else
            static const bool use_stream = [] {
                const char *v = std::getenv("INFINILM_IX_FUSED_GEMV");
                return v && v[0] == '1' && v[1] == '\0';
            }();
#endif
            if (use_stream && is_decode && seq_len == 1 && requests == 1 && hidden_states->numel() == 2048
                && runtime.graphCaptureState() == infinilm::execution::graph::GraphManager::CaptureState::kInactive) {
#if defined(INFINILM_NT_IX_DECODE_STORAGE) && defined(INFINILM_NT_IX_STEP) && defined(INFINILM_NT_IX_HEADS) && !defined(INFINILM_NT_IX_STEP_TRIAL)
                // Resolve both operators before updating the convolution state. Once
                // either state has been touched, an error must abort the forward.
                if (ix::DecodeWorkspace::row_delta(&runtime, seq_len) && ix_step_mode(1)
                    && device_.type() == Device::Type::kIluvatar && local_num_key_heads_ == 2
                    && local_num_value_heads_ == 4 && key_head_dim_ == 128 && value_head_dim_ == 128
                    && norm_->eps() > 0 && valid(norm_->weight(), DataType::kBFloat16, 128)) {
                    auto pool = forward_context.ssm_state_vec[layer_idx_];
                    if (pool && pool->ndim() == 4 && pool->size(0) && pool->size(1) == 4
                        && pool->size(2) == 128 && pool->size(3) == 128
                        && valid(pool, DataType::kBFloat16, pool->size(0) * 65536)) {
                        using Row = ix::RowDeltaLayout;
                        auto area = ix::DecodeWorkspace::get(runtime, 1, ix::Temporary::RowDelta,
                                                             {Row::bytes / 2}, DataType::kBFloat16);
                        auto gated = ix::DecodeWorkspace::get(runtime, 1, ix::Temporary::Gated,
                                                              {1, 1, 512}, DataType::kBFloat16);
                        auto *base = static_cast<unsigned char *>(area->data());
                        auto rc = ix_stream(runtime.stream(), state->size(0), hidden_states->data(),
                            packed_decode_weight_->data(), weight->data(), state->data(), first->data(), last->data(),
                            a_log->data(), bias->data(), base + Row::g, base + Row::beta, base);
                        if (rc) throw std::runtime_error("TP8 row DeltaNet projection: " + std::to_string(rc));
                        INFINILM_TRACE_OP(NineToothedStreamDelta, area);
                        IX_PHASE_MARK("delta_projection");
                        rc = ix_step(runtime.stream(), 1, pool->size(0), static_cast<float>(norm_->eps()),
                                     base, base + Row::g, base + Row::beta, pool->data(),
                                     first->data(), last->data(), base + Row::z, norm_->weight()->data(),
                                     base + Row::scratch, gated->data());
                        if (rc) throw std::runtime_error("TP8 row DeltaNet step: " + std::to_string(rc));
                        static std::once_flag row_reported;
                        std::call_once(row_reported, [] {
                            std::fprintf(stderr, "[ix-stream] active 1544x2048\n[ix-step] active 1 mode %d\n",
                                         ix_step_mode(1));
                        });
                        INFINILM_TRACE_OP(NineToothedDeltaStep, gated);
                        IX_PHASE_MARK("recurrence");
#ifdef INFINILM_NT_IX_PEER_NORM
                        if (adjacent) return adjacent->project(runtime, *out_proj_, gated);
#endif
                        return out_proj_->forward(runtime, gated);
                    }
                }
#endif
                // The one-row layout stores QKV, Z and the two four-head projections.
                // Views keep the same allocation alive through the recurrent consumer.
                auto packed = Tensor::empty(runtime, {1544}, DataType::kBFloat16);
#ifdef INFINILM_NT_IX_DECODE_STORAGE
                packed_g = ix::DecodeWorkspace::get(runtime, seq_len, ix::Temporary::Decay,
                                                   {1, 1, 4}, DataType::kFloat32);
                packed_beta = ix::DecodeWorkspace::get(runtime, seq_len, ix::Temporary::Beta,
                                                      {1, 1, 4}, DataType::kFloat32);
#else
                packed_g = Tensor::empty(runtime, {1, 1, 4}, DataType::kFloat32);
                packed_beta = Tensor::empty(runtime, {1, 1, 4}, DataType::kFloat32);
#endif
                conv_qkv = packed->narrow({{0, 0, 1024}})->as_strided({1, 1, 1024}, {1024, 1024, 1});
                z = packed->narrow({{0, 1024, 512}})->as_strided({1, 1, 512}, {512, 512, 1});
                const int rc = ix_stream(runtime.stream(), state->size(0), hidden_states->data(),
                    packed_decode_weight_->data(), weight->data(), state->data(), first->data(), last->data(),
                    a_log->data(), bias->data(), packed_g->data(), packed_beta->data(), packed->data());
                if (rc) throw std::runtime_error("TP8 streamed DeltaNet projection: " + std::to_string(rc));
#ifdef INFINILM_NT_IX_STEP_TRIAL
                if (trial_arm.load(std::memory_order_relaxed) >= 0)
                    usage.at(device_.index()).fused.fetch_add(1, std::memory_order_relaxed);
#endif
                static std::once_flag reported;
                std::call_once(reported, [] { std::fprintf(stderr, "[ix-stream] active 1544x2048\n"); });
                INFINILM_TRACE_OP(NineToothedStreamDelta, conv_qkv);
                IX_PHASE_MARK("delta_projection");
            } else
#endif
            {
                auto packed = layers::linear::dense_projection(runtime, hidden_states, packed_decode_weight_, std::nullopt);
                IX_PHASE_MARK("delta_projection");
#if defined(INFINILM_NT_IX_SHARED_HEADS) && defined(INFINILM_NT_IX_STEP) && defined(INFINILM_NT_IX_HEADS)
#ifdef INFINILM_NT_IX_STEP_TRIAL
                const bool share_heads = arm == 1;
#else
                static const bool share_heads = [] {
                    const char *v = std::getenv("INFINILM_IX_SHARED_HEADS");
                    return v && v[0] == '1' && v[1] == '\0';
                }();
#endif
                if (share_heads && is_decode && seq_len == 1 && requests == 1
                    && device_.type() == Device::Type::kIluvatar && local_num_key_heads_ == 2
                    && local_num_value_heads_ == 4 && key_head_dim_ == 128 && value_head_dim_ == 128
                    && runtime.graphCaptureState() == infinilm::execution::graph::GraphManager::CaptureState::kInactive
                    && valid(packed, DataType::kBFloat16, 1544) && norm_->eps() > 0
                    && valid(norm_->weight(), DataType::kBFloat16, 128)) {
                    auto pool = forward_context.ssm_state_vec[layer_idx_];
                    if (pool && pool->ndim() == 4 && pool->size(0) && pool->size(1) == 4
                        && pool->size(2) == 128 && pool->size(3) == 128
                        && valid(pool, DataType::kBFloat16, pool->size(0) * 65536)) {
                        auto scratch = Tensor::empty(runtime, {ix::head_scratch_floats}, DataType::kFloat32);
                        auto gated = Tensor::empty(runtime, {1, 1, 512}, DataType::kBFloat16);
                        const int rc = ix_head_step(runtime.stream(), state->size(0), pool->size(0),
                            static_cast<float>(norm_->eps()), packed->data(), weight->data(), state->data(),
                            cu->data(), first->data(), last->data(), a_log->data(), bias->data(), pool->data(),
                            norm_->weight()->data(), scratch->data(), gated->data());
                        if (rc) throw std::runtime_error("shared DeltaNet head statistics: " + std::to_string(rc));
#ifdef INFINILM_NT_IX_STEP_TRIAL
                        if (trial_arm.load(std::memory_order_relaxed) >= 0)
                            usage.at(device_.index()).heads.fetch_add(1, std::memory_order_relaxed);
#endif
                        static std::once_flag reported;
                        std::call_once(reported, [] { std::fprintf(stderr, "[ix-shared-heads] active 1\n"); });
                        INFINILM_TRACE_OP(NineToothedDeltaSharedHeads, gated);
                        IX_PHASE_MARK("recurrence");
#ifdef INFINILM_NT_IX_PEER_NORM
                        if (adjacent) return adjacent->project(runtime, *out_proj_, gated);
#endif
                        return out_proj_->forward(runtime, gated);
                    }
                }
#endif
                conv_qkv = Tensor::empty(runtime, {1, seq_len, 1024}, DataType::kBFloat16);
                z = Tensor::empty(runtime, {1, seq_len, 512}, DataType::kBFloat16);
#ifdef INFINILM_NT_IX_PROMPT_DELTA
                if (packed_prompt) {
                    packed_g = Tensor::empty(runtime, {1, seq_len, 4}, DataType::kFloat32);
                    packed_beta = Tensor::empty(runtime, {1, seq_len, 4}, DataType::kFloat32);
                    const int rc = ix_prompt_delta(runtime.stream(), requests, seq_len, state->size(0),
                        packed->data(), weight->data(), state->data(), cu->data(), first->data(), last->data(),
                        a_log->data(), bias->data(), conv_qkv->data(), packed_g->data(), packed_beta->data(), z->data());
                    if (rc) throw std::runtime_error("TP8 packed prompt convolution: " + std::to_string(rc));
                    static std::once_flag reported;
                    std::call_once(reported, [=] {
                        std::fprintf(stderr, "[ix-projection] active %zu rows, %zu tokens\n", size_t(requests), seq_len);
                    });
                    INFINILM_TRACE_OP(NineToothedPackedPromptGate, conv_qkv);
                    IX_PHASE_MARK("convolution");
                } else
#endif
                {
#ifdef INFINILM_NT_IX_DECODE_STORAGE
                    packed_g = ix::DecodeWorkspace::get(runtime, seq_len, ix::Temporary::Decay,
                                                       {seq_len, 1, 4}, DataType::kFloat32);
                    packed_beta = ix::DecodeWorkspace::get(runtime, seq_len, ix::Temporary::Beta,
                                                          {seq_len, 1, 4}, DataType::kFloat32);
#else
                    packed_g = Tensor::empty(runtime, {seq_len, 1, 4}, DataType::kFloat32);
                    packed_beta = Tensor::empty(runtime, {seq_len, 1, 4}, DataType::kFloat32);
#endif
                    const int rc = ix_delta(runtime.stream(), seq_len, state->size(0), packed->data(), weight->data(),
                        state->data(), cu->data(), first->data(), last->data(), a_log->data(), bias->data(),
                        conv_qkv->data(), packed_g->data(), packed_beta->data(), z->data());
                    if (rc) throw std::runtime_error("TP8 DeltaNet convolution and gating: " + std::to_string(rc));
                    INFINILM_TRACE_OP(NineToothedPackedDeltaGate, conv_qkv);
                    IX_PHASE_MARK("convolution");
                }
            }
        }
    }
#endif
    if (!conv_qkv) {
#ifdef INFINILM_NT_EXPERTS
        if (packed_decode_weight_ && is_decode && batch_size == 1 && seq_len == 1
            && !runtime.isGraphRecording() && hidden_states->is_contiguous()
            && hidden_states->dtype() == infinilm::runtime::DataType::kBFloat16) {
            auto packed = layers::linear::dense_projection(runtime, hidden_states, packed_decode_weight_, std::nullopt);
            const size_t qkv_width = 2 * local_key_dim_ + local_value_dim_;
            const size_t a_offset = qkv_width + local_value_dim_;
            qkv = packed->narrow({{2, 0, qkv_width}})->contiguous(runtime);
            z = packed->narrow({{2, qkv_width, local_value_dim_}})->contiguous(runtime);
            a = packed->narrow({{2, a_offset, local_num_value_heads_}});
            b = packed->narrow({{2, a_offset + local_num_value_heads_, local_num_value_heads_}});
            INFINILM_TRACE_OP(DeltaNetPackedDecodeProjection, packed);
        } else
#endif
        {
            qkv = in_proj_qkv_->forward(runtime, hidden_states_mutable);
            z = in_proj_z_->forward(runtime, hidden_states_mutable);
            a = in_proj_a_->forward(runtime, hidden_states_mutable);
            b = in_proj_b_->forward(runtime, hidden_states_mutable);
        }
        conv_qkv = this->conv1d_->forward(qkv, forward_context);
    }

#if defined(INFINILM_NT_IX_STEP) && defined(INFINILM_NT_IX_HEADS)
    auto packed_recurrence = [&](infinilm::runtime::Tensor delta_out) -> std::optional<infinilm::runtime::Tensor> {
        // packed_g is produced exclusively by the contiguous TP8 packed
        // convolution above, with INT32 state descriptors on this device.
        if (packed_g && runtime.device().type() == infinilm::runtime::Device::Type::kIluvatar
            && !runtime.isGraphRecording() && local_num_key_heads_ == 2 && local_num_value_heads_ == 4
            && key_head_dim_ == 128 && value_head_dim_ == 128 && ix_step_mode(seq_len)) {
            using namespace infinilm::runtime;
            const auto &g = packed_g;
            const auto &beta = packed_beta;
            auto ssm_state = forward_context.ssm_state_vec[layer_idx_];
            const auto &delta_initial_indices = mamba_metadata.init_state_indices.value();
            const auto &delta_final_indices = mamba_metadata.final_state_indices.value();
            const auto valid = [&](const Tensor &t, DataType dtype, size_t count) {
                return t && t->device() == device_ && t->dtype() == dtype
                    && t->is_contiguous() && t->numel() == count;
            };
            if (valid(conv_qkv, DataType::kBFloat16, seq_len * 1024)
                && valid(g, DataType::kFloat32, seq_len * 4) && valid(beta, DataType::kFloat32, seq_len * 4)
                && valid(z, DataType::kBFloat16, seq_len * 512) && norm_->eps() > 0
                && valid(norm_->weight(), DataType::kBFloat16, 128)
                && valid(delta_initial_indices, DataType::kInt32, seq_len)
                && valid(delta_final_indices, DataType::kInt32, seq_len)
                && ssm_state && ssm_state->ndim() == 4 && ssm_state->size(0) && ssm_state->size(1) == 4
                && ssm_state->size(2) == 128 && ssm_state->size(3) == 128
                && valid(ssm_state, DataType::kBFloat16, ssm_state->size(0) * 65536)) {
#ifdef INFINILM_NT_IX_DECODE_STORAGE
                if (!delta_out)
                    delta_out = ix::DecodeWorkspace::get(runtime, seq_len, ix::Temporary::Recurrent,
                                                        {seq_len, 1, 4, 128}, DataType::kBFloat16);
                auto gated = ix::DecodeWorkspace::get(runtime, seq_len, ix::Temporary::Gated, z->shape(), z->dtype());
#else
                auto gated = Tensor::empty(runtime, z->shape(), z->dtype());
#endif
                const int rc = ix_step(runtime.stream(), seq_len, ssm_state->size(0), static_cast<float>(norm_->eps()),
                                       conv_qkv->data(), g->data(), beta->data(), ssm_state->data(),
                                       delta_initial_indices->data(), delta_final_indices->data(), z->data(),
                                       norm_->weight()->data(), delta_out->data(), gated->data());
                if (rc) throw std::runtime_error("packed DeltaNet step failed: " + std::to_string(rc));
#ifdef INFINILM_NT_IX_STEP_TRIAL
                if (trial_arm.load(std::memory_order_relaxed) >= 0)
                    usage.at(device_.index()).normal.fetch_add(1, std::memory_order_relaxed);
#endif
                static std::once_flag reported;
                std::call_once(reported, [=] {
                    std::fprintf(stderr, "[ix-step] active %llu mode %d\n",
                                 static_cast<unsigned long long>(seq_len), ix_step_mode(seq_len));
                });
                INFINILM_TRACE_OP(NineToothedDeltaStep, gated);
                IX_PHASE_MARK("recurrence");
#ifdef INFINILM_NT_IX_PEER_NORM
                if (adjacent) return adjacent->project(runtime, *out_proj_, gated);
#endif
                return out_proj_->forward(runtime, gated);
            }
        }
        return {};
    };
#ifdef INFINILM_NT_IX_DECODE_STORAGE
    // The packed step consumes the Q/K/V layout directly. Only build the
    // six individual views if this step has to fall back to the generic op.
    if (is_decode && packed_g && ix::DecodeWorkspace::active(&runtime, seq_len)) {
        if (auto result = packed_recurrence({})) return *result;
    }
#endif
#endif
    auto q = conv_qkv->narrow({{2, 0, local_key_dim_}});
    auto k = conv_qkv->narrow({{2, local_key_dim_, local_key_dim_}});
    auto v = conv_qkv->narrow({{2, local_key_dim_ * 2, local_value_dim_}});
    infinilm::runtime::Tensor delta_out;
    if (is_decode) {
        auto ssm_state = forward_context.ssm_state_vec[layer_idx_];
        auto q_delta = q->as_strided(
            {seq_len, 1, local_num_key_heads_, key_head_dim_},
            {q->stride(1), q->stride(0), static_cast<infinilm::runtime::Stride>(key_head_dim_), 1});
        auto k_delta = k->as_strided(
            {seq_len, 1, local_num_key_heads_, key_head_dim_},
            {k->stride(1), k->stride(0), static_cast<infinilm::runtime::Stride>(key_head_dim_), 1});
        auto v_delta = v->as_strided(
            {seq_len, 1, local_num_value_heads_, value_head_dim_},
            {v->stride(1), v->stride(0), static_cast<infinilm::runtime::Stride>(value_head_dim_), 1});

        auto g = packed_g;
        auto beta = packed_beta;
        if (!g) {
            auto a_heads = a->as_strided(
                {seq_len, 1, local_num_value_heads_},
                {a->stride(1), a->stride(0), 1});
            auto b_heads = b->as_strided(
                {seq_len, 1, local_num_value_heads_},
                {b->stride(1), b->stride(0), 1});
            const auto &gating_A_log = A_log_.tensor();
            const auto &gating_dt_bias = dt_bias_.tensor();
            if (!a_heads || a_heads->device() != runtime.device()) {
                throw std::invalid_argument("gating input device mismatch");
            }
            g = infinilm::runtime::Tensor::empty(runtime, a_heads->shape(), infinilm::runtime::DataType::kFloat32);
            beta = infinilm::runtime::Tensor::empty(runtime, a_heads->shape(), infinilm::runtime::DataType::kFloat32);
            const std::array<infinilm::runtime::Tensor, 6> gating_tensors{
                gating_A_log, a_heads, b_heads, gating_dt_bias, g, beta};
            for (const auto &gating_tensor : gating_tensors) {
                if (!gating_tensor || gating_tensor->device() != runtime.device()) {
                    throw std::invalid_argument("gating Runtime/tensor device mismatch");
                }
            }
            infinilm::execution::submit<infini::ops::FusedGatedDeltaNetGating>(
                runtime, infinilm::execution::RecordingPolicy::HostOnly,
                infini::ops::FusedGatedDeltaNetGating::DefaultConfig(runtime.device().type()),
                gating_A_log, a_heads, b_heads, gating_dt_bias, 1.0f, 20.0f, g, beta);
            INFINILM_TRACE_OP(FusedGatedDeltaNetGating, g);
        }
        const auto &delta_initial_indices = mamba_metadata.init_state_indices.value();
        const auto &delta_final_indices = mamba_metadata.final_state_indices.value();
        delta_out = infinilm::runtime::Tensor::empty(runtime, v_delta->shape(), v_delta->dtype());
        const std::array<infinilm::runtime::Tensor, 8> delta_inputs{
            q_delta, k_delta, v_delta, g, beta, ssm_state,
            delta_initial_indices, delta_final_indices};
        for (const auto &delta_input : delta_inputs) {
            if (!delta_input || delta_input->device() != runtime.device()) {
                throw std::invalid_argument("recurrent delta Runtime/tensor device mismatch");
            }
        }
#if defined(INFINILM_NT_IX_STEP) && defined(INFINILM_NT_IX_HEADS)
        if (auto result = packed_recurrence(delta_out)) return *result;
#endif
        infinilm::execution::submit<infini::ops::RecurrentGatedDeltaRule>(
            runtime, infinilm::execution::RecordingPolicy::HostOnly,
            infini::ops::RecurrentGatedDeltaRule::DefaultConfig(runtime.device().type()),
            q_delta, k_delta, v_delta, g, beta, ssm_state,
            std::optional<infinilm::runtime::Tensor>{delta_initial_indices},
            std::optional<infinilm::runtime::Tensor>{delta_final_indices}, delta_out,
            std::optional<infinilm::runtime::Tensor>{}, true);
        INFINILM_TRACE_OP(RecurrentGatedDeltaRule, delta_out);
        delta_out = delta_out->as_strided(
            {seq_len, local_num_value_heads_, value_head_dim_},
            {delta_out->stride(0), delta_out->stride(2), delta_out->stride(3)});
    } else {
        auto ssm_state = forward_context.ssm_state_vec[layer_idx_];
        auto q_delta = q->as_strided(
            {1, seq_len, local_num_key_heads_, key_head_dim_},
            {q->stride(0), q->stride(1), static_cast<infinilm::runtime::Stride>(key_head_dim_), 1});
        auto k_delta = k->as_strided(
            {1, seq_len, local_num_key_heads_, key_head_dim_},
            {k->stride(0), k->stride(1), static_cast<infinilm::runtime::Stride>(key_head_dim_), 1});
        auto v_delta = v->as_strided(
            {1, seq_len, local_num_value_heads_, value_head_dim_},
            {v->stride(0), v->stride(1), static_cast<infinilm::runtime::Stride>(value_head_dim_), 1});

        auto g = packed_g;
        auto beta = packed_beta;
        if (!g) {
            auto a_heads = a->as_strided(
                {1, seq_len, local_num_value_heads_},
                {a->stride(0), a->stride(1), 1});
            auto b_heads = b->as_strided(
                {1, seq_len, local_num_value_heads_},
                {b->stride(0), b->stride(1), 1});
            const auto &gating_A_log = A_log_.tensor();
            const auto &gating_dt_bias = dt_bias_.tensor();
            if (!a_heads || a_heads->device() != runtime.device()) {
                throw std::invalid_argument("gating input device mismatch");
            }
            g = infinilm::runtime::Tensor::empty(runtime, a_heads->shape(), infinilm::runtime::DataType::kFloat32);
            beta = infinilm::runtime::Tensor::empty(runtime, a_heads->shape(), infinilm::runtime::DataType::kFloat32);
            const std::array<infinilm::runtime::Tensor, 6> gating_tensors{
                gating_A_log, a_heads, b_heads, gating_dt_bias, g, beta};
            for (const auto &gating_tensor : gating_tensors) {
                if (!gating_tensor || gating_tensor->device() != runtime.device()) {
                    throw std::invalid_argument("gating Runtime/tensor device mismatch");
                }
            }
            infinilm::execution::submit<infini::ops::FusedGatedDeltaNetGating>(
                runtime, infinilm::execution::RecordingPolicy::HostOnly,
                infini::ops::FusedGatedDeltaNetGating::DefaultConfig(runtime.device().type()),
                gating_A_log, a_heads, b_heads, gating_dt_bias, 1.0f, 20.0f, g, beta);
            INFINILM_TRACE_OP(FusedGatedDeltaNetGating, g);
        }

        const auto &chunk_offsets = mamba_metadata.input_offsets.value();
        const auto &chunk_initial = mamba_metadata.init_state_indices.value();
        const auto &chunk_final = mamba_metadata.final_state_indices.value();
        if (!q_delta || !k_delta || !v_delta || !ssm_state
            || q_delta->ndim() != 4 || k_delta->ndim() != 4 || v_delta->ndim() != 4) {
            throw std::invalid_argument("chunk delta required sequence rank mismatch");
        }
        if (!chunk_offsets || chunk_offsets->ndim() != 1 || chunk_offsets->numel() < 2) {
            throw std::invalid_argument("chunk delta cu shape mismatch");
        }
        delta_out = infinilm::runtime::Tensor::empty(runtime, v_delta->shape(), v_delta->dtype());
        for (const auto &chunk_input : {q_delta, k_delta, v_delta, g, beta, ssm_state,
                                        chunk_offsets, chunk_initial, chunk_final}) {
            if (!chunk_input || chunk_input->device() != runtime.device()) {
                throw std::invalid_argument("chunk delta Runtime/tensor device mismatch");
            }
        }
#ifdef INFINILM_NT_IX_TUNED
        const auto staged = [&] {
            using namespace infinilm::runtime;
            if (runtime.device().type() != Device::Type::kIluvatar || runtime.isGraphRecording()
                || runtime.graphCaptureState() != infinilm::execution::graph::GraphManager::CaptureState::kInactive
                || batch_size != 1 || local_num_key_heads_ != 2 || local_num_value_heads_ != 4
                || key_head_dim_ != 128 || value_head_dim_ != 128) return false;
            const auto n = chunk_offsets->numel() - 1;
            auto launch = ix_staged;
            auto scratch = ix_staged_size(n, seq_len);
#ifdef INFINILM_NT_IX_PROMPT_DELTA
            const auto longest = forward_context.attn_metadata.max_query_length;
            // A long outlier need not force the whole batch back to
            // the serial recurrence. Size scratch from total packed rows.
            const bool skewed = n >= 9 && n <= 16 && longest > 515 && longest <= 1040
                                && longest <= seq_len && seq_len >= 64 * n && seq_len <= 282 * n;
            if (auto count = ix_ragged_size(n, seq_len)) {
                if (n == 1 || (longest > 0 && longest <= 515) || skewed) {
                    launch = ix_ragged;
                    scratch = count;
                }
            }
#endif
#ifdef INFINILM_NT_IX_BLOCK
            // Both metadata objects borrow the same packed offsets. Only
            // use complete blocks when every request has the maximum length.
            const auto &attention = forward_context.attn_metadata;
            const size_t length = attention.max_query_length;
            if ((n == 1 || n == 16) && length && !(length % 16) && !(seq_len % n)
                && seq_len / n == length && attention.input_offsets && *attention.input_offsets
                && attention.input_offsets.value()->data() == chunk_offsets->data()) {
                if (auto count = ix_block_size(n, seq_len)) {
                    launch = ix_block;
                    scratch = count;
                }
            }
#endif
            if (!scratch) return false;
            const auto raw = [&](const Tensor &t) {
                return t->dtype() == DataType::kBFloat16 && t->stride(1) == 1024
                       && t->stride(2) == 128 && t->stride(3) == 1;
            };
            const auto indices = [](const Tensor &t, size_t count) {
                return t->dtype() == DataType::kInt32 && t->ndim() == 1 && t->numel() == count
                       && t->is_contiguous();
            };
            if (!raw(q_delta) || !raw(k_delta) || !raw(v_delta)
                || !indices(chunk_offsets, n + 1) || !indices(chunk_initial, n) || !indices(chunk_final, n)
                || !g->is_contiguous() || !beta->is_contiguous()
                || !ssm_state->is_contiguous() || ssm_state->dtype() != DataType::kBFloat16
                || ssm_state->ndim() != 4 || !ssm_state->size(0) || ssm_state->size(1) != 4
                || ssm_state->size(2) != 128 || ssm_state->size(3) != 128) return false;
            auto tmp = Tensor::empty(runtime, {scratch}, DataType::kFloat32);
            auto last = Tensor::empty(runtime, {n, 4, 128, 128}, DataType::kBFloat16);
            if (launch(runtime.stream(), n, seq_len, ssm_state->size(0),
                          q_delta->data(), k_delta->data(), v_delta->data(), g->data(), beta->data(),
                          ssm_state->data(), chunk_offsets->data(), chunk_initial->data(), chunk_final->data(),
                          tmp->data(), delta_out->data(), last->data())) {
                throw std::runtime_error("NineToothed staged DeltaNet failed");
            }
#ifdef INFINILM_NT_IX_PROMPT_DELTA
            if (launch == ix_ragged) {
                if (skewed) {
                    static std::once_flag reported_skew;
                    std::call_once(reported_skew, [=] {
                        std::fprintf(stderr, "[ix-ragged-skew] active %zu requests, %zu tokens, max %zu\n",
                                     size_t(n), size_t(seq_len), size_t(longest));
                    });
                }
                static std::once_flag reported;
                std::call_once(reported, [=] {
                    std::fprintf(stderr, "[ix-ragged] active %zu requests, %zu tokens\n", size_t(n), seq_len);
                });
            }
#endif
#ifdef INFINILM_NT_IX_BLOCK
            if (launch == ix_block) {
                static std::once_flag reported;
                std::call_once(reported, [=] {
                    std::fprintf(stderr, "[ix-block] active %zu x %zu\n", size_t(n), length);
                });
            }
#endif
            return true;
        }();
        if (!staged)
#endif
        {
            const std::optional<infinilm::runtime::Tensor> no_chunk_final_state;
            infinilm::execution::submit<infini::ops::ChunkGatedDeltaRule>(
                runtime, infinilm::execution::RecordingPolicy::HostOnly,
                infini::ops::ChunkGatedDeltaRule::DefaultConfig(runtime.device().type()),
                q_delta, k_delta, v_delta, g, beta, ssm_state,
                std::optional<infinilm::runtime::Tensor>{chunk_offsets},
                std::optional<infinilm::runtime::Tensor>{chunk_initial},
                std::optional<infinilm::runtime::Tensor>{chunk_final},
                delta_out, no_chunk_final_state, true, size_t{64});
        }
        INFINILM_TRACE_OP(ChunkGatedDeltaRule, delta_out);
        delta_out = delta_out->as_strided(
            {seq_len, local_num_value_heads_, value_head_dim_},
            {delta_out->stride(1), delta_out->stride(2), delta_out->stride(3)});
    }

    auto delta_out_2d = delta_out->as_strided(
        {batch_size * seq_len * local_num_value_heads_, value_head_dim_},
        {static_cast<infinilm::runtime::Stride>(value_head_dim_), 1});
#ifdef INFINILM_NT_EXPERTS
#ifdef INFINILM_NT_IX_HEADS
    const bool gated_shape = delta_out_2d->size(0) <= 65536;
#else
    const bool gated_shape = is_decode && delta_out_2d->size(0) <= 128;
#endif
    if (gated_shape && runtime.device().type() == infinilm::runtime::Device::Type::kIluvatar
        && !runtime.isGraphRecording() && local_num_value_heads_ == 4 && value_head_dim_ == 128
        && delta_out_2d->size(0) > 0
        && delta_out_2d->dtype() == infinilm::runtime::DataType::kBFloat16
        && z->dtype() == delta_out_2d->dtype() && z->numel() == delta_out_2d->numel()
        && z->is_contiguous() && norm_->weight()->is_contiguous() && norm_->dtype() == z->dtype()) {
        auto gated = infinilm::runtime::Tensor::empty(runtime, z->shape(), z->dtype());
#ifdef INFINILM_NT_IX_HEADS
        const auto rc = ix_gated(runtime.stream(),
#else
        const auto rc = infinilm_nt_delta_norm(runtime.device().index(), runtime.stream(),
#endif
            delta_out_2d->size(0), static_cast<float>(norm_->eps()), delta_out_2d->data(), z->data(),
            norm_->weight()->data(), gated->data());
        if (rc != 0) throw std::runtime_error("NineToothed gated normalization launch failed: " + std::to_string(rc));
        INFINILM_TRACE_OP(NineToothedDeltaGatedNorm, gated);
#ifdef INFINILM_NT_IX_PEER_NORM
        IX_PHASE_MARK("recurrence");
        if (adjacent) return adjacent->project(runtime, *out_proj_, gated);
#endif
        return out_proj_->forward(runtime, gated);
    }
#endif
    auto v_norm_2d = norm_->forward(runtime, delta_out_2d);
    auto v_norm = v_norm_2d->as_strided(
        {batch_size, seq_len, local_value_dim_},
        {static_cast<infinilm::runtime::Stride>(seq_len * local_value_dim_), static_cast<infinilm::runtime::Stride>(local_value_dim_), 1});
    const auto ops_other = [&]() {
        auto gated = infinilm::runtime::Tensor::empty(runtime, z->shape(), z->dtype());
        infinilm::execution::submit<infini::ops::Silu>(
            runtime, infini::ops::Silu::DefaultConfig(runtime.device().type()), z, gated);
        return gated;
    }();
    auto gated = infinilm::runtime::Tensor::empty(runtime, v_norm->shape(), v_norm->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()), v_norm, ops_other, gated);
    INFINILM_TRACE_OP(Mul, gated);
    return out_proj_->forward(runtime, gated);
}

} // namespace infinilm::models::qwen3_next
