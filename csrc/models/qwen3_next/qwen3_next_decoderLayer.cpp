#include "nt_ix_phase.hpp"
#include "qwen3_next_decoderLayer.hpp"
#include "nt_ix_final_norm.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "execution/graph/graph.hpp"
#include <cstdlib>
#include "../../layers/normalization/rmsnorm.hpp"
#include "runtime/runtime.hpp"
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::qwen3_next {

Qwen3NextDecoderLayer::Qwen3NextDecoderLayer(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t layer_idx, const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config)
    : layer_idx_(layer_idx) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording() || !model_config || rank_info.device != runtime.device()
        || rank_info.tp_size <= 0 || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Next construction requires matching eager Runtime/rank");
    }
    const auto dtype = model_config->get_dtype();
    const size_t hidden_size = model_config->get<size_t>("hidden_size");
    const double rms_norm_eps = model_config->get<double>("rms_norm_eps");
    const auto layer_types = model_config->get<std::vector<std::string>>("layer_types");
    layer_type_ = layer_types.at(layer_idx);
#ifdef INFINILM_NT_IX_PEER_NORM
    if (rank_info.tp_size == 8 && hidden_size == 2048 && ep_config.backend == layers::moe::EPBackend::Disabled &&
        ep_config.ep_size == 1 &&
        rank_info.device.type() == infinilm::runtime::Device::Type::kIluvatar)
        single_comm_ = rank_info.comm;
#endif
    if (layer_type_ != "linear_attention" && layer_type_ != "full_attention") {
        throw std::invalid_argument("Qwen3NextDecoderLayer: unsupported layer_type");
    }
    try {
        input_layernorm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size, rms_norm_eps, dtype);
        this->bind_child("input_layernorm", input_layernorm_);
        post_attention_layernorm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size, rms_norm_eps, dtype);
        this->bind_child("post_attention_layernorm", post_attention_layernorm_);
        mlp_ = std::make_shared<Qwen3NextSparseMoeBlock>(
            runtime, model_config, layer_idx, rank_info, attention_backend, ep_config);
        this->bind_child("mlp", mlp_);
        if ("linear_attention" == layer_type_) {
            linear_attn_ = std::make_shared<Qwen3NextGatedDeltaNet>(
                runtime, model_config, layer_idx, rank_info, attention_backend, ep_config);
            this->bind_child("linear_attn", linear_attn_);
        } else {
            self_attn_ = std::make_shared<Qwen3NextAttention>(
                runtime, model_config, layer_idx, rank_info, attention_backend, ep_config);
            this->bind_child("self_attn", self_attn_);
        }
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        std::rethrow_exception(failure);
    }
}

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor> Qwen3NextDecoderLayer::forward(const infinilm::runtime::Tensor &positions,
                                                                                                infinilm::runtime::Tensor &hidden_states,
                                                                                                infinilm::runtime::Tensor &residual,
                                                                                                infinilm::global_state::ForwardContext &forward_context) {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (!hidden_states || hidden_states->device() != runtime.device()
        || (residual && residual->device() != runtime.device())
        || input_layernorm_->weight()->device() != runtime.device()
        || post_attention_layernorm_->weight()->device() != runtime.device()) {
        throw std::invalid_argument("Qwen3NextDecoderLayer: forward Runtime/input/norm device mismatch");
    }
    IX_PHASE_LAYER();
    input_layernorm_->forward_inplace(runtime, hidden_states, residual);
    IX_PHASE_MARK("norm");
    if ("linear_attention" == layer_type_) {
        hidden_states = linear_attn_->forward(hidden_states, forward_context);
    } else if ("full_attention" == layer_type_) {
        hidden_states = self_attn_->forward(positions, hidden_states, forward_context);
    }

    IX_PHASE_MARK("attention");
    post_attention_layernorm_->forward_inplace(runtime, hidden_states, residual);
    IX_PHASE_MARK("post_norm");
    hidden_states = mlp_->forward(runtime, hidden_states);
    IX_PHASE_MARK("block");
    return std::make_tuple(hidden_states, residual);
}

#ifdef INFINILM_NT_IX_PEER_NORM
bool Qwen3NextDecoderLayer::forward_single_tp8(
    const std::vector<std::shared_ptr<Qwen3NextDecoderLayer>> &stack,
    const layers::RMSNorm &last, const infinilm::runtime::Tensor &positions,
    infinilm::runtime::Tensor &hidden, infinilm::global_state::ForwardContext &context) {
    static const bool enabled = [] {
        const char *s = std::getenv("INFINILM_IX_SUM_NORM");
        return s && std::string(s) == "1";
    }();
    if (!enabled || stack.empty() || !stack.front()->single_comm_ || !hidden || hidden->numel() != 2048 ||
        hidden->ndim() != 3 || hidden->size(2) != 2048 || !hidden->is_contiguous() ||
        hidden->dtype() != infinilm::runtime::DataType::kBFloat16) return false;
    auto &runtime = context.require_runtime();
    runtime.assertOwnerThread();
    if (runtime.device() != hidden->device() || runtime.isGraphRecording() ||
        runtime.graphCaptureState() != infinilm::execution::graph::GraphManager::CaptureState::kInactive)
        return false;
    for (const auto &layer : stack) {
        if (layer->single_comm_ != stack.front()->single_comm_ ||
            layer->input_layernorm_->weight()->device() != runtime.device() ||
            layer->post_attention_layernorm_->weight()->device() != runtime.device()) return false;
    }
    // The first norm has no residual. All later norms consume the immediately
    // preceding sum, including the last model norm. Fallback stays local to
    // that pair when a layer uses a generic projection or native collective.
    infinilm::runtime::Tensor residual;
    stack.front()->input_layernorm_->forward_inplace(runtime, hidden, residual);
    for (size_t i = 0; i < stack.size(); ++i) {
        IX_PHASE_LAYER();
        const auto &layer = *stack[i];
        IxFinalNorm post{*layer.post_attention_layernorm_, residual, layer.single_comm_};
        if (layer.linear_attn_) {
            hidden = layer.linear_attn_->forward(hidden, context, &post);
        } else {
            hidden = layer.self_attn_->forward(positions, hidden, context, &post);
        }
        post.finish(runtime, hidden);
        IX_PHASE_MARK("attention");

        const auto &following = i + 1 == stack.size() ? last : *stack[i + 1]->input_layernorm_;
        IxFinalNorm next{following, residual, layer.single_comm_};
        next.last = i + 1 == stack.size();
        hidden = layer.mlp_->forward(runtime, hidden, &next);
        next.finish(runtime, hidden);
        IX_PHASE_MARK("block");
    }
    return true;
}
#endif
} // namespace infinilm::models::qwen3_next
