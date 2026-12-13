#include "nt_ix_phase.hpp"
#include "nt_ix_final_norm.hpp"
#ifdef INFINILM_NT_IX_HEADS
#include "nt_ix_heads.h"
#endif
#include "qwen3_next_attention.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "execution/submit.hpp"

#include "../../global_state/forward_context.hpp"
#include "../../layers/attention/attention.hpp"
#include "../../utils.hpp"
#include "runtime/runtime.hpp"
#include <cmath>
#include <exception>
#include <stdexcept>

namespace infinilm::models::qwen3_next {

Qwen3NextAttention::Qwen3NextAttention(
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
    hidden_size_ = model_config->get<size_t>("hidden_size");
    head_dim_ = model_config->get<size_t>("head_dim");
    const size_t total_num_heads = model_config->get<size_t>("num_attention_heads");
    const size_t total_num_kv_heads = model_config->get<size_t>("num_key_value_heads");
    const bool use_bias = model_config->get_or<bool>("attention_bias", true);
    const bool use_output_bias = model_config->get_or<bool>("attention_output_bias", false);
    const double rms_norm_eps = model_config->get<double>("rms_norm_eps");
    const bool attn_output_gate = model_config->get_or<bool>("attn_output_gate", true);
    attention_backend_ = attention_backend;
    const size_t tp_size = static_cast<size_t>(rank_info.tp_size);
    if (!total_num_heads || !total_num_kv_heads || total_num_heads % tp_size
        || (total_num_kv_heads >= tp_size ? total_num_kv_heads % tp_size : tp_size % total_num_kv_heads)) {
        throw std::invalid_argument("Qwen3NextAttention: invalid TP head geometry");
    }
    num_attention_heads_ = total_num_heads / tp_size;
    num_key_value_heads_ = total_num_kv_heads < tp_size ? 1 : total_num_kv_heads / tp_size;
    auto quantization_method = model_config->get_quantization_method();
    try {
        auto register_fn = [this](const std::string &n, infinilm::weights::Weight p) { this->bind_weight(n, std::move(p)); };
        qkv_proj_ = std::make_shared<layers::linear::QKVParallelLinear>(
            runtime, hidden_size_, head_dim_, total_num_heads * (1 + attn_output_gate), total_num_kv_heads,
            "q_proj", "k_proj", "v_proj", register_fn,
            quantization_method, use_bias, dtype, rank_info);
        o_proj_ = std::make_shared<layers::linear::RowParallelLinear>(
            runtime, total_num_heads * head_dim_, hidden_size_, quantization_method,
            use_output_bias, dtype, rank_info.tp_rank, rank_info.tp_size, rank_info.comm);
        this->bind_child("o_proj", o_proj_);
        rotary_emb_ = infinilm::layers::rotary_embedding::get_rope(runtime, model_config, runtime.device());
        const float scaling = 1.0f / std::sqrt(static_cast<float>(head_dim_));
        attn_ = std::make_shared<infinilm::layers::attention::AttentionLayer>(
            num_attention_heads_, head_dim_, scaling, num_key_value_heads_, layer_idx_,
            kv_cache_k_scale_, kv_cache_v_scale_, attention_backend_, model_config->get_kv_quant_scheme());
        q_norm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps, dtype);
        this->bind_child("q_norm", q_norm_);
        k_norm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps, dtype);
        this->bind_child("k_norm", k_norm_);
        infinilm::layers::attention::init_kv_cache_quant_params(runtime, register_fn,
                                                                kv_cache_k_scale_, kv_cache_v_scale_, model_config->get_kv_quant_scheme());
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        std::rethrow_exception(failure);
    }
}

infinilm::runtime::Tensor Qwen3NextAttention::forward(const infinilm::runtime::Tensor &positions,
                                                      const infinilm::runtime::Tensor &hidden_states,
                                                      infinilm::global_state::ForwardContext &forward_context,
                                                      [[maybe_unused]] IxFinalNorm *adjacent) const {
    if (::infinilm::backends::AttentionBackend::STATIC_ATTN == attention_backend_) {
        return forward_static_(positions, hidden_states, forward_context);
    }
    return forward_paged_(positions, hidden_states, forward_context, adjacent);
}

infinilm::runtime::Tensor Qwen3NextAttention::forward_static_(const infinilm::runtime::Tensor &position_ids,
                                                              const infinilm::runtime::Tensor &hidden_states,
                                                              infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto hidden_states_mutable = hidden_states;
    auto shape = hidden_states->shape();
    size_t batch_size = shape[0];
    size_t seq_len = shape[1];

    auto [q_proj_out, k, v] = qkv_proj_->forward_split(runtime, hidden_states_mutable);
    IX_PHASE_MARK("qkv");
    auto q_proj_heads = q_proj_out->as_strided(
        {batch_size * seq_len, num_attention_heads_, head_dim_ * 2},
        {q_proj_out->stride(1), static_cast<infinilm::runtime::Stride>(head_dim_ * 2), 1});
    auto q = q_proj_heads->narrow({{2, 0, head_dim_}});
    auto gate = q_proj_heads->narrow({{2, head_dim_, head_dim_}})
                    ->contiguous(runtime)
                    ->view({batch_size, seq_len, num_attention_heads_ * head_dim_});

    q = q_norm_->forward(runtime, q);
    auto k_heads = k->as_strided(
        {batch_size * seq_len, num_key_value_heads_, head_dim_},
        {k->stride(1), static_cast<infinilm::runtime::Stride>(head_dim_), 1});
    k = k_norm_->forward(runtime, k_heads);

    auto q_reshaped = q->as_strided(
        {batch_size, seq_len, num_attention_heads_, head_dim_},
        {static_cast<infinilm::runtime::Stride>(seq_len * num_attention_heads_ * head_dim_),
         static_cast<infinilm::runtime::Stride>(num_attention_heads_ * head_dim_),
         static_cast<infinilm::runtime::Stride>(head_dim_),
         1});
    auto k_reshaped = k->as_strided(
        {batch_size, seq_len, num_key_value_heads_, head_dim_},
        {static_cast<infinilm::runtime::Stride>(seq_len * num_key_value_heads_ * head_dim_),
         static_cast<infinilm::runtime::Stride>(num_key_value_heads_ * head_dim_),
         static_cast<infinilm::runtime::Stride>(head_dim_),
         1});
    auto v_reshaped = v->as_strided(
        {batch_size, seq_len, num_key_value_heads_, head_dim_},
        {v->stride(0), v->stride(1), static_cast<infinilm::runtime::Stride>(head_dim_), 1});

    auto pos_shape = position_ids->shape();
    infinilm::runtime::Tensor pos_ids_for_rope = position_ids;
    if (pos_shape.size() == 2) {
        ASSERT_EQ(pos_shape[0], batch_size);
        ASSERT_EQ(pos_shape[1], seq_len);
        pos_ids_for_rope = position_ids->contiguous(runtime);
    } else if (pos_shape.size() == 1) {
        ASSERT_EQ(batch_size, 1);
        ASSERT_EQ(pos_shape[0], seq_len);
        pos_ids_for_rope = position_ids->contiguous(runtime)->view({1, seq_len});
    } else {
        throw std::runtime_error("infinilm::models::qwen3_next::Qwen3NextAttention: Unexpected position_ids shape");
    }

    rotary_emb_->forward(runtime, q_reshaped, pos_ids_for_rope, true);
    rotary_emb_->forward(runtime, k_reshaped, pos_ids_for_rope, true);

    auto attn_output = attn_->forward(q_reshaped, k_reshaped, v_reshaped, forward_context);
    infinilm::layers::attention::detail::apply_output_gate(runtime, attn_output, gate, false);
    return o_proj_->forward(runtime, attn_output);
}

infinilm::runtime::Tensor Qwen3NextAttention::forward_paged_(const infinilm::runtime::Tensor &position_ids,
                                                             const infinilm::runtime::Tensor &hidden_states,
                                                             infinilm::global_state::ForwardContext &forward_context,
                                                             [[maybe_unused]] IxFinalNorm *adjacent) const {
    auto &runtime = forward_context.require_runtime();
    auto hidden_states_mutable = hidden_states;
    auto shape = hidden_states->shape();
    size_t batch_size = shape[0];
    size_t seq_len = shape[1];

    ASSERT_EQ(batch_size, 1);

    auto [q_proj_out, k, v] = qkv_proj_->forward_split(runtime, hidden_states_mutable);
    IX_PHASE_MARK("qkv");
#ifdef INFINILM_NT_IX_HEADS
    using namespace infinilm::runtime;
    // forward_split returns three views of the same packed projection. Prove
    // its offsets, head geometry and cache format before using the shared base.
    if (runtime.device().type() == Device::Type::kIluvatar && !runtime.isGraphRecording()
        && seq_len > 0 && seq_len <= 16384 && head_dim_ == 256
        && num_attention_heads_ == 2 && num_key_value_heads_ == 1
        && q_proj_out->shape() == Shape{1, seq_len, 1024}
        && k->shape() == Shape{1, seq_len, 256} && v->shape() == k->shape()
        && q_proj_out->dtype() == DataType::kBFloat16 && k->dtype() == q_proj_out->dtype()
        && v->dtype() == q_proj_out->dtype() && q_proj_out->stride(1) == 1536
        && q_proj_out->stride(2) == 1 && k->stride(1) == 1536 && k->stride(2) == 1
        && v->stride(1) == 1536 && v->stride(2) == 1
        && q_proj_out->data() + 1024 * sizeof(std::uint16_t) == k->data()
        && q_proj_out->data() + 1280 * sizeof(std::uint16_t) == v->data()
        && position_ids && position_ids->device() == runtime.device() && position_ids->is_contiguous()
        && position_ids->dtype() == DataType::kInt64
        && (position_ids->shape() == Shape{seq_len} || position_ids->shape() == Shape{1, seq_len})
        && rotary_emb_->algo() == layers::RoPE::Algo::GPT_NEOX && !rotary_emb_->mrope_section()
        && rotary_emb_->head_dim() == 256 && rotary_emb_->rotary_dim() == 64
        && static_cast<float>(q_norm_->eps()) == 1.e-6f && static_cast<float>(k_norm_->eps()) == 1.e-6f) {
        const auto &table = rotary_emb_->cos_cache();
        const auto &sin = rotary_emb_->sin_cache();
        const auto qw = q_norm_->weight(), kw = k_norm_->weight();
        const auto bf = [&](const Tensor &t) {
            return t && t->dtype() == DataType::kBFloat16 && t->device() == runtime.device();
        };
        if (bf(table) && bf(sin) && bf(qw) && bf(kw) && qw->is_contiguous() && kw->is_contiguous()
            && qw->shape() == Shape{256} && kw->shape() == Shape{256}
            && table->shape() == Shape{rotary_emb_->max_seq_len(), 32} && sin->shape() == table->shape()
            && table->stride(0) == 64 && table->stride(1) == 1 && sin->stride(0) == 64
            && sin->stride(1) == 1 && table->data() + 32 * sizeof(std::uint16_t) == sin->data()) {
            runtime.assertOwnerThread();
            auto qk = Tensor::empty(runtime, {3 * seq_len, 256}, DataType::kBFloat16);
            if (ix_qk(runtime.stream(), seq_len, table->size(0), q_proj_out->data(), qw->data(), kw->data(),
                      position_ids->data(), table->data(), qk->data()))
                throw std::runtime_error("NineToothed rotary QK launch failed");
            INFINILM_TRACE_OP(NineToothedQKNormRope, qk);
            IX_PHASE_MARK("rope");
            auto queries = qk->narrow({{0, 0, 2 * seq_len}})->view({seq_len, 2, 256});
            auto keys = qk->narrow({{0, 2 * seq_len, seq_len}})->view({seq_len, 1, 256});
            auto values = v->as_strided({seq_len, 1, 256}, {1536, 256, 1});
            auto a = attn_->forward(queries, keys, values, forward_context);
            IX_PHASE_MARK("paged");
            if (bf(a) && a->numel() == seq_len * 512 && a->is_contiguous()) {
                auto gated = Tensor::empty(runtime, a->shape(), DataType::kBFloat16);
                if (ix_attngate(runtime.stream(), seq_len, q_proj_out->data(), a->data(), gated->data()))
                    throw std::runtime_error("NineToothed attention gate launch failed");
                INFINILM_TRACE_OP(NineToothedAttentionGate, gated);
                IX_PHASE_MARK("attn_gate");
#ifdef INFINILM_NT_IX_PEER_NORM
                if (adjacent) return adjacent->project(runtime, *o_proj_, gated);
#endif
                return o_proj_->forward(runtime, gated);
            }
            // The attention backend has already populated KV. Do not run it twice.
            auto logits = q_proj_out->as_strided({seq_len, 2, 512}, {1536, 512, 1})
                              ->narrow({{2, 256, 256}})->contiguous(runtime)->view({seq_len, 512});
            layers::attention::detail::apply_output_gate(runtime, a, logits, true);
            return o_proj_->forward(runtime, a);
        }
    }
#endif
    auto q_proj_heads = q_proj_out->as_strided(
        {seq_len, num_attention_heads_, head_dim_ * 2},
        {q_proj_out->stride(1), static_cast<infinilm::runtime::Stride>(head_dim_ * 2), 1});
    auto q = q_proj_heads->narrow({{2, 0, head_dim_}});
    auto gate = q_proj_heads->narrow({{2, head_dim_, head_dim_}})
                    ->contiguous(runtime)
                    ->view({seq_len, num_attention_heads_ * head_dim_});

    auto q_reshaped = q_norm_->forward(runtime, q);
    auto k_heads = k->as_strided(
        {seq_len, num_key_value_heads_, head_dim_},
        {k->stride(1), static_cast<infinilm::runtime::Stride>(head_dim_), 1});
    auto k_reshaped = k_norm_->forward(runtime, k_heads);
    auto v_reshaped = v->as_strided(
        {seq_len, num_key_value_heads_, head_dim_},
        {v->stride(1), static_cast<infinilm::runtime::Stride>(head_dim_), 1});

    auto pos_shape = position_ids->shape();
    infinilm::runtime::Tensor pos_ids_for_rope = position_ids;
    if (pos_shape.size() == 2) {
        auto pos_narrowed = position_ids->narrow({{0, 0, 1}});
        pos_ids_for_rope = pos_narrowed->view({pos_shape[1]});
    } else if (pos_shape.size() == 1) {
        pos_ids_for_rope = position_ids;
    } else {
        throw std::runtime_error("infinilm::models::qwen3_next::Qwen3NextAttention: Unexpected position_ids shape");
    }

    rotary_emb_->forward(runtime, q_reshaped, pos_ids_for_rope, true);
    rotary_emb_->forward(runtime, k_reshaped, pos_ids_for_rope, true);

    auto attn_output = attn_->forward(q_reshaped, k_reshaped, v_reshaped, forward_context);
    infinilm::layers::attention::detail::apply_output_gate(runtime, attn_output, gate, true);
    return o_proj_->forward(runtime, attn_output);
}

} // namespace infinilm::models::qwen3_next
