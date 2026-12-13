#pragma once
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"

#include "qwen3_next_attention.hpp"
#include "qwen3_next_gated_deltanet.hpp"
#include "qwen3_next_sparse_moe_block.hpp"
#include <string>
#include <tuple>
#include <vector>

namespace infinilm::models::qwen3_next {

class Qwen3NextDecoderLayer : public infinilm::weights::ModelWeights {
public:
    Qwen3NextDecoderLayer(infinilm::runtime::Runtime &runtime,
                          std::shared_ptr<infinilm::config::ModelConfig> model_config,
                          size_t layer_idx,
                          const engine::distributed::RankInfo &rank_info,
                          backends::AttentionBackend attention_backend,
                          const layers::moe::EPConfig &ep_config);

    std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor> forward(const infinilm::runtime::Tensor &positions,
                                                                             infinilm::runtime::Tensor &hidden_states,
                                                                             infinilm::runtime::Tensor &residual,
                                                                             infinilm::global_state::ForwardContext &forward_context);

#ifdef INFINILM_NT_IX_PEER_NORM
    static bool forward_single_tp8(const std::vector<std::shared_ptr<Qwen3NextDecoderLayer>> &stack,
                                   const layers::RMSNorm &last, const infinilm::runtime::Tensor &positions,
                                   infinilm::runtime::Tensor &hidden,
                                   infinilm::global_state::ForwardContext &context);
#endif

    size_t layer_idx() const { return layer_idx_; }

protected:
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<Qwen3NextAttention> self_attn_;
    std::shared_ptr<Qwen3NextGatedDeltaNet> linear_attn_;
    std::shared_ptr<Qwen3NextSparseMoeBlock> mlp_;

private:
#ifdef INFINILM_NT_IX_PEER_NORM
    infinicclComm_t single_comm_ = nullptr;
#endif
    size_t layer_idx_;
    std::string layer_type_;
};

} // namespace infinilm::models::qwen3_next
