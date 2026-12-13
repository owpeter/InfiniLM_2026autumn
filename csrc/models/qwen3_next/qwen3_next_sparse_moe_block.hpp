#pragma once
#include "../../weights/weights.hpp"

#include "../../config/model_config.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/moe/experts/fused_moe_experts.hpp"
#include "../../layers/moe/fused_moe.hpp"
#include "../../layers/moe/router/topk_router.hpp"

#include <memory>

namespace infinilm::models::qwen3_next {
struct IxFinalNorm;

class Qwen3NextSharedExpert : public infinilm::weights::ModelWeights {
    friend class Qwen3NextSparseMoeBlock;
protected:
    infinilm::runtime::Device device_;

public:
    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override {
        auto result = ModelWeights::loading_children();
        if (gate_up_proj_) {
            result.push_back(gate_up_proj_);
        }
        return result;
    }

    Qwen3NextSharedExpert(infinilm::runtime::Runtime &runtime,
                          std::shared_ptr<infinilm::config::ModelConfig> model_config,
                          const engine::distributed::RankInfo &rank_info,
                          backends::AttentionBackend attention_backend,
                          const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states) const;

protected:
    std::shared_ptr<infinilm::layers::linear::GateUpParallelLinear> gate_up_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> down_proj_;
};

class Qwen3NextSparseMoeBlock : public infinilm::weights::ModelWeights {
public:
    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;
    Qwen3NextSparseMoeBlock(infinilm::runtime::Runtime &runtime,
                            std::shared_ptr<infinilm::config::ModelConfig> model_config,
                            size_t layer_idx,
                            const engine::distributed::RankInfo &rank_info,
                            backends::AttentionBackend attention_backend,
                            const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      IxFinalNorm *adjacent = nullptr) const;

protected:
    std::shared_ptr<infinilm::layers::moe::TopKRouter> gate_;
    std::shared_ptr<infinilm::layers::moe::FusedMoeExperts> experts_;
    std::shared_ptr<infinilm::layers::moe::FusedMoE> fused_moe_;
    std::shared_ptr<Qwen3NextSharedExpert> shared_expert_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> shared_expert_gate_;
#ifdef INFINILM_NT_BIV150
    infinicclComm_t local_comm_ = nullptr;
#endif
    bool pack_router_projection_{false};
    infinilm::runtime::Tensor packed_router_weight_;
};

} // namespace infinilm::models::qwen3_next
