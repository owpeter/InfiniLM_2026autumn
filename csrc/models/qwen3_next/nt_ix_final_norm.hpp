#pragma once
// Private, stack-scoped handoff between an unquantized output projection
// and the very next RMSNorm. All kernels stay on the same execution stream.
#ifdef INFINILM_NT_IX_PEER_NORM
#include "../../engine/distributed/communication_group.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"

namespace infinilm::models::qwen3_next {
struct IxFinalNorm {
    using Tensor = infinilm::runtime::Tensor;
    using Runtime = infinilm::runtime::Runtime;
    const layers::RMSNorm &norm;
    Tensor &residual;
    infinicclComm_t comm;
    bool fused = false;

    void reduce(Runtime &runtime, Tensor &partial) {
        fused = engine::distributed::try_sum_norm_(runtime, partial, residual, norm.weight(),
                                                   static_cast<float>(norm.eps()), comm);
        if (!fused) engine::distributed::allreduce_(runtime, partial, partial, infinicclSum, comm);
    }

    Tensor project(Runtime &runtime, const nn::RowParallelLinear &layer, Tensor &input) {
        if (layer.has_bias() || layer.output_dtype() != infinilm::runtime::DataType::kBFloat16 ||
            layer.get_quantization()->get_quant_scheme() != quantization::QuantScheme::NONE)
            return layer.forward(runtime, input);
        // BaseLinear uses the same local projection, omitting the TP reduction.
        auto partial = static_cast<const nn::BaseLinear &>(layer).forward(runtime, input);
        reduce(runtime, partial);
        return partial;
    }

    void finish(Runtime &runtime, Tensor &output) const {
        if (!fused) norm.forward_inplace(runtime, output, residual);
    }
};
} // namespace infinilm::models::qwen3_next
#endif
