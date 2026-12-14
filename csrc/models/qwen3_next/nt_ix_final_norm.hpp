#pragma once
// Private, stack-scoped handoff between an unquantized output projection
// and the very next RMSNorm. All kernels stay on the same execution stream.
#ifdef INFINILM_NT_IX_PEER_NORM
#include "../../engine/distributed/communication_group.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#if defined(INFINILM_NT_IX_DECODE_STORAGE) && defined(INFINILM_NT_IX_SMALL)
#include "nt_decode_workspace.hpp"
#include "nt_ix_small.h"
#include "execution/graph/graph.hpp"
#include "runtime/runtime.hpp"
#endif

namespace infinilm::models::qwen3_next {
struct IxFinalNorm {
    using Tensor = infinilm::runtime::Tensor;
    using Runtime = infinilm::runtime::Runtime;
    const layers::RMSNorm &norm;
    Tensor &residual;
    infinicclComm_t comm;
    bool fused = false;
    bool last = false;

#if defined(INFINILM_NT_IX_DECODE_STORAGE) && defined(INFINILM_NT_IX_SMALL)
    // Only the current one-token stack can request recycled partials. The
    // output of the final expert layer is consumed outside the stack.
    bool recycle_experts(Runtime &runtime, const infinilm::runtime::Shape &shape) const {
        return !last && ix::DecodeWorkspace::partials(&runtime)
            && shape == infinilm::runtime::Shape{1, 1, 2048};
    }
#endif

    void reduce(Runtime &runtime, Tensor &partial) {
        fused = engine::distributed::try_sum_norm_(runtime, partial, residual, norm.weight(),
                                                   static_cast<float>(norm.eps()), comm);
        if (!fused) engine::distributed::allreduce_(runtime, partial, partial, infinicclSum, comm);
    }

    Tensor project(Runtime &runtime, const nn::RowParallelLinear &layer, Tensor &input) {
        if (layer.has_bias() || layer.output_dtype() != infinilm::runtime::DataType::kBFloat16 ||
            layer.get_quantization()->get_quant_scheme() != quantization::QuantScheme::NONE)
            return layer.forward(runtime, input);
#if defined(INFINILM_NT_IX_DECODE_STORAGE) && defined(INFINILM_NT_IX_SMALL)
        // This exact TP8 column count is shared by the DeltaNet and GQA
        // output projections. The residual and the expert partial stay live
        // in other allocations. Never pass a recycled buffer to generic GEMM.
        using namespace infinilm::runtime;
        if (ix::DecodeWorkspace::partials(&runtime) && layer.alpha() == 1.0f
            && input && input->shape() == Shape{1, 1, 512} && input->is_contiguous()
            && input->dtype() == DataType::kBFloat16 && input->device() == runtime.device()) {
            auto weight = layer.weight();
            if (weight && weight->shape() == Shape{2048, 512} && weight->is_contiguous()
                && weight->dtype() == DataType::kBFloat16 && weight->device() == runtime.device()) {
                auto partial = ix::DecodeWorkspace::get(runtime, 1, ix::Temporary::AttnPartial,
                                                        {1, 1, 2048}, DataType::kBFloat16);
                const int rc = ix_dense(runtime.stream(), 1, 2048, 512,
                                        input->data(), weight->data(), partial->data());
                if (rc < 0) throw std::runtime_error("TP8 output projection failed");
                if (!rc) {
                    INFINILM_TRACE_OP(NineToothedSmallProjection, partial);
                    reduce(runtime, partial);
                    return partial;
                }
            }
        }
#endif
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
