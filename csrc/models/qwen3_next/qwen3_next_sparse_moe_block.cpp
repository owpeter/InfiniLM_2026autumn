#include "nt_ix_phase.hpp"
#ifdef INFINILM_NT_IX_DECODE_STORAGE
#include "nt_decode_workspace.hpp"
#endif
#include "nt_ix_final_norm.hpp"
#include "qwen3_next_sparse_moe_block.hpp"
#include "../../layers/mlp/fused_activation.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../weights/weights.hpp"
#include "execution/submit.hpp"

#include "runtime/runtime.hpp"

#include "../../engine/distributed/communication_group.hpp"

#include <exception>
#include <stdexcept>
#include <string>

#ifdef INFINILM_NT_EXPERTS
#include "nt_expert_epilogue.h"
#ifdef INFINILM_NT_BIV150
#include "nt_biv150.h"
#ifdef INFINILM_NT_PARALLEL_PROMPT
#include "nt_parallel_prompt.h"
#ifdef INFINILM_NT_IX_PMIX
#include "nt_prompt_ranges.h"
#include <cstdio>
#include <mutex>
#endif
#endif
#endif
#include "../../layers/linear/dense.hpp"
#include <array>
#endif

namespace infinilm::models::qwen3_next {

Qwen3NextSharedExpert::Qwen3NextSharedExpert(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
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
    const auto dtype = model_config->get_dtype();
    const size_t hidden_size = model_config->get<size_t>("hidden_size");
    const size_t intermediate_size = model_config->get<size_t>("shared_expert_intermediate_size");
    auto quantization_method = model_config->get_quantization_method();
    try {
        auto register_fn = [this](const std::string &n, infinilm::weights::Weight p) { this->bind_weight(n, std::move(p)); };
        gate_up_proj_ = std::make_shared<layers::linear::GateUpParallelLinear>(
            runtime, hidden_size, intermediate_size, "gate_proj", "up_proj", register_fn,
            quantization_method, false, dtype, rank_info);
        down_proj_ = std::make_shared<layers::linear::RowParallelLinear>(
            runtime, intermediate_size, hidden_size, quantization_method, false, dtype,
            rank_info.tp_rank, rank_info.tp_size, rank_info.comm);
        this->bind_child("down_proj", down_proj_);
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        std::rethrow_exception(failure);
    }
}

infinilm::runtime::Tensor Qwen3NextSharedExpert::forward(infinilm::runtime::Runtime &runtime,
                                                         const infinilm::runtime::Tensor &hidden_states) const {
    auto hidden_states_mutable = hidden_states;
    auto gate_up = gate_up_proj_->forward(runtime, hidden_states_mutable);
    auto activation_shape = gate_up->shape();
    if (activation_shape.empty() || activation_shape.back() % 2 != 0) {
        throw std::runtime_error("SiluAndMul input last dim must be even.");
    }
    activation_shape.back() /= 2;
    auto intermediate = infinilm::runtime::Tensor::empty(runtime, activation_shape, gate_up->dtype());
    infinilm::layers::mlp::packed_activation_into(runtime, intermediate, gate_up);
    return down_proj_->forward(runtime, intermediate);
}

Qwen3NextSparseMoeBlock::Qwen3NextSparseMoeBlock(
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
    try {
        pack_router_projection_ = rank_info.tp_size == 8 && ep_config.backend == layers::moe::EPBackend::Disabled;
#ifdef INFINILM_NT_BIV150
        if (pack_router_projection_ && runtime.device().type() == infinilm::runtime::Device::Type::kIluvatar)
            local_comm_ = rank_info.comm;
#endif
        gate_ = std::make_shared<infinilm::layers::moe::TopKRouter>(runtime, model_config);
        this->bind_child("gate", gate_);
        experts_ = std::make_shared<infinilm::layers::moe::FusedMoeExperts>(runtime, model_config, rank_info, ep_config);
        this->bind_child("experts", experts_);
        fused_moe_ = std::make_shared<infinilm::layers::moe::FusedMoE>(runtime, model_config, rank_info, ep_config, layer_idx);
        this->bind_child("fused_moe", fused_moe_);
        shared_expert_ = std::make_shared<Qwen3NextSharedExpert>(runtime, model_config, rank_info, attention_backend, ep_config);
        this->bind_child("shared_expert", shared_expert_);
        shared_expert_gate_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, model_config->get<size_t>("hidden_size"), 1, false, model_config->get_dtype());
        this->bind_child("shared_expert_gate", shared_expert_gate_);
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        std::rethrow_exception(failure);
    }
}

void Qwen3NextSparseMoeBlock::process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) {
#ifdef INFINILM_NT_EXPERTS
    using namespace infinilm::runtime;
    runtime.assertOwnerThread();
    packed_router_weight_ = {};
    if (!pack_router_projection_ || pre_transpose || runtime.device().type() != Device::Type::kIluvatar
        || runtime.graphCaptureState() != execution::graph::GraphManager::CaptureState::kInactive) {
        return;
    }
    const auto &gate_up = *shared_expert_->gate_up_proj_;
    for (const nn::BaseLinear *projection : std::array<const nn::BaseLinear *, 2>{&gate_up, shared_expert_gate_.get()}) {
        if (projection->get_quantization()->get_quant_scheme() != quantization::QuantScheme::NONE
            || projection->has_bias() || projection->alpha() != 1.0f || projection->output_dtype() != DataType::kBFloat16) {
            return;
        }
    }
    const std::array<Tensor, 3> weights{
        gate_->normalized_softmax_weight(512, 10), gate_up.weight(), shared_expert_gate_->weight()};
    constexpr std::array<size_t, 3> widths{512, 128, 1};
    for (size_t i = 0; i < widths.size(); ++i) {
        if (!weights[i] || weights[i]->shape() != Shape{widths[i], 2048}
            || weights[i]->device() != runtime.device() || weights[i]->dtype() != DataType::kBFloat16
            || !weights[i]->is_contiguous()) {
            return;
        }
    }
    auto packed = Tensor::empty(runtime, {672, 2048}, DataType::kBFloat16);
    auto padding = packed->narrow({{0, 641, 31}});
    std::array<Tensor, 3> destinations;
    size_t offset = 0;
    for (size_t i = 0; i < widths.size(); ++i) {
        destinations[i] = packed->narrow({{0, offset, widths[i]}});
        offset += widths[i];
    }
    try {
        for (size_t i = 0; i < widths.size(); ++i) {
            destinations[i]->copy_from(runtime, weights[i]);
        }
        execution::submit<infini::ops::Fill>(runtime, execution::RecordingPolicy::DeviceOnly,
            infini::ops::Fill::DefaultConfig(runtime.device().type()), padding, 0.0, padding);
        runtime.syncStream();
        packed_router_weight_ = std::move(packed);
    } catch (...) {
        try { runtime.syncStream(); } catch (...) { std::terminate(); }
        throw;
    }
#endif
}

infinilm::runtime::Tensor Qwen3NextSparseMoeBlock::forward(infinilm::runtime::Runtime &runtime,
                                                           const infinilm::runtime::Tensor &hidden_states,
                                                           [[maybe_unused]] IxFinalNorm *adjacent) const {
    ASSERT(hidden_states->ndim() == 3);

    auto shape = hidden_states->shape();

#ifdef INFINILM_NT_BIV150
    // Bypass the generic EP dispatcher only for its standard TP8, EP-disabled
    // layout. The shared gate is replicated, so both local contributions can
    // be added before a single sum. Rounding changes and must be validated.
    const auto count = shape[0] * shape[1];
    const bool direct = count && count <= kMaxDirectTpExpertTokens;
    bool prompt = false;
#ifdef INFINILM_NT_PARALLEL_PROMPT
    prompt = nt_prompt::use_parallel(count);
#endif
    if (packed_router_weight_ && local_comm_ && !runtime.isGraphRecording()
        && ((count <= 16 && direct && ix::enabled(ix::DecodeMix))
            || (count > 16 && (direct || prompt) && ix::enabled(ix::PromptMix)))
        && hidden_states->is_contiguous() && shape[2] == 2048
        && hidden_states->dtype() == infinilm::runtime::DataType::kBFloat16
        && hidden_states->device() == runtime.device()) {
        using namespace infinilm::runtime;
        const auto &weights = experts_->moe_weights();
        const auto &down = *shared_expert_->down_proj_;
        const auto dense = [&](const Tensor &t, const Shape &expected) {
            return t && t->shape() == expected && t->dtype() == DataType::kBFloat16 &&
                   t->device() == runtime.device() && t->is_contiguous();
        };
        if (weights.has_packed_dense_weights() && !weights.packed_b13 && !weights.packed_b2
            && dense(weights.packed_w13, {512, 128, 2048})
            && dense(weights.packed_w2, {512, 2048, 64})
            && down.get_quantization()->get_quant_scheme() == quantization::QuantScheme::NONE
            && down.output_dtype() == DataType::kBFloat16 && down.alpha() == 1.0f
            && !down.has_bias() && dense(down.weight(), {2048, 64})) {
            const auto alloc = [&](size_t cols, DataType dtype = DataType::kBFloat16) {
                return Tensor::empty(runtime, {count, cols}, dtype);
            };
            const int mode = ix::enabled(ix::VectorTopK) ? 2 : ix::enabled(ix::KeyedTopK) ? 1 : 0;
#if defined(INFINILM_NT_IX_DECODE_STORAGE) && defined(INFINILM_NT_IX_PEER_NORM) && defined(INFINILM_NT_IX_SMALL)
            // Use the very same NineToothed projections and rounding points.
            // Weight packing and the live workspace prove a dense BF16 TP8 row.
            // Keep the output separate from every temporary and the residual.
            if (direct && count == 1 && adjacent && adjacent->comm == local_comm_
                && ix::DecodeWorkspace::row_experts(&runtime, count) && ix_has_shared(1)
                && dense(packed_router_weight_, {672, 2048})) {
                using Row = ix::RowExpertLayout<ix::scratch_width>;
                auto area = ix::DecodeWorkspace::get(runtime, count, ix::Temporary::RowExperts,
                                                     {Row::bytes / 4}, DataType::kInt32);
                auto *base = area->data();
                auto stream = runtime.stream();
                int status = ix_dense(stream, 1, 672, 2048, hidden_states->data(),
                                      packed_router_weight_->data(), base + Row::projection);
                if (status < 0) throw std::runtime_error("TP8 compact router projection failed");
                if (!status) {
                    IX_PHASE_MARK("router_projection");
                    auto result = adjacent->recycle_experts(runtime, shape)
                        ? ix::DecodeWorkspace::get(runtime, 1, ix::Temporary::ExpertPartial, shape, DataType::kBFloat16)
                        : Tensor::empty(runtime, shape, DataType::kBFloat16);
                    status = ix_route(stream, 1, base + Row::projection, base + Row::ids,
                                      base + Row::act, base + Row::logit, base + Row::scores, mode);
                    if (status) throw std::runtime_error("TP8 compact routing failed");
                    IX_PHASE_MARK("topk");
                    status = ix_project_shared(stream, 1, hidden_states->data(), weights.packed_w13->data(),
                                               weights.packed_w2->data(), base + Row::ids, base + Row::scores,
                                               base + Row::act, down.weight()->data(), base + Row::logit,
                                               base + Row::scratch, result->data(), 0);
                    if (status) throw std::runtime_error("TP8 compact experts failed");
                    INFINILM_TRACE_OP(NineToothedLocalExperts, result);
                    IX_PHASE_MARK("expert");
                    adjacent->reduce(runtime, result);
                    return result;
                }
                // Missing AOT row shape. No launch has occurred; use the general path.
            }
#endif
            auto hidden_states_reshaped = hidden_states->view({shape[0] * shape[1], shape[2]});
            auto projection = layers::linear::dense_projection(
                runtime, hidden_states_reshaped, packed_router_weight_, std::nullopt);
            IX_PHASE_MARK("router_projection");
#ifdef INFINILM_NT_IX_DECODE_STORAGE
            auto ids = ix::DecodeWorkspace::get(runtime, count, ix::Temporary::Ids, {count, 10}, DataType::kInt32);
            auto scores = ix::DecodeWorkspace::get(runtime, count, ix::Temporary::Scores, {count, 10}, DataType::kFloat32);
            auto act = ix::DecodeWorkspace::get(runtime, count, ix::Temporary::Activation, {count, 64}, DataType::kBFloat16);
            auto logit = ix::DecodeWorkspace::get(runtime, count, ix::Temporary::Logit, {count, 1}, DataType::kBFloat16);
#else
            auto ids = alloc(10, DataType::kInt32);
            auto scores = alloc(10, DataType::kFloat32);
            auto act = alloc(64);
            auto logit = alloc(1);
#endif
#if defined(INFINILM_NT_IX_DECODE_STORAGE) && defined(INFINILM_NT_IX_PEER_NORM) && defined(INFINILM_NT_IX_SMALL)
            const bool recycle = direct && count == 1 && adjacent && adjacent->comm == local_comm_
                                 && adjacent->recycle_experts(runtime, shape);
            auto mixed = recycle
                ? ix::DecodeWorkspace::get(runtime, 1, ix::Temporary::ExpertPartial, shape, DataType::kBFloat16)
                : alloc(2048);
#else
            auto mixed = alloc(2048);
#endif
            auto stream = runtime.stream();
            const int routing = ix_route(stream, count, projection->data(), ids->data(),
                                         act->data(), logit->data(), scores->data(), mode);
            if (routing) throw std::runtime_error("TP8 fused router: " + std::to_string(routing));
            IX_PHASE_MARK("topk");
            if (direct) {
#ifdef INFINILM_NT_IX_DECODE_STORAGE
                auto scratch = ix::DecodeWorkspace::get(runtime, count, ix::Temporary::Experts,
                                                        {count, 10 * ix::scratch_width}, DataType::kBFloat16);
#else
                auto scratch = alloc(10 * ix::scratch_width);
#endif
                const bool grouped = count == 16 && ix::enabled(ix::MatchExperts);
                int rc;
#ifdef INFINILM_NT_IX_SMALL
                if (ix_has_shared(count)) {
                    rc = ix_project_shared(stream, count, hidden_states->data(), weights.packed_w13->data(),
                        weights.packed_w2->data(), ids->data(), scores->data(), act->data(), down.weight()->data(),
                        logit->data(), scratch->data(), mixed->data(), grouped);
                } else
#endif
                {
                    auto shared = layers::linear::dense_projection(runtime, act, down.weight(), std::nullopt);
                    rc = ix_project(stream, count, hidden_states->data(), weights.packed_w13->data(),
                        weights.packed_w2->data(), ids->data(), scores->data(), shared->data(), logit->data(),
                        scratch->data(), mixed->data(), grouped);
                }
                if (rc) throw std::runtime_error("TP8 routed projection: " + std::to_string(rc));
            }
#ifdef INFINILM_NT_PARALLEL_PROMPT
            else {
                auto shared = layers::linear::dense_projection(runtime, act, down.weight(), std::nullopt);
                const nt_prompt::Layout layout(count);
                auto scratch = Tensor::empty(runtime, {layout.elements()}, DataType::kBFloat16);
#ifdef INFINILM_NT_IX_PMIX
#ifdef INFINILM_NT_IX_PLANES
                static const bool split = [] {
                    const auto *v = std::getenv("INFINILM_IX_PLANES");
                    return v && std::strcmp(v, "1") == 0;
                }();
                if (split && !adjacent && ix_prompt_can_split(count)
                    && runtime.device().type() == Device::Type::kIluvatar
                    && runtime.graphCaptureState() == infinilm::execution::graph::GraphManager::CaptureState::kInactive) {
                    auto planes = Tensor::empty(runtime, {2, count, 1024}, DataType::kBFloat16);
                    struct Reduction {
                        Runtime &runtime;
                        infinicclComm_t comm;
                        Tensor &planes;
                    } ctx{runtime, local_comm_, planes};
                    auto reduce = [](void *opaque, void *stream, unsigned part, void *base, std::uint64_t numel) {
                        auto &c = *static_cast<Reduction *>(opaque);
                        if (part >= 2 || stream != c.runtime.stream()) return -1;
                        auto slice = c.planes->narrow({{0, part, 1}});
                        if (slice->data() != base || slice->numel() != numel || !slice->is_contiguous()) return -2;
                        engine::distributed::allreduce_(c.runtime, slice, slice, infinicclSum, c.comm);
                        return 0;
                    };
                    const int rc = ix_split_prompt(runtime.device().index(), stream, count,
                        hidden_states->data(), weights.packed_w13->data(), weights.packed_w2->data(),
                        scores->data(), ids->data(), shared->data(), logit->data(), scratch->data(),
                        planes->data(), mixed->data(), reduce, &ctx);
                    if (rc) throw std::runtime_error("TP8 split expert projection: " + std::to_string(rc));
                    static std::once_flag logged;
                    std::call_once(logged, [count] {
                        std::fprintf(stderr, "[ix-planes] active %zu rows\n", static_cast<size_t>(count));
                    });
                    INFINILM_TRACE_OP(NineToothedSplitExperts, mixed);
                    IX_PHASE_MARK("expert");
                    return mixed->view(shape);
                }
#endif
                static const bool fuse = [] {
                    const auto* v = std::getenv("INFINILM_IX_PMIX");
                    return v && std::strcmp(v, "1") == 0;
                }();
                if (fuse && ix_prompt_can_mix(count)) {
                    const int rc = ix_mixed_prompt(runtime.device().index(), stream, count,
                        hidden_states->data(), weights.packed_w13->data(), weights.packed_w2->data(),
                        scores->data(), ids->data(), shared->data(), logit->data(), scratch->data(), mixed->data());
                    if (rc) throw std::runtime_error("TP8 mixed prompt projection: " + std::to_string(rc));
                    static std::once_flag logged;
                    std::call_once(logged, [count] {
                        std::fprintf(stderr, "[ix-pmix] active %zu rows\n", static_cast<size_t>(count));
                    });
                } else
#endif
                {
                    auto routed = alloc(2048);
                    const int rc = infinilm_nt_parallel_prompt(runtime.device().index(), stream, count,
                        hidden_states->data(), weights.packed_w13->data(), weights.packed_w2->data(),
                        scores->data(), ids->data(), scratch->data(), routed->data());
                    if (rc) throw std::runtime_error("TP8 prompt projection: " + std::to_string(rc));
                    const int add = ix_merge(stream, count, routed->data(), shared->data(), logit->data(), mixed->data());
                    if (add) throw std::runtime_error("TP8 local prompt mix: " + std::to_string(add));
                }
            }
#endif
            INFINILM_TRACE_OP(NineToothedLocalExperts, mixed);
            IX_PHASE_MARK("expert");
#ifdef INFINILM_NT_IX_PEER_NORM
            if (adjacent && adjacent->comm == local_comm_) {
                auto result = mixed->shape() == shape ? mixed : mixed->view(shape);
                adjacent->reduce(runtime, result);
                return result;
            }
#endif
            engine::distributed::allreduce_(runtime, mixed, mixed, infinicclSum, local_comm_);
            return mixed->view(shape);
        }
    }
#endif

    auto hidden_states_reshaped = hidden_states->view({shape[0] * shape[1], shape[2]});
    infinilm::runtime::Tensor routing_weights, selected_experts, intermediate, ops_input;
#ifdef INFINILM_NT_EXPERTS
    const auto tokens = shape[0] * shape[1];
    if (packed_router_weight_ && !runtime.isGraphRecording() && tokens > 0 && tokens <= 16
        && shape[2] == 2048 && hidden_states->is_contiguous()
        && hidden_states->device() == runtime.device() && hidden_states->dtype() == infinilm::runtime::DataType::kBFloat16) {
        using namespace infinilm::runtime;
        auto packed = layers::linear::dense_projection(runtime, hidden_states_reshaped, packed_router_weight_, std::nullopt);
        routing_weights = Tensor::empty(runtime, {tokens, 10}, DataType::kFloat32);
        selected_experts = Tensor::empty(runtime, {tokens, 10}, DataType::kInt32);
        intermediate = Tensor::empty(runtime, {shape[0], shape[1], 64}, DataType::kBFloat16);
        ops_input = Tensor::empty(runtime, {shape[0], shape[1], 1}, DataType::kBFloat16);
        const int rc = infinilm_nt_shared_router(runtime.device().index(), runtime.stream(), tokens,
            packed->data(), selected_experts->data(), intermediate->data(), ops_input->data(), routing_weights->data());
        if (rc) throw std::runtime_error("NineToothed shared router launch failed: " + std::to_string(rc));
        INFINILM_TRACE_OP(NineToothedPackedSharedRouter, routing_weights);
    } else
#endif
    {
        std::tie(routing_weights, selected_experts) = gate_->forward(runtime, hidden_states_reshaped);
    }
    infinilm::layers::moe::TopKOutput topk_output{
        routing_weights,
        selected_experts,
        infinilm::runtime::Tensor(),
    };
    infinilm::runtime::Tensor routed_states, shared_states;
#ifdef INFINILM_NT_EXPERTS
    const auto &down = *shared_expert_->down_proj_;
    if (intermediate && down.get_quantization()->get_quant_scheme() == quantization::QuantScheme::NONE
        && !down.has_bias() && down.alpha() == 1.0f && down.output_dtype() == intermediate->dtype()
        && down.weight() && down.weight()->shape() == infinilm::runtime::Shape{2048, 64}
        && down.weight()->dtype() == intermediate->dtype() && down.weight()->is_contiguous()) {
        // Two independent BF16 vectors still get their own sums. Sharing their
        // allocation eliminates a collective and avoids an explicit pack copy.
        auto paired = infinilm::runtime::Tensor::empty(runtime, {2 * tokens, 2048}, intermediate->dtype());
        shared_states = paired->narrow({{0, tokens, tokens}})->view(shape);
        layers::linear::dense_projection(runtime, intermediate, down.weight(), std::nullopt,
                                         1.0f, intermediate->dtype(), false, shared_states);
        routed_states = fused_moe_->forward_tp_paired(runtime, hidden_states_reshaped, topk_output,
                                                      experts_->moe_weights(), paired);
    } else
#endif
    {
        routed_states = fused_moe_->forward(runtime, hidden_states_reshaped, topk_output, experts_->moe_weights());
        shared_states = intermediate ? shared_expert_->down_proj_->forward(runtime, intermediate)
                                     : shared_expert_->forward(runtime, hidden_states);
    }
    if (!ops_input) {
        auto hidden_states_for_gate = hidden_states;
        ops_input = shared_expert_gate_->forward(runtime, hidden_states_for_gate);
    }
#ifdef INFINILM_NT_EXPERTS
    if (runtime.device().type() == infinilm::runtime::Device::Type::kIluvatar
        && !runtime.isGraphRecording() && tokens > 0 && tokens <= 16 && shape[2] == 2048
        && routed_states->dtype() == infinilm::runtime::DataType::kBFloat16
        && shared_states->dtype() == routed_states->dtype() && ops_input->dtype() == routed_states->dtype()
        && routed_states->is_contiguous() && shared_states->is_contiguous() && ops_input->is_contiguous()
        && routed_states->numel() == tokens * shape[2] && shared_states->shape() == shape
        && ops_input->numel() == tokens) {
        runtime.assertOwnerThread();
        auto output = infinilm::runtime::Tensor::empty(runtime, shape, routed_states->dtype());
        const auto rc = infinilm_nt_expert_epilogue(runtime.device().index(), runtime.stream(), tokens,
            routed_states->data(), shared_states->data(), ops_input->data(), output->data());
        if (rc != 0) throw std::runtime_error("NineToothed shared expert launch failed: " + std::to_string(rc));
        INFINILM_TRACE_OP(NineToothedSharedExpert, output);
        return output;
    }
#endif
    auto shared_gate = infinilm::runtime::Tensor::empty(runtime, ops_input->shape(), ops_input->dtype());
    infinilm::execution::submit<infini::ops::Sigmoid>(
        runtime, infini::ops::Sigmoid::DefaultConfig(runtime.device().type()), ops_input, shared_gate);
    INFINILM_TRACE_OP(Sigmoid, shared_gate);
    shared_gate = shared_gate->as_strided(shared_states->shape(), {shared_gate->stride(0), shared_gate->stride(1), 0});
    {
        auto ops_output = infinilm::runtime::Tensor::empty(runtime, shared_states->shape(), shared_states->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()), shared_states, shared_gate, ops_output);
        INFINILM_TRACE_OP(Mul, ops_output);
        shared_states = std::move(ops_output);
    }

    auto routed_states_3d = routed_states->as_strided(
        {shape[0], shape[1], shape[2]},
        {static_cast<infinilm::runtime::Stride>(shape[1] * shape[2]), static_cast<infinilm::runtime::Stride>(shape[2]), 1});
    auto ops_output = infinilm::runtime::Tensor::empty(runtime, routed_states_3d->shape(), routed_states_3d->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()), routed_states_3d, shared_states, ops_output);
    INFINILM_TRACE_OP(Add, ops_output);
    return ops_output;
}

} // namespace infinilm::models::qwen3_next
