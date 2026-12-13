#pragma once
#ifdef INFINILM_NT_IX_INPUT_PACKET
#include "nt_ix_input_packet.hpp"
#ifdef INFINILM_NT_IX_SUBMIT_CLOCK
#include "nt_ix_packet_trial.hpp"
#endif
#include "rank_worker.hpp"
#include "runtime/runtime.hpp"
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <stdexcept>

extern "C" int ix_expand_input(void *stream, std::uint64_t count, const void *packed, void *out);

namespace infinilm::ix_input {
using Field = std::optional<infinilm::runtime::Tensor>;
struct Prepared {
    std::array<const Field *, 10> source;
    std::array<infinilm::runtime::Tensor, 10> tensors;
};

inline std::optional<Prepared> transfer(infinilm::runtime::Runtime &runtime,
                                        const engine::RankWorker::Input &input) {
    using namespace infinilm::runtime;
    static const int mode = [] {
        auto *s = std::getenv("INFINILM_IX_INPUT_PACKET");
        return !s ? 0 : std::strcmp(s, "verify") == 0 ? 2 : std::strcmp(s, "1") == 0 ? 1 : 0;
    }();
    if (!mode || !input.tokens_only || input.sample_all_positions || input.target_hidden_states
        || input.pixel_values || input.image_bound || input.tgt_sizes || input.image_grid_thw
        || input.nsa_owner_snapshot || runtime.device().type() != Device::Type::kIluvatar
        || runtime.graphCaptureState() != execution::graph::GraphManager::CaptureState::kInactive)
        return std::nullopt;
#ifdef INFINILM_NT_IX_SUBMIT_CLOCK
    const int arm = mode == 1 ? packet_trial.current() : -1;
    if (arm >= 0) {
        packet_trial.count(runtime.device().index(), false);
        if (!arm) return std::nullopt;
    }
#endif
    Prepared prepared{{&input.input_ids, &input.position_ids, &input.slot_mapping,
                       &input.past_sequence_lengths, &input.total_sequence_lengths,
                       &input.input_offsets, &input.cu_seqlens, &input.block_tables,
                       &input.mamba_init_state_indices, &input.mamba_final_state_indices}, {}};
    Fields fields{};
    for (std::size_t i = 0; i < fields.size(); ++i) {
        const auto &v = *prepared.source[i];
        if (!v || !*v || (*v)->device().type() != Device::Type::kCpu || !(*v)->is_contiguous()
            || (*v)->dtype() != (i < prefix ? DataType::kInt64 : DataType::kInt32))
            return std::nullopt;
        fields[i] = {(*v)->data(), (*v)->numel()};
    }
    Packet packet;
    if (!packet.build(fields)) return std::nullopt;
    const auto extended = packet.offset[prefix];
    auto compact = Tensor::empty(runtime, {packet.data.size()}, DataType::kInt32);
    auto wide = Tensor::empty(runtime, {extended}, DataType::kInt64);
    // Runtime drains failed copies and completes this synchronous upload
    // before the host vector can go out of scope. The unpack follows on the
    // same stream and both device allocations are retained by narrow views.
    runtime.memcpyH2D(compact->data(), packet.data.data(), compact->nbytes(), false);
    if (ix_expand_input(runtime.stream(), extended, compact->data(), wide->data()))
        throw std::runtime_error("NineToothed input expansion failed");
    for (std::size_t i = 0; i < fields.size(); ++i) {
        const auto &original = *prepared.source[i];
        const auto &base = i < prefix ? wide : compact;
        auto slice = base->narrow({{0, packet.offset[i], fields[i].count}});
        auto view = slice->view((*original)->shape());
        if (mode == 2) {
            // Diagnostics only. Read back the actual descriptors the model sees.
            auto cpu = view->to(runtime, Device{Device::Type::kCpu});
            if (cpu->shape() != (*original)->shape() || cpu->dtype() != (*original)->dtype()
                || cpu->nbytes() != (*original)->nbytes()
                || std::memcmp(cpu->data(), fields[i].data, cpu->nbytes()))
                throw std::runtime_error("input expansion changed a model field");
        }
        prepared.tensors[i] = std::move(view);
    }
    static std::once_flag reported[2];
    const bool decode = fields[0].count == fields[3].count;
    std::call_once(reported[decode], [=] {
        std::fprintf(stderr, "[ix-input] %s %s requests=%zu tokens=%zu fields=10\n",
                     mode == 2 ? "verified" : "active", decode ? "decode" : "prefill",
                     fields[3].count, fields[0].count);
    });
#ifdef INFINILM_NT_IX_SUBMIT_CLOCK
    if (arm > 0) packet_trial.count(runtime.device().index(), true);
#endif
    return prepared;
}
} // namespace infinilm::ix_input
#endif
