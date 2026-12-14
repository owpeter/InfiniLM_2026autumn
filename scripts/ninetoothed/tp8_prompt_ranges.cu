// Two-slice TP8 grouped projections. Reuse the private prompt rank, offsets
// and inverse scatter, keeping all model parameters and allocations in place.
#define infinilm_nt_parallel_prompt ix_v3_prompt
#include "tp8_prompt_layout.cu"
#undef infinilm_nt_parallel_prompt
#include "nt_prompt_ranges.h"
#ifdef IX_MATCH_ROWS
#include "tp8_distinct.cuh"
#endif

struct Plan {
    const char* name;
    int width;
    decltype(&launch_infinilm_tp_prompt_gate) gate;
    decltype(&launch_infinilm_tp_prompt_down) down;
    decltype(&launch_infinilm_tp_prompt_sum) sum;
    // Same six tensor ABI as gate. This variant writes only active rows and
    // the invalid-ID sentinel. The sixth argument describes its work grid.
    decltype(&launch_infinilm_tp_prompt_gate) active_down = nullptr;
    int active_columns = 0;
    // The guarded gate skips rows beyond total. Only pair it with a down
    // projection that reads the same active range and zeroes the sentinel.
    using GateGrid = int (*)(void*, NineToothedTensor, NineToothedTensor,
        NineToothedTensor, NineToothedTensor, NineToothedTensor,
        NineToothedTensor, NineToothedTensor);
    GateGrid active_gate = nullptr;
    int gate_columns = 0;
};
#include "plans.inc"

namespace {
// One block handles all 512 experts. Splitting the projected columns lets us
// increase the alignment without enlarging the v3 allocation.
__global__ void wide_offsets(int width, int* offsets, int* experts, int* total) {
    __shared__ int scan[512];
    const int e = threadIdx.x;
    const int blocks = (offsets[e] + width - 1) / width;
    scan[e] = blocks;
    __syncthreads();
    for (int k = 1; k < 512; k *= 2) {
        const int x = e >= k ? scan[e - k] : 0;
        __syncthreads();
        scan[e] += x;
        __syncthreads();
    }
    const int end = scan[e];
    offsets[e] = (end - blocks) * width;
    for (int i = end - blocks; i < end; ++i) experts[i] = e;
    if (e == 511) *total = end * width;
}
}

extern "C" const char* ix_grouped_name(unsigned index) {
    return index < sizeof(choices) / sizeof(Plan) ? choices[index].name : nullptr;
}

static int project_halves(const char* name, int device, void* stream, std::uint64_t tokens,
        const void* hidden, const void* w13, const void* w2, const void* scores,
        const void* ids, void* scratch, void* output, IxPromptPlane consume, void* context) {
    using namespace ix_grouped;
    if (!name || !*name || std::strcmp(name, "v3") == 0) {
        if (consume) return -3;
        return ix_v3_prompt(device, stream, tokens, hidden, w13, w2, scores, ids, scratch, output);
    }
    const Plan* plan = nullptr;
    for (const auto& p : choices) if (std::strcmp(p.name, name) == 0) plan = &p;
    if (!plan || tokens > infinilm::nt_prompt::kLimit || !hidden || !w13 || !w2 || !scores
        || !ids || !scratch || (!output && !consume)) return -1;
    if (tokens < min_tokens(plan->width)) {
        if (consume) return -3;
        return ix_v3_prompt(device, stream, tokens, hidden, w13, w2, scores, ids, scratch, output);
    }
    const WideLayout l(tokens, plan->width);
    const auto columns = plan->active_columns;
    if (!plan->sum || (plan->gate != nullptr) == (plan->active_gate != nullptr)
        || (plan->down != nullptr) == (plan->active_down != nullptr))
        return -1;
    if (plan->active_down ? (columns != 64 && columns != 128 && columns != 256) : columns != 0)
        return -1;
    const auto gcols = plan->gate_columns;
    if (plan->active_gate ? (!plan->active_down || (gcols != 16 && gcols != 32 && gcols != 64)) : gcols != 0)
        return -1;
    const auto anchors = columns ? l.rows / plan->width * (1024 / columns) : 0;
    const auto gate_work = gcols ? l.rows / plan->width * (64 / gcols) : 0;
    if (gate_work > anchors) return -2;
    // Layout sizes are expressed in BF16 elements, grid entries are int32.
    if (l.elements() + 2 * anchors > Layout(tokens).elements()) return -2;
    auto s = static_cast<cudaStream_t>(stream);
    auto base = static_cast<int*>(scratch);
    auto offsets = base + l.offsets;
    auto status = cudaSetDevice(device);
    if (status != cudaSuccess) return static_cast<int>(status);
    status = cudaMemsetAsync(offsets, 0, 512 * sizeof(int), s);
    if (status != cudaSuccess) return static_cast<int>(status);
#ifdef IX_MATCH_ROWS
    const bool distinct = match_enabled(tokens, hidden);
    if (distinct) {
        const int match = group_distinct(s, tokens, hidden, static_cast<const int*>(ids), l, base);
        if (match) return match;
    } else
#endif
    {
        rank_pairs<<<(l.rows + 255) / 256, 256, 0, s>>>(static_cast<const int*>(ids), l.pairs,
            l.rows, base, base + l.sorted, base + l.experts, offsets);
    }
    status = cudaGetLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    wide_offsets<<<1, 512, 0, s>>>(plan->width, offsets, base + l.experts, base + l.total);
    status = cudaGetLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
#ifdef IX_MATCH_ROWS
    if (distinct) {
        const int* ranks = base + l.metadata + kBuckets + 2 * tokens;
        invert_distinct<<<(l.pairs + 255) / 256, 256, 0, s>>>(static_cast<const int*>(ids), l.pairs,
            l.rows, ranks, base, base + l.sorted, offsets);
    } else
#endif
    {
        invert_pairs<<<(l.pairs + 255) / 256, 256, 0, s>>>(static_cast<const int*>(ids), l.pairs,
            l.rows, base, base + l.sorted, offsets);
    }
    status = cudaGetLastError();
    if (status != cudaSuccess) return static_cast<int>(status);

    std::uint64_t x_shape[]{tokens, 2048}, route_shape[]{tokens, 10}, y_shape[]{tokens, 1024};
    std::uint64_t w13_shape[]{512, 128, 2048}, w2_shape[]{512, 1024, 64};
    std::uint64_t rows[]{l.rows}, blocks[]{l.rows / plan->width}, scalar[]{1};
    std::uint64_t act_shape[]{l.rows, 64}, projected_shape[]{l.rows, 1024};
    std::int64_t pitch[]{2048, 1}, route_pitch[]{10, 1}, flat[]{1}, act_pitch[]{64, 1};
    std::int64_t w13_pitch[]{262144, 2048, 1}, w2_pitch[]{131072, 64, 1}, proj_pitch[]{1024, 1};
    auto act = reinterpret_cast<std::uint16_t*>(base + l.metadata);
    NineToothedTensor activated{act, act_shape, act_pitch};
    NineToothedTensor projected{act + l.rows * 64, projected_shape, proj_pitch};
    NineToothedTensor experts{base + l.experts, blocks, flat};
    NineToothedTensor total{base + l.total, scalar, flat};
    NineToothedTensor x{const_cast<void*>(hidden), x_shape, pitch};
    NineToothedTensor w_gate{const_cast<void*>(w13), w13_shape, w13_pitch};
    NineToothedTensor ordered{base + l.sorted, rows, flat};
    // The two grid launches use the same stream. No storage grows, no host
    // readback of the number of assigned rows is necessary.
    auto *anchor = act + l.rows * (64 + 1024);
    std::uint64_t gate_grid_shape[]{gate_work};
    int rc = plan->active_gate
        ? plan->active_gate(stream, x, w_gate, ordered, experts, total, activated,
                            {anchor, gate_grid_shape, flat})
        : plan->gate(stream, x, w_gate, ordered, experts, total, activated);
    if (rc) return rc;
    auto matrix = static_cast<std::uint16_t*>(const_cast<void*>(w2));
    auto y = static_cast<std::uint16_t*>(output);
    std::uint64_t grid_shape[]{anchors};
    NineToothedTensor grid{anchor, grid_shape, flat};
    // Both the projected values and the grid are private to this stream.
    for (int col = 0; col < 2048; col += 1024) {
        NineToothedTensor w{matrix + col * 64, w2_shape, w2_pitch};
        rc = plan->active_down ? plan->active_down(stream, activated, w, experts, total, projected, grid)
                               : plan->down(stream, activated, w, experts, total, projected);
        if (rc) return rc;
        if (consume) {
            rc = consume(context, stream, static_cast<unsigned>(col / 1024),
                         l.rows, base, act + l.rows * 64);
        } else {
            rc = plan->sum(stream, projected, {base, route_shape, route_pitch},
                           {const_cast<void*>(scores), route_shape, route_pitch}, {y + col, y_shape, pitch});
        }
        if (rc) return rc;
    }
    return 0;
}

extern "C" int ix_grouped_run(const char* name, int device, void* stream, std::uint64_t tokens,
        const void* hidden, const void* w13, const void* w2, const void* scores,
        const void* ids, void* scratch, void* output) {
    return project_halves(name, device, stream, tokens, hidden, w13, w2, scores, ids, scratch, output,
                          nullptr, nullptr);
}

extern "C" int ix_visit_prompt_planes(int device, void* stream, std::uint64_t tokens,
        const void* hidden, const void* w13, const void* w2, const void* scores,
        const void* ids, void* scratch, IxPromptPlane consume, void* context) {
    if (!consume || !context || tokens < 65 || tokens > infinilm::nt_prompt::kLimit) return -1;
    return project_halves(ix_grouped::select(tokens), device, stream, tokens, hidden, w13, w2, scores, ids,
                          scratch, nullptr, consume, context);
}

extern "C" int infinilm_nt_parallel_prompt(int device, void* stream, std::uint64_t tokens,
        const void* hidden, const void* w13, const void* w2, const void* scores,
        const void* ids, void* scratch, void* output) {
    const auto* name = ix_grouped::select(tokens);
    return ix_grouped_run(name, device, stream, tokens, hidden, w13, w2, scores, ids, scratch, output);
}
