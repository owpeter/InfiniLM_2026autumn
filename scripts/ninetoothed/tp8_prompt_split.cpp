// Keep each projected half alive through an in-place TP reduction. Both
// halves and the final interleave execute on the original model stream.
#include "nt_prompt_ranges.h"
#include "ix5_pwire_10512_2.h"
#include "ix5_pjoinrows_80512_4.h"

namespace {
struct Split {
    std::uint64_t n;
    const void* scores;
    const std::uint16_t* shared;
    const void* logit;
    std::uint16_t* planes;
    IxReducePlane reduce;
    void* context;
    unsigned next = 0;
};

int reduce_half(void* ctx, void* stream, unsigned half, std::uint64_t padded,
                const void* positions, const void* buffer) {
    auto& state = *static_cast<Split*>(ctx);
    if (half > 1 || half != state.next || !positions || !buffer) return -1;
    std::uint64_t x[]{padded, 1024}, r[]{state.n, 10}, a[]{state.n, 1024}, g[]{state.n, 1};
    std::int64_t xp[]{1024, 1}, rp[]{10, 1}, ap[]{2048, 1}, gp[]{1, 1};
    auto* plane = state.planes + half * state.n * 1024;
    int rc = launch_ix5_pwire_10512_2(stream, {const_cast<void*>(buffer), x, xp},
        {const_cast<void*>(positions), r, rp}, {const_cast<void*>(state.scores), r, rp},
        {const_cast<std::uint16_t*>(state.shared + half * 1024), a, ap},
        {const_cast<void*>(state.logit), g, gp}, {plane, a, xp});
    if (rc) return rc;
    ++state.next;
    return state.reduce(state.context, stream, half, plane, state.n * 1024);
}
}  // namespace

extern "C" int ix_prompt_can_split(std::uint64_t n) {
    return ix_grouped::can_split(n, ix_grouped::select(n));
}

extern "C" int ix_split_prompt(int device, void* stream, std::uint64_t n,
        const void* hidden, const void* w13, const void* w2, const void* scores, const void* ids,
        const void* shared, const void* logit, void* scratch, void* planes, void* output,
        IxReducePlane reduce, void* context) {
    if (!ix_prompt_can_split(n) || !shared || !logit || !reduce || !context || !planes || !output
        || output == planes || output == scratch || planes == scratch || planes == shared || planes == hidden
        || output == hidden || output == shared) return -1;
    Split state{n, scores, static_cast<const std::uint16_t*>(shared), logit,
                static_cast<std::uint16_t*>(planes), reduce, context};
    const int rc = ix_visit_prompt_planes(device, stream, n, hidden, w13, w2, scores, ids,
                                           scratch, reduce_half, &state);
    if (rc) return rc;
    if (state.next != 2) return -2;
    std::uint64_t in[]{2*n, 1024}, out[]{n, 2048};
    std::int64_t xp[]{1024, 1}, yp[]{2048, 1};
    return launch_ix5_pjoinrows_80512_4(stream, {planes, in, xp}, {output, out, yp});
}
