// Fold each half with the shared branch while the down projection is still live.
// No scratch, shared parameter, or tensor escapes the computation stream.
#include "nt_prompt_ranges.h"
#include "ix5_pmix_20256_2.h"

namespace {
struct Fold {
    std::uint64_t n;
    const void* scores;
    const std::uint16_t* shared;
    const void* gate;
    std::uint16_t* output;
};

int merge(void* ctx, void* stream, unsigned half, std::uint64_t padded,
          const void* positions, const void* buffer) {
    const auto& state = *static_cast<const Fold*>(ctx);
    if (half > 1 || !positions || !buffer) return -1;
    std::uint64_t x[]{padded, 1024}, r[]{state.n, 10}, a[]{state.n, 1024}, g[]{state.n, 1};
    std::int64_t xp[]{1024, 1}, rp[]{10, 1}, ap[]{2048, 1}, gp[]{1, 1};
    const auto offset = half * 1024;
    return launch_ix5_pmix_20256_2(stream, {const_cast<void*>(buffer), x, xp},
        {const_cast<void*>(positions), r, rp}, {const_cast<void*>(state.scores), r, rp},
        {const_cast<std::uint16_t*>(state.shared + offset), a, ap},
        {const_cast<void*>(state.gate), g, gp}, {state.output + offset, a, ap});
}
}  // namespace

extern "C" int ix_prompt_can_mix(std::uint64_t tokens) {
    return ix_grouped::can_mix(tokens, ix_grouped::select(tokens));
}

extern "C" int ix_mixed_prompt(int device, void* stream, std::uint64_t tokens,
        const void* hidden, const void* w13, const void* w2, const void* scores, const void* ids,
        const void* shared, const void* logit, void* scratch, void* output) {
    if (!ix_prompt_can_mix(tokens) || !shared || !logit || !output || output == shared
        || output == hidden || output == scratch) return -1;
    Fold state{tokens, scores, static_cast<const std::uint16_t*>(shared), logit,
               static_cast<std::uint16_t*>(output)};
    return ix_visit_prompt_planes(device, stream, tokens, hidden, w13, w2, scores, ids, scratch,
                                  merge, &state);
}
