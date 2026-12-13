#include "nt_biv150.h"
#include "ix5_bindings.h"
#include "ix_g4k256w1f.h"
#include "ix_down4_nk_n128k16w2.h"
#include "infinilm_packed_shared_router.h"

#include <array>
#include <cstdint>

namespace {
using Count = std::uint64_t;

// Descriptors borrow these small stack arrays for the duration of a launch.
// Each function accepts only dense inputs checked by its model-side guard.
template <std::size_t Rank> struct View {
    void *ptr;
    std::array<Count, Rank> shape;
    std::array<std::int64_t, Rank> stride;

    View(const void *data, std::array<Count, Rank> extents)
        : ptr(const_cast<void *>(data)), shape(extents) {
        std::int64_t step = 1;
        for (auto i = Rank; i-- > 0;) {
            stride[i] = step;
            step *= shape[i];
        }
    }
    operator NineToothedTensor() { return {ptr, shape.data(), stride.data()}; }
};

template <typename... Dims>
inline auto view(const void *data, Dims... dims) {
    return View<sizeof...(dims)>(data, {static_cast<Count>(dims)...});
}
} // namespace

extern "C" int ix_route(void *stream, Count n, const void *packed,
                       void *ids, void *activated, void *logit, void *scores, int mode) {
    if (!n || n > 16384 || !packed || !ids || !activated || !logit || !scores) return -1;
    auto route = mode == 2 ? ix5_vector : mode == 1 ? ix5_router : launch_infinilm_packed_shared_router;
    return route(stream, view(packed, n, 672), view(ids, n, 10), view(activated, n, 64),
                 view(logit, n, 1), view(scores, n, 10));
}

extern "C" int ix_project(void *stream, Count n, const void *x, const void *gate,
                         const void *down, const void *ids, const void *scores,
                         const void *shared, const void *logit, void *scratch,
                         void *out, int grouped) {
    if (!n || n > 64 || !x || !gate || !down || !ids || !scores || !shared ||
        !logit || !scratch || !out || (grouped && n != 16)) return -1;
    const Count pairs = n * 10;
    auto *base = static_cast<std::uint16_t *>(scratch);
    auto hidden = view(x, n, 2048);
    auto w13 = view(gate, 512, 128, 2048);
    auto w2 = view(down, 512, 2048, 64);
    auto route = view(ids, n, 10);
    auto gated = view(base, pairs, 128);
    auto projected = view(base + pairs * 128, pairs, 2048);
    int rc;
    if (grouped) {
        auto *activation = base + pairs * (128 + 2048);
        auto *metadata = reinterpret_cast<std::int32_t *>(activation + pairs * 64);
        auto plan = view(metadata, pairs, 1);
        auto members = view(metadata + pairs, pairs, 16);
        auto *anchor = metadata + pairs * 17;
        static_assert(128 + 2048 + 64 + 2 * (17 + 64) <= infinilm::ix::scratch_width);
        auto act = view(activation, pairs, 64);
        rc = ix5_schedule(stream, route, plan, members);
        if (rc) return rc;
        rc = ix5_gate(stream, hidden, w13, plan, members, gated, view(anchor, pairs * 32));
        if (rc) return rc;
        rc = ix5_activate(stream, gated, act);
        if (rc) return rc;
        rc = ix5_down(stream, act, w2, plan, members, projected,
                      view(anchor, pairs * (2048 / ix5_down_width)));
    } else {
        rc = launch_ix_g4k256w1f(stream, hidden, w13, route, gated);
        if (rc) return rc;
        rc = launch_ix_down4_nk_n128k16w2(stream, gated, w2, route, projected);
    }
    if (rc) return rc;
    return ix5_mix(stream, projected, view(scores, n, 10), view(shared, n, 2048),
                   view(logit, n, 1), view(out, n, 2048));
}

extern "C" int ix_merge(void *stream, Count n, const void *routed,
                       const void *shared, const void *logit, void *out) {
    if (!n || n > 16384 || !routed || !shared || !logit || !out) return -1;
    return ix5_merge(stream, view(routed, n, 2048), view(shared, n, 2048),
                     view(logit, n, 1), view(out, n, 2048));
}

extern "C" int ix_vocab(void *stream, Count n, const void *gathered, void *logits) {
    if (!n || n > 16 || !gathered || !logits) return -1;
    return ix5_vocab(stream, view(gathered, 8, n, 18992), view(logits, n, 8, 18992));
}

extern "C" int ix_delta(void *stream, Count n, Count rows,
                       const void *packed, const void *weight, void *state,
                       const void *cu, const void *in, const void *out,
                       const void *a_log, const void *bias, void *qkv, void *g,
                       void *beta, void *z) {
    if (!n || n > 16 || !rows || !packed || !weight || !state || !cu || !in || !out ||
        !a_log || !bias || !qkv || !g || !beta || !z) return -1;
    return ix5_delta(stream, view(packed, n, 1544), view(weight, 1024, 1, 4),
                     view(state, rows, 1024, 3), view(cu, n + 1), view(in, n), view(out, n),
                     view(a_log, 4), view(bias, 4), view(qkv, n, 1024), view(g, n, 4),
                     view(beta, n, 4), view(z, n, 512));
}
