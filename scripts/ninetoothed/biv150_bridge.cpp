#include "nt_biv150.h"
#include "ix5_bindings.h"
#include "ix_g4k256w1f.h"
#include "ix_down4_nk_n128k16w2.h"
#include "infinilm_packed_shared_router.h"

#include <array>
#include <cstdint>

namespace {
using Count = std::uint64_t;
#ifdef INFINILM_IX_PACKED64_LINKED
constexpr Count max_packed_requests = 64;
#elif defined(INFINILM_IX_PACKED32_LINKED)
constexpr Count max_packed_requests = 32;
#else
constexpr Count max_packed_requests = 16;
#endif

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

#ifdef INFINILM_IX_INPUT_LINKED
extern "C" int ix_expand_input(void *stream, Count count, const void *packed, void *out) {
    if (!count || count > 3 * 16384 || !packed || !out || packed == out) return -1;
    return ix5_expandids(stream, view(packed, count), view(out, count));
}
#endif

extern "C" int ix_route(void *stream, Count n, const void *packed,
                       void *ids, void *activated, void *logit, void *scores, int mode) {
    if (!n || n > 16384 || !packed || !ids || !activated || !logit || !scores) return -1;
    auto route = mode == 2 ? ix5_vector : mode == 1 ? ix5_router : launch_infinilm_packed_shared_router;
#ifdef INFINILM_IX_TUNED_LINKED
    if (mode == 2) {
        if (auto tuned = pick_fn(n)) route = tuned;
    }
#endif
    return route(stream, view(packed, n, 672), view(ids, n, 10), view(activated, n, 64),
                 view(logit, n, 1), view(scores, n, 10));
}

static int project(void *stream, Count n, const void *x, const void *gate,
                         const void *down, const void *ids, const void *scores,
                         const void *shared, const void *logit, void *scratch,
                         void *out, int grouped, const void *shared_weight) {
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
#if defined(INFINILM_IX_DIRECT_GEMV) && defined(INFINILM_IX_SMALL_LINKED)
    if (n == 1 && shared_weight) {
        // The mixed output consumes ten routed projections and the local
        // shared branch directly. Keep each branch's BF16 rounding boundary.
        rc = ix5_one_gate(stream, hidden, w13, route, gated);
        if (rc) return rc;
        return ix5_one_mix(stream, gated, w2, route, view(scores, 1, 10), view(shared, 1, 64),
                           view(shared_weight, 2048, 64), view(logit, 1, 1), view(out, 1, 2048));
    }
#endif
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
#ifdef INFINILM_IX_SPLIT_GATE
        // Projected outputs are dead until ix5_down. Use the same capacity
        // for up to eight FP32 partials per column, with no extra allocations.
        static_assert(ix5_split_count * 128 * sizeof(float) <= 2048 * sizeof(std::uint16_t));
        auto partials = view(base + pairs * 128, ix5_split_count, pairs, 128);
#ifdef INFINILM_IX_WIDE_GATE
        static_assert(ix5_split_count == 8);
        rc = ix5_widegate(stream, hidden, w13, plan, members, partials, view(anchor, pairs * 16));
#else
        rc = ix5_sgate(stream, hidden, w13, plan, members, partials, view(anchor, pairs * 32));
#endif
        if (rc) return rc;
        rc = ix5_sact(stream, partials, plan, act);
#else
        rc = ix5_gate(stream, hidden, w13, plan, members, gated, view(anchor, pairs * 32));
        if (rc) return rc;
        rc = ix5_activate(stream, gated, act);
#endif
        if (rc) return rc;
#ifdef INFINILM_IX_WIDE_DOWN
        rc = ix5_widedown(stream, act, w2, plan, members, projected,
                          view(anchor, pairs * (2048 / ix5_widedown_width)));
#else
        rc = ix5_down(stream, act, w2, plan, members, projected,
                      view(anchor, pairs * (2048 / ix5_down_width)));
#endif
    } else {
        auto gate_fn = launch_ix_g4k256w1f;
#ifdef INFINILM_IX_PANEL_PARTIAL
        if (n >= 2 && n < 16) gate_fn = ix5_partial_gate;
#endif
#ifdef INFINILM_IX_PANEL_SHORT
        if (n > 16 && n <= 64) gate_fn = ix5_short_gate;
#endif
        rc = gate_fn(stream, hidden, w13, route, gated);
        if (rc) return rc;
        rc = launch_ix_down4_nk_n128k16w2(stream, gated, w2, route, projected);
    }
    if (rc) return rc;
#ifdef INFINILM_IX_SMALL_LINKED
    if (shared_weight) {
        auto fn = shared_fn(static_cast<int>(n));
        if (!fn) return -1;
        return fn(stream, view(shared, n, 64), view(shared_weight, 2048, 64), projected,
                  view(scores, n, 10), view(logit, n, 1), view(out, n, 2048));
    }
#endif
    return ix5_mix(stream, projected, view(scores, n, 10), view(shared, n, 2048),
                   view(logit, n, 1), view(out, n, 2048));
}

extern "C" int ix_project(void *stream, Count n, const void *x, const void *gate,
                         const void *down, const void *ids, const void *scores,
                         const void *shared, const void *logit, void *scratch,
                         void *out, int grouped) {
    return project(stream, n, x, gate, down, ids, scores, shared, logit, scratch, out, grouped, nullptr);
}

#ifdef INFINILM_IX_SMALL_LINKED
#include "nt_ix_small.h"

extern "C" int ix_layout(void *stream, Count n, const void *x, void *out, int inverse) {
    if (!n || n > 16384 || n % 16 || !x || !out || x == out) return -1;
    if (inverse == 0) return ix5_pack(stream, view(x, n, 32, 64), view(out, 32, n, 64));
    if (inverse == 1) return ix5_unpack(stream, view(x, 32, n, 64), view(out, n, 32, 64));
    return -1;
}

extern "C" int ix_dense(void *stream, Count n, Count d, Count k,
                         const void *x, const void *w, void *out) {
    if ((n != 1 && n != 16) || d > 18992 || k > 2048) return 1;
    auto fn = dense_fn(static_cast<int>(n), static_cast<int>(d), static_cast<int>(k));
    if (!fn) return 1;
    if (!x || !w || !out || out == x || out == w) return -1;
    return fn(stream, view(x, n, k), view(w, d, k), view(out, n, d)) ? -1 : 0;
}

extern "C" int ix_has_shared(Count n) {
    return (n == 1 || n == 16) && shared_fn(static_cast<int>(n)) != nullptr;
}

extern "C" int ix_project_shared(void *stream, Count n, const void *x, const void *gate,
                                 const void *down, const void *ids, const void *scores,
                                 const void *activation, const void *shared_weight,
                                 const void *logit, void *scratch, void *out, int grouped) {
    if (!ix_has_shared(n) || !shared_weight) return -1;
    return project(stream, n, x, gate, down, ids, scores, activation, logit, scratch, out,
                   grouped, shared_weight);
}
#endif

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

#ifdef INFINILM_IX_STREAM_LINKED
extern "C" int ix_stream(void *stream, Count rows,
                         const void *x, const void *matrix, const void *taps, void *state,
                         const void *in, const void *out, const void *logs, const void *bias,
                         void *g, void *beta, void *packed) {
    if (!rows || !x || !matrix || !taps || !state || !in || !out || !logs || !bias
        || !g || !beta || !packed || g == beta || x == packed || state == packed) return -1;
    return ix5_statev(stream, view(x, 2048), view(matrix, 1544, 2048), view(taps, 1024, 4),
                      view(state, rows, 1024, 3), view(in, 1), view(out, 1),
                      view(logs, 4), view(bias, 4), view(g, 4), view(beta, 4), view(packed, 1544));
}
#endif

extern "C" int ix_delta(void *stream, Count n, Count rows,
                       const void *packed, const void *weight, void *state,
                       const void *cu, const void *in, const void *out,
                       const void *a_log, const void *bias, void *qkv, void *g,
                       void *beta, void *z) {
    if (!n || n > max_packed_requests || !rows || !packed || !weight || !state || !cu || !in || !out ||
        !a_log || !bias || !qkv || !g || !beta || !z) return -1;
    return ix5_delta(stream, view(packed, n, 1544), view(weight, 1024, 1, 4),
                     view(state, rows, 1024, 3), view(cu, n + 1), view(in, n), view(out, n),
                     view(a_log, 4), view(bias, 4), view(qkv, n, 1024), view(g, n, 4),
                     view(beta, n, 4), view(z, n, 512));
}

#ifdef INFINILM_IX_TAILS_LINKED
#include "nt_ix_heads.h"
extern "C" int ix_packed_tails(void *stream, Count tokens, Count requests,
                               const void *hidden, const void *offsets, void *out) {
    if (!requests || requests > max_packed_requests || requests > tokens || tokens > 16384 ||
        !hidden || !offsets || !out || hidden == out || offsets == out) return -1;
    return ix5_tails(stream, view(hidden, tokens, 2048), view(offsets, requests + 1), view(out, requests, 2048));
}
#endif

#ifdef INFINILM_IX_HEADS_LINKED
#include "nt_ix_heads.h"
#include "infinilm_delta_gated_norm.h"

extern "C" int ix_qk(void *stream, Count n, Count capacity, const void *packed, const void *qw,
                     const void *kw, const void *pos, const void *table, void *out) {
    if (!n || n > 16384 || !capacity || !packed || !qw || !kw || !pos || !table || !out) return -1;
    return ix5_qk(stream, view(packed, n, 1536), view(qw, 256), view(kw, 256), view(pos, n),
                  view(table, capacity, 64), view(out, 3 * n, 256));
}

extern "C" int ix_attngate(void *stream, Count n, const void *packed, const void *attention, void *out) {
    if (!n || n > 16384 || !packed || !attention || !out) return -1;
    return ix5_attngate(stream, view(packed, n, 1536), view(attention, n, 512), view(out, n, 512));
}

extern "C" int ix_greedy(void *stream, Count n, const void *scores, void *scratch, void *out) {
    if (!n || n > 16 || !scores || !scratch || !out) return -1;
    constexpr Count parts = (151936 + ix5_logits_width - 1) / ix5_logits_width;
    static_assert(parts <= 320);
    int rc = ix5_select(stream, view(scores, n, 151936), view(scratch, n, parts));
    if (rc) return rc;
    return ix5_finish(stream, view(scores, n, 151936), view(scratch, n, parts), view(out, n));
}

extern "C" int ix_gated(void *stream, Count rows, float eps, const void *delta, const void *z,
                        const void *weight, void *out) {
    if (!rows || rows > 65536 || !delta || !z || !weight || !out) return -1;
    double scalar = eps;
    return launch_infinilm_delta_gated_norm(stream, view(delta, rows, 128), view(z, rows, 128),
                                           view(weight, 128), view(&scalar, 1), view(out, rows, 128));
}
#endif

#ifdef INFINILM_IX_CODEC_LINKED
#include "nt_ix_codec.h"
#include <cuda_runtime_api.h>
#include <vector>

extern "C" int ix_compressed_sum(void *stream, Count count, const void *src, void *dst,
                                  void *temporary, void *metadata, IxReduce reduce,
                                  void *ctx, Count *sent) {
    constexpr Count width = ix5_codec_width;
    static_assert(width >= 32 && width <= 256 && 1024 % width == 0);
    if (!src || !dst || !temporary || !metadata || !sent || !reduce || !count ||
        count > 16384 * 2048 || count % (16 * 2048) != 0) return -1;
    const Count blocks = count / (32 * width);
    auto *map = static_cast<std::int32_t *>(metadata);
    auto raw = view(src, 16, blocks, width);
    auto table = view(map, blocks);
    if (ix5_diff(stream, raw, table)) return -2;
    if (reduce(ctx, map, map, blocks, 1)) return -3;

    // Every rank decides from the same summed flags before submitting the
    // next collective. No rank-local fallback is allowed after submission.
    auto native = static_cast<cudaStream_t>(stream);
    thread_local std::vector<std::int32_t> host;
    host.resize(blocks);
    const auto bytes = blocks * sizeof(*map);
    if (cudaMemcpyAsync(host.data(), map, bytes, cudaMemcpyDeviceToHost, native) != cudaSuccess ||
        cudaStreamSynchronize(native) != cudaSuccess) return -4;
    Count dense = 0;
    for (auto &entry : host) {
        if (entry < 0 || entry > 8) return -5;
        const bool full = entry != 0;
        entry = static_cast<std::int32_t>(2 * dense + full);
        dense += full;
    }
    *sent = count;
    if (4 * dense >= 3 * blocks) return 1;
    const Count vectors = blocks + 15 * dense;
    *sent = 2 * vectors * width;
    auto wire = view(temporary, vectors, width);
    const void *payload = src;
    if (dense) {
        // For all-short data the summed flags already form a zero map,
        // and the first stripe itself is a contiguous payload.
        if (cudaMemcpyAsync(map, host.data(), bytes, cudaMemcpyHostToDevice, native) != cudaSuccess ||
            cudaStreamSynchronize(native) != cudaSuccess) return -6;
        if (ix5_encode(stream, raw, table, wire, view(map + blocks, blocks))) return -7;
        payload = temporary;
    }
    if (reduce(ctx, payload, temporary, *sent, 0)) return -8;
    return ix5_decode(stream, wire, table, view(dst, 16, blocks, width)) ? -9 : 0;
}
#endif

#ifdef INFINILM_IX_TUNED_LINKED
#include "nt_ix_tuned.h"

extern "C" Count ix_rank_size(Count n) {
    return 2 * vocab_fn(n).parts;
}

extern "C" int ix_shard_max(void *stream, Count n, const void *scores, void *candidates) {
    const auto fn = vocab_fn(n);
    if (!fn.shard || !scores || !candidates) return -1;
    return fn.shard(stream, view(scores, n, 18992), view(candidates, n, fn.parts, 2));
}

extern "C" int ix_rank_resolve(void *stream, Count n, const void *candidates, void *indices) {
    const auto fn = vocab_fn(n);
    if (!fn.resolve || !candidates || !indices) return -1;
    return fn.resolve(stream, view(candidates, 8, n, fn.parts, 2), view(indices, n));
}

extern "C" int ix_addnorm(void *stream, Count tokens, float eps, void *x, void *residual, const void *weight) {
    auto fn = norm_fn(tokens);
    if (!fn) return 1;
    if (!x || !residual || !weight || x == residual || x == weight || residual == weight) return -1;
    double e = eps;
    auto hidden = view(x, tokens, 2048);
    return fn(stream, hidden, view(residual, tokens, 2048), view(weight, 2048),
              view(&e, 1), hidden) ? -1 : 0;
}

extern "C" Count ix_sliced_size(Count d, Count k) {
    return sliced_fn(d, k).parts * 16 * d;
}

extern "C" int ix_sliced(void *stream, Count d, Count k, const void *x, const void *w,
                          void *scratch, void *out) {
    auto fn = sliced_fn(d, k);
    if (!fn.parts) return 1;
    if (!x || !w || !scratch || !out || out == x || out == w || scratch == out) return -1;
    auto p = view(scratch, fn.parts, 16, d);
    if (fn.mm(stream, view(x, 16, k), view(w, d, k), p)) return -2;
    return fn.sum(stream, p, view(out, 16, d)) ? -3 : 0;
}

#ifdef INFINILM_IX_HEADS_LINKED
#ifdef INFINILM_IX_SHARED_HEADS_LINKED
extern "C" int ix_head_step(void *stream, Count rows, Count slots, float eps,
                            const void *packed, const void *taps, void *history, const void *cu,
                            const void *first, const void *last, const void *logs, const void *bias,
                            void *state, const void *weight, void *scratch, void *out) {
    if (!rows || !slots || !(eps > 0) || !packed || !taps || !history || !cu || !first || !last
        || !logs || !bias || !state || !weight || !scratch || !out || scratch == out) return -1;
    // This path is fixed to one request. Both persistent pools use the
    // engine's common state-slot descriptors. Commit each pool once.
    auto *qkv = static_cast<std::uint16_t *>(scratch);
    auto *z = qkv + 1024;
    auto *raw = z + 512;
    auto *g = static_cast<float *>(scratch) + 1024;
    auto *beta = g + 4;
    auto *stats = beta + 4;
    static_assert(infinilm::ix::head_scratch_floats == (1024 + 512 + 512) / 2 + 4 + 4 + 10);
    auto rc = ix5_headconv(stream, view(packed, 1, 1544), view(taps, 1024, 1, 4),
                           view(history, rows, 1024, 3), view(cu, 2), view(first, 1), view(last, 1),
                           view(logs, 4), view(bias, 4), view(qkv, 1, 1024),
                           view(g, 1, 4), view(beta, 1, 4), view(stats, 1, 10), view(z, 1, 512));
    if (rc) return rc;
    rc = ix5_headstep(stream, view(qkv, 1, 1024), view(stats, 1, 10), view(beta, 1, 4),
                      view(state, slots, 4, 128, 128), view(first, 1), view(last, 1), view(raw, 1, 4, 128));
    if (rc) return rc;
    return ix_gated(stream, 4, eps, raw, z, weight, out);
}
#endif

extern "C" int ix_step_mode(Count batch) {
    auto op = step_fn(batch);
    return op.joint ? 2 : (op.step ? 1 : 0);
}

extern "C" int ix_step(void *stream, Count batch, Count slots, float eps, const void *packed,
                       const void *g, const void *beta, void *state, const void *start, const void *end,
                       const void *z, const void *weight, void *scratch, void *out) {
    const auto op = step_fn(batch);
    if ((!op.joint && !op.step) || !slots || !packed || !g || !beta || !state || !start || !end
        || !z || !weight || !out || !(eps > 0) || (op.step && !scratch)) return -1;
    double scalar = eps;
    if (op.joint) {
        return op.joint(stream, view(packed, batch, 1024), view(g, batch, 4), view(beta, batch, 4),
                        view(state, slots, 4, 128, 128), view(start, batch), view(end, batch),
                        view(z, batch, 4, 128), view(weight, 128), view(&scalar, 1), view(out, batch, 4, 128));
    }
    const auto rc = op.step(stream, view(packed, batch, 1024), view(g, batch, 4), view(beta, batch, 4),
                            view(state, slots, 4, 128, 128), view(start, batch), view(end, batch),
                            view(scratch, batch, 4, 128));
    if (rc) return rc;
    return ix_gated(stream, batch * 4, eps, scratch, z, weight, out);
}
#endif

extern "C" Count ix_block_size(Count batch, Count tokens) {
    return block_fn(batch, tokens).prep ? 144 * tokens : 0;
}

extern "C" Count ix_ragged_size(Count batch, Count tokens) {
    if (!ragged_fn(batch, tokens).prep) return 0;
    return 144 * 16 * ((tokens + 15) / 16 + batch - 1);
}

namespace {
int run_chunk(bool ragged, void *stream, Count batch, Count tokens, Count slots,
                         const void *q, const void *k, const void *v, const void *g, const void *beta,
                         void *state, const void *offsets, const void *start, const void *end,
                         void *scratch, void *out, void *final) {
    const auto full = block_fn(batch, tokens);
    const auto mixed = ragged_fn(batch, tokens);
    if (!(ragged ? mixed.scan : full.scan)) return 1;
    if (!batch || (!ragged && tokens % (16 * batch)) || !slots || !q || !k || !v || !g || !beta ||
        !state || !offsets || !start || !end || !scratch || !out || !final || state == final ||
        scratch == out || scratch == state || out == state || out == final || scratch == final) return -1;
    const Count chunks = ragged ? (tokens + 15) / 16 + batch - 1 : tokens / 16;
    auto *buf = static_cast<float *>(scratch);
    auto scales = view(buf, chunks, 4, 4, 16);
    auto lower = view(buf + chunks * 256, chunks, 4, 16, 16);
    auto scores = view(buf + chunks * 1280, chunks, 4, 16, 16);
    auto raw_q = view(q, 1, tokens, 2, 128);
    auto raw_k = view(k, 1, tokens, 2, 128);
    auto raw_v = view(v, 1, tokens, 4, 128);
    raw_q.stride[0] = raw_k.stride[0] = raw_v.stride[0] = tokens * 1024;
    raw_q.stride[1] = raw_k.stride[1] = raw_v.stride[1] = 1024;
    auto gv = view(g, 1, tokens, 4);
    auto bv = view(beta, 1, tokens, 4);
    auto cu = view(offsets, batch + 1);
    const int rc = ragged ? mixed.prep(stream, raw_q, raw_k, gv, bv, cu, scales, lower, scores)
                          : full.prep(stream, raw_q, raw_k, gv, bv, scales, lower, scores);
    if (rc) return -2;
    auto scan = ragged ? mixed.scan : full.scan;
    return scan(stream, raw_q, raw_k, raw_v, scales, lower, scores, view(state, slots, 4, 128, 128),
                cu, view(start, batch), view(end, batch), view(out, 1, tokens, 4, 128),
                view(final, batch, 4, 128, 128)) ? -3 : 0;
}
} // namespace

extern "C" int ix_block(void *stream, Count batch, Count tokens, Count slots,
                         const void *q, const void *k, const void *v, const void *g, const void *beta,
                         void *state, const void *offsets, const void *start, const void *end,
                         void *scratch, void *out, void *final) {
    return run_chunk(false, stream, batch, tokens, slots, q, k, v, g, beta, state, offsets, start, end, scratch, out, final);
}

extern "C" int ix_ragged(void *stream, Count batch, Count tokens, Count slots,
                         const void *q, const void *k, const void *v, const void *g, const void *beta,
                         void *state, const void *offsets, const void *start, const void *end,
                         void *scratch, void *out, void *final) {
    return run_chunk(true, stream, batch, tokens, slots, q, k, v, g, beta, state, offsets, start, end, scratch, out, final);
}

extern "C" int ix_has_prompt_delta(Count batch, Count tokens) {
    return projection_fn(batch, tokens).conv ? 1 : 0;
}

extern "C" int ix_prompt_delta(void *stream, Count batch, Count tokens, Count slots,
                                 const void *packed, const void *weight, void *state, const void *offsets,
                                 const void *start, const void *end, const void *logs, const void *bias,
                                 void *out, void *g, void *beta, void *z) {
    const auto op = projection_fn(batch, tokens);
    if (!op.conv || !op.finish) return 1;
    if (!slots || !packed || !weight || !state || !offsets || !start || !end || !logs || !bias
        || !out || !g || !beta || !z || state == out || state == packed || packed == out || g == beta) return -1;
    auto data = view(packed, tokens, 1544);
    auto history = view(state, slots, 1024, 3);
    auto cu = view(offsets, batch + 1);
    auto src = view(start, batch);
    if (op.conv(stream, data, view(weight, 1024, 1, 4), history, cu, src, view(out, tokens, 1024))) return -2;
    return op.finish(stream, data, history, cu, src, view(end, batch), view(logs, 4), view(bias, 4),
                     view(g, tokens, 4), view(beta, tokens, 4), view(z, tokens, 512)) ? -3 : 0;
}

extern "C" Count ix_staged_size(Count batch, Count tokens) {
    return staged_fn(batch, tokens).prep ? 516 * tokens : 0;
}

extern "C" int ix_staged(void *stream, Count batch, Count tokens, Count slots,
                          const void *q, const void *k, const void *v, const void *g, const void *beta,
                          void *state, const void *offsets, const void *start, const void *end,
                          void *scratch, void *out, void *final) {
    auto fn = staged_fn(batch, tokens);
    if (!fn.prep) return 1;
    if (!slots || !q || !k || !v || !g || !beta || !state || !offsets || !start || !end ||
        !scratch || !out || !final || state == final) return -1;
    auto *buffer = static_cast<float *>(scratch);
    auto qn = view(buffer, tokens, 2, 128);
    auto kn = view(buffer + tokens * 256, tokens, 2, 128);
    auto decay = view(buffer + tokens * 512, tokens, 4);
    // The three views borrow the 1024-wide post-convolution tensor.
    auto raw_q = view(q, 1, tokens, 2, 128);
    auto raw_k = view(k, 1, tokens, 2, 128);
    auto raw_v = view(v, 1, tokens, 4, 128);
    raw_q.stride[0] = raw_k.stride[0] = raw_v.stride[0] = tokens * 1024;
    raw_q.stride[1] = raw_k.stride[1] = raw_v.stride[1] = 1024;
    if (fn.prep(stream, raw_q, raw_k, view(g, 1, tokens, 4), decay, kn, qn)) return -2;
    return fn.scan(stream, qn, kn, raw_v, decay, view(beta, 1, tokens, 4), view(state, slots, 4, 128, 128),
                   view(offsets, batch + 1), view(start, batch), view(end, batch),
                   view(out, 1, tokens, 4, 128), view(final, batch, 4, 128, 128)) ? -3 : 0;
}
#endif
