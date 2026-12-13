#pragma once
#include <cstdint>

// All tensors use contiguous BF16 storage. Indices and positions are int64,
// the private workspace for the two-pass vocabulary maximum is int32.
extern "C" int ix_qk(void *stream, std::uint64_t n, std::uint64_t capacity, const void *packed,
                     const void *qw, const void *kw, const void *pos, const void *table, void *out);
extern "C" int ix_attngate(void *stream, std::uint64_t n, const void *packed,
                           const void *attention, void *out);
extern "C" int ix_greedy(void *stream, std::uint64_t n, const void *scores, void *scratch, void *out);
extern "C" int ix_gated(void *stream, std::uint64_t rows, float eps, const void *delta, const void *z,
                        const void *weight, void *out);

// Packed final rows use the prefix-offset dtype of the paged input.
extern "C" int ix_packed_tails(void *stream, std::uint64_t tokens, std::uint64_t requests,
                               const void *hidden, const void *offsets, void *out);
