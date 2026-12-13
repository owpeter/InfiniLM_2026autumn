#pragma once
#include <cstdint>

// Optional dense projections for untransposed, contiguous [N,K] weights.
// Return 1 for an unselected shape, 0 on success, negative on launch error.
extern "C" int ix_dense(void *stream, std::uint64_t n, std::uint64_t d, std::uint64_t k,
                         const void *x, const void *w, void *out);
extern "C" int ix_has_shared(std::uint64_t n);
extern "C" int ix_project_shared(void *stream, std::uint64_t n, const void *x, const void *gate,
                                 const void *down, const void *ids, const void *scores,
                                 const void *activation, const void *shared_weight,
                                 const void *logit, void *scratch, void *out, int grouped);

// Reversible [N,32,64] <-> [32,N,64] permutation for BF16 TP sums.
extern "C" int ix_layout(void *stream, std::uint64_t n, const void *x, void *out, int inverse);
