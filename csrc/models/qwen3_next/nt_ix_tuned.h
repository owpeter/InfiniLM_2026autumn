#pragma once

#include <cstdint>

// Optional private AOT dispatch. It is legal to link an empty table.
// Values returned by the size queries are FP32 element counts or zero.
extern "C" {
// FP32 elements per token on a single rank. Zero selects full logits.
std::uint64_t ix_rank_size(std::uint64_t n);
int ix_shard_max(void *stream, std::uint64_t n, const void *scores, void *candidates);
int ix_rank_resolve(void *stream, std::uint64_t n, const void *candidates, void *indices);

int ix_addnorm(void *stream, std::uint64_t tokens, float eps, void *x, void *residual, const void *weight);
std::uint64_t ix_sliced_size(std::uint64_t d, std::uint64_t k);
int ix_sliced(void *stream, std::uint64_t d, std::uint64_t k, const void *x, const void *w,
              void *scratch, void *out);

// 0 means fallback, 1 means packed state + separate normalization,
// and 2 means a single launch that produces the normalized output.
int ix_step_mode(std::uint64_t batch);
int ix_step(void *stream, std::uint64_t batch, std::uint64_t slots, float eps,
            const void *packed, const void *g, const void *beta, void *state,
            const void *start, const void *end, const void *z, const void *weight,
            void *scratch, void *out);

// The caller has verified that every sequence consists of whole 16-row blocks.
std::uint64_t ix_block_size(std::uint64_t batch, std::uint64_t tokens);
int ix_block(void *stream, std::uint64_t batch, std::uint64_t tokens, std::uint64_t slots,
             const void *q, const void *k, const void *v, const void *g, const void *beta,
             void *state, const void *offsets, const void *start, const void *end,
             void *scratch, void *out, void *final);

// The offset-aware path allows a final partial tile in each request.
std::uint64_t ix_ragged_size(std::uint64_t batch, std::uint64_t tokens);
int ix_ragged(void *stream, std::uint64_t batch, std::uint64_t tokens, std::uint64_t slots,
             const void *q, const void *k, const void *v, const void *g, const void *beta,
             void *state, const void *offsets, const void *start, const void *end,
             void *scratch, void *out, void *final);

int ix_has_prompt_delta(std::uint64_t batch, std::uint64_t tokens);
int ix_prompt_delta(void *stream, std::uint64_t batch, std::uint64_t tokens, std::uint64_t slots,
                    const void *packed, const void *weight, void *state, const void *offsets,
                    const void *start, const void *end, const void *logs, const void *bias,
                    void *out, void *g, void *beta, void *z);

std::uint64_t ix_staged_size(std::uint64_t batch, std::uint64_t tokens);
int ix_staged(void *stream, std::uint64_t batch, std::uint64_t tokens, std::uint64_t slots,
              const void *q, const void *k, const void *v, const void *g, const void *beta,
              void *state, const void *offsets, const void *start, const void *end,
              void *scratch, void *out, void *final);
}
