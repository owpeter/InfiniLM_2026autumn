// Reversible two-BF16 transport for an entire 2048-element row. The
// row has its own counter and two independent banks. Every rank writes
// every slot of a bank on every use (other ranks only). The marker in
// each slot changes on each reuse. No clearing or cross-word ordering
// is needed on the common path.
#pragma once
#include "ix_pair_bits.h"

#if defined(__CUDACC__) || defined(__CUDA__) || defined(__IVCOREX__) || defined(IX_PEER_PAIRS)
#define IX_EPOCH_FN __device__ __forceinline__
#else
#define IX_EPOCH_FN inline
#endif

namespace row_epoch {
constexpr unsigned pitch = 1024;
constexpr unsigned words = 3 * pitch;
constexpr unsigned flag = 1u << 30;

IX_EPOCH_FN unsigned phase(unsigned row) {
    // Slots start at zero. Rows 0/1 set the marker in banks 0/1, then
    // rows 2/3 clear the marker in those banks. Unrelated calls do not
    // participate in this counter or access these slots.
    return row & 2u ? 0u : flag;
}

IX_EPOCH_FN unsigned marker(unsigned value) {
    return (value ^ (value << 1)) & flag;
}

IX_EPOCH_FN void post(volatile unsigned *slot, unsigned expected, unsigned value) {
    // Exponents 64 through 191 have unequal high bits. Flip bit 30 to
    // encode the even reuse. All other pairs, and the one reserved word,
    // use an independently acknowledged escape slot.
    unsigned word = value ^ (expected ^ flag);
    if (marker(value) != flag || value == flag) {
        pair_bits::put(slot + pitch, pitch, value);
        word = expected;
    }
    slot[0] = word;
}

IX_EPOCH_FN unsigned poll(volatile unsigned *slot, unsigned expected) {
    unsigned word = slot[0], tries = 0;
    while (marker(word) != expected) {
        if (++tries == (1u << 27)) __builtin_trap();
        word = slot[0];
    }
    return word == expected ? pair_bits::get(slot + pitch, pitch) : word ^ (expected ^ flag);
}
} // namespace row_epoch
#undef IX_EPOCH_FN
