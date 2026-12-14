#pragma once

#include <cstdint>

// Flat TP8 slices are contiguous even for an odd number of rows.
// Keep the collective layout independent of token lengths and routing.
namespace ix_bulk {
constexpr unsigned ranks = 8;
constexpr unsigned width = 2048;
constexpr unsigned limit = 4096;
constexpr unsigned pitch = width / ranks * limit;
constexpr unsigned lanes = 256;
constexpr unsigned elements = 2; // a self-contained bit-preserving pair
static_assert((width / ranks) % elements == 0);

constexpr bool eligible(std::uint64_t count) {
    return count > 128 * width && count <= limit * width && count % width == 0;
}

#ifdef IX_PEER_BANDS
constexpr unsigned slots = pitch + pitch / (2 * IX_PEER_BANDS);
#else
constexpr unsigned slots = pitch;
#endif

struct alignas(128) Frame {
#ifdef IX_PEER_BANDS
    std::uint16_t middle[pitch];
#endif
    std::uint16_t parts[ranks][pitch];
    // Scatter and gather have disjoint regions, each large enough for
    // a second word for every pair if all payloads require escaping.
    volatile std::uint32_t words[2][ranks][slots];
};
} // namespace ix_bulk
