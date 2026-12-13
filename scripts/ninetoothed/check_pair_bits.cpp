// Compile with a host C++17 compiler to exhaust both low/high BF16 positions,
// the two escape codes, mixed dense columns and repeated values on reused words.
#include "ix_pair_bits.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>

template<int H>
void exercise() {
    constexpr int pitch = 128;
    std::array<unsigned int, pitch * (2 * H + 1) + 2> storage{};
    storage.front() = storage.back() = 0xabcdef01;
    std::mt19937 rng(1120 + H);
    int fast = 0, escaped = 0;
    for (int i = 0; i < 262144; ++i) {
        unsigned int a[H], decoded[H];
        const auto lo = static_cast<unsigned int>(i % 65536);
        const auto packed = (i & 65536) ? ((lo << 16) | 0x42f6) : (0x42f60000 | lo);
        for (int j = 0; j < H; ++j)
            a[j] = (i < 131072 || !j) ? packed : rng();
        // Every lane can take either escape independently.
        if ((i % 31) == 0 && i >= 131072)
            for (int j = 0; j < H; ++j) a[j] = pair_bits::mask ^ (j & 1);
        auto *p = storage.data() + 1 + i % pitch;
        pair_bits::send(p, pitch, a);
        pair_bits::receive(p, pitch, decoded);
        for (int j = 0; j < H; ++j) assert(decoded[j] == a[j]);
        for (int j = 0; j < 2 * H + 1; ++j) assert(p[j * pitch] == 0);
        if constexpr (H >= 2) {
            bool same = true;
            for (int j = 1; j < H; ++j) same &= a[j] == a[0];
            // An entire warp may use dense transport even for a repeated lane.
            same &= (i % 7 != 0);
            const auto code = pair_bits::first_code(a[0]);
            if (code == 1u) ++escaped;
            else {
                assert(code > 1u && code < 0x80000000u && pair_bits::first_bits(code) == a[0]);
                ++fast;
            }
            pair_bits::send_first(p, pitch, a, same);
            assert((p[0] >> 31) == static_cast<unsigned>(same));
            if (same && code != 1u)
                for (int j = 1; j < 2 * H + 1; ++j) assert(!p[j * pitch]);
            pair_bits::receive_first(p, pitch, decoded);
            for (int j = 0; j < H; ++j) assert(decoded[j] == a[j]);
            for (int j = 0; j < 2 * H + 1; ++j) assert(!p[j * pitch]);
        }
    }
    if constexpr (H >= 2) assert(fast && escaped);
    assert(storage.front() == 0xabcdef01 && storage.back() == 0xabcdef01);
    std::printf("height %d: %d pairs verified\n", H, H * 262144);
}

int main() {
    exercise<1>();
    exercise<2>();
    exercise<4>();
    exercise<8>();
    exercise<16>();
}
