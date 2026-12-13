// Standalone C++17 replay of the full-matrix mailbox layout and reuse.
#include "ix_full_pairs.h"
#include "ix_pair_bits.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>

template<int H>
void replay() {
    using Tile = FullColumns<H>;
    std::array<unsigned, Tile::words + 2> words{};
    std::array<std::uint16_t, 16 * 2048> src{}, dst{};
    std::array<unsigned char, 16 * 2048> writes{};
    std::mt19937 rng(124 + H);
    words.front() = words.back() = 0xf1f505a3u;
    for (int round = 0; round < 256; ++round) {
        int step = 128 * (1 << (round % 4));
        for (int i = 0; i < 16 * 2048; ++i) {
            auto bits = static_cast<std::uint16_t>(rng());
            if (round % 3 == 0 && i >= 2048) bits = src[i % 2048];
            if (round % 3 == 1 && i >= 2048 && i % 1024 < 512) bits = src[i % 2048];
            if (i % 128 < 8) bits = static_cast<std::uint16_t>(0x42f6u ^ ((i / 2 % 2) && i % 2 == 0));
            src[i] = bits;
        }
        writes.fill(0);
        for (int lane = 0; lane < step; ++lane) {
            for (int item = lane; item < Tile::pitch; item += step) {
                unsigned values[H];
                bool same = true;
                for (int i = 0; i < H; ++i) {
                    int at = Tile::offset(item, i);
                    assert(at >= 0 && at + 1 < 16 * 2048);
                    values[i] = src[at] | (static_cast<unsigned>(src[at + 1]) << 16);
                    same = same && values[0] == values[i];
                }
                auto *p = words.data() + 1 + item;
                if ((round / 4) % 2) pair_bits::send(p, Tile::pitch, values);
                else pair_bits::send_first(p, Tile::pitch, values, same && item % 3 != 0);
            }
        }
        // Read in reverse order after every writer has finished.
        for (int item = Tile::pitch - 1; item >= 0; --item) {
            auto *p = words.data() + 1 + item;
            unsigned values[H];
            if ((round / 4) % 2) pair_bits::receive(p, Tile::pitch, values);
            else pair_bits::receive_first(p, Tile::pitch, values);
            for (int i = 0; i < H; ++i) {
                int at = Tile::offset(item, i);
                ++writes[at];
                ++writes[at + 1];
                dst[at] = static_cast<std::uint16_t>(values[i]);
                dst[at + 1] = static_cast<std::uint16_t>(values[i] >> 16);
            }
        }
        assert(dst == src && std::all_of(writes.begin(), writes.end(), [](int n) { return n == 1; }));
        assert(words.front() == 0xf1f505a3u && words.back() == 0xf1f505a3u);
        assert(std::all_of(words.begin() + 1, words.end() - 1, [](unsigned n) { return n == 0u; }));
    }
    std::printf("full columns H=%d passed 256 reuse rounds\n", H);
}

int main() {
    replay<8>();
    replay<16>();
}
