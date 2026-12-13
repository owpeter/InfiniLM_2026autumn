// CPU check for topology, mailbox reuse, FP32 bit patterns and burst tails.
#include "ix_groups.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <vector>

template<int Burst>
void check_bridge(int length, int stripes) {
    using namespace ix_groups;
    const int count = length * static_cast<int>(width / size);
    const int step = stripes * static_cast<int>(lanes * size);
    std::vector<unsigned> slot(count * 2 + 2), input(count), output(count);
    slot.front() = 0x1199aabbu;
    slot.back() = 0x73320132u;
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < count; ++i) {
            constexpr unsigned special[] = {
                pair_bits::mask, pair_bits::mask ^ 1u, 0u, 0x80000000u, 0x7f800000u,
                0xff800000u, 0xffc00111u, 0x7fc00111u, 0x80000001u};
            int sel = (pass + i) % 17;
            input[i] = sel < 9 ? special[sel] : (0x9e3779b9u * i) ^ length ^ pass;
        }
        for (int offset = 0; offset < count; offset += step * Burst)
            for (int x = 0; x < step; ++x)
                put<Burst>(&slot[1], input.data(), count, offset + x, step);
        for (int x = step - 1; x >= 0; --x)
            for (int pos = x; pos < count; pos += step * Burst)
                get<Burst>(&slot[1], output.data(), count, pos, step);
        assert(input == output);
        assert(slot.front() == 0x1199aabbu && slot.back() == 0x73320132u);
        assert(!std::any_of(slot.begin() + 1, slot.end() - 1, [](auto x) { return x != 0; }));
    }
}

int main() {
    using namespace ix_groups;
    static_assert(sizeof(Frame) == 96u * 1024u * 1024u);
    static_assert(!eligible(128 * width) && eligible(129 * width));
    static_assert(eligible(rows * width) && !eligible(rows * width + width));
    static_assert(!eligible(257 * width - 1));
    for (unsigned r = 0; r < size * 2; ++r) {
        unsigned seen = 0;
        for (unsigned hop = 0; hop < size; ++hop) {
            unsigned other = r ^ hop;
            assert(other / size == r / size && (other ^ r) == hop);
            seen |= 1u << (other % size);
        }
        unsigned cross = r ^ size;
        assert(seen == (1u << size) - 1);
        assert(cross % size == r % size && cross / size == 1 - r / size);
    }
    for (int n : {129, 152, 255, 256, 257, 511, 512, 1024, 1955, 3913, 4095, 4096}) {
        for (int stripes : {1, 2, 4, 8}) {
            check_bridge<1>(n, stripes);
            check_bridge<4>(n, stripes);
            check_bridge<8>(n, stripes);
            check_bridge<16>(n, stripes);
        }
    }
    std::puts("paired FP32 bridge passed for 192 burst/stride/length combinations");
}
