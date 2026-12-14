// Exercise every dispatch size and the private two-slice address contract.
#include "nt_prompt_ranges.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

using namespace ix_grouped;

namespace ix_grouped {
static thread_local Count request_count = 0;
extern "C" Count ix_swap_prompt_requests(Count requests) noexcept {
    const Count previous = request_count;
    request_count = requests;
    return previous;
}
} // namespace ix_grouped

int main() {
    assert(request_count == 0);
    {
        RequestScope batch(4);
        assert(request_count == 4);
        { RequestScope single(1); assert(request_count == 1); }
        assert(request_count == 4);
    }
    assert(request_count == 0);
    for (Count n = 0; n <= infinilm::nt_prompt::kLimit + 1; ++n) {
        assert(!can_match(n, 0) && !can_match(n, 1) && !can_match(n, n));
        assert(!can_match(n, n / 2 + 1));
        for (Count requests : {2, 16, 31})
            assert(can_match(n, requests) == (n >= 512 && n <= infinilm::nt_prompt::kLimit));
        assert(!can_split(n, nullptr) && !can_split(n, "other"));
        assert(!can_split(n, "m16ki1a128-extra") && !can_split(n, "m64ki5a25"));
        assert(can_split(n, "m16ki1a128") == (n == 512 || n == 1024));
        assert(can_split(n, "m64ki5a256") == (n == 2048 || n == 3072));
        assert(!can_mix(n, nullptr) && !can_mix(n, "v3"));
        assert(!can_mix(n, "m16ki1a128-extra") && !can_mix(n, "m64ki5a25"));
        assert(can_mix(n, "m16ki1a128") == (n >= 1024 && n < 2048));
        assert(can_mix(n, "m64ki5a256") == (n >= 2048 && n <= 16384));
    }
    Count bounds = 0, cases = 0;
    std::mt19937 random(121204);
    for (Count width : {16, 32, 64}) {
        for (Count n = min_tokens(width); n <= infinilm::nt_prompt::kLimit; ++n) {
            WideLayout l(n, width);
            assert(match_storage(n) <= l.rows * 32);
            assert(l.metadata + match_storage(n) < l.elements() / 2);
            ++bounds;
            for (Count columns : {64, 128, 256}) {
                const auto anchors = l.rows / width * (1024 / columns);
                assert(l.rows % width == 0);
                assert(l.elements() % 2 == 0);
                assert(l.elements() + 2 * anchors <= Layout(n).elements());
                for (Count gate : {16, 32, 64}) {
                    const auto work = l.rows / width * (64 / gate);
                    assert(work > 0 && work <= anchors);
                    assert((work - 1) / (64 / gate) == l.rows / width - 1);
                }
            }
            assert(l.rows >= l.pairs + 512 * (width - 1) + width && !(l.rows % width));
            assert(l.sorted >= l.pairs && l.experts >= l.sorted + l.rows);
            assert(l.offsets >= l.experts + l.rows / 16 && l.total == l.offsets + 512);
            assert(l.metadata >= l.total + 1 && l.metadata % 64 == 0);
            for (auto offset : {l.sorted, l.experts, l.offsets, l.total}) assert(offset % 4 == 0);
        }
        for (Count n : {65, 127, 128, 129, 511, 512, 1024, 2047, 2048, 8191, 8192, 8193, 16383, 16384}) {
            if (n < min_tokens(width)) continue;
            WideLayout l(n, width);
            for (int mode = 0; mode < 5; ++mode) {
                ++cases;
                std::vector<int> order(l.pairs), ids(l.pairs), pos(l.pairs);
                std::vector<int> sorted(l.rows, 0), experts(l.rows / 16, -1);
                std::array<int, 512> counts{}, scan{}, offsets{};
                std::iota(order.begin(), order.end(), 0);
                std::shuffle(order.begin(), order.end(), random);
                for (int i : order) {
                    int e = random() % 512;
                    if (mode == 1) e = i % 10;
                    if (mode == 2) e = i < 512 ? i : 0;
                    if (mode == 3 && i % 7 == 0) e = -1;
                    if (mode == 4) e = 512;
                    ids[i] = e;
                    pos[i] = unsigned(e) < 512 ? counts[e]++ : -1;
                }
                for (int e = 0; e < 512; ++e) scan[e] = (counts[e] + width - 1) / width;
                for (int step = 1; step < 512; step *= 2) {
                    auto previous = scan;
                    for (int e = step; e < 512; ++e) scan[e] += previous[e - step];
                }
                for (int e = 0; e < 512; ++e) {
                    int start = e ? scan[e - 1] : 0;
                    offsets[e] = start * width;
                    for (int i = start; i < scan[e]; ++i) experts.at(i) = e;
                }
                assert((scan[511] + 1) * width <= l.rows);
                for (int i : order) {
                    if (pos[i] < 0) pos[i] = l.rows - 1;
                    else sorted.at(pos[i] += offsets[ids[i]]) = i;
                }
                for (int i : order) {
                    int expert = experts.at(pos[i] / width);
                    if (unsigned(ids[i]) >= 512) assert(expert == -1);
                    else assert(expert == ids[i] && sorted.at(pos[i]) == i);
                    // Half-width temporary uses packed rows. The weight and final
                    // output views retain their full pitch even in the second half.
                    for (int col : {0, 1023, 1024, 2047}) {
                        int offset = col % 1024, start = col - offset;
                        Count tmp = l.metadata * 2 + l.rows * 64 + pos[i] * 1024 + offset;
                        assert(tmp < l.elements());
                        if (expert >= 0) assert(start * 64 + expert * 131072 + offset * 64
                                                == (expert * 2048 + col) * 64);
                        assert(start + i / 10 * 2048 + offset == i / 10 * 2048 + col);
                        Count plane = col / 1024;
                        Count row = i / 10;
                        Count wire = (plane * n + row) * 1024 + offset;
                        assert(wire < Count(n) * 2048);
                        assert((wire / 1024) % n == row);
                        assert((wire / (n * 1024)) * 1024 + wire % 1024 == Count(col));
                    }
                }
            }
            std::cout << "n=" << n << " M=" << width << " used=" << 2 * l.elements()
                      << " allocated=" << 2 * Layout(n).elements() << '\n';
        }
    }
    std::cout << "PASS " << bounds << " scratch bounds, " << cases << " route cases\n";
}
