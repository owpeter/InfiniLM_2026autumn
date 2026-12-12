// Pure CPU checks of the scratch bounds, unordered route inversion and mode selection.
#include "nt_parallel_prompt.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace infinilm::nt_prompt;

int main(int argc, char** argv) {
    assert(argc == 2);
    unsigned modes = std::stoul(argv[1]);
    for (int n = 0; n <= 16385; ++n) {
        const bool expected = n > 64 && n <= 16384 && (modes & (n <= 1024 ? 1u : 2u));
        assert(use_parallel(n) == expected);
    }
    std::mt19937 rng(121212);
    int tests = 0;
    for (int n : {65, 127, 512, 1024, 1025, 4096, 4097, 16384}) {
        Layout l(n);
        assert(l.sorted >= l.pairs && l.experts >= l.sorted + l.rows);
        assert(l.offsets >= l.experts + l.blocks && l.total == l.offsets + 512);
        assert(l.metadata > l.total && !(l.metadata % 64) && !(l.sorted % 4));
        assert(!(l.experts % 4) && !(l.offsets % 4) && !(l.total % 4));
        assert(l.elements() * sizeof(std::uint16_t) == l.metadata * 4 + l.rows * 4224);
        for (int scenario = 0; scenario < 5; ++scenario) {
            std::vector<int> order(l.pairs), ids(l.pairs), positions(l.pairs), sorted(l.rows, 0);
            std::vector<bool> occupied(l.rows);
            std::vector<int> experts(l.blocks, -1);
            std::array<int, 512> counts{}, offsets{}, scan{};
            std::iota(order.begin(), order.end(), 0);
            std::shuffle(order.begin(), order.end(), rng);
            for (int p = 0; p < int(l.pairs); ++p) {
                ids[p] = rng()%512;
                if (scenario == 1) ids[p] = p%10;
                if (scenario == 2 && p >= 320) ids[p] = ids[p%320];
                if (scenario == 3 && p%9 == 1) ids[p] = p%2 ? -1 : 512;
                if (scenario == 4) ids[p] = p < 512 ? p : 0;
            }
            for (auto i : order) {
                positions[i] = unsigned(ids[i]) < 512 ? counts[ids[i]]++ : -1;
            }
            for (int i = 0; i < 512; ++i) scan[i] = (counts[i]+15)/16;
            for (int k = 1; k < 512; k *= 2) {
                const auto previous = scan;
                for (int i = k; i < 512; ++i) scan[i] += previous[i-k];
            }
            int total = 0;
            for (int i = 0; i < 512; ++i) {
                int blocks = (counts[i]+15)/16;
                offsets[i] = (scan[i]-blocks)*16;
                assert(offsets[i] == total);
                total += blocks*16;
                for (int j = scan[i]-blocks; j < scan[i]; ++j) experts.at(j) = i;
            }
            assert(total == 16*scan[511] && total+16 <= int(l.rows));
            for (int i = 0; i < int(l.pairs); ++i) {
                if (positions[i] < 0) { positions[i] = l.rows-1; continue; }
                positions[i] += offsets[ids[i]];
                assert(positions[i] < total && !occupied.at(positions[i]));
                occupied[positions[i]] = true;
                sorted[positions[i]] = i;
            }
            for (int i = 0; i < int(l.pairs); ++i) {
                const int row = positions[i];
                if (unsigned(ids[i]) >= 512) {
                    assert(row == int(l.rows)-1 && experts.at(row/16) == -1);
                } else {
                    assert(experts.at(row/16) == ids[i] && sorted.at(row) == i);
                }
            }
            for (int row = 0; row < total; ++row) {
                assert(sorted[row] >= 0 && sorted[row] / 10 < n);
                if (!occupied[row]) assert(sorted[row] == 0);
            }
            ++tests;
        }
        if (modes == 3) std::cout << "n=" << n << " rows=" << l.rows
            << " scratch_bytes=" << 2*l.elements() << '\n';
    }
    std::cout << "modes=" << modes << " dispatch=16386 inversion=" << tests << " PASS\n";
}
