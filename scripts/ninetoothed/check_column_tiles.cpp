// Check all mailbox addresses and complete coverage of the local panel.
#include "ix_column_tiles.h"
#include <array>
#include <cassert>
#include <iostream>

template<int S, int Threads, bool Pairs>
void test() {
    using T = ColumnTile<S, Threads, Pairs>;
    constexpr int pitch = T::pitch, width = T::width, height = T::height;
    std::array<int, 4096> source{};
    std::array<int, 8192> wire{};
    for (int stripe = 0; stripe < S; ++stripe) {
        for (int lane = 0; lane < Threads; ++lane) {
            for (int item = stripe * Threads + lane; item < pitch; item += T::step) {
                const int row = item / width * height;
                const int col = item % width;
                const int index = row * width + col;
                for (int i = 0; i < height; ++i) {
                    for (int j = 0; j < (Pairs ? 2 : 1); ++j)
                        ++source.at((index + i * width) * (Pairs ? 2 : 1) + j);
                    if (!Pairs) ++wire.at(index + i * width);
                }
                if (Pairs)
                    for (int i = 0; i <= 2 * height; ++i) ++wire.at(i * pitch + item);
            }
        }
    }
    for (int visits : source) assert(visits == 1);
    constexpr int count = Pairs ? (2 * height + 1) * pitch : 4096;
    for (int i = 0; i < 8192; ++i) assert(wire[i] == (i < count));
}

template<int S>
void cover() {
    test<S, 64, false>();
    test<S, 128, false>();
    test<S, 256, false>();
    test<S, 64, true>();
    test<S, 128, true>();
}

int main() {
    cover<1>();
    cover<2>();
    cover<4>();
    cover<8>();
    std::cout << "20 scatter and gather tile layouts covered\n";
}
