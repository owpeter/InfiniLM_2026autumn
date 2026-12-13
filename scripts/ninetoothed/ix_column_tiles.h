// Tile the 16 x 256 scatter/gather slice. Partial groups are disallowed:
// a warp must take part in the run-length vote with all its lanes.
#pragma once

template<int Stripes, int Threads, bool Pairs>
struct ColumnTile {
    static_assert(Stripes == 1 || Stripes == 2 || Stripes == 4 || Stripes == 8);
    static_assert(Threads == 64 || Threads == 128 || (!Pairs && Threads == 256));
    static constexpr int width = Pairs ? 128 : 256;
    static constexpr int step = Stripes * Threads;
    static constexpr int height = step <= width ? 16 : (16 * width / step);
    static constexpr int pitch = 16 * width / height;
    static_assert(height >= 2 && height <= 16 && 16 % height == 0);
    static_assert(pitch >= step && pitch % step == 0 && pitch % 64 == 0);
    static_assert(!Pairs || pitch * (1 + 2 * height) <= 8192);
};
