// Optional diagnostic path for the CPU side of TP8 checkpoint publication.
#pragma once

#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace infinilm::runtime::ix_checkpoint {

// dst belongs to a fresh private gather buffer, never to the source mapping.
// Counts and strides are in elements. Keep the original element order and bits.
template<class Shape, class Strides>
inline bool pack_rows(std::byte *dst, std::size_t capacity,
                      const std::byte *src, std::size_t available,
                      const Shape &shape, const Strides &strides, std::size_t element) {
    if (shape.size() != 2 || strides.size() != 2 || !shape[0] || !shape[1] || !element
        || strides[0] <= 0 || strides[1] != 1
        || static_cast<std::size_t>(strides[0]) < shape[1])
        return false;
    const auto pitch = static_cast<std::size_t>(strides[0]);
    const auto rows = shape[0], width = shape[1];
    if (pitch > std::numeric_limits<std::size_t>::max() / element)
        throw std::overflow_error("checkpoint byte pitch overflows");
    const auto src_bytes = pitch * element;
    const auto row_bytes = width * element;
    if (!dst || !src || rows > capacity / row_bytes || row_bytes > available
        || rows - 1 > (available - row_bytes) / src_bytes)
        throw std::out_of_range("checkpoint row exceeds the source or packing buffer");
    for (std::size_t r = 0; r < rows; ++r)
        std::memcpy(dst + r * row_bytes, src + r * src_bytes, row_bytes);
    return true;
}

} // namespace infinilm::runtime::ix_checkpoint
