#pragma once
#include <cstdint>

// Private TP8 bridge. The callback reduces integer metadata when flags = 1
// and BF16 payloads otherwise. Zero denotes a successful submission.
using IxReduce = int (*)(void *ctx, const void *src, void *dst, std::uint64_t count, int flags);

// BF16 src, dst and temporary each have count elements. Metadata requires
// count / 512 int32 slots. Return 0 after a complete reduction, 1 if all
// ranks agreed to use ordered CCL, or a negative value on a fatal error.
extern "C" int ix_compressed_sum(void *stream, std::uint64_t count, const void *src,
                                 void *dst, void *temporary, void *metadata, IxReduce reduce,
                                 void *ctx, std::uint64_t *sent);
