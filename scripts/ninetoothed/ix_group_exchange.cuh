// Included by ix_peer.cu when the optional quartet/halves AOT is linked.
// Logical grouping keeps FP32 addition order independent of card order.
static_assert(ranks == 2 * ix_groups::size);

template<bool Gather>
__global__ void group_exchange(Mailboxes boxes, int rank, const std::uint16_t *src, unsigned shard,
                               unsigned epoch, unsigned stripes, std::uint16_t *out) {
    constexpr unsigned phase = Gather ? 1u : 0u;
    const unsigned hop = blockIdx.x / stripes;
    const unsigned other = rank ^ hop;
    const unsigned member = other % ix_groups::size;
    const int first = static_cast<int>((blockIdx.x % stripes) * blockDim.x + threadIdx.x);
    const int step = static_cast<int>(stripes * blockDim.x);
    auto &local = boxes.buffer[rank][epoch & 1u].groups;
    const auto *input = Gather ? src : src + member * shard;
    auto *dest = Gather ? out + member * shard : local.parts[member];
    const int pairs = static_cast<int>(shard / 2);
    if (!hop) {
        if constexpr (!Gather)
            for (int i = first; i < pairs; i += step)
                prompt_pairs::unpack(dest, i, prompt_pairs::pack(input, i));
        return;
    }
    auto &peer = boxes.buffer[other][epoch & 1u].groups;
    auto *send = peer.words[phase][hop - 1];
    auto *recv = local.words[phase][hop - 1];
    constexpr int burst = IX_PEER_PROMPT_BURST;
    for (int i = first; i < pairs; i += burst * step)
        prompt_pairs::push<burst>(send, input, pairs, i, step);
    for (int i = first; i < pairs; i += burst * step)
        prompt_pairs::pull<burst>(recv, dest, pairs, i, step);
}

// Exchange one FP32 quarter per rank across the two quartets. Treat
// every word as its own completion record. No reliance on peer ordering.
__global__ void exchange_fp32(Mailboxes boxes, unsigned rank, int shard, unsigned epoch) {
    const unsigned side = rank / ix_groups::size;
    const unsigned other = rank ^ ix_groups::size;
    const int first = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int step = static_cast<int>(gridDim.x * blockDim.x);
    auto &local = boxes.buffer[rank][epoch & 1u].groups;
    auto &remote = boxes.buffer[other][epoch & 1u].groups;
    constexpr int burst = IX_PEER_PROMPT_BURST;
    for (int i = first; i < shard; i += burst * step)
        ix_groups::put<burst>(remote.bridge, local.halves[side], shard, i, step);
    for (int i = first; i < shard; i += burst * step)
        ix_groups::get<burst>(local.bridge, local.halves[1 - side], shard, i, step);
}

int group_panels(Mailboxes boxes, int rank, cudaStream_t stream, const std::uint16_t *x,
                 unsigned n, unsigned epoch, int variant, unsigned stripes, void *output) {
    constexpr unsigned g = ix_groups::size;
    constexpr unsigned threads = ix_groups::lanes;
    const unsigned shard = n / g;
    auto &frame = boxes.buffer[rank][epoch & 1u].groups;
    auto *y = static_cast<std::uint16_t *>(output);
    auto *own = y + (rank % g) * shard;
    group_exchange<false><<<g * stripes, threads, 0, stream>>>(
        boxes, rank, x, shard, epoch, stripes, nullptr);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    std::uint64_t sizes[]{g, shard};
    std::int64_t strides[]{ix_groups::pitch, 1};
    int rc = quartet_kernels[variant](stream, {frame.parts, sizes, strides},
                                     {frame.halves[rank / g], sizes + 1, strides + 1});
    if (rc) return rc;
    exchange_fp32<<<g * stripes, threads, 0, stream>>>(boxes, rank, shard, epoch);
    status = cudaGetLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    // Final BF16 rounding is after the join. The original source can be
    // aliased by output because scatter has finished reading it locally.
    sizes[0] = 2;
    rc = halves_kernels[variant](stream, {frame.halves, sizes, strides}, {own, sizes + 1, strides + 1});
    if (rc) return rc;
    group_exchange<true><<<g * stripes, threads, 0, stream>>>(
        boxes, rank, own, shard, epoch, stripes, y);
    return static_cast<int>(cudaGetLastError());
}
