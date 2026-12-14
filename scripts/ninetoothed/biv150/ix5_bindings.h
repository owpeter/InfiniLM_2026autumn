#include "ix5_schedule_0_1/ix5_schedule_0_1.h"
constexpr auto ix5_schedule = launch_ix5_schedule_0_1;
#include "ix5_gate_32_2/ix5_gate_32_2.h"
constexpr auto ix5_gate = launch_ix5_gate_32_2;
#include "ix5_activate_0_2/ix5_activate_0_2.h"
constexpr auto ix5_activate = launch_ix5_activate_0_2;
#include "ix5_down_128_2/ix5_down_128_2.h"
constexpr auto ix5_down = launch_ix5_down_128_2;
#include "ix5_mix_256_1/ix5_mix_256_1.h"
constexpr auto ix5_mix = launch_ix5_mix_256_1;
#include "ix5_router_0_1/ix5_router_0_1.h"
constexpr auto ix5_router = launch_ix5_router_0_1;
#include "ix5_vector_0_1/ix5_vector_0_1.h"
constexpr auto ix5_vector = launch_ix5_vector_0_1;
#include "ix5_delta_128_1/ix5_delta_128_1.h"
constexpr auto ix5_delta = launch_ix5_delta_128_1;
#include "ix5_merge_256_1/ix5_merge_256_1.h"
constexpr auto ix5_merge = launch_ix5_merge_256_1;
#include "ix5_vocab_0_2/ix5_vocab_0_2.h"
constexpr auto ix5_vocab = launch_ix5_vocab_0_2;
constexpr int ix5_down_width = 128 ;
#include "ix5_pack_0_2/ix5_pack_0_2.h"
constexpr auto ix5_pack = launch_ix5_pack_0_2;
#include "ix5_unpack_0_2/ix5_unpack_0_2.h"
constexpr auto ix5_unpack = launch_ix5_unpack_0_2;
#include "ix5_mm64_160032_1/ix5_mm64_160032_1.h"
#include "ix5_row1536_12048_1/ix5_row1536_12048_1.h"
#include "ix5_row1544_11024_1/ix5_row1544_11024_1.h"
#include "ix5_row2048_10512_1/ix5_row2048_10512_1.h"
#include "ix5_mv64_80064_1/ix5_mv64_80064_1.h"
#include "ix5_row672_11024_1/ix5_row672_11024_1.h"
#include "ix5_sharedv_32_2/ix5_sharedv_32_2.h"
#include "ix5_sharedm_16_1/ix5_sharedm_16_1.h"
#define INFINILM_IX_SMALL_LINKED 1
using DenseFn = NineToothedResult (*)(NineToothedStream, NineToothedTensor, NineToothedTensor, NineToothedTensor);
using SharedFn = NineToothedResult (*)(NineToothedStream, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor);
inline DenseFn dense_fn(int n, int d, int k) {
    if (n == 16 && d == 2048 && k == 64) return launch_ix5_mm64_160032_1;
    if (n == 1 && d == 1536 && k == 2048) return launch_ix5_row1536_12048_1;
    if (n == 1 && d == 1544 && k == 2048) return launch_ix5_row1544_11024_1;
    if (n == 1 && d == 2048 && k == 512) return launch_ix5_row2048_10512_1;
    if (n == 1 && d == 2048 && k == 64) return launch_ix5_mv64_80064_1;
    if (n == 1 && d == 672 && k == 2048) return launch_ix5_row672_11024_1;
    return nullptr;
}
inline SharedFn shared_fn(int n) {
    if (n == 1) return launch_ix5_sharedv_32_2;
    if (n == 16) return launch_ix5_sharedm_16_1;
    return nullptr;
}
#include "ix5_sact_80000_1/ix5_sact_80000_1.h"
constexpr auto ix5_sact = launch_ix5_sact_80000_1;
#include "ix5_sgate_86432_2/ix5_sgate_86432_2.h"
constexpr auto ix5_sgate = launch_ix5_sgate_86432_2;
constexpr int ix5_split_count = 8 ;
#define INFINILM_IX_SPLIT_GATE 1
#include "ix5_decode_128_2/ix5_decode_128_2.h"
constexpr auto ix5_decode = launch_ix5_decode_128_2;
#include "ix5_diff_128_1/ix5_diff_128_1.h"
constexpr auto ix5_diff = launch_ix5_diff_128_1;
#include "ix5_encode_128_4/ix5_encode_128_4.h"
constexpr auto ix5_encode = launch_ix5_encode_128_4;
constexpr int ix5_codec_width = 128 ;
#define INFINILM_IX_CODEC_LINKED 1
#include "ix5_tails_2048_4/ix5_tails_2048_4.h"
constexpr auto ix5_tails = launch_ix5_tails_2048_4;
#define INFINILM_IX_TAILS_LINKED 1
#include "ix5_attngate_512_2/ix5_attngate_512_2.h"
constexpr auto ix5_attngate = launch_ix5_attngate_512_2;
#include "ix5_finish_1024_1/ix5_finish_1024_1.h"
constexpr auto ix5_finish = launch_ix5_finish_1024_1;
#include "ix5_qk_0_1/ix5_qk_0_1.h"
constexpr auto ix5_qk = launch_ix5_qk_0_1;
#include "ix5_select_1024_1/ix5_select_1024_1.h"
constexpr auto ix5_select = launch_ix5_select_1024_1;
constexpr int ix5_logits_width = 1024 ;
#define INFINILM_IX_HEADS_LINKED 1
#include "ix5_statev_11024_1/ix5_statev_11024_1.h"
constexpr auto ix5_statev = launch_ix5_statev_11024_1;
#define INFINILM_IX_STREAM_LINKED 1
#include "ix5_expandids_256_1/ix5_expandids_256_1.h"
constexpr auto ix5_expandids = launch_ix5_expandids_256_1;
#define INFINILM_IX_INPUT_LINKED 1
#include "ix5_widedown_12816_4/ix5_widedown_12816_4.h"
constexpr int ix5_widedown_width = 128;
constexpr auto ix5_widedown = launch_ix5_widedown_12816_4;
#define INFINILM_IX_WIDE_DOWN 1
#include "ix5_widegate_64_4/ix5_widegate_64_4.h"
constexpr auto ix5_widegate = launch_ix5_widegate_64_4;
#define INFINILM_IX_WIDE_GATE 1
#include "ix5_panelgate_10512_1/ix5_panelgate_10512_1.h"
constexpr auto ix5_partial_gate = launch_ix5_panelgate_10512_1;
#define INFINILM_IX_PANEL_PARTIAL 1
constexpr auto ix5_short_gate = launch_ix5_panelgate_10512_1;
#define INFINILM_IX_PANEL_SHORT 1
#include "ix5_singlegate_10256_1/ix5_singlegate_10256_1.h"
#include "ix5_singlemix_4_1/ix5_singlemix_4_1.h"
constexpr auto ix5_one_gate = launch_ix5_singlegate_10256_1;
constexpr auto ix5_one_mix = launch_ix5_singlemix_4_1;
#define INFINILM_IX_DIRECT_GEMV 1
#include "ix5_addnorm_1_8/ix5_addnorm_1_8.h"
#include "ix5_addnorm_2_8/ix5_addnorm_2_8.h"
#include "ix5_addnorm_1_4/ix5_addnorm_1_4.h"
#include "ix5_addnorm_2_4/ix5_addnorm_2_4.h"
#include "ix5_dprep_2_1/ix5_dprep_2_1.h"
#include "ix5_dscan_1_1/ix5_dscan_1_1.h"
#include "ix5_dprep_1_1/ix5_dprep_1_1.h"
#include "ix5_drange_16_4/ix5_drange_16_4.h"
#include "ix5_drun_32_4/ix5_drun_32_4.h"
#include "ix5_drange_16_2/ix5_drange_16_2.h"
#include "ix5_drun_64_4/ix5_drun_64_4.h"
#include "ix5_pconv_2128_1/ix5_pconv_2128_1.h"
#include "ix5_pfinish_512_2/ix5_pfinish_512_2.h"
#include "ix5_pfinish_128_1/ix5_pfinish_128_1.h"
#include "ix5_pconv_4064_2/ix5_pconv_4064_2.h"
#include "ix5_dfactor_16_2/ix5_dfactor_16_2.h"
#include "ix5_dsplit_64_2/ix5_dsplit_64_2.h"
#include "ix5_dsplit_32_4/ix5_dsplit_32_4.h"
#include "ix5_dfactor_16_4/ix5_dfactor_16_4.h"
#include "ix5_rstep_1_1/ix5_rstep_1_1.h"
#include "ix5_rstep_4_1/ix5_rstep_4_1.h"
#include "ix5_shard_4096_4/ix5_shard_4096_4.h"
#include "ix5_resolve_4096_2/ix5_resolve_4096_2.h"
#include "ix5_shard_2048_1/ix5_shard_2048_1.h"
#include "ix5_resolve_2048_1/ix5_resolve_2048_1.h"
#include "ix5_shard_1024_1/ix5_shard_1024_1.h"
#include "ix5_resolve_1024_1/ix5_resolve_1024_1.h"
#include "ix5_drange32_16_2/ix5_drange32_16_2.h"
#include "ix5_pconv32_2128_1/ix5_pconv32_2128_1.h"
#define INFINILM_IX_PACKED32_LINKED 1
#define INFINILM_IX_TUNED_LINKED 1
using NormFn = NineToothedResult (*)(NineToothedStream, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor);
using PartsFn = NineToothedResult (*)(NineToothedStream, NineToothedTensor, NineToothedTensor, NineToothedTensor);
using CombineFn = NineToothedResult (*)(NineToothedStream, NineToothedTensor, NineToothedTensor);
using PrepareFn = NineToothedResult (*)(NineToothedStream, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor);
using ScanFn = NineToothedResult (*)(NineToothedStream, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor);
using FactorFn = NineToothedResult (*)(NineToothedStream, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor);
using ChunkFn = NineToothedResult (*)(NineToothedStream, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor);
using StepFn = NineToothedResult (*)(NineToothedStream, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor);
using JointFn = NineToothedResult (*)(NineToothedStream, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor);
using PickFn = NineToothedResult (*)(NineToothedStream, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor);
using RangeFn = NineToothedResult (*)(NineToothedStream, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor);
using ConvolveFn = NineToothedResult (*)(NineToothedStream, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor);
using CommitFn = NineToothedResult (*)(NineToothedStream, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor);
struct Sliced { unsigned parts; PartsFn mm; CombineFn sum; };
struct Staged { PrepareFn prep; ScanFn scan; };
inline NormFn norm_fn(unsigned long long n) {
    if (n == 1) return launch_ix5_addnorm_1_8;
    if (n == 16) return launch_ix5_addnorm_2_8;
    if (n == 31) return launch_ix5_addnorm_1_8;
    if (n == 32) return launch_ix5_addnorm_1_8;
    if (n == 128) return launch_ix5_addnorm_1_4;
    if (n == 512) return launch_ix5_addnorm_1_4;
    if (n == 1024) return launch_ix5_addnorm_2_4;
    if (n == 4096) return launch_ix5_addnorm_1_8;
    if (n == 16384) return launch_ix5_addnorm_1_8;
    if (n >= 128 && n <= 511) return launch_ix5_addnorm_1_4;
    if (n >= 32 && n <= 127) return launch_ix5_addnorm_1_8;
    if (n >= 512 && n <= 2048) return launch_ix5_addnorm_2_4;
    return nullptr;
}
inline Sliced sliced_fn(unsigned long long d, unsigned long long k) {
    return {};
}
inline Staged staged_fn(unsigned long long n, unsigned long long t) {
    if (n == 1 && t == 1024) return {launch_ix5_dprep_2_1, launch_ix5_dscan_1_1};
    if (n == 1 && t == 32) return {launch_ix5_dprep_1_1, launch_ix5_dscan_1_1};
    if (n == 1 && t >= 128 && t <= 511) return {launch_ix5_dprep_1_1, launch_ix5_dscan_1_1};
    if (n == 1 && t >= 32 && t <= 127) return {launch_ix5_dprep_1_1, launch_ix5_dscan_1_1};
    if (n == 1 && t >= 512 && t <= 2048) return {launch_ix5_dprep_1_1, launch_ix5_dscan_1_1};
    return {};
}
struct BlockScan { FactorFn prep; ChunkFn scan; };
inline BlockScan block_fn(unsigned long long n, unsigned long long t) {
    if (n == 16 && t == 16384) return {launch_ix5_dfactor_16_2, launch_ix5_dsplit_64_2};
    if (n == 16 && t == 512) return {launch_ix5_dfactor_16_2, launch_ix5_dsplit_64_2};
    if (n == 1 && t == 1024) return {launch_ix5_dfactor_16_2, launch_ix5_dsplit_32_4};
    if (n == 1 && t == 32) return {launch_ix5_dfactor_16_4, launch_ix5_dsplit_32_4};
    return {};
}
struct RaggedScan { RangeFn prep; ChunkFn scan; };
struct Projection { ConvolveFn conv; CommitFn finish; };
inline RaggedScan ragged_fn(unsigned long long n, unsigned long long t) {
    if (n >= 17 && n <= 32 && t >= 64 * n && t <= 256 * n && t <= 4096) return {launch_ix5_drange32_16_2, launch_ix5_drun_64_4};
    if (n >= 2 && n <= 4 && t >= 64 * n && t <= 282 * n) return {launch_ix5_drange_16_4, launch_ix5_drun_32_4};
    if (n >= 5 && n <= 8 && t >= 64 * n && t <= 282 * n) return {launch_ix5_drange_16_2, launch_ix5_drun_64_4};
    if (n >= 9 && n <= 16 && t >= 64 * n && t <= 282 * n) return {launch_ix5_drange_16_2, launch_ix5_drun_64_4};
    if (n >= 1 && n <= 1 && t >= 128 * n && t <= 255 * n) return {launch_ix5_drange_16_4, launch_ix5_drun_32_4};
    if (n >= 1 && n <= 1 && t >= 256 * n && t <= 511 * n) return {launch_ix5_drange_16_4, launch_ix5_drun_32_4};
    if (n >= 1 && n <= 1 && t >= 33 * n && t <= 63 * n) return {launch_ix5_drange_16_4, launch_ix5_drun_32_4};
    if (n >= 1 && n <= 1 && t >= 512 * n && t <= 1040 * n) return {launch_ix5_drange_16_2, launch_ix5_drun_32_4};
    if (n >= 1 && n <= 1 && t >= 64 * n && t <= 127 * n) return {launch_ix5_drange_16_4, launch_ix5_drun_32_4};
    return {};
}
inline Projection projection_fn(unsigned long long n, unsigned long long t) {
    if (n >= 17 && n <= 32 && t >= 64 * n && t <= 256 * n && t <= 4096) return {launch_ix5_pconv32_2128_1, launch_ix5_pfinish_128_1};
    if (n >= 1 && n <= 1 && t >= 512 * n && t <= 1039 * n) return {launch_ix5_pconv_2128_1, launch_ix5_pfinish_512_2};
    if (n >= 1 && n <= 1 && t >= 128 * n && t <= 511 * n) return {launch_ix5_pconv_2128_1, launch_ix5_pfinish_128_1};
    if (n >= 16 && n <= 16 && t >= 32 * n && t <= 256 * n) return {launch_ix5_pconv_2128_1, launch_ix5_pfinish_128_1};
    if (n >= 1 && n <= 1 && t >= 32 * n && t <= 127 * n) return {launch_ix5_pconv_4064_2, launch_ix5_pfinish_128_1};
    if (n >= 16 && n <= 16 && t >= 512 * n && t <= 1024 * n) return {launch_ix5_pconv_2128_1, launch_ix5_pfinish_512_2};
    return {};
}
struct DecodeStep { StepFn step; JointFn joint; };
inline DecodeStep step_fn(unsigned long long n) {
    if (n >= 17 && n <= 32) return {launch_ix5_rstep_4_1, nullptr};
    if (n == 1) return {launch_ix5_rstep_1_1, nullptr};
    if (n == 16) return {launch_ix5_rstep_4_1, nullptr};
    return {};
}
inline PickFn pick_fn(unsigned long long n) {
    return nullptr;
}
struct Vocab { unsigned parts; CombineFn shard; CombineFn resolve; };
inline Vocab vocab_fn(unsigned long long n) {
    if (n >= 17 && n <= 32) return {10, launch_ix5_shard_2048_1, launch_ix5_resolve_2048_1};
    if (n == 1) return {5, launch_ix5_shard_4096_4, launch_ix5_resolve_4096_2};
    if (n == 16) return {10, launch_ix5_shard_2048_1, launch_ix5_resolve_2048_1};
    if (n == 3) return {19, launch_ix5_shard_1024_1, launch_ix5_resolve_1024_1};
    return {};
}
