#pragma once
#include <cstdint>
#include <common/arch2201.h>
#include <qwen4_common/layout.h>

namespace qwen4_qsa {
// Plain constexpr helpers work in host/device static_assert on bisheng;
// runtime helpers invoked from both host and __aicore__ kernels use QWEN4_QSA_DEV.
#define QWEN4_QSA_API
#if defined(__NPU_DEVICE__)
#define QWEN4_QSA_DEV __aicore__
#else
#define QWEN4_QSA_DEV
#endif

using qwen4_common::in_bank;
using qwen4_common::is_bg;
using qwen4_common::kDmaBlockBytes;
using qwen4_common::kFp32VecElems;
using qwen4_common::kFractalElems;
using qwen4_common::kL0ABytes;
using qwen4_common::kL0BBytes;
using qwen4_common::kL0CBytes;
using qwen4_common::kRepeatBlocks;
using qwen4_common::kUbBankBytes;
using qwen4_common::kUbBytes;
using qwen4_common::kVecBlockBytes;

inline constexpr uint32_t kL1UsableBytes = uint32_t(arch2201::kL1Bytes);
inline constexpr uint32_t kFp32BlockElems = kDmaBlockBytes / sizeof(float);
inline constexpr uint32_t kFractal = 16u;
inline constexpr uint32_t kMaxSparseSplits = 32u;
inline constexpr uint32_t kSparseMlStrideFloats = 32u; // [sub0 m(8), sub0 l(8), sub1 m(8), sub1 l(8)]

QWEN4_QSA_API inline constexpr uint32_t align_up(uint32_t v, uint32_t a) {
    return (v + a - 1u) / a * a;
}

QWEN4_QSA_API inline constexpr uint32_t odd_16k_stride(uint32_t bytes) {
    const uint32_t blocks = (bytes + 16383u) / 16384u;
    return ((blocks & 1u) ? blocks : (blocks + 1u)) * 16384u;
}

// ---------------------------------------------------------------------------
// 1. Block Expansion Plan (AIV-only, fully vectorized PIPE_V + vreducev2)
// ---------------------------------------------------------------------------
template <uint32_t BlockTopK, uint32_t TokenTopK, uint32_t Ratio> struct ExpandPlan {
    static constexpr uint32_t kBlockTopK = BlockTopK;
    static constexpr uint32_t kTokenTopK = TokenTopK;
    static constexpr uint32_t kRatio = Ratio;
    static constexpr uint32_t kFinalTopK = TokenTopK + Ratio - 1u;
    static constexpr uint32_t kN =
        (uint64_t(BlockTopK) * uint64_t(Ratio) < uint64_t(TokenTopK))
            ? (BlockTopK * Ratio)
            : TokenTopK;

    static constexpr uint32_t kBlkPad = align_up(BlockTopK > 0u ? BlockTopK : 64u, 64u);
    static constexpr uint32_t kNPad = align_up(kN > 0u ? kN : 64u, 64u);
    static constexpr uint32_t kOutPad = align_up(kFinalTopK > 0u ? kFinalTopK : 64u, 64u);

    static constexpr uint32_t kBlkBytes = align_up(kBlkPad * uint32_t(sizeof(int32_t)), 256u);
    static constexpr uint32_t kNBytes = align_up(kNPad * uint32_t(sizeof(int32_t)), 256u);
    static constexpr uint32_t kOutBytes = align_up(kOutPad * uint32_t(sizeof(int32_t)), 256u);
    static constexpr uint32_t kMaskBytes = align_up(kNPad / 8u, 256u);

    // Bank 0: double-buffered blk inputs, clamped/scaled blk_tmp, precomputed gather/lane tables, masks
    static constexpr uint32_t blk_ub_0 = 0u;
    static constexpr uint32_t blk_ub_1 = blk_ub_0 + kBlkBytes;
    static constexpr uint32_t blk_tmp = blk_ub_1 + kBlkBytes;
    static constexpr uint32_t gather_off = blk_tmp + kBlkBytes;
    static constexpr uint32_t lane_off = gather_off + kNBytes;
    static constexpr uint32_t mask_a = lane_off + kNBytes;
    static constexpr uint32_t mask_b = mask_a + kMaskBytes;
    static constexpr uint32_t bank0_end = mask_b + kMaskBytes;

    // Bank 1: expanded int32 tokens + float cast for vectorized range compare
    static constexpr uint32_t expanded = kUbBankBytes;
    static constexpr uint32_t exp_f = expanded + kNBytes;
    static constexpr uint32_t bank1_end = exp_f + kNBytes;

    // Bank 2: double-buffered outputs + prefilled -1 clamp vector
    static constexpr uint32_t out_ub_0 = 2u * kUbBankBytes;
    static constexpr uint32_t out_ub_1 = out_ub_0 + kOutBytes;
    static constexpr uint32_t neg1_blk = out_ub_1 + kOutBytes;
    static constexpr uint32_t bank2_end = neg1_blk + kBlkBytes;

    static constexpr bool fits() {
        return (kNPad / kFp32VecElems) <= 255u && bank0_end <= kUbBankBytes &&
               bank1_end <= 2u * kUbBankBytes && bank2_end <= kUbBytes;
    }
};

// ---------------------------------------------------------------------------
// 2. Weight-free MQA Indexer Packed Plan (Prefill, 1C2V Mixed)
//    m_rows = 64 for Hq in {4, 8, 16}, double-buffered l1_k[2] / l0b[2] / l0c[2]
// ---------------------------------------------------------------------------
QWEN4_QSA_API inline constexpr uint32_t mqa_packed_q_tile(uint32_t Hq) {
    return (Hq <= 4u) ? 16u : ((Hq <= 8u) ? 8u : 4u);
}

QWEN4_QSA_API inline constexpr uint32_t mqa_packed_ws_core_bytes(uint32_t Hq) {
    const uint32_t m_rows = align_up(mqa_packed_q_tile(Hq) * Hq, 16u);
    return odd_16k_stride(2u * m_rows * 128u * 4u);
}

QWEN4_QSA_DEV inline int64_t mqa_packed_eff_strips(int64_t M, int64_t N, uint32_t q_tile,
                                                   uint32_t cube_cores) {
    const int64_t q_tiles = (M + int64_t(q_tile) - 1) / int64_t(q_tile);
    const int64_t k_tiles = (N + 127) / 128;
    if (q_tiles <= 0 || k_tiles <= 0)
        return 0;
    const int64_t strips = (q_tiles >= int64_t(cube_cores))
                               ? 1
                               : ((int64_t(cube_cores) + q_tiles - 1) / q_tiles);
    return strips < k_tiles ? strips : k_tiles;
}

template <uint32_t Hq, uint32_t Dim> struct MqaPackedPlan {
    static constexpr uint32_t kHq = Hq;
    static constexpr uint32_t kD = Dim;
    static constexpr uint32_t kQTile = mqa_packed_q_tile(Hq);
    static constexpr uint32_t kMRows = align_up(kQTile * Hq, 16u);
    static constexpr uint32_t kKTile = 128u;
    static constexpr uint32_t kDot = 64u;
    static constexpr uint32_t kSlots = 2u;

    // L1: Q [kMRows, kD] BF16 + double-buffered K [2][kKTile, kD] BF16
    static constexpr uint32_t l1_q = 0u;
    static constexpr uint32_t l1_k_0 = align_up(kMRows * kD * 2u, 512u);
    static constexpr uint32_t l1_k_1 = align_up(l1_k_0 + kKTile * kD * 2u, 512u);
    static constexpr uint32_t l1_end = l1_k_1 + kKTile * kD * 2u;

    // L0A: cache entire Q [kMRows, kD] when it fits in 64 KiB (true for D <= 512)
    static constexpr bool kCacheQInL0A = (kMRows * kD * 2u) <= kL0ABytes;
    static constexpr uint32_t l0a_bytes = kCacheQInL0A ? (kMRows * kD * 2u) : (kMRows * kDot * 2u);

    // L0B: double-buffered [kKTile, kDot] BF16 (16 KiB each)
    static constexpr uint32_t l0b_stride = kKTile * kDot * 2u;
    static constexpr uint32_t l0b_0 = 0u;
    static constexpr uint32_t l0b_1 = l0b_stride;
    static constexpr uint32_t l0b_end = 2u * l0b_stride;

    // L0C: double-buffered [kMRows, kKTile] FP32 (<= 32 KiB each)
    static constexpr uint32_t l0c_stride = kMRows * kKTile * 4u;
    static constexpr uint32_t l0c_0 = 0u;
    static constexpr uint32_t l0c_1 = l0c_stride;
    static constexpr uint32_t l0c_end = 2u * l0c_stride;

    // Workspace per AIC core: 2 slots of [kMRows, kKTile] FP32, padded to odd 16 KiB
    static constexpr uint32_t kSlotFloats = kMRows * kKTile;
    static constexpr uint32_t kWsCoreBytes = odd_16k_stride(kSlots * kSlotFloats * 4u);
    static constexpr uint32_t kWsCoreFloats = kWsCoreBytes / 4u;

    // UB per AIV (3-Bank isolated, each subblock owns 64 columns):
    // Bank 0: scores [kMRows, 64] FP32 (<= 16 KiB)
    static constexpr uint32_t ub_scores = 0u;
    static constexpr uint32_t ub_bank0_end = ub_scores + kMRows * 64u * 4u;

    // Bank 1: double-buffered sum [2][kQTile, 64] FP32 (<= 8 KiB)
    static constexpr uint32_t kSumBytes = align_up(kQTile * 64u * 4u, 512u);
    static constexpr uint32_t ub_sum_0 = kUbBankBytes;
    static constexpr uint32_t ub_sum_1 = ub_sum_0 + kSumBytes;
    static constexpr uint32_t ub_bank1_end = ub_sum_1 + kSumBytes;

    // Bank 2: neg_inf tile [kQTile, 64] FP32 (<= 4 KiB) for fast bulk -inf writes
    static constexpr uint32_t ub_neg_inf = 2u * kUbBankBytes;
    static constexpr uint32_t ub_bank2_end = ub_neg_inf + kSumBytes;

    static constexpr bool fits() {
        return l1_end <= kL1UsableBytes && l0a_bytes <= kL0ABytes && l0b_end <= kL0BBytes &&
               l0c_end <= kL0CBytes && ub_bank0_end <= kUbBankBytes &&
               ub_bank1_end <= 2u * kUbBankBytes && ub_bank2_end <= kUbBytes;
    }
};

// ---------------------------------------------------------------------------
// 3. Weight-free MQA Indexer Paged Plan (Decode/Verify, 1C2V Mixed)
//    Grouped query rows (up to 4 verify rows x 4 heads = 16 = kMRows -> 4x less K BW),
//    kKTile up to 512 (4x fewer FFTS+ handshakes), double-buffered l1_k[2]/l0b[2]/l0c[2].
// ---------------------------------------------------------------------------
QWEN4_QSA_API inline constexpr uint32_t mqa_paged_max_group_q(uint32_t Hq) {
    return (Hq <= 4u) ? 4u : ((Hq <= 8u) ? 2u : 1u);
}

QWEN4_QSA_API inline constexpr uint32_t mqa_paged_k_tile(uint32_t Dim, uint32_t PageSize) {
    return (PageSize >= 4u) ? ((Dim <= 128u) ? 512u : 256u) : 128u;
}

QWEN4_QSA_API inline constexpr uint32_t mqa_paged_ws_core_bytes(uint32_t Hq, uint32_t Dim,
                                                                uint32_t PageSize) {
    const uint32_t m_rows = align_up(mqa_paged_max_group_q(Hq) * Hq, 16u);
    const uint32_t k_tile = mqa_paged_k_tile(Dim, PageSize);
    return odd_16k_stride(2u * m_rows * k_tile * 4u);
}

template <uint32_t Hq, uint32_t Dim, uint32_t PageSize> struct MqaPagedPlan {
    static constexpr uint32_t kHq = Hq;
    static constexpr uint32_t kD = Dim;
    static constexpr uint32_t kPageSize = PageSize;
    static constexpr uint32_t kMaxGroupQ = mqa_paged_max_group_q(Hq);
    static constexpr uint32_t kMRows = align_up(kMaxGroupQ * Hq, 16u);
    static constexpr uint32_t kKTile = mqa_paged_k_tile(Dim, PageSize);
    static constexpr uint32_t kDot = (kKTile >= 512u) ? 32u : 64u;
    static constexpr uint32_t kSubCols = kKTile / 2u;
    static constexpr uint32_t kSubReps = kSubCols / kFp32VecElems;
    static constexpr uint32_t kSlots = 2u;
    static constexpr uint32_t kBulkNegInfElems = 4096u; // 16 KiB contiguous -inf burst

    // L1: Q [kMRows, kD] BF16 + double-buffered K [2][kKTile, kD] BF16
    static constexpr uint32_t l1_q = 0u;
    static constexpr uint32_t l1_k_0 = align_up(kMRows * kD * 2u, 512u);
    static constexpr uint32_t l1_k_1 = align_up(l1_k_0 + kKTile * kD * 2u, 512u);
    static constexpr uint32_t l1_end = l1_k_1 + kKTile * kD * 2u;

    // L0A: cache entire Q [kMRows, kD] (4 KiB for D=128)
    static constexpr bool kCacheQInL0A = (kMRows * kD * 2u) <= kL0ABytes;
    static constexpr uint32_t l0a_bytes = kCacheQInL0A ? (kMRows * kD * 2u) : (kMRows * kDot * 2u);

    // L0B: double-buffered [kKTile, kDot] BF16 (<= 32 KiB each)
    static constexpr uint32_t l0b_stride = kKTile * kDot * 2u;
    static constexpr uint32_t l0b_0 = 0u;
    static constexpr uint32_t l0b_1 = l0b_stride;
    static constexpr uint32_t l0b_end = 2u * l0b_stride;

    // L0C: double-buffered [kMRows, kKTile] FP32 (<= 32 KiB each)
    static constexpr uint32_t l0c_stride = kMRows * kKTile * 4u;
    static constexpr uint32_t l0c_0 = 0u;
    static constexpr uint32_t l0c_1 = l0c_stride;
    static constexpr uint32_t l0c_end = 2u * l0c_stride;

    // Workspace per AIC core: 2 slots of [kMRows, kKTile] FP32, padded to odd 16 KiB
    static constexpr uint32_t kSlotFloats = kMRows * kKTile;
    static constexpr uint32_t kWsCoreBytes = odd_16k_stride(kSlots * kSlotFloats * 4u);
    static constexpr uint32_t kWsCoreFloats = kWsCoreBytes / 4u;

    // UB per AIV (3-Bank isolated, each subblock owns kSubCols = kKTile / 2 columns):
    static constexpr uint32_t ub_scores = 0u;
    static constexpr uint32_t ub_bank0_end = ub_scores + kMRows * kSubCols * 4u;

    static constexpr uint32_t kSumBytes = align_up(kMaxGroupQ * kSubCols * 4u, 512u);
    static constexpr uint32_t ub_sum_0 = kUbBankBytes;
    static constexpr uint32_t ub_sum_1 = ub_sum_0 + kSumBytes;
    static constexpr uint32_t ub_bank1_end = ub_sum_1 + kSumBytes;

    static constexpr uint32_t ub_neg_inf_bulk = 2u * kUbBankBytes;
    static constexpr uint32_t ub_bank2_end = ub_neg_inf_bulk + kBulkNegInfElems * 4u;

    static constexpr bool fits() {
        return l1_end <= kL1UsableBytes && l0a_bytes <= kL0ABytes && l0b_end <= kL0BBytes &&
               l0c_end <= kL0CBytes && ub_bank0_end <= kUbBankBytes &&
               ub_bank1_end <= 2u * kUbBankBytes && ub_bank2_end <= kUbBytes &&
               (kD % kDot) == 0u && kWsCoreBytes == mqa_paged_ws_core_bytes(Hq, Dim, PageSize);
    }
};

// ---------------------------------------------------------------------------
// 3b. Fused Weight-free MQA Paged + Online Top-K Plan (Decode/Verify, 1C2V Mixed)
//     Streams K-tiles through AIC -> AIV hardware vbitsort/vmrgsort4 with zero-loss
//     threshold filtering (asc_gt_scalar + vreducev2). Eliminates [M, max_model_len]
//     FP32 logits allocation, -inf suffix blast, and aclnnTopk across up to 1M context.
// ---------------------------------------------------------------------------
QWEN4_QSA_API inline constexpr int64_t mqa_paged_topk_groups(int64_t M, int64_t rpr, uint32_t Hq) {
    if (M <= 0)
        return 0;
    const int64_t eff_rpr = (rpr >= 1 && (M % rpr) == 0) ? rpr : 1;
    const int64_t max_gq = int64_t(mqa_paged_max_group_q(Hq));
    const int64_t gpr = (eff_rpr + max_gq - 1) / max_gq;
    return (M / eff_rpr) * gpr;
}

QWEN4_QSA_API inline constexpr int64_t mqa_paged_topk_max_splits(int64_t M, int64_t rpr,
                                                                 uint32_t Hq, uint32_t cube_cores) {
    const int64_t ng = mqa_paged_topk_groups(M, rpr, Hq);
    if (ng <= 0 || ng >= int64_t(cube_cores))
        return 1;
    return (int64_t(cube_cores) + ng - 1) / ng;
}

QWEN4_QSA_API inline constexpr uint64_t mqa_paged_topk_rank_offset(uint32_t cube_cores,
                                                                   uint32_t Hq, uint32_t Dim,
                                                                   uint32_t PageSize) {
    return uint64_t(cube_cores) * uint64_t(mqa_paged_ws_core_bytes(Hq, Dim, PageSize));
}

QWEN4_QSA_API inline constexpr uint64_t mqa_paged_topk_ws_bytes(uint32_t cube_cores, int64_t M,
                                                                int64_t rpr, uint32_t Hq,
                                                                uint32_t Dim, uint32_t PageSize,
                                                                uint32_t TopK) {
    const uint64_t score_bytes = mqa_paged_topk_rank_offset(cube_cores, Hq, Dim, PageSize);
    const int64_t max_splits = mqa_paged_topk_max_splits(M, rpr, Hq, cube_cores);
    const uint64_t rank_bytes =
        (max_splits > 1)
            ? uint64_t(M) * uint64_t(max_splits) * uint64_t(TopK) * 2ull * sizeof(float)
            : 0ull;
    return score_bytes + rank_bytes;
}


// Packed QSA processes 16 queries of four heads each against 256 contiguous keys.
// GM handoff slots are independent of the two 64 KiB L0C accumulators.
inline constexpr uint32_t kPackedScoreSlots = 3u;
QWEN4_QSA_API inline constexpr uint64_t mqa_packed_topk_ws_bytes(uint32_t cube_cores) {
    return uint64_t(cube_cores) * odd_16k_stride(kPackedScoreSlots * 64u * 256u * sizeof(float));
}

template <uint32_t Hq, uint32_t Dim, uint32_t PageSize, uint32_t TopK, bool Packed = false>
struct MqaPagedTopkPlan {
    static constexpr uint32_t kHq = Hq;
    static constexpr uint32_t kD = Dim;
    static constexpr uint32_t kPageSize = PageSize;
    static constexpr uint32_t kTopK = TopK;
    static constexpr uint32_t kMaxGroupQ = Packed ? 16u : mqa_paged_max_group_q(Hq);
    static constexpr uint32_t kLocalQ = (kMaxGroupQ + 1u) / 2u;
    static constexpr uint32_t kMRows = align_up(kMaxGroupQ * Hq, 16u);
    static constexpr uint32_t kKTile = Packed ? 256u : mqa_paged_k_tile(Dim, PageSize);
    static constexpr uint32_t kDot = (kKTile >= 512u) ? 32u : 64u;
    static constexpr uint32_t kKTileReps = kKTile / kFp32VecElems;
    static constexpr uint32_t kSlots = Packed ? kPackedScoreSlots : 2u;
    static constexpr uint32_t kPairFloats = 2u * TopK;

    // L1 / L0A / L0B / L0C: identical to MqaPagedPlan
    static constexpr uint32_t l1_q = 0u;
    static constexpr uint32_t l1_k_0 = align_up(kMRows * kD * 2u, 512u);
    static constexpr uint32_t l1_k_1 = align_up(l1_k_0 + kKTile * kD * 2u, 512u);
    static constexpr uint32_t l1_end = l1_k_1 + kKTile * kD * 2u;

    static constexpr bool kCacheQInL0A = (kMRows * kD * 2u) <= kL0ABytes;
    static constexpr uint32_t l0a_bytes = kCacheQInL0A ? (kMRows * kD * 2u) : (kMRows * kDot * 2u);

    static constexpr uint32_t l0b_stride = kKTile * kDot * 2u;
    static constexpr uint32_t l0b_0 = 0u;
    static constexpr uint32_t l0b_1 = l0b_stride;
    static constexpr uint32_t l0b_end = 2u * l0b_stride;

    static constexpr uint32_t l0c_stride = kMRows * kKTile * 4u;
    static constexpr uint32_t l0c_0 = 0u;
    static constexpr uint32_t l0c_1 = l0c_stride;
    static constexpr uint32_t l0c_end = 2u * l0c_stride;

    static constexpr uint32_t kSlotFloats = kMRows * kKTile;
    static constexpr uint32_t kWsCoreBytes = odd_16k_stride(kSlots * kSlotFloats * 4u);
    static constexpr uint32_t kWsCoreFloats = kWsCoreBytes / 4u;

    // Each packed AIV stores four consecutive Cube tiles per row, then
    // filters and merges the contiguous scores once. Paged splits are strided.
    static constexpr uint32_t kStageTiles = Packed ? 4u : 1u;
    static constexpr uint32_t kScan = kStageTiles * kKTile;

    // Bank 0: MTE2 scores, IDs, threshold filter scratch, final output.
    // Move packed row sums to bank 1 so staging needs no extra GM space.
    // Keep a contiguous DMA. Offset raw scores from the row sums by one
    // Bank Group for the two in-place additions of heads 2 and 3.
    static constexpr uint32_t ub_scores = Packed ? kVecBlockBytes : 0u;
    static constexpr uint32_t ub_scores_end =
        align_up(ub_scores + kLocalQ * kHq * kKTile * 4u, 512u);
    static constexpr uint32_t ub_sum = Packed ? kUbBankBytes : ub_scores_end;
    static_assert(!Packed || (is_bg(ub_scores, 1) && is_bg(ub_sum, 0) && kKTile % 128u == 0u));
    static constexpr uint32_t ub_sum_end = align_up(ub_sum + kLocalQ * kScan * 4u, 256u);
    static constexpr uint32_t ub_ids = Packed ? ub_scores_end : ub_sum_end;
    static constexpr uint32_t ub_seq = align_up(ub_ids + kScan * 4u, 256u);
    static constexpr uint32_t ub_mask = align_up(ub_seq + kScan * 4u, 256u);
    static constexpr uint32_t kMaskBytes = Packed ? kLocalQ * kScan / 8u : 256u;
    static constexpr uint32_t ub_filt_scores = align_up(ub_mask + kMaskBytes, 256u);
    static constexpr uint32_t ub_filt_ids = align_up(ub_filt_scores + kScan * 4u, 256u);
    static constexpr uint32_t ub_out_ids = align_up(ub_filt_ids + kScan * 4u, 256u);
    static constexpr uint32_t ub_bank0_end = ub_out_ids + TopK * 4u;

    // Bank 1: packed row sums, sort scratch and merge staging.
    static constexpr uint32_t ub_sort0 = Packed ? ub_sum_end : kUbBankBytes;
    static constexpr uint32_t ub_sort1 = align_up(ub_sort0 + 2u * kScan * 4u, 256u);
    static constexpr uint32_t ub_merge = align_up(ub_sort1 + 2u * kScan * 4u, 256u);
    // Packed merges write up to 2*TopK pairs into a spare slot. Swap
    // ownership with the updated row instead of copying the top half back.
    static constexpr uint32_t kRankStride = Packed ? 2u * kPairFloats : kPairFloats;
    static constexpr uint32_t ub_bank1_end =
        ub_merge + 2u * (TopK + (Packed ? TopK : kKTile)) * 4u;

    // Packed places its first rank slot at the end of bank 1, the rest in bank 2.
    static constexpr uint32_t ub_acc = 2u * kUbBankBytes - (Packed ? 4u * kRankStride : 0u);
    static constexpr uint32_t ub_bank2_end = ub_acc + kLocalQ * kRankStride * 4u;

    static constexpr bool fits() {
        return l1_end <= kL1UsableBytes && l0a_bytes <= kL0ABytes && l0b_end <= kL0BBytes &&
               l0c_end <= kL0CBytes && ub_bank0_end <= kUbBankBytes &&
               ub_bank1_end <= ub_acc && ub_bank2_end <= kUbBytes &&
               kScan <= 2048u && (kD % kDot) == 0u && (TopK >= 32u) && ((TopK % 64u) == 0u) &&
               kWsCoreBytes == (Packed ? mqa_packed_topk_ws_bytes(1u)
                                      : mqa_paged_ws_core_bytes(Hq, Dim, PageSize));
    }
};

template <uint32_t TopK> struct MqaPagedTopkMergePlan {
    static constexpr uint32_t kTopK = TopK;
    static constexpr uint32_t kPairFloats = 2u * TopK;
    static constexpr uint32_t kPairBytes = kPairFloats * uint32_t(sizeof(float));

    // Bank 0: double-buffered incoming split ranks + static 0..TopK-1 sequence
    static constexpr uint32_t ub_in_0 = 0u;
    static constexpr uint32_t ub_in_1 = align_up(ub_in_0 + kPairBytes, 256u);
    static constexpr uint32_t ub_seq = align_up(ub_in_1 + kPairBytes, 256u);
    static constexpr uint32_t ub_bank0_end = ub_seq + TopK * uint32_t(sizeof(int32_t));

    // Bank 1: vmrgsort4 output buffer (2 * TopK pairs)
    static constexpr uint32_t ub_merge = kUbBankBytes;
    static constexpr uint32_t ub_bank1_end = ub_merge + 2u * kPairBytes;

    // Bank 2: running top-K accumulator + extracted int32 IDs
    static constexpr uint32_t ub_acc = 2u * kUbBankBytes;
    static constexpr uint32_t ub_out_ids = align_up(ub_acc + kPairBytes, 256u);
    static constexpr uint32_t ub_bank2_end = ub_out_ids + TopK * uint32_t(sizeof(int32_t));

    static constexpr bool fits() {
        return (TopK >= 64u) && ((TopK % 64u) == 0u) && ub_bank0_end <= kUbBankBytes &&
               ub_bank1_end <= 2u * kUbBankBytes && ub_bank2_end <= kUbBytes;
    }
};

// ---------------------------------------------------------------------------
// 4. Flash-Sparse GQA Attention (1C2V, Split-S, fused gate)
// Per head, keep all signed-rank nibbles followed by all FP16 S/2 factors.
// Four consecutive slots cost one 512-byte code DMA and one 128-byte scale DMA.
struct Fp4KV {
    static constexpr uint32_t kDim = 256;
    static constexpr uint32_t kGroup = 16;
    static constexpr uint32_t kCodes = kDim / 2;
    static constexpr uint32_t kScales = kDim / kGroup * sizeof(uint16_t);
    static constexpr uint32_t kBytes = kCodes + kScales;
    static constexpr uint32_t kStoreRows = 16;
    static constexpr uint32_t kGatherOffsets = kStoreRows * kDim / kGroup;
};

// Packed prefill has one slot base per complete block, followed immediately
// by the optional tail base. The final word is the live TOKEN count. Each
// row occupies a whole number of 32-byte blocks, including the -1 padding.
struct PhysicalBlocks {
    static constexpr uint32_t kTop = 512;
    static constexpr uint32_t kTokens = kTop * 4 + 3;
    static constexpr uint32_t kStride = align_up(kTop + 2, 8);
    static constexpr uint32_t kLength = kStride - 1;
};
// ---------------------------------------------------------------------------
QWEN4_QSA_API inline constexpr uint32_t sparse_tile_s(uint32_t Dim) {
    return (Dim <= 256u) ? 256u : 64u;
}

QWEN4_QSA_API inline constexpr uint32_t sparse_ws_core_bytes(uint32_t G, uint32_t Dim) {
    const uint32_t m_rows = align_up(G, 16u);
    const uint32_t tile_s = sparse_tile_s(Dim);
    const uint32_t ws_scores = m_rows * tile_s * 4u;
    const uint32_t ws_probs_off = align_up(ws_scores, 512u);
    const uint32_t ws_pv_off = align_up(ws_probs_off + m_rows * tile_s * 2u, 512u);
    const uint32_t ws_k0_off = align_up(ws_pv_off + m_rows * Dim * 4u, 512u);
    const uint32_t ws_k1_off = align_up(ws_k0_off + tile_s * Dim * 2u, 512u);
    const uint32_t ws_v0_off = align_up(ws_k1_off + tile_s * Dim * 2u, 512u);
    const uint32_t ws_v1_off = align_up(ws_v0_off + tile_s * Dim * 2u, 512u);
    const uint32_t ws_ctrl_off = align_up(ws_v1_off + tile_s * Dim * 2u, 512u);
    return odd_16k_stride(ws_ctrl_off + 512u);
}

QWEN4_QSA_API inline constexpr uint32_t choose_sparse_splits(int64_t M, int64_t H_kv, int64_t S,
                                                             uint32_t cube_cores, uint32_t tile_s) {
    if (M <= 0 || H_kv <= 0 || S <= int64_t(tile_s) * 2)
        return 1u;
    const uint64_t base_tasks = uint64_t(M) * uint64_t(H_kv);
    if (base_tasks >= uint64_t(cube_cores))
        return 1u;
    uint64_t splits = uint64_t(cube_cores) / base_tasks;
    const uint64_t s_tiles = (uint64_t(S) + uint64_t(tile_s) - 1u) / uint64_t(tile_s);
    if (splits > s_tiles)
        splits = s_tiles;
    if (splits > uint64_t(kMaxSparseSplits))
        splits = uint64_t(kMaxSparseSplits);
    return splits >= 2u ? uint32_t(splits) : 1u;
}

QWEN4_QSA_DEV inline uint64_t sparse_split_o_offset(uint32_t cube_cores, uint32_t G, uint32_t Dim) {
    const uint32_t m_rows = (G + 15u) / 16u * 16u;
    const uint32_t tile_s = (Dim <= 256u) ? 256u : 64u;
    const uint32_t ws_probs_off = (m_rows * tile_s * 4u + 511u) / 512u * 512u;
    const uint32_t ws_pv_off = (ws_probs_off + m_rows * tile_s * 2u + 511u) / 512u * 512u;
    const uint32_t ws_k0_off = (ws_pv_off + m_rows * Dim * 4u + 511u) / 512u * 512u;
    const uint32_t ws_k1_off = (ws_k0_off + tile_s * Dim * 2u + 511u) / 512u * 512u;
    const uint32_t ws_v0_off = (ws_k1_off + tile_s * Dim * 2u + 511u) / 512u * 512u;
    const uint32_t ws_v1_off = (ws_v0_off + tile_s * Dim * 2u + 511u) / 512u * 512u;
    const uint32_t ws_ctrl_off = (ws_v1_off + tile_s * Dim * 2u + 511u) / 512u * 512u;
    const uint32_t raw = ws_ctrl_off + 512u;
    const uint32_t blocks = (raw + 16383u) / 16384u;
    const uint32_t ws_core = ((blocks & 1u) ? blocks : (blocks + 1u)) * 16384u;
    const uint64_t core_bytes = uint64_t(cube_cores) * uint64_t(ws_core);
    return (core_bytes + 511ull) & ~511ull;
}

QWEN4_QSA_DEV inline uint64_t sparse_split_ml_offset(uint32_t cube_cores, uint32_t G, uint32_t Dim,
                                                     uint64_t total_splits) {
    const uint64_t o_off = sparse_split_o_offset(cube_cores, G, Dim);
    const uint64_t o_bytes = total_splits * uint64_t(G) * uint64_t(Dim) * 4ull;
    return (o_off + o_bytes + 511ull) & ~511ull;
}

#if !defined(__NPU_DEVICE__)
inline uint64_t sparse_needed_ws_bytes(uint32_t cube_cores, int64_t M, int64_t H_kv, int64_t S,
                                       uint32_t G, uint32_t Dim) {
    const uint32_t tile_s = sparse_tile_s(Dim);
    const uint32_t num_splits = choose_sparse_splits(M, H_kv, S, cube_cores, tile_s);
    if (num_splits <= 1u)
        return uint64_t(cube_cores) * uint64_t(sparse_ws_core_bytes(G, Dim));
    const uint64_t total_splits = uint64_t(M) * uint64_t(H_kv) * uint64_t(num_splits);
    const uint64_t ml_off = sparse_split_ml_offset(cube_cores, G, Dim, total_splits);
    return ml_off + total_splits * uint64_t(kSparseMlStrideFloats) * 4ull;
}
#endif

template <uint32_t GroupHeads, uint32_t Dim> struct SparseAttnPlan {
    static constexpr uint32_t kG = GroupHeads;
    static constexpr uint32_t kD = Dim;
    static constexpr uint32_t kMRows = align_up(GroupHeads, 16u);
    static constexpr uint32_t kTileS = sparse_tile_s(Dim);
    static constexpr uint32_t kDot = 64u;
    static constexpr uint32_t kSReps = kTileS / kFp32VecElems;
    static constexpr uint32_t kBatch = 16u;
    static constexpr uint32_t kSlotBytes = kBatch * kTileS * 4u;
    static constexpr uint32_t kGatherRows = kTileS / 4u;
    static constexpr uint32_t kGatherBytes = kGatherRows * Dim * 2u;
    static constexpr uint32_t kHalf0 = (GroupHeads + 1u) / 2u;
    static constexpr uint32_t kHalf1 = GroupHeads - kHalf0;
    static constexpr uint32_t kMaxLocalH = kHalf0;

    // Cube input panels, each reusable after the last L1-to-L0 transfer.
    static constexpr uint32_t l1_q = 0u;
    static constexpr uint32_t l1_k = align_up(kMRows * kD * 2u, 512u);
    static constexpr uint32_t l1_v = align_up(l1_k + kTileS * kD * 2u, 512u);
    static constexpr uint32_t l1_p = align_up(l1_v + kTileS * kD * 2u, 512u);
    static constexpr uint32_t l1_end = l1_p + kMRows * kTileS * 2u;

    // L0A: Q permanently resident [kMRows, kD], P at offset l0a_p [kMRows, kTileS]
    static constexpr uint32_t l0a_q = 0u;
    static constexpr uint32_t l0a_p = align_up(kMRows * kD * 2u, 512u);
    static constexpr uint32_t l0a_end = l0a_p + kMRows * kTileS * 2u;

    // L0B: double-buffered [kTileS, kDot] BF16 (32 KiB each for kTileS=256)
    static constexpr uint32_t l0b_stride = align_up(kTileS * kDot * 2u, 512u);
    static constexpr uint32_t l0b_0 = 0u;
    static constexpr uint32_t l0b_1 = l0b_stride;
    static constexpr uint32_t l0b_end = 2u * l0b_stride;

    // L0C: scores [kMRows, kTileS] FP32 (16 KiB), PV [kMRows, kD] FP32 (16 KiB)
    static constexpr uint32_t l0c_s = 0u;
    static constexpr uint32_t l0c_pv = align_up(kMRows * kTileS * 4u, 512u);
    static constexpr uint32_t l0c_end = l0c_pv + kMRows * kD * 4u;

    // Preserve the host's per-core allocation and the offsets of both K/V pairs.
    static constexpr uint32_t kScoreBytes = align_up(kMRows * kTileS * 4u, 512u);
    static constexpr uint32_t kProbBytes = align_up(kMRows * kTileS * 2u, 512u);
    static constexpr uint32_t kPvBytes = align_up(kMRows * kD * 4u, 512u);
    static constexpr uint32_t ws_k0_off = kScoreBytes + kProbBytes + kPvBytes;
    static constexpr uint32_t ws_k1_off = align_up(ws_k0_off + kTileS * kD * 2u, 512u);
    static constexpr uint32_t ws_v0_off = align_up(ws_k1_off + kTileS * kD * 2u, 512u);
    static constexpr uint32_t ws_v1_off = align_up(ws_v0_off + kTileS * kD * 2u, 512u);
    static constexpr uint32_t ws_ctrl_off = align_up(ws_v1_off + kTileS * kD * 2u, 512u);
    static constexpr uint32_t ws_raw_bytes = ws_ctrl_off + 512u;
    static constexpr uint32_t kWsCoreBytes = odd_16k_stride(ws_raw_bytes);

    // For small groups both generations fit in the original padded buffers.
    // For wider groups FIX returns scores in the consumed K panel and PV in V.
    // Place the boundary between the two AIVs' heads exactly at the middle
    // of each panel, so neither AIV can overwrite a result owned by its peer.
    // Probabilities use the original score space. Strides count tensor elements.
    static constexpr bool kWideGroup = 2u * kG > kMRows;
    static constexpr uint32_t kHalfPanelBytes = kTileS * kD;
    static constexpr uint32_t ws_scores_off =
        kWideGroup ? ws_k0_off + kHalfPanelBytes - kHalf0 * kTileS * 4u : 0u;
    static constexpr uint32_t ws_probs_off = kWideGroup ? 0u : kScoreBytes;
    static constexpr uint32_t ws_pv_off =
        kWideGroup ? ws_v0_off + kHalfPanelBytes - kHalf0 * kD * 4u : kScoreBytes + kProbBytes;
    static constexpr uint32_t kScoreStride = kWideGroup ? kHalfPanelBytes / 2u : kG * kTileS;
    static constexpr uint32_t kProbStride = kG * kTileS;
    static constexpr uint32_t kPvStride = kWideGroup ? kHalfPanelBytes / 2u : kG * kD;
    static constexpr uint32_t kVStride = kTileS * kD;
    static_assert(!kWideGroup || (kMaxLocalH * kTileS * 4u <= kHalfPanelBytes &&
                                  kMaxLocalH * kD * 4u <= kHalfPanelBytes &&
                                  2u * kProbStride * 2u <= kScoreBytes));
    // Rounding up the base can consume at most 511 bytes of stride padding.
    // Even the last core ends before the unshifted Split-S output region.
    static_assert(ws_raw_bytes + 511u <= kWsCoreBytes);

    // UB bank 0 holds scores, probabilities, packed validity, control and one gather buffer.
    static constexpr uint32_t ub_scores = 0u;
    static constexpr uint32_t ub_p_f32 = align_up(ub_scores + kMaxLocalH * kTileS * 4u, 256u);
    static constexpr uint32_t ub_p_bf16 = align_up(ub_p_f32 + kMaxLocalH * kTileS * 4u, 256u);
    static constexpr uint32_t ub_o_bf16 = align_up(ub_p_bf16 + kMaxLocalH * kTileS * 2u, 256u);
    static constexpr uint32_t ub_gate_bf16 = align_up(ub_o_bf16 + kMaxLocalH * kD * 2u, 256u);
    static constexpr uint32_t ub_mask = align_up(ub_gate_bf16 + kMaxLocalH * kD * 2u, 256u);
    static constexpr uint32_t ub_stat = align_up(ub_mask + kBatch * kTileS / 8u, 256u);
    static constexpr uint32_t ub_ones = ub_stat + 256u;
    static constexpr uint32_t ub_ctrl = ub_ones + 256u;
    static constexpr uint32_t ub_gather_0 = align_up(ub_ctrl + 256u, 512u);
    static constexpr uint32_t ub_bank0_end = ub_gather_0 + kGatherBytes;

    // Bank 1 (BG0): o_acc [kMaxLocalH, kD] FP32, ml_out, gate_f32, gather_1 (disjoint bank from gather_0!)
    static constexpr uint32_t ub_o_acc = kUbBankBytes;
    static constexpr uint32_t ub_ml_out = align_up(ub_o_acc + kMaxLocalH * kD * 4u, 256u);
    static constexpr uint32_t ub_gate_f32 = align_up(ub_ml_out + 256u, 512u);
    static constexpr uint32_t ub_gather_1 = align_up(ub_gate_f32 + kMaxLocalH * kD * 4u, 512u);
    static constexpr uint32_t ub_bank1_end = ub_gather_1 + kGatherBytes;

    // Bank 2 holds PV, the gate and a batch of slot indices with conversion scratch.
    static constexpr uint32_t ub_o_tile = 2u * kUbBankBytes + 256u;
    static constexpr uint32_t ub_gate_tmp = align_up(ub_o_tile + kMaxLocalH * kD * 4u, 512u) + 256u;
    static constexpr uint32_t ub_slots = align_up(ub_gate_tmp + kMaxLocalH * kD * 4u, 512u);
    static constexpr uint32_t ub_slots_f = ub_slots + kSlotBytes;
    static constexpr uint32_t ub_bank2_end = ub_slots_f + kSlotBytes;

    static constexpr bool fits() {
        return l1_end <= kL1UsableBytes && l0a_end <= kL0ABytes && l0b_end <= kL0BBytes &&
               l0c_end <= kL0CBytes && ub_bank0_end <= kUbBankBytes &&
               ub_bank1_end <= 2u * kUbBankBytes && ub_bank2_end <= kUbBytes &&
               kWsCoreBytes == sparse_ws_core_bytes(kG, kD);
    }
};

// ---------------------------------------------------------------------------
// 5. Flash-Sparse Split-S Merge Plan (AIV-only, online LSE reduction + optional fused gate)
// ---------------------------------------------------------------------------
template <uint32_t GroupHeads, uint32_t Dim> struct SparseMergePlan {
    static constexpr uint32_t kG = GroupHeads;
    static constexpr uint32_t kD = Dim;
    static constexpr uint32_t kHalf0 = (GroupHeads + 1u) / 2u;
    static constexpr uint32_t kMaxSplits = kMaxSparseSplits;
    static constexpr uint32_t kRowF32Bytes = align_up(Dim * 4u, 256u);
    static constexpr uint32_t kRowBf16Bytes = align_up(Dim * 2u, 256u);
    static constexpr uint32_t kRawBatch = 32768u / kRowF32Bytes;
    static constexpr uint32_t kBatchSplits =
        kRawBatch > kMaxSplits ? kMaxSplits : (kRawBatch > 0u ? kRawBatch : 1u);

    // Bank 0 (BG0): batched partial O inputs + ml_part + softmax stats + zero row + gate_bf16
    static constexpr uint32_t ub_o_batch = 0u;
    static constexpr uint32_t ub_ml = align_up(ub_o_batch + kBatchSplits * kRowF32Bytes, 256u);
    static constexpr uint32_t ub_diff = ub_ml + kMaxSplits * kSparseMlStrideFloats * 4u;
    static constexpr uint32_t ub_w = ub_diff + 256u;
    static constexpr uint32_t ub_stat = ub_w + 256u;
    static constexpr uint32_t ub_ones = ub_stat + 256u;
    static constexpr uint32_t ub_zero_bf16 = ub_ones + 256u;
    static constexpr uint32_t ub_gate_bf16 = ub_zero_bf16 + kRowBf16Bytes;
    static constexpr uint32_t ub_bank0_end = ub_gate_bf16 + kRowBf16Bytes;

    // Bank 1 (BG1): FP32 accumulator + gate_f32 (zero bank/BG conflict with ub_o_batch!)
    static constexpr uint32_t ub_o_acc = kUbBankBytes + 256u;
    static constexpr uint32_t ub_gate_f32 = align_up(ub_o_acc + kRowF32Bytes, 512u);
    static constexpr uint32_t ub_bank1_end = ub_gate_f32 + kRowF32Bytes;

    // Bank 2: double-buffered BF16 output row + gate_tmp (BG1)
    static constexpr uint32_t ub_out_bf16_0 = 2u * kUbBankBytes;
    static constexpr uint32_t ub_out_bf16_1 = ub_out_bf16_0 + kRowBf16Bytes;
    static constexpr uint32_t ub_gate_tmp = align_up(ub_out_bf16_1 + kRowBf16Bytes, 512u) + 256u;
    static constexpr uint32_t ub_bank2_end = ub_gate_tmp + kRowF32Bytes;

    static constexpr bool fits() {
        return ub_bank0_end <= kUbBankBytes && ub_bank1_end <= 2u * kUbBankBytes &&
               ub_bank2_end <= kUbBytes;
    }
};

// ---------------------------------------------------------------------------
// 6. Compressed-KV FP4 (E4M3FN block-16 + E2M1) Fake Quant Plan (AIV-only)
//    3-Bank isolated, BG0 x BG1 paired dual-source operands, double-buffered DMA.
// ---------------------------------------------------------------------------
struct Fp4FakeQuantPlan {
    static constexpr uint32_t kBlockElems = 16u;
    static constexpr uint32_t kTileBlocks = 256u; // 4096 elems = 8 KiB BF16 = 16 KiB FP32
    static constexpr uint32_t kTileElems = kTileBlocks * kBlockElems;
    static constexpr uint32_t kBf16Bytes = kTileElems * uint32_t(sizeof(uint16_t)); // 8 KiB
    static constexpr uint32_t kF32Bytes = kTileElems * uint32_t(sizeof(float));     // 16 KiB
    static constexpr uint32_t kRedBytes = (kTileElems / 8u) * uint32_t(sizeof(float)); // 2 KiB
    static constexpr uint32_t kScDupBytes = (kTileBlocks * 2u) * uint32_t(sizeof(float)); // 2 KiB

    // Bank 0: double-buffered BF16 input, buf_a0 (BG0), buf_a1 (BG1), reduce & scale scratch
    static constexpr uint32_t ub_x_bf_0 = 0u;
    static constexpr uint32_t ub_x_bf_1 = ub_x_bf_0 + kBf16Bytes;
    static constexpr uint32_t ub_buf_a0 = ub_x_bf_1 + kBf16Bytes;          // 0x04000, BG0
    static constexpr uint32_t ub_buf_a1 = ub_buf_a0 + kF32Bytes + 256u;    // 0x08100, BG1
    static constexpr uint32_t ub_red = align_up(ub_buf_a1 + kF32Bytes, 256u);
    static constexpr uint32_t ub_sc_dup = ub_red + kRedBytes;
    static constexpr uint32_t bank0_end = ub_sc_dup + kScDupBytes;

    // Bank 1: buf_b0 (BG0: x_f / s2 / q2 / deq) and buf_b1 (BG1: s0 / q0)
    static constexpr uint32_t ub_buf_b0 = kUbBankBytes;                    // 0x10000, BG0
    static constexpr uint32_t ub_buf_b1 = ub_buf_b0 + kF32Bytes + 256u;    // 0x14100, BG1
    static constexpr uint32_t bank1_end = ub_buf_b1 + kF32Bytes;

    // Bank 2: double-buffered BF16 output, buf_c0 (BG0: abs_f / r1 / tmp_i2), scale_exp (BG1)
    static constexpr uint32_t ub_out_bf_0 = 2u * kUbBankBytes;             // 0x20000, BG0
    static constexpr uint32_t ub_out_bf_1 = ub_out_bf_0 + kBf16Bytes;      // 0x22000, BG0
    static constexpr uint32_t ub_buf_c0 = ub_out_bf_1 + kBf16Bytes;        // 0x24000, BG0
    static constexpr uint32_t ub_scale_exp = ub_buf_c0 + kF32Bytes + 256u; // 0x28100, BG1
    static constexpr uint32_t bank2_end = ub_scale_exp + kF32Bytes;

    static constexpr bool fits() {
        return in_bank(ub_x_bf_0, kBf16Bytes, 0u) && in_bank(ub_x_bf_1, kBf16Bytes, 0u) &&
               in_bank(ub_buf_a0, kF32Bytes, 0u) && in_bank(ub_buf_a1, kF32Bytes, 0u) &&
               bank0_end <= kUbBankBytes && in_bank(ub_buf_b0, kF32Bytes, 1u) &&
               in_bank(ub_buf_b1, kF32Bytes, 1u) && bank1_end <= 2u * kUbBankBytes &&
               in_bank(ub_out_bf_0, kBf16Bytes, 2u) && in_bank(ub_out_bf_1, kBf16Bytes, 2u) &&
               in_bank(ub_buf_c0, kF32Bytes, 2u) && in_bank(ub_scale_exp, kF32Bytes, 2u) &&
               bank2_end <= kUbBytes && is_bg(ub_buf_a0, 0u) && is_bg(ub_buf_a1, 1u) &&
               is_bg(ub_buf_b0, 0u) && is_bg(ub_buf_b1, 1u) && is_bg(ub_buf_c0, 0u) &&
               is_bg(ub_scale_exp, 1u);
    }
};

// ---------------------------------------------------------------------------
// 7. Logical-to-Physical Slot Mapping Plan (AIV-only, 3-Bank UB-Cached Paged Gather)
// ---------------------------------------------------------------------------
struct LogicalToPhysicalPlan {
    static constexpr uint32_t kTileS = 1024u;
    static constexpr uint32_t kTileReps = kTileS / kFp32VecElems; // 16
    static constexpr uint32_t kTileBytes = kTileS * uint32_t(sizeof(int32_t)); // 4096 B
    static constexpr uint32_t kHalfCachedPages = 8192u;  // 32 KiB per bank (< 32 KiB gather offset)
    static constexpr uint32_t kMaxCachedPages = 16384u;  // 64 KiB across 2 banks -> 1M ctx @ ps=64
    static constexpr uint32_t kHalfPageBytes = kHalfCachedPages * uint32_t(sizeof(int32_t));
    static constexpr uint32_t kPageLoadChunk = 512u; // 512 x 32B = 16 KiB staging
    static constexpr uint32_t kStageBytes = kPageLoadChunk * kDmaBlockBytes;
    static constexpr uint32_t kStride8OffBytes = kPageLoadChunk * uint32_t(sizeof(uint32_t));
    static constexpr uint32_t kMaskBytes = 256u;

    // Bank 0: double-buffered logical inputs, vector temporaries, page-load staging
    static constexpr uint32_t ub_in_0 = 0u;
    static constexpr uint32_t ub_in_1 = ub_in_0 + kTileBytes;
    static constexpr uint32_t ub_clamped = ub_in_1 + kTileBytes;
    static constexpr uint32_t ub_safe = ub_clamped + kTileBytes;
    static constexpr uint32_t ub_page = ub_safe + kTileBytes;
    static constexpr uint32_t ub_off = ub_page + kTileBytes;
    static constexpr uint32_t ub_f = ub_off + kTileBytes;
    static constexpr uint32_t ub_neg1 = ub_f + kTileBytes;
    static constexpr uint32_t ub_zero = ub_neg1 + kTileBytes;
    static constexpr uint32_t stride8_off = ub_zero + kTileBytes;
    static constexpr uint32_t mask_a = stride8_off + kStride8OffBytes;
    static constexpr uint32_t mask_b = mask_a + kMaskBytes;
    static constexpr uint32_t ub_stage = mask_b + kMaskBytes;
    static constexpr uint32_t bank0_end = ub_stage + kStageBytes;

    // Bank 1: double-buffered outputs + hi-half page cache [8192..16383] + hi-gather scratch
    static constexpr uint32_t ub_out_0 = kUbBankBytes;
    static constexpr uint32_t ub_out_1 = ub_out_0 + kTileBytes;
    static constexpr uint32_t ub_hi_page = ub_out_1 + kTileBytes;
    static constexpr uint32_t ub_hi_tmp = ub_hi_page + kTileBytes;
    static constexpr uint32_t ub_page_base_hi = ub_hi_tmp + kTileBytes;
    static constexpr uint32_t bank1_end = ub_page_base_hi + kHalfPageBytes;

    // Bank 2: lo-half UB-cached page-base table [0..8191]
    static constexpr uint32_t ub_page_base_lo = 2u * kUbBankBytes;
    static constexpr uint32_t bank2_end = ub_page_base_lo + kHalfPageBytes;

    static constexpr bool fits() {
        return bank0_end <= kUbBankBytes && bank1_end <= 2u * kUbBankBytes &&
               bank2_end <= kUbBytes && (kTileBytes % kDmaBlockBytes) == 0u && kTileReps <= 255u;
    }
};

// ---------------------------------------------------------------------------
// 7b. Fused Expand-Blocks + Logical-to-Physical Plan (AIV-only, 3-Bank UB-Cached, 1M-ready)
// ---------------------------------------------------------------------------
template <uint32_t BlockTopK, uint32_t TokenTopK, uint32_t Ratio> struct ExpandToPhysicalPlan {
    static constexpr uint32_t kBlockTopK = BlockTopK;
    static constexpr uint32_t kTokenTopK = TokenTopK;
    static constexpr uint32_t kRatio = Ratio;
    static constexpr uint32_t kFinalTopK = TokenTopK + Ratio - 1u;
    static constexpr uint32_t kN =
        (uint64_t(BlockTopK) * uint64_t(Ratio) < uint64_t(TokenTopK))
            ? (BlockTopK * Ratio)
            : TokenTopK;

    static constexpr uint32_t kBlkPad = align_up(BlockTopK > 0u ? BlockTopK : 64u, 64u);
    static constexpr uint32_t kNPad = align_up(kN > 0u ? kN : 64u, 64u);
    static constexpr uint32_t kOutPad = align_up(kFinalTopK > 0u ? kFinalTopK : 64u, 64u);

    static constexpr uint32_t kBlkBytes = align_up(kBlkPad * uint32_t(sizeof(int32_t)), 256u);
    static constexpr uint32_t kNBytes = align_up(kNPad * uint32_t(sizeof(int32_t)), 256u);
    static constexpr uint32_t kOutBytes = align_up(kOutPad * uint32_t(sizeof(int32_t)), 256u);
    static constexpr uint32_t kMaskBytes = align_up(kNPad / 8u, 256u);

    static constexpr uint32_t kHalfCachedPages = 8192u;  // 32 KiB per bank (< 32 KiB gather offset)
    static constexpr uint32_t kMaxCachedPages = 16384u;  // 64 KiB across 2 banks -> 1M ctx @ ps=64
    static constexpr uint32_t kHalfPageBytes = kHalfCachedPages * uint32_t(sizeof(int32_t));
    static constexpr uint32_t kPageLoadChunk = 512u; // 512 x 32B = 16 KiB
    static constexpr uint32_t kStageBytes = kPageLoadChunk * kDmaBlockBytes;
    static constexpr uint32_t kStride8OffBytes = kPageLoadChunk * uint32_t(sizeof(uint32_t));

    // Bank 0: double-buffered blk inputs, block-level temps, static tables, masks, page staging
    static constexpr uint32_t blk_ub_0 = 0u;
    static constexpr uint32_t blk_ub_1 = blk_ub_0 + kBlkBytes;
    static constexpr uint32_t blk_tmp = blk_ub_1 + kBlkBytes;
    static constexpr uint32_t blk_phys = blk_tmp + kBlkBytes;
    static constexpr uint32_t blk_tmp2 = blk_phys + kBlkBytes;
    static constexpr uint32_t blk_hi_idx = blk_tmp2 + kBlkBytes;
    static constexpr uint32_t blk_hi_val = blk_hi_idx + kBlkBytes;
    static constexpr uint32_t gather_off = blk_hi_val + kBlkBytes;
    static constexpr uint32_t lane_off = gather_off + kNBytes;
    static constexpr uint32_t stride8_off = lane_off + kNBytes;
    static constexpr uint32_t mask_a = stride8_off + kStride8OffBytes;
    static constexpr uint32_t mask_b = mask_a + kMaskBytes;
    static constexpr uint32_t neg1_blk = mask_b + kMaskBytes;
    static constexpr uint32_t zero_blk = neg1_blk + kBlkBytes;
    static constexpr uint32_t ub_stage = zero_blk + kBlkBytes;
    static constexpr uint32_t bank0_end = ub_stage + kStageBytes;

    // Bank 1: expanded logical/physical tokens, float compare scratch, hi-half page cache [8192..16383]
    static constexpr uint32_t expanded_log = kUbBankBytes;
    static constexpr uint32_t expanded_phys = expanded_log + kNBytes;
    static constexpr uint32_t exp_f = expanded_phys + kNBytes;
    static constexpr uint32_t ub_page_base_hi = exp_f + kNBytes;
    static constexpr uint32_t bank1_end = ub_page_base_hi + kHalfPageBytes;

    // Bank 2: lo-half UB-cached page-base table [0..8191] + double-buffered outputs
    static constexpr uint32_t ub_page_base_lo = 2u * kUbBankBytes;
    static constexpr uint32_t out_ub_0 = ub_page_base_lo + kHalfPageBytes;
    static constexpr uint32_t out_ub_1 = out_ub_0 + kOutBytes;
    static constexpr uint32_t bank2_end = out_ub_1 + kOutBytes;

    static constexpr bool fits() {
        return (kNPad / kFp32VecElems) <= 255u && bank0_end <= kUbBankBytes &&
               bank1_end <= 2u * kUbBankBytes && bank2_end <= kUbBytes;
    }
};

// ---------------------------------------------------------------------------
// 8. Graph Replay Metadata Builder Plan (AIV-only, 3-Bank Strided-DMA Vectorized)
// ---------------------------------------------------------------------------
struct GraphMetadataPlan {
    static constexpr uint32_t kRowTile = 256u;
    static constexpr uint32_t kPageTile = 256u;
    static constexpr uint32_t kChunkPages = 512u; // 2D strided DMA chunk (16 KiB stage -> 2 KiB pt)
    static constexpr uint32_t kMaxMode2Reqs = 4096u;
    static constexpr uint32_t kRingElems = 2048u; // >= 256 * 8 int32s
    static constexpr uint32_t kRowI32Bytes = kRowTile * uint32_t(sizeof(int32_t));    // 1024 B
    static constexpr uint32_t kRowI64Bytes = kRowTile * uint32_t(sizeof(int64_t));    // 2048 B
    static constexpr uint32_t kRingBytes = kRingElems * uint32_t(sizeof(int32_t));    // 8192 B
    static constexpr uint32_t kChunkBytes = kChunkPages * uint32_t(sizeof(int32_t));  // 2048 B
    static constexpr uint32_t kStageBytes = kChunkPages * kDmaBlockBytes;             // 16384 B

    // Bank 0: core-0 per-row staging + vectorized page-table staging & static gather tables
    static constexpr uint32_t ub_row_seq = 0u;
    static constexpr uint32_t ub_row_req = ub_row_seq + kRowI32Bytes;
    static constexpr uint32_t ub_row_pre = ub_row_req + kRowI32Bytes;
    static constexpr uint32_t ub_cmp_len = ub_row_pre + kRowI32Bytes;
    static constexpr uint32_t ub_wloc = ub_cmp_len + kRowI32Bytes;
    static constexpr uint32_t ub_lpos = ub_wloc + kRowI32Bytes;
    static constexpr uint32_t ub_sslot = ub_lpos + kRowI32Bytes;
    static constexpr uint32_t ub_rloc = ub_sslot + kRowI64Bytes;
    static constexpr uint32_t ub_ext_off = ub_rloc + kRingBytes;
    static constexpr uint32_t ub_stride8_off =
        align_up(ub_ext_off + (kMaxMode2Reqs + 1u) * uint32_t(sizeof(int32_t)), 256u);
    static constexpr uint32_t ub_zero = align_up(ub_stride8_off + kChunkBytes, 256u);
    static constexpr uint32_t ub_stage = align_up(ub_zero + kChunkBytes, 256u);
    static constexpr uint32_t bank0_end = ub_stage + kStageBytes;

    // Bank 1: double-buffered page-table output chunks + gather temp
    static constexpr uint32_t ub_pt_0 = kUbBankBytes;
    static constexpr uint32_t ub_pt_1 = ub_pt_0 + kChunkBytes;
    static constexpr uint32_t ub_pt_tmp = ub_pt_1 + kChunkBytes;
    static constexpr uint32_t bank1_end = ub_pt_tmp + kChunkBytes;

    static constexpr bool fits() {
        return bank0_end <= kUbBankBytes && bank1_end <= 2u * kUbBankBytes &&
               (kRowI32Bytes % kDmaBlockBytes) == 0u && (kChunkBytes % kDmaBlockBytes) == 0u;
    }
};

// ---------------------------------------------------------------------------
// 9. Compressed-Key Gather Plan (AIV-only, 3-Bank Run-Coalesced Ping-Pong DMA)
// ---------------------------------------------------------------------------
struct GatherCompressedKeysPlan {
    static constexpr uint32_t kMaxTileB = 64u;
    static constexpr uint32_t kMaxBufBytes = 32768u;
    static constexpr uint32_t kMaxTokElems = 4096u;
    static constexpr uint32_t kMaxCachedCu = 4096u;

    // Bank 0: token_slot_table DMA staging + cached cu_blocks
    static constexpr uint32_t ub_tok = 0u;
    static constexpr uint32_t ub_cu = ub_tok + kMaxTokElems * uint32_t(sizeof(int32_t));
    static constexpr uint32_t bank0_end = ub_cu + kMaxCachedCu * uint32_t(sizeof(int32_t));

    // Bank 1 & Bank 2: double-buffered output key tiles (32 KiB each)
    static constexpr uint32_t ub_data_0 = kUbBankBytes;
    static constexpr uint32_t bank1_end = ub_data_0 + kMaxBufBytes;
    static constexpr uint32_t ub_data_1 = 2u * kUbBankBytes;
    static constexpr uint32_t bank2_end = ub_data_1 + kMaxBufBytes;

    static constexpr bool fits() {
        return bank0_end <= kUbBankBytes && bank1_end <= 2u * kUbBankBytes && bank2_end <= kUbBytes;
    }
};

// ---------------------------------------------------------------------------
// 10. Fused QSA Indexer Prep Plan (AIV-only, 3-Bank Isolated)
//     Supports qsa_index_q_norm_rope_store (mode 0) & qsa_index_k_compress_store (mode 1)
//     for Dim in {64, 128, 256}, Hq_pad <= 16, compress_ratio <= 16.
// ---------------------------------------------------------------------------
template <uint32_t Dim> struct IndexerPrepPlan {
    static constexpr uint32_t kD = Dim;
    static constexpr uint32_t kDReps = Dim / kFp32VecElems;
    static constexpr uint32_t kMaxHeads = 16u;
    static constexpr uint32_t kMaxRatio = 16u;
    static constexpr uint32_t kF32RowBytes = Dim * uint32_t(sizeof(float));
    static constexpr uint32_t kBf16RowBytes = Dim * uint32_t(sizeof(uint16_t));
    static constexpr uint32_t kInSlotBytes = align_up((kMaxHeads + 1u) * kBf16RowBytes, 256u);
    static constexpr uint32_t kOutSlotBytes = align_up(kMaxHeads * kBf16RowBytes, 256u);
    static constexpr uint32_t kF32BufBytes = align_up(kMaxHeads * kF32RowBytes, 256u);
    static constexpr uint32_t kHalfBufBytes = align_up((Dim / 2u) * uint32_t(sizeof(float)), 256u);
    static constexpr uint32_t kCs3Bytes = align_up(3u * kF32RowBytes, 256u);

    // Bank 0: double-buffered BF16 inputs, weight+1, MRoPE tables/cache, stat/pos scratch
    static constexpr uint32_t ub_in_0 = 0u;
    static constexpr uint32_t ub_in_1 = ub_in_0 + kInSlotBytes;
    static constexpr uint32_t ub_w_plus1 = ub_in_1 + kInSlotBytes;
    static constexpr uint32_t ub_w_bf16 = ub_w_plus1 + kF32RowBytes;
    static constexpr uint32_t ub_axis_map = align_up(ub_w_bf16 + kBf16RowBytes, 256u);
    static constexpr uint32_t ub_cs_raw = ub_axis_map + 512u;
    static constexpr uint32_t ub_cos_off = ub_cs_raw + kCs3Bytes;
    static constexpr uint32_t ub_sin_off = ub_cos_off + 512u;
    static constexpr uint32_t ub_even_off = ub_sin_off + 512u;
    static constexpr uint32_t ub_odd_off = ub_even_off + 512u;
    static constexpr uint32_t ub_cos = ub_odd_off + 512u;
    static constexpr uint32_t ub_sin = ub_cos + kHalfBufBytes;
    static constexpr uint32_t ub_cs_bf16 = ub_sin + kHalfBufBytes;
    static constexpr uint32_t ub_pos_0 = align_up(ub_cs_bf16 + kF32RowBytes, 256u);
    static constexpr uint32_t ub_pos_1 = ub_pos_0 + 256u;
    static constexpr uint32_t ub_ones = ub_pos_1 + 256u;
    static constexpr uint32_t ub_stat = ub_ones + 256u;
    static constexpr uint32_t bank0_end = ub_stat + 512u;

    // Bank 1: FP32 compute buffers + RoPE vector temporaries
    static constexpr uint32_t ub_x_f32 = kUbBankBytes;
    static constexpr uint32_t ub_tmp_f32 = ub_x_f32 + kF32BufBytes;
    static constexpr uint32_t ub_rope_a = ub_tmp_f32 + kF32BufBytes;
    static constexpr uint32_t ub_rope_b = ub_rope_a + kHalfBufBytes;
    static constexpr uint32_t ub_rope_c = ub_rope_b + kHalfBufBytes;
    static constexpr uint32_t ub_rope_d = ub_rope_c + kHalfBufBytes;
    static constexpr uint32_t bank1_end = ub_rope_d + kHalfBufBytes;

    // Bank 2: double-buffered BF16 outputs + prefilled zero rows for padded heads
    static constexpr uint32_t ub_out_0 = 2u * kUbBankBytes;
    static constexpr uint32_t ub_out_1 = ub_out_0 + kOutSlotBytes;
    static constexpr uint32_t ub_zero_bf16 = ub_out_1 + kOutSlotBytes;
    static constexpr uint32_t bank2_end = ub_zero_bf16 + kOutSlotBytes;

    static constexpr bool fits() {
        return (Dim == 64u || Dim == 128u || Dim == 256u) && bank0_end <= kUbBankBytes &&
               bank1_end <= 2u * kUbBankBytes && bank2_end <= kUbBytes &&
               (kMaxHeads * kDReps) <= 255u;
    }
};

} // namespace qwen4_qsa
