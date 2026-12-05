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
//    L0A-cached Q, double-buffered l1_k[2] / l0b[2] / l0c[2], 16 KiB bulk -inf
// ---------------------------------------------------------------------------
QWEN4_QSA_API inline constexpr uint32_t mqa_paged_ws_core_bytes(uint32_t Hq) {
    const uint32_t m_rows = align_up(Hq, 16u);
    return odd_16k_stride(2u * m_rows * 128u * 4u);
}

template <uint32_t Hq, uint32_t Dim> struct MqaPagedPlan {
    static constexpr uint32_t kHq = Hq;
    static constexpr uint32_t kD = Dim;
    static constexpr uint32_t kMRows = align_up(Hq, 16u);
    static constexpr uint32_t kKTile = 128u;
    static constexpr uint32_t kDot = 64u;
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

    // L0B: double-buffered [kKTile, kDot] BF16 (16 KiB each)
    static constexpr uint32_t l0b_stride = kKTile * kDot * 2u;
    static constexpr uint32_t l0b_0 = 0u;
    static constexpr uint32_t l0b_1 = l0b_stride;
    static constexpr uint32_t l0b_end = 2u * l0b_stride;

    // L0C: double-buffered [kMRows, kKTile] FP32 (8 KiB each)
    static constexpr uint32_t l0c_stride = kMRows * kKTile * 4u;
    static constexpr uint32_t l0c_0 = 0u;
    static constexpr uint32_t l0c_1 = l0c_stride;
    static constexpr uint32_t l0c_end = 2u * l0c_stride;

    // Workspace per AIC core: 2 slots of [kMRows, kKTile] FP32, padded to odd 16 KiB
    static constexpr uint32_t kSlotFloats = kMRows * kKTile;
    static constexpr uint32_t kWsCoreBytes = odd_16k_stride(kSlots * kSlotFloats * 4u);
    static constexpr uint32_t kWsCoreFloats = kWsCoreBytes / 4u;

    // UB per AIV (3-Bank isolated):
    static constexpr uint32_t ub_scores = 0u;
    static constexpr uint32_t ub_bank0_end = ub_scores + kMRows * 64u * 4u;

    static constexpr uint32_t ub_sum_0 = kUbBankBytes;
    static constexpr uint32_t ub_sum_1 = ub_sum_0 + 512u;
    static constexpr uint32_t ub_bank1_end = ub_sum_1 + 256u;

    static constexpr uint32_t ub_neg_inf_bulk = 2u * kUbBankBytes;
    static constexpr uint32_t ub_bank2_end = ub_neg_inf_bulk + kBulkNegInfElems * 4u;

    static constexpr bool fits() {
        return l1_end <= kL1UsableBytes && l0a_bytes <= kL0ABytes && l0b_end <= kL0BBytes &&
               l0c_end <= kL0CBytes && ub_bank0_end <= kUbBankBytes &&
               ub_bank1_end <= 2u * kUbBankBytes && ub_bank2_end <= kUbBytes;
    }
};

// ---------------------------------------------------------------------------
// 4. Flash-Sparse GQA Attention Plan (1C2V Mixed, Split-S + Double-Buffered L1)
// ---------------------------------------------------------------------------
QWEN4_QSA_API inline constexpr uint32_t sparse_tile_s(uint32_t Dim) {
    return (Dim <= 256u) ? 128u : 64u;
}

QWEN4_QSA_API inline constexpr uint32_t sparse_ws_core_bytes(uint32_t G, uint32_t Dim) {
    const uint32_t m_rows = align_up(G, 16u);
    const uint32_t tile_s = sparse_tile_s(Dim);
    const uint32_t ws_scores = m_rows * tile_s * 4u;
    const uint32_t ws_probs_off = align_up(ws_scores, 512u);
    const uint32_t ws_pv_off = align_up(ws_probs_off + m_rows * tile_s * 2u, 512u);
    return odd_16k_stride(ws_pv_off + m_rows * Dim * 4u);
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
    const uint32_t tile_s = (Dim <= 256u) ? 128u : 64u;
    const uint32_t ws_probs_off = (m_rows * tile_s * 4u + 511u) / 512u * 512u;
    const uint32_t ws_pv_off = (ws_probs_off + m_rows * tile_s * 2u + 511u) / 512u * 512u;
    const uint32_t raw = ws_pv_off + m_rows * Dim * 4u;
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
    static constexpr uint32_t kHalf0 = (GroupHeads + 1u) / 2u;
    static constexpr uint32_t kHalf1 = GroupHeads - kHalf0;
    static constexpr uint32_t kMaxLocalH = kHalf0;

    // L1: Q [kMRows, kD] + double-buffered K[2][kTileS, kD] + V[2][kTileS, kD] + P [kMRows, kTileS]
    // For D=256, kTileS=128: 8 + 128 + 128 + 4 = 268 KiB <= 511.75 KiB!
    static constexpr uint32_t l1_q = 0u;
    static constexpr uint32_t l1_k_0 = align_up(kMRows * kD * 2u, 512u);
    static constexpr uint32_t l1_k_1 = align_up(l1_k_0 + kTileS * kD * 2u, 512u);
    static constexpr uint32_t l1_v_0 = align_up(l1_k_1 + kTileS * kD * 2u, 512u);
    static constexpr uint32_t l1_v_1 = align_up(l1_v_0 + kTileS * kD * 2u, 512u);
    static constexpr uint32_t l1_p = align_up(l1_v_1 + kTileS * kD * 2u, 512u);
    static constexpr uint32_t l1_end = l1_p + kMRows * kTileS * 2u;

    // L0A: Q permanently resident [kMRows, kD], P at offset l0a_p [kMRows, kTileS]
    static constexpr uint32_t l0a_q = 0u;
    static constexpr uint32_t l0a_p = align_up(kMRows * kD * 2u, 512u);
    static constexpr uint32_t l0a_end = l0a_p + kMRows * kTileS * 2u;

    // L0B: double-buffered [kTileS, kDot] BF16 (16 KiB each for kTileS=128)
    static constexpr uint32_t l0b_stride = align_up(kTileS * kDot * 2u, 512u);
    static constexpr uint32_t l0b_0 = 0u;
    static constexpr uint32_t l0b_1 = l0b_stride;
    static constexpr uint32_t l0b_end = 2u * l0b_stride;

    // L0C: scores [kMRows, kTileS] FP32 (8 KiB), PV [kMRows, kD] FP32 (16 KiB)
    static constexpr uint32_t l0c_s = 0u;
    static constexpr uint32_t l0c_pv = align_up(kMRows * kTileS * 4u, 512u);
    static constexpr uint32_t l0c_end = l0c_pv + kMRows * kD * 4u;

    // Workspace per AIC core (L2-hot, odd 16 KiB stride)
    static constexpr uint32_t ws_scores_off = 0u;
    static constexpr uint32_t ws_probs_off = align_up(kMRows * kTileS * 4u, 512u);
    static constexpr uint32_t ws_pv_off = align_up(ws_probs_off + kMRows * kTileS * 2u, 512u);
    static constexpr uint32_t ws_raw_bytes = ws_pv_off + kMRows * kD * 4u;
    static constexpr uint32_t kWsCoreBytes = odd_16k_stride(ws_raw_bytes);

    // UB per AIV (3-Bank isolated):
    // Bank 0: scores, p_f32, p_bf16, o_bf16, slots (DMA loaded), slots_f, mask, stat, ones
    static constexpr uint32_t ub_scores = 0u;
    static constexpr uint32_t ub_p_f32 = align_up(ub_scores + kMaxLocalH * kTileS * 4u, 256u);
    static constexpr uint32_t ub_p_bf16 = align_up(ub_p_f32 + kMaxLocalH * kTileS * 4u, 256u);
    static constexpr uint32_t ub_o_bf16 = align_up(ub_p_bf16 + kMaxLocalH * kTileS * 2u, 256u);
    static constexpr uint32_t ub_slots = align_up(ub_o_bf16 + kMaxLocalH * kD * 2u, 256u);
    static constexpr uint32_t ub_slots_f =
        align_up(ub_slots + align_up(kTileS * 4u, 256u), 256u);
    static constexpr uint32_t ub_mask =
        align_up(ub_slots_f + align_up(kTileS * 4u, 256u), 256u);
    static constexpr uint32_t ub_stat = ub_mask + 256u;
    static constexpr uint32_t ub_ones = ub_stat + 256u;
    static constexpr uint32_t ub_bank0_end = ub_ones + 256u;

    // Bank 1 (BG0): o_acc [kMaxLocalH, kD] FP32 + Split-S (m, l) output staging
    static constexpr uint32_t ub_o_acc = kUbBankBytes;
    static constexpr uint32_t ub_ml_out = align_up(ub_o_acc + kMaxLocalH * kD * 4u, 256u);
    static constexpr uint32_t ub_bank1_end = ub_ml_out + 256u;

    // Bank 2 (BG1): o_tile [kMaxLocalH, kD] FP32 (isolated Bank + BG from o_acc!)
    static constexpr uint32_t ub_o_tile = 2u * kUbBankBytes + 256u;
    static constexpr uint32_t ub_bank2_end = ub_o_tile + kMaxLocalH * kD * 4u;

    static constexpr bool fits() {
        return l1_end <= kL1UsableBytes && l0a_end <= kL0ABytes && l0b_end <= kL0BBytes &&
               l0c_end <= kL0CBytes && ub_bank0_end <= kUbBankBytes &&
               ub_bank1_end <= 2u * kUbBankBytes && ub_bank2_end <= kUbBytes &&
               kWsCoreBytes == sparse_ws_core_bytes(GroupHeads, Dim);
    }
};

// ---------------------------------------------------------------------------
// 5. Flash-Sparse Split-S Merge Plan (AIV-only, online LSE reduction)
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

    // Bank 0 (BG0): batched partial O inputs + ml_part + softmax stats + zero row
    static constexpr uint32_t ub_o_batch = 0u;
    static constexpr uint32_t ub_ml = align_up(ub_o_batch + kBatchSplits * kRowF32Bytes, 256u);
    static constexpr uint32_t ub_diff = ub_ml + kMaxSplits * kSparseMlStrideFloats * 4u;
    static constexpr uint32_t ub_w = ub_diff + 256u;
    static constexpr uint32_t ub_stat = ub_w + 256u;
    static constexpr uint32_t ub_ones = ub_stat + 256u;
    static constexpr uint32_t ub_zero_bf16 = ub_ones + 256u;
    static constexpr uint32_t ub_bank0_end = ub_zero_bf16 + kRowBf16Bytes;

    // Bank 1 (BG1): FP32 accumulator (zero bank/BG conflict with ub_o_batch!)
    static constexpr uint32_t ub_o_acc = kUbBankBytes + 256u;
    static constexpr uint32_t ub_bank1_end = ub_o_acc + kRowF32Bytes;

    // Bank 2: double-buffered BF16 output row
    static constexpr uint32_t ub_out_bf16_0 = 2u * kUbBankBytes;
    static constexpr uint32_t ub_out_bf16_1 = ub_out_bf16_0 + kRowBf16Bytes;
    static constexpr uint32_t ub_bank2_end = ub_out_bf16_1 + kRowBf16Bytes;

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
// 7. Logical-to-Physical Slot Mapping Plan (AIV-only, 3-Bank Double-Buffered)
// ---------------------------------------------------------------------------
struct LogicalToPhysicalPlan {
    static constexpr uint32_t kTileS = 256u;
    static constexpr uint32_t kTileBytes = kTileS * uint32_t(sizeof(int32_t)); // 1024 B

    // Bank 0: double-buffered logical_indices tile
    static constexpr uint32_t ub_in_0 = 0u;
    static constexpr uint32_t ub_in_1 = ub_in_0 + kTileBytes;
    static constexpr uint32_t bank0_end = ub_in_1 + kTileBytes;

    // Bank 1: double-buffered physical slot outputs
    static constexpr uint32_t ub_out_0 = kUbBankBytes;
    static constexpr uint32_t ub_out_1 = ub_out_0 + kTileBytes;
    static constexpr uint32_t bank1_end = ub_out_1 + kTileBytes;

    // Bank 2: prefilled -1 sentinel tile for fast invalid-row stores
    static constexpr uint32_t ub_neg1 = 2u * kUbBankBytes;
    static constexpr uint32_t bank2_end = ub_neg1 + kTileBytes;

    static constexpr bool fits() {
        return bank0_end <= kUbBankBytes && bank1_end <= 2u * kUbBankBytes &&
               bank2_end <= kUbBytes && (kTileBytes % kDmaBlockBytes) == 0u;
    }
};

// ---------------------------------------------------------------------------
// 8. Graph Replay Metadata Builder Plan (AIV-only, 3-Bank Aligned DMA)
// ---------------------------------------------------------------------------
struct GraphMetadataPlan {
    static constexpr uint32_t kRowTile = 256u;
    static constexpr uint32_t kPageTile = 256u;
    static constexpr uint32_t kRingElems = 2048u; // >= 256 * 8 int32s
    static constexpr uint32_t kRowI32Bytes = kRowTile * uint32_t(sizeof(int32_t));   // 1024 B
    static constexpr uint32_t kRowI64Bytes = kRowTile * uint32_t(sizeof(int64_t));   // 2048 B
    static constexpr uint32_t kRingBytes = kRingElems * uint32_t(sizeof(int32_t));   // 8192 B
    static constexpr uint32_t kPageTileBytes = kPageTile * uint32_t(sizeof(int32_t)); // 1024 B

    // Bank 0: core-0 per-row scalar metadata staging buffers
    static constexpr uint32_t ub_row_seq = 0u;
    static constexpr uint32_t ub_row_req = ub_row_seq + kRowI32Bytes;
    static constexpr uint32_t ub_row_pre = ub_row_req + kRowI32Bytes;
    static constexpr uint32_t ub_cmp_len = ub_row_pre + kRowI32Bytes;
    static constexpr uint32_t ub_wloc = ub_cmp_len + kRowI32Bytes;
    static constexpr uint32_t ub_lpos = ub_wloc + kRowI32Bytes;
    static constexpr uint32_t ub_sslot = ub_lpos + kRowI32Bytes;
    static constexpr uint32_t ub_rloc = ub_sslot + kRowI64Bytes;
    static constexpr uint32_t bank0_end = ub_rloc + kRingBytes;

    // Bank 1: double-buffered page-table output tiles across all AIV workers
    static constexpr uint32_t ub_pt_0 = kUbBankBytes;
    static constexpr uint32_t ub_pt_1 = ub_pt_0 + kPageTileBytes;
    static constexpr uint32_t bank1_end = ub_pt_1 + kPageTileBytes;

    static constexpr bool fits() {
        return bank0_end <= kUbBankBytes && bank1_end <= 2u * kUbBankBytes &&
               (kRowI32Bytes % kDmaBlockBytes) == 0u && (kPageTileBytes % kDmaBlockBytes) == 0u;
    }
};

} // namespace qwen4_qsa
