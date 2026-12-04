#pragma once
#include <cstdint>
#include <common/arch2201.h>

namespace qwen4_qsa {
#if defined(__NPU_ARCH__)
#define QWEN4_QSA_API __aicore__
#else
#define QWEN4_QSA_API
#endif

inline constexpr uint32_t kDmaBlockBytes = 32;
inline constexpr uint32_t kVectorRepeatBytes = 256;
inline constexpr uint32_t kRepeatBlocks = kVectorRepeatBytes / kDmaBlockBytes;
inline constexpr uint32_t kFp32BlockElements = kDmaBlockBytes / sizeof(float);
inline constexpr uint32_t kFp32VectorElements = kVectorRepeatBytes / sizeof(float);
inline constexpr uint32_t kUbBankBytes = uint32_t(arch2201::kUbBankBytes);
inline constexpr uint32_t kUbBgBytes = uint32_t(arch2201::kUbBankGroupBytes);
inline constexpr uint32_t kUbBgPeriod = 2 * kUbBgBytes;
inline constexpr uint32_t kUbBank2Limit = uint32_t(arch2201::kUbBytes);
inline constexpr uint32_t kL1Bytes = uint32_t(arch2201::kL1Bytes);
inline constexpr uint32_t kL0ABytes = uint32_t(arch2201::kL0ABytes);
inline constexpr uint32_t kL0BBytes = uint32_t(arch2201::kL0BBytes);
inline constexpr uint32_t kL0CBytes = uint32_t(arch2201::kL0CBytes);
inline constexpr uint32_t kFractal = 16;
inline constexpr uint32_t kFractalElems = 256;

QWEN4_QSA_API inline constexpr uint32_t align_up(uint32_t v, uint32_t a) {
    return (v + a - 1) / a * a;
}
QWEN4_QSA_API inline constexpr uint32_t odd_16k_stride(uint32_t bytes) {
    const uint32_t blocks = (bytes + 16383) / 16384;
    return ((blocks & 1) ? blocks : (blocks + 1)) * 16384;
}

// ---------------------------------------------------------------------------
// 1. Block Expansion Layout (AIV-only)
// ---------------------------------------------------------------------------
template <uint32_t BlockTopK, uint32_t FinalTopK> struct ExpandPlan {
    static constexpr uint32_t kBlkBytes = align_up(BlockTopK * sizeof(int32_t), 256);
    static constexpr uint32_t kOutBytes = align_up(FinalTopK * sizeof(int32_t), 256);
    static constexpr uint32_t blk_ub = 0;
    static constexpr uint32_t out_ub_0 = kUbBankBytes;
    static constexpr uint32_t out_ub_1 = 2 * kUbBankBytes;

    static constexpr bool fits() {
        return kBlkBytes <= kUbBankBytes && kOutBytes <= kUbBankBytes &&
               (out_ub_1 + kOutBytes) <= kUbBank2Limit;
    }
};

// ---------------------------------------------------------------------------
// 2. Weight-free MQA Indexer Layout (Packed & Paged, 1C2V Mixed)
// ---------------------------------------------------------------------------
template <uint32_t Hq, uint32_t Dim, uint32_t QTile> struct MqaPlan {
    static constexpr uint32_t kHq = Hq;
    static constexpr uint32_t kD = Dim;
    static constexpr uint32_t kQTile = QTile;
    static constexpr uint32_t kMRows = align_up(QTile * Hq, 16);
    static constexpr uint32_t kKTile = 128;
    static constexpr uint32_t kDot = 64;
    static constexpr uint32_t kSlots = 2;

    // L1: Q [kMRows, kD] BF16 + K [kKTile, kD] BF16
    static constexpr uint32_t l1_q = 0;
    static constexpr uint32_t l1_k = align_up(kMRows * kD * 2, 512);
    static constexpr uint32_t l1_end = l1_k + kKTile * kD * 2;

    // L0A: [kMRows, kDot] BF16, L0B: [kKTile, kDot] BF16, L0C: [kMRows, kKTile] FP32
    static constexpr uint32_t l0a_bytes = kMRows * kDot * 2;
    static constexpr uint32_t l0b_bytes = kKTile * kDot * 2;
    static constexpr uint32_t l0c_bytes = kMRows * kKTile * 4;

    // Workspace per AIC core: 2 slots of [kMRows, kKTile] FP32, padded to odd 16 KiB
    static constexpr uint32_t kSlotFloats = kMRows * kKTile;
    static constexpr uint32_t kWsCoreBytes = odd_16k_stride(kSlots * kSlotFloats * sizeof(float));
    static constexpr uint32_t kWsCoreFloats = kWsCoreBytes / sizeof(float);

    // UB per AIV (each subblock owns 64 columns):
    // Bank 0: scores [kMRows, 64] FP32
    // Bank 1: sum [kQTile, 64] FP32
    // Bank 2: neg_inf [64] FP32
    static constexpr uint32_t ub_scores = 0;
    static constexpr uint32_t ub_sum = kUbBankBytes;
    static constexpr uint32_t ub_neg_inf = 2 * kUbBankBytes;

    static constexpr bool fits() {
        return l1_end <= kL1Bytes && l0a_bytes <= kL0ABytes && l0b_bytes <= kL0BBytes &&
               l0c_bytes <= kL0CBytes && (kMRows * 64 * 4) <= kUbBankBytes &&
               (kQTile * 64 * 4) <= kUbBankBytes;
    }
};

// ---------------------------------------------------------------------------
// 3. Flash-Sparse GQA Attention Layout (1C2V Mixed, online softmax)
// ---------------------------------------------------------------------------
template <uint32_t GroupHeads, uint32_t Dim> struct SparseAttnPlan {
    static constexpr uint32_t kG = GroupHeads;
    static constexpr uint32_t kD = Dim;
    static constexpr uint32_t kMRows = align_up(GroupHeads, 16);
    static constexpr uint32_t kTileS = 64;
    static constexpr uint32_t kDot = 64;
    static constexpr uint32_t kHalf0 = (GroupHeads + 1) / 2;
    static constexpr uint32_t kHalf1 = GroupHeads - kHalf0;
    static constexpr uint32_t kMaxLocalH = kHalf0;

    // L1: Q [kMRows, kD] + K [kTileS, kD] + V [kTileS, kD] + P [kMRows, kTileS] (all BF16)
    static constexpr uint32_t l1_q = 0;
    static constexpr uint32_t l1_k = align_up(kMRows * kD * 2, 512);
    static constexpr uint32_t l1_v = align_up(l1_k + kTileS * kD * 2, 512);
    static constexpr uint32_t l1_p = align_up(l1_v + kTileS * kD * 2, 512);
    static constexpr uint32_t l1_end = l1_p + kMRows * kTileS * 2;

    // L0A: Q permanently resident [kMRows, kD], P at offset l0a_p [kMRows, kTileS]
    static constexpr uint32_t l0a_q = 0;
    static constexpr uint32_t l0a_p = align_up(kMRows * kD * 2, 512);
    static constexpr uint32_t l0a_end = l0a_p + kMRows * kTileS * 2;

    // L0B: [kTileS, kDot] BF16 (8 KiB)
    static constexpr uint32_t l0b_bytes = kTileS * kDot * 2;

    // L0C: scores [kMRows, kTileS] FP32 (4 KiB), PV [kMRows, kD] FP32 (16 KiB)
    static constexpr uint32_t l0c_s = 0;
    static constexpr uint32_t l0c_pv = align_up(kMRows * kTileS * 4, 512);
    static constexpr uint32_t l0c_end = l0c_pv + kMRows * kD * 4;

    // Workspace per AIC core (L2-hot, odd 16 KiB stride):
    //   ws_scores: [kMRows, kTileS] FP32
    //   ws_probs:  [kMRows, kTileS] BF16
    //   ws_pv:     [kMRows, kD]     FP32
    static constexpr uint32_t ws_scores_off = 0;
    static constexpr uint32_t ws_probs_off = align_up(kMRows * kTileS * 4, 512);
    static constexpr uint32_t ws_pv_off = align_up(ws_probs_off + kMRows * kTileS * 2, 512);
    static constexpr uint32_t ws_raw_bytes = ws_pv_off + kMRows * kD * 4;
    static constexpr uint32_t kWsCoreBytes = odd_16k_stride(ws_raw_bytes);

    // UB per AIV (3-Bank isolated):
    // Bank 0: scores [kMaxLocalH, 64] FP32, p_f32 [kMaxLocalH, 64] FP32, p_bf16 [kMaxLocalH, 64] BF16,
    //         o_bf16 [kMaxLocalH, kD] BF16, stat/ones
    // Bank 1: o_acc [kMaxLocalH, kD] FP32
    // Bank 2: o_tile [kMaxLocalH, kD] FP32
    static constexpr uint32_t ub_scores = 0;
    static constexpr uint32_t ub_p_f32 = align_up(ub_scores + kMaxLocalH * kTileS * 4, 256);
    static constexpr uint32_t ub_p_bf16 = align_up(ub_p_f32 + kMaxLocalH * kTileS * 4, 256);
    static constexpr uint32_t ub_o_bf16 = align_up(ub_p_bf16 + kMaxLocalH * kTileS * 2, 256);
    static constexpr uint32_t ub_stat = align_up(ub_o_bf16 + kMaxLocalH * kD * 2, 256);
    static constexpr uint32_t ub_ones = ub_stat + 256;
    static constexpr uint32_t ub_bank0_end = ub_ones + 256;

    static constexpr uint32_t ub_o_acc = kUbBankBytes;
    static constexpr uint32_t ub_bank1_end = ub_o_acc + kMaxLocalH * kD * 4;

    static constexpr uint32_t ub_o_tile = 2 * kUbBankBytes;
    static constexpr uint32_t ub_bank2_end = ub_o_tile + kMaxLocalH * kD * 4;

    static constexpr bool fits() {
        return l1_end <= kL1Bytes && l0a_end <= kL0ABytes && l0b_bytes <= kL0BBytes &&
               l0c_end <= kL0CBytes && ub_bank0_end <= kUbBankBytes &&
               ub_bank1_end <= 2 * kUbBankBytes && ub_bank2_end <= kUbBank2Limit;
    }
};

} // namespace qwen4_qsa
