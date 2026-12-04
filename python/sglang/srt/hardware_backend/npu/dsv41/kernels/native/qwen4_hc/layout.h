#pragma once
#include <cstdint>
#include <common/arch2201.h>
#include <qwen4_common/layout.h>

namespace qwen4_hc {
// Plain constexpr helpers work in host/device static_assert on bisheng;
// runtime helpers invoked from both host and __aicore__ kernels use QWEN4_HC_DEV.
#if defined(__NPU_DEVICE__)
#define QWEN4_HC_DEV __aicore__
#else
#define QWEN4_HC_DEV
#endif

using qwen4_common::align_up;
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
using qwen4_common::odd_16k_stride;

inline constexpr uint32_t kL1UsableBytes = uint32_t(arch2201::kL1Bytes);
inline constexpr uint32_t kFp32BlockElems = kDmaBlockBytes / sizeof(float);
inline constexpr uint32_t kUbBgPeriod = 2u * kVecBlockBytes;
inline constexpr uint32_t kMaxHc = 8u;
inline constexpr uint32_t kMaxHidden = 4096u;
inline constexpr uint32_t kMaxLowrank = 512u;
inline constexpr uint32_t kMixFusedMaxM = 64u;
inline constexpr uint32_t kMixSiluTileElems = 2048u;
inline constexpr uint32_t kMixEpilogueDTile = 512u;

inline constexpr uint32_t align_bg0(uint32_t off) { return align_up(off, kUbBgPeriod); }

inline constexpr uint32_t align_bg1(uint32_t off) {
    const uint32_t base = align_up(off, kVecBlockBytes);
    return (base & (kUbBgPeriod - 1u)) == kVecBlockBytes ? base : (base + kVecBlockBytes);
}

inline constexpr uint32_t hc_mix_up_dtile(uint32_t hidden_size) {
    return (hidden_size >= 128u && (hidden_size % 128u) == 0u) ? 128u : 64u;
}

inline constexpr uint32_t hc_mix_down_ws_core_bytes() {
    // 2 slots of [kMixFusedMaxM=64, kNTile=16] FP32 -> 8192 B -> odd 16 KiB = 16384 B.
    return odd_16k_stride(2u * kMixFusedMaxM * 16u * uint32_t(sizeof(float)));
}

inline constexpr uint32_t hc_mix_up_ws_core_bytes(uint32_t hidden_size) {
    const uint32_t dtile = hc_mix_up_dtile(hidden_size);
    return odd_16k_stride(2u * kMixFusedMaxM * dtile * uint32_t(sizeof(float)));
}

QWEN4_HC_DEV inline uint32_t dev_align_up(uint32_t v, uint32_t a) {
    return ((v + a - 1u) / a) * a;
}

// ---------------------------------------------------------------------------
// 1. Fused HC Combine + Optional GroupedGemmaRMSNorm (AIV-only, 3-Bank)
// ---------------------------------------------------------------------------
template <uint32_t HcCount, uint32_t HiddenSize> struct HcCombineNormPlan {
    static constexpr uint32_t kHc = HcCount;
    static constexpr uint32_t kD = HiddenSize;
    static constexpr uint32_t kK = HcCount * HiddenSize;
    static constexpr uint32_t kKTile = (kK < 2048u) ? kK : 2048u;
    static constexpr uint32_t kKTileReps = kKTile / kFp32VecElems;
    static constexpr uint32_t kDReps = kD / kFp32VecElems;
    static constexpr bool kCacheInject = (kK <= 16384u);

    static constexpr uint32_t kInjBfBytes =
        align_up((kCacheInject ? kK : kKTile) * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kKTileBfBytes =
        align_up(kKTile * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kDBfBytes = align_up(kD * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kMaxElems = (kKTile > kD) ? kKTile : kD;
    static constexpr uint32_t kMaxF32Bytes =
        align_up(kMaxElems * uint32_t(sizeof(float)), kUbBgPeriod);
    static constexpr uint32_t kKTileF32Bytes =
        align_up(kKTile * uint32_t(sizeof(float)), kUbBgPeriod);
    static constexpr uint32_t kDF32Bytes = align_up(kD * uint32_t(sizeof(float)), kUbBgPeriod);

    // Bank 0: MTE2 input staging + resident inject_weight[b, :] BF16 (when K <= 16384)
    static constexpr uint32_t inj_bf_0 = 0u;
    static constexpr uint32_t inj_bf_1 = kCacheInject ? 0u : (inj_bf_0 + kInjBfBytes);
    static constexpr uint32_t hn_bf_0 =
        kCacheInject ? (inj_bf_0 + kInjBfBytes) : (inj_bf_1 + kInjBfBytes);
    static constexpr uint32_t hn_bf_1 = hn_bf_0 + kKTileBfBytes;
    static constexpr uint32_t h_bf = hn_bf_1 + kKTileBfBytes; // also stages norm_weight[b] on switch
    static constexpr uint32_t bo_bf = h_bf + kDBfBytes;
    static constexpr uint32_t bank0_end = bo_bf + kDBfBytes;

    // Bank 1: primary FP32 vector operand (BG0), K-dot accumulator (BG0), resident 1+norm_w (BG1)
    static constexpr uint32_t vec_a_f = kUbBankBytes;
    static constexpr uint32_t dot_acc_f = align_bg0(vec_a_f + kMaxF32Bytes);
    static constexpr uint32_t nw_f = align_bg1(dot_acc_f + kKTileF32Bytes);
    static constexpr uint32_t bank1_end = nw_f + kDF32Bytes;

    // Bank 2: secondary FP32 operand (BG1), product/scaled scratch (BG0), stats/ones, MTE3 outputs
    static constexpr uint32_t vec_b_f = align_bg1(2u * kUbBankBytes);
    static constexpr uint32_t prod_f = align_bg0(vec_b_f + kMaxF32Bytes);
    static constexpr uint32_t stat = align_bg0(prod_f + kMaxF32Bytes);
    static constexpr uint32_t ones = align_bg1(stat + kVecBlockBytes);
    static constexpr uint32_t out_res_bf = align_bg0(ones + kVecBlockBytes);
    static constexpr uint32_t out_norm_bf = align_bg0(out_res_bf + kDBfBytes);
    static constexpr uint32_t bank2_end = out_norm_bf + kDBfBytes;

    static constexpr bool fits() {
        return (kHc >= 1u && kHc <= kMaxHc) && (kD >= 64u && kD <= kMaxHidden) &&
               ((kD % kFp32VecElems) == 0u) && (kKTileReps <= 255u) && (kDReps <= 255u) &&
               in_bank(inj_bf_0, kInjBfBytes, 0u) && in_bank(hn_bf_0, kKTileBfBytes, 0u) &&
               in_bank(hn_bf_1, kKTileBfBytes, 0u) && in_bank(h_bf, kDBfBytes, 0u) &&
               in_bank(bo_bf, kDBfBytes, 0u) && in_bank(vec_a_f, kMaxF32Bytes, 1u) &&
               in_bank(dot_acc_f, kKTileF32Bytes, 1u) && in_bank(nw_f, kDF32Bytes, 1u) &&
               in_bank(vec_b_f, kMaxF32Bytes, 2u) && in_bank(prod_f, kMaxF32Bytes, 2u) &&
               in_bank(stat, kVecBlockBytes, 2u) && in_bank(ones, kVecBlockBytes, 2u) &&
               in_bank(out_res_bf, kDBfBytes, 2u) && in_bank(out_norm_bf, kDBfBytes, 2u) &&
               is_bg(vec_a_f, 0u) && is_bg(dot_acc_f, 0u) && is_bg(nw_f, 1u) &&
               is_bg(vec_b_f, 1u) && is_bg(prod_f, 0u) && is_bg(stat, 0u) && is_bg(ones, 1u);
    }
};

// ---------------------------------------------------------------------------
// 2A. HC Mix SiLU(down_out / HC) Plan (AIV-only, double-buffered 3-Bank)
// ---------------------------------------------------------------------------
struct HcMixSiluDivPlan {
    static constexpr uint32_t kTileElems = kMixSiluTileElems;
    static constexpr uint32_t kTileReps = kTileElems / kFp32VecElems;
    static constexpr uint32_t kBfBytes =
        align_up(kTileElems * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kF32Bytes =
        align_up(kTileElems * uint32_t(sizeof(float)), kUbBgPeriod);

    // Bank 0: double-buffered BF16 inputs + ones
    static constexpr uint32_t in_bf_0 = 0u;
    static constexpr uint32_t in_bf_1 = in_bf_0 + kBfBytes;
    static constexpr uint32_t ones = align_bg1(in_bf_1 + kBfBytes);
    static constexpr uint32_t bank0_end = ones + kVecBlockBytes;

    // Bank 1: primary FP32 buffer (BG0) + double-buffered MTE3 outputs
    static constexpr uint32_t x_f = kUbBankBytes;
    static constexpr uint32_t out_bf_0 = align_bg0(x_f + kF32Bytes);
    static constexpr uint32_t out_bf_1 = out_bf_0 + kBfBytes;
    static constexpr uint32_t bank1_end = out_bf_1 + kBfBytes;

    // Bank 2: FP32 sigmoid scratch (BG1)
    static constexpr uint32_t tmp_f = align_bg1(2u * kUbBankBytes);
    static constexpr uint32_t bank2_end = tmp_f + kF32Bytes;

    static constexpr bool fits() {
        return in_bank(in_bf_0, kBfBytes, 0u) && in_bank(in_bf_1, kBfBytes, 0u) &&
               in_bank(ones, kVecBlockBytes, 0u) && in_bank(x_f, kF32Bytes, 1u) &&
               in_bank(out_bf_0, kBfBytes, 1u) && in_bank(out_bf_1, kBfBytes, 1u) &&
               in_bank(tmp_f, kF32Bytes, 2u) && is_bg(ones, 1u) && is_bg(x_f, 0u) &&
               is_bg(tmp_f, 1u);
    }
};

// ---------------------------------------------------------------------------
// 2B. HC Mix Epilogue Plan (AIV-only, large-M & general fallback, 3-Bank)
// ---------------------------------------------------------------------------
template <uint32_t HcCount, uint32_t HiddenSize> struct HcMixEpiloguePlan {
    static constexpr uint32_t kHc = HcCount;
    static constexpr uint32_t kD = HiddenSize;
    static constexpr uint32_t kDTile = (kD < kMixEpilogueDTile) ? kD : kMixEpilogueDTile;
    static constexpr uint32_t kMaxBatchElems = kHc * kDTile;
    static constexpr uint32_t kMaxBfBytes =
        align_up(kMaxBatchElems * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kMaxF32Bytes =
        align_up(kMaxBatchElems * uint32_t(sizeof(float)), kUbBgPeriod);
    static constexpr uint32_t kOutBfBytes =
        align_up(kDTile * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kOutF32Bytes =
        align_up(kDTile * uint32_t(sizeof(float)), kUbBgPeriod);

    // Bank 0: double-buffered MTE2 inputs (up_out[HC, tc], h_norm[HC, tc]) + ones
    static constexpr uint32_t up_bf_0 = 0u;
    static constexpr uint32_t up_bf_1 = up_bf_0 + kMaxBfBytes;
    static constexpr uint32_t hn_bf_0 = up_bf_1 + kMaxBfBytes;
    static constexpr uint32_t hn_bf_1 = hn_bf_0 + kMaxBfBytes;
    static constexpr uint32_t ones = align_bg1(hn_bf_1 + kMaxBfBytes);
    static constexpr uint32_t bank0_end = ones + kVecBlockBytes;

    // Bank 1: up_f/sig_f (BG0), acc_f (BG0), double-buffered out_bf[0..1]
    static constexpr uint32_t up_f = kUbBankBytes;
    static constexpr uint32_t acc_f = align_bg0(up_f + kMaxF32Bytes);
    static constexpr uint32_t out_bf_0 = align_bg0(acc_f + kOutF32Bytes);
    static constexpr uint32_t out_bf_1 = out_bf_0 + kOutBfBytes;
    static constexpr uint32_t bank1_end = out_bf_1 + kOutBfBytes;

    // Bank 2: hn_f (BG1) and sigmoid/product scratch tmp_f (BG0)
    static constexpr uint32_t hn_f = align_bg1(2u * kUbBankBytes);
    static constexpr uint32_t tmp_f = align_bg0(hn_f + kMaxF32Bytes);
    static constexpr uint32_t bank2_end = tmp_f + kMaxF32Bytes;

    static constexpr bool fits() {
        return (kHc >= 1u && kHc <= kMaxHc) && (kD >= 64u) && ((kD % kFp32VecElems) == 0u) &&
               ((kMaxBatchElems / kFp32VecElems) <= 255u) && in_bank(up_bf_0, kMaxBfBytes, 0u) &&
               in_bank(up_bf_1, kMaxBfBytes, 0u) && in_bank(hn_bf_0, kMaxBfBytes, 0u) &&
               in_bank(hn_bf_1, kMaxBfBytes, 0u) && in_bank(ones, kVecBlockBytes, 0u) &&
               in_bank(up_f, kMaxF32Bytes, 1u) && in_bank(acc_f, kOutF32Bytes, 1u) &&
               in_bank(out_bf_0, kOutBfBytes, 1u) && in_bank(out_bf_1, kOutBfBytes, 1u) &&
               in_bank(hn_f, kMaxF32Bytes, 2u) && in_bank(tmp_f, kMaxF32Bytes, 2u) &&
               is_bg(ones, 1u) && is_bg(up_f, 0u) && is_bg(acc_f, 0u) && is_bg(hn_f, 1u) &&
               is_bg(tmp_f, 0u);
    }
};

// ---------------------------------------------------------------------------
// 2C. HC Mix Stage 1: Fused Down GEMM + Div(HC) + SiLU (1C2V Mixed, M <= 64)
// ---------------------------------------------------------------------------
template <uint32_t HcCount, uint32_t HiddenSize, uint32_t LowRank> struct HcMixDownPlan {
    static constexpr uint32_t kHc = HcCount;
    static constexpr uint32_t kD = HiddenSize;
    static constexpr uint32_t kK = HcCount * HiddenSize;
    static constexpr uint32_t kR = LowRank;
    static constexpr uint32_t kMaxM = kMixFusedMaxM;
    static constexpr uint32_t kNTile = 16u;
    static constexpr uint32_t kKPanel = (kK < 1024u) ? kK : 1024u;
    static constexpr uint32_t kDotK = 64u;
    static constexpr uint32_t kSlots = 2u;

    // AIC L1: double-buffered A [kMaxM, kKPanel] + B [kNTile, kKPanel]
    static constexpr uint32_t kA1Elems = kMaxM * kKPanel;
    static constexpr uint32_t kB1Elems = kNTile * kKPanel;
    static constexpr uint32_t l1_a_0 = 0u;
    static constexpr uint32_t l1_a_1 = align_up(l1_a_0 + kA1Elems * 2u, 512u);
    static constexpr uint32_t l1_b_0 = align_up(l1_a_1 + kA1Elems * 2u, 512u);
    static constexpr uint32_t l1_b_1 = align_up(l1_b_0 + kB1Elems * 2u, 512u);
    static constexpr uint32_t l1_end = l1_b_1 + kB1Elems * 2u;

    // AIC L0A / L0B / L0C double-buffered
    static constexpr uint32_t l0a_stride = kMaxM * kDotK * 2u;
    static constexpr uint32_t l0a_end = 2u * l0a_stride;
    static constexpr uint32_t l0b_stride = kNTile * kDotK * 2u;
    static constexpr uint32_t l0b_end = 2u * l0b_stride;
    static constexpr uint32_t l0c_stride = kMaxM * kNTile * 4u;
    static constexpr uint32_t l0c_end = 2u * l0c_stride;

    // Per-AIC-core L2 workspace: 2 slots of [kMaxM, kNTile] FP32
    static constexpr uint32_t kSlotFloats = kMaxM * kNTile;
    static constexpr uint32_t kWsCoreBytes = hc_mix_down_ws_core_bytes();
    static constexpr uint32_t kWsCoreFloats = kWsCoreBytes / uint32_t(sizeof(float));

    // AIV UB (each subblock handles <= 32 rows * 16 cols = 512 elems -> 2 KiB FP32, 1 KiB BF16)
    static constexpr uint32_t kSubMaxElems = (kMaxM / 2u) * kNTile;
    static constexpr uint32_t kSubF32Bytes =
        align_up(kSubMaxElems * uint32_t(sizeof(float)), kUbBgPeriod);
    static constexpr uint32_t kSubBfBytes =
        align_up(kSubMaxElems * uint32_t(sizeof(uint16_t)), kUbBgPeriod);

    // Bank 0: x_f (MTE2 from L2 ws, BG0)
    static constexpr uint32_t ub_x_f = 0u;
    static constexpr uint32_t ub_bank0_end = ub_x_f + kSubF32Bytes;
    // Bank 1: ones (BG1) + double-buffered out_bf[0..1]
    static constexpr uint32_t ub_ones = align_bg1(kUbBankBytes);
    static constexpr uint32_t ub_out_bf_0 = align_bg0(ub_ones + kVecBlockBytes);
    static constexpr uint32_t ub_out_bf_1 = ub_out_bf_0 + kSubBfBytes;
    static constexpr uint32_t ub_bank1_end = ub_out_bf_1 + kSubBfBytes;
    // Bank 2: sigmoid scratch tmp_f (BG1)
    static constexpr uint32_t ub_tmp_f = align_bg1(2u * kUbBankBytes);
    static constexpr uint32_t ub_bank2_end = ub_tmp_f + kSubF32Bytes;

    static constexpr bool fits() {
        return (kHc >= 1u && kHc <= kMaxHc) && (kD >= 64u && kD <= kMaxHidden) &&
               ((kD % 64u) == 0u) && (kK <= 65535u) && (kR >= 16u && kR <= kMaxLowrank) &&
               ((kR % kNTile) == 0u) && l1_end <= kL1UsableBytes && l0a_end <= kL0ABytes &&
               l0b_end <= kL0BBytes && l0c_end <= kL0CBytes &&
               in_bank(ub_x_f, kSubF32Bytes, 0u) && in_bank(ub_ones, kVecBlockBytes, 1u) &&
               in_bank(ub_out_bf_0, kSubBfBytes, 1u) && in_bank(ub_out_bf_1, kSubBfBytes, 1u) &&
               in_bank(ub_tmp_f, kSubF32Bytes, 2u) && is_bg(ub_x_f, 0u) && is_bg(ub_ones, 1u) &&
               is_bg(ub_tmp_f, 1u);
    }
};

// ---------------------------------------------------------------------------
// 2D. HC Mix Stage 2: Fused Up GEMM + Sigmoid + Branch Mean (1C2V, M <= 64)
// ---------------------------------------------------------------------------
template <uint32_t HcCount, uint32_t HiddenSize, uint32_t LowRank> struct HcMixUpPlan {
    static constexpr uint32_t kHc = HcCount;
    static constexpr uint32_t kD = HiddenSize;
    static constexpr uint32_t kR = LowRank;
    static constexpr uint32_t kMaxM = kMixFusedMaxM;
    static constexpr uint32_t kDTile = hc_mix_up_dtile(HiddenSize);
    static constexpr uint32_t kSubD = kDTile / 2u;
    static constexpr uint32_t kDotK = 64u;
    static constexpr uint32_t kSlots = 2u;

    // AIC L1: resident z [kMaxM, kR] + double-buffered W_up [2][kDTile, kR]
    static constexpr uint32_t l1_z = 0u;
    static constexpr uint32_t l1_w_0 = align_up(l1_z + kMaxM * kR * 2u, 512u);
    static constexpr uint32_t l1_w_1 = align_up(l1_w_0 + kDTile * kR * 2u, 512u);
    static constexpr uint32_t l1_end = l1_w_1 + kDTile * kR * 2u;

    // AIC L0A: entire z [kMaxM, kR] resident once per core (<= 64 KiB for R <= 512)
    static constexpr uint32_t l0a_bytes = kMaxM * kR * 2u;
    // AIC L0B: double-buffered [kDTile, kDotK] BF16 (<= 16 KiB each)
    static constexpr uint32_t l0b_stride = kDTile * kDotK * 2u;
    static constexpr uint32_t l0b_end = 2u * l0b_stride;
    // AIC L0C: double-buffered [kMaxM, kDTile] FP32 (<= 32 KiB each)
    static constexpr uint32_t l0c_stride = kMaxM * kDTile * 4u;
    static constexpr uint32_t l0c_end = 2u * l0c_stride;

    // Per-AIC-core L2 workspace: 2 slots of [kMaxM, kDTile] FP32
    static constexpr uint32_t kSlotFloats = kMaxM * kDTile;
    static constexpr uint32_t kWsCoreBytes = hc_mix_up_ws_core_bytes(HiddenSize);
    static constexpr uint32_t kWsCoreFloats = kWsCoreBytes / uint32_t(sizeof(float));

    // AIV UB (each subblock owns kSubD in {64, 32} cols across all M <= 64 rows)
    static constexpr uint32_t kTileElems = kMaxM * kSubD;
    static constexpr uint32_t kBfBytes =
        align_up(kTileElems * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kF32Bytes =
        align_up(kTileElems * uint32_t(sizeof(float)), kUbBgPeriod);

    // Bank 0: MTE2 staging hn_bf (h_norm) + u_f (from L2 ws, BG0) + ones (BG1)
    static constexpr uint32_t ub_hn_bf = 0u;
    static constexpr uint32_t ub_u_f = align_bg0(ub_hn_bf + kBfBytes);
    static constexpr uint32_t ub_ones = align_bg1(ub_u_f + kF32Bytes);
    static constexpr uint32_t ub_bank0_end = ub_ones + kVecBlockBytes;

    // Bank 1: acc_f (BG0), sig_f (BG0), double-buffered MTE3 out_bf[0..1]
    static constexpr uint32_t ub_acc_f = kUbBankBytes;
    static constexpr uint32_t ub_sig_f = align_bg0(ub_acc_f + kF32Bytes);
    static constexpr uint32_t ub_out_bf_0 = align_bg0(ub_sig_f + kF32Bytes);
    static constexpr uint32_t ub_out_bf_1 = ub_out_bf_0 + kBfBytes;
    static constexpr uint32_t ub_bank1_end = ub_out_bf_1 + kBfBytes;

    // Bank 2: hn_f (BG1) and sigmoid/product scratch tmp_f (BG1)
    static constexpr uint32_t ub_hn_f = align_bg1(2u * kUbBankBytes);
    static constexpr uint32_t ub_tmp_f = align_bg1(ub_hn_f + kF32Bytes);
    static constexpr uint32_t ub_bank2_end = ub_tmp_f + kF32Bytes;

    static constexpr bool fits() {
        return (kHc >= 1u && kHc <= kMaxHc) && (kD >= 64u && kD <= kMaxHidden) &&
               ((kD % kDTile) == 0u) && (kR >= 16u && kR <= kMaxLowrank) && ((kR % 16u) == 0u) &&
               l1_end <= kL1UsableBytes && l0a_bytes <= kL0ABytes && l0b_end <= kL0BBytes &&
               l0c_end <= kL0CBytes && in_bank(ub_hn_bf, kBfBytes, 0u) &&
               in_bank(ub_u_f, kF32Bytes, 0u) && in_bank(ub_ones, kVecBlockBytes, 0u) &&
               in_bank(ub_acc_f, kF32Bytes, 1u) && in_bank(ub_sig_f, kF32Bytes, 1u) &&
               in_bank(ub_out_bf_0, kBfBytes, 1u) && in_bank(ub_out_bf_1, kBfBytes, 1u) &&
               in_bank(ub_hn_f, kF32Bytes, 2u) && in_bank(ub_tmp_f, kF32Bytes, 2u) &&
               is_bg(ub_u_f, 0u) && is_bg(ub_ones, 1u) && is_bg(ub_acc_f, 0u) &&
               is_bg(ub_sig_f, 0u) && is_bg(ub_hn_f, 1u) && is_bg(ub_tmp_f, 1u);
    }
};

} // namespace qwen4_hc
