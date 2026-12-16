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
inline constexpr uint32_t kCombine1C2VMinM = 16u;
inline constexpr uint32_t kCombine1C2VMaxMTile = 64u;

inline constexpr uint32_t align_bg0(uint32_t off) { return align_up(off, kUbBgPeriod); }

inline constexpr uint32_t align_bg1(uint32_t off) {
    const uint32_t base = align_up(off, kVecBlockBytes);
    return (base & (kUbBgPeriod - 1u)) == kVecBlockBytes ? base : (base + kVecBlockBytes);
}

inline constexpr uint32_t hc_combine_1c2v_ws_core_bytes() {
    // 2 slots of [kCombine1C2VMaxMTile=64, 16] FP32 -> 8192 B -> odd 16 KiB = 16384 B.
    return odd_16k_stride(2u * kCombine1C2VMaxMTile * 16u * uint32_t(sizeof(float)));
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

inline constexpr uint32_t hc_mix_up_large_ws_core_bytes(uint32_t hc_count) {
    const uint32_t pair_b = (hc_count >= 2u) ? 2u : 1u;
    // 2 slots of [pair_b, 64, 256] FP32 -> 256 KiB -> odd 16 KiB = 272 KiB per core.
    return odd_16k_stride(2u * pair_b * 64u * 256u * uint32_t(sizeof(float)));
}

inline constexpr uint32_t hc_mix_fused_z_bytes() {
    // [kMixFusedMaxM=64, kMaxLowrank=512] BF16 = 64 KiB -> odd 16 KiB = 80 KiB.
    return odd_16k_stride(kMixFusedMaxM * kMaxLowrank * uint32_t(sizeof(uint16_t)));
}

inline constexpr uint32_t hc_mix_fused_ws_core_bytes(uint32_t hc_count, uint32_t hidden_size) {
    const uint32_t batch_b = (hc_count <= 4u) ? hc_count : 4u;
    const uint32_t dtile = hc_mix_up_dtile(hidden_size);
    const uint32_t up_bytes = 2u * batch_b * kMixFusedMaxM * dtile * uint32_t(sizeof(float));
    const uint32_t dn_bytes = 2u * kMixFusedMaxM * 16u * uint32_t(sizeof(float));
    return odd_16k_stride((up_bytes > dn_bytes) ? up_bytes : dn_bytes);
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
// 1B. Fused HC Combine + Optional GroupedGemmaRMSNorm (1C2V Mixed, 3-Bank)
// ---------------------------------------------------------------------------
// AIC reads hyper_input_normed ONCE + resident inject_weight -> logits [MTile, 16] FP32
// in L2 workspace; paired AIVs read block_output & hyper_input ONCE and emit
// out_residual (+ optional out_normed) with zero redundant HBM traffic.
template <uint32_t HcCount, uint32_t HiddenSize> struct HcCombine1C2VPlan {
    static constexpr uint32_t kHc = HcCount;
    static constexpr uint32_t kD = HiddenSize;
    static constexpr uint32_t kK = HcCount * HiddenSize;
    static constexpr uint32_t kNPad = 16u;
    static constexpr uint32_t kMTile = kCombine1C2VMaxMTile;
    static constexpr uint32_t kDReps = kD / kFp32VecElems;
    static constexpr uint32_t kPairB = (kHc >= 2u) ? 2u : 1u;
    static constexpr bool kCacheInjectL1 = (kK <= 10240u);
    static constexpr uint32_t kKPanel =
        kCacheInjectL1 ? ((kK < 512u) ? kK : 512u) : ((kK < 1024u) ? kK : 1024u);
    static constexpr uint32_t kDotK = (kKPanel < 256u) ? kKPanel : 256u;

    // AIC L1 layout: resident or double-buffered W_inject + double-buffered A panel
    static constexpr uint32_t kB1Elems = kNPad * (kCacheInjectL1 ? kK : kKPanel);
    static constexpr uint32_t kA1Elems = kMTile * kKPanel;
    static constexpr uint32_t l1_b_0 = 0u;
    static constexpr uint32_t l1_b_1 = kCacheInjectL1 ? 0u : align_up(l1_b_0 + kB1Elems * 2u, 512u);
    static constexpr uint32_t l1_a_0 =
        align_up((kCacheInjectL1 ? l1_b_0 : l1_b_1) + kB1Elems * 2u, 512u);
    static constexpr uint32_t l1_a_1 = align_up(l1_a_0 + kA1Elems * 2u, 512u);
    static constexpr uint32_t l1_end = l1_a_1 + kA1Elems * 2u;

    // AIC L0A / L0B / L0C double-buffered
    static constexpr uint32_t l0a_stride = kMTile * kDotK * 2u;
    static constexpr uint32_t l0a_end = 2u * l0a_stride;
    static constexpr uint32_t l0b_stride = kNPad * ((kK < 512u) ? kDotK : 512u) * 2u;
    static constexpr uint32_t l0b_end = 2u * l0b_stride;
    static constexpr uint32_t l0c_stride = kMTile * kNPad * 4u;
    static constexpr uint32_t l0c_end = 2u * l0c_stride;

    // Per-AIC-core L2 workspace: 2 slots of [kMTile=64, 16] FP32
    static constexpr uint32_t kSlotFloats = kMTile * kNPad;
    static constexpr uint32_t kWsCoreBytes = hc_combine_1c2v_ws_core_bytes();
    static constexpr uint32_t kWsCoreFloats = kWsCoreBytes / uint32_t(sizeof(float));

    // AIV UB (3-Bank, zero bank/BG conflict)
    static constexpr uint32_t kKBfBytes = align_up(kK * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kDBfBytes = align_up(kD * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kPairBfBytes =
        align_up(kPairB * kD * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kDF32Bytes = align_up(kD * uint32_t(sizeof(float)), kUbBgPeriod);
    static constexpr uint32_t kKF32Bytes = align_up(kK * uint32_t(sizeof(float)), kUbBgPeriod);
    static constexpr uint32_t kGateBytes =
        align_up((kMTile / 2u) * kNPad * uint32_t(sizeof(float)), kUbBgPeriod);
    static constexpr uint32_t kVecB0Bytes = (kDF32Bytes > kGateBytes) ? kDF32Bytes : kGateBytes;

    // Bank 0: double-buffered MTE2 inputs (hi_bf[2], bo_bf[2]) + ub_logits/gates
    static constexpr uint32_t hi_bf_0 = 0u;
    static constexpr uint32_t hi_bf_1 = hi_bf_0 + kKBfBytes;
    static constexpr uint32_t bo_bf_0 = hi_bf_1 + kKBfBytes;
    static constexpr uint32_t bo_bf_1 = bo_bf_0 + kDBfBytes;
    static constexpr uint32_t ub_logits = align_bg0(bo_bf_1 + kDBfBytes);
    static constexpr uint32_t bank0_end = ub_logits + kGateBytes;

    // Bank 1: primary FP32 pair (vec_a0, vec_a1 in BG0) + resident (1+nw) FP32 or BF16 (BG1)
    static constexpr uint32_t vec_a0 = kUbBankBytes;
    static constexpr uint32_t vec_a1 = align_bg0(vec_a0 + kDF32Bytes);
    static constexpr uint32_t nw_f = align_bg1(vec_a1 + (kPairB == 2u ? kDF32Bytes : 0u));
    static constexpr bool kCacheNormF32 = (nw_f + kKF32Bytes <= 2u * kUbBankBytes);
    static constexpr uint32_t nw_bf = kCacheNormF32 ? 0u : align_bg0(nw_f + kDF32Bytes);
    static constexpr uint32_t bank1_end =
        kCacheNormF32 ? (nw_f + kKF32Bytes) : (nw_bf + kKBfBytes);

    // Bank 2: bo_f (BG1), vec_b0/1 (BG0), stat/ones/twos, MTE3 outputs (out_res_bf, out_norm_bf[2])
    static constexpr uint32_t bo_f = align_bg1(2u * kUbBankBytes);
    static constexpr uint32_t vec_b0 = align_bg0(bo_f + kDF32Bytes);
    static constexpr uint32_t vec_b1 = align_bg0(vec_b0 + kVecB0Bytes);
    static constexpr uint32_t stat = align_bg0(vec_b1 + (kPairB == 2u ? kDF32Bytes : 0u));
    static constexpr uint32_t ones = align_bg1(stat + 3u * kVecBlockBytes);
    static constexpr uint32_t twos = align_bg1(ones + kVecBlockBytes);
    static constexpr uint32_t out_res_bf_0 = align_bg0(twos + kVecBlockBytes);
    static constexpr uint32_t out_norm_bf_0 = align_bg0(out_res_bf_0 + kPairBfBytes);
    static constexpr uint32_t out_norm_bf_1 = align_bg0(out_norm_bf_0 + kPairBfBytes);
    static constexpr uint32_t bank2_end = out_norm_bf_1 + kPairBfBytes;

    static constexpr bool fits() {
        return (kHc >= 1u && kHc <= kMaxHc) && (kD >= 64u && kD <= 2560u) &&
               ((kD % kFp32VecElems) == 0u) && (kK <= 65535u) && (kDReps <= 64u) &&
               l1_end <= kL1UsableBytes && l0a_end <= kL0ABytes && l0b_end <= kL0BBytes &&
               l0c_end <= kL0CBytes && in_bank(hi_bf_0, kKBfBytes, 0u) &&
               in_bank(hi_bf_1, kKBfBytes, 0u) && in_bank(bo_bf_0, kDBfBytes, 0u) &&
               in_bank(bo_bf_1, kDBfBytes, 0u) && in_bank(ub_logits, kGateBytes, 0u) &&
               in_bank(vec_a0, kDF32Bytes, 1u) &&
               (kPairB < 2u || in_bank(vec_a1, kDF32Bytes, 1u)) &&
               (kCacheNormF32 ? in_bank(nw_f, kKF32Bytes, 1u)
                              : (in_bank(nw_f, kDF32Bytes, 1u) && in_bank(nw_bf, kKBfBytes, 1u))) &&
               in_bank(bo_f, kDF32Bytes, 2u) && in_bank(vec_b0, kVecB0Bytes, 2u) &&
               (kPairB < 2u || in_bank(vec_b1, kDF32Bytes, 2u)) &&
               in_bank(stat, 3u * kVecBlockBytes, 2u) && in_bank(ones, kVecBlockBytes, 2u) &&
               in_bank(twos, kVecBlockBytes, 2u) && in_bank(out_res_bf_0, kPairBfBytes, 2u) &&
               in_bank(out_norm_bf_0, kPairBfBytes, 2u) &&
               in_bank(out_norm_bf_1, kPairBfBytes, 2u) && is_bg(ub_logits, 0u) &&
               is_bg(vec_a0, 0u) && is_bg(vec_a1, 0u) && is_bg(nw_f, 1u) && is_bg(bo_f, 1u) &&
               is_bg(vec_b0, 0u) && is_bg(vec_b1, 0u) && is_bg(stat, 0u) && is_bg(ones, 1u) &&
               is_bg(twos, 1u);
    }
};

inline constexpr bool hc_combine_1c2v_supported(uint32_t hc_count, uint32_t hidden_size) {
    if (hc_count < 1u || hc_count > kMaxHc || hidden_size < 64u || hidden_size > 2560u ||
        (hidden_size % kFp32VecElems) != 0u)
        return false;
    const uint32_t k = hc_count * hidden_size;
    if (k > 12800u)
        return false;
    const uint32_t k_bf = align_up(k * 2u, kUbBgPeriod);
    const uint32_t d_bf = align_up(hidden_size * 2u, kUbBgPeriod);
    const uint32_t pair_b = (hc_count >= 2u) ? 2u : 1u;
    const uint32_t pair_bf = align_up(pair_b * hidden_size * 2u, kUbBgPeriod);
    const uint32_t d_f32 = align_up(hidden_size * 4u, kUbBgPeriod);
    const uint32_t gate_b = align_up((kCombine1C2VMaxMTile / 2u) * 16u * 4u, kUbBgPeriod);
    const uint32_t vb0_b = (d_f32 > gate_b) ? d_f32 : gate_b;
    if (align_bg0(2u * k_bf + 2u * d_bf) + gate_b > kUbBankBytes)
        return false;
    const uint32_t va_end = kUbBankBytes + d_f32 + (pair_b == 2u ? d_f32 : 0u);
    const uint32_t nw_f = align_bg1(va_end);
    const uint32_t k_f32 = align_up(k * 4u, kUbBgPeriod);
    if (nw_f + k_f32 > 2u * kUbBankBytes) {
        const uint32_t nw_bf = align_bg0(nw_f + d_f32);
        if (nw_bf + k_bf > 2u * kUbBankBytes)
            return false;
    }
    const uint32_t bo_f = align_bg1(2u * kUbBankBytes);
    const uint32_t vb0 = align_bg0(bo_f + d_f32);
    const uint32_t vb1 = align_bg0(vb0 + vb0_b);
    const uint32_t st = align_bg0(vb1 + (pair_b == 2u ? d_f32 : 0u));
    const uint32_t on = align_bg1(st + 3u * kVecBlockBytes);
    const uint32_t tw = align_bg1(on + kVecBlockBytes);
    const uint32_t r0 = align_bg0(tw + kVecBlockBytes);
    const uint32_t n0 = align_bg0(r0 + pair_bf);
    const uint32_t n1 = align_bg0(n0 + pair_bf);
    return (n1 + pair_bf) <= kUbBytes;
}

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

    // Bank 0: double-buffered BF16 inputs + full-width ones (BG0, zero BG conflict vs tmp_f BG1)
    static constexpr uint32_t in_bf_0 = 0u;
    static constexpr uint32_t in_bf_1 = in_bf_0 + kBfBytes;
    static constexpr uint32_t ones = align_bg0(in_bf_1 + kBfBytes);
    static constexpr uint32_t bank0_end = ones + kF32Bytes;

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
               in_bank(ones, kF32Bytes, 0u) && in_bank(x_f, kF32Bytes, 1u) &&
               in_bank(out_bf_0, kBfBytes, 1u) && in_bank(out_bf_1, kBfBytes, 1u) &&
               in_bank(tmp_f, kF32Bytes, 2u) && is_bg(ones, 0u) && is_bg(x_f, 0u) &&
               is_bg(tmp_f, 1u);
    }
};

// ---------------------------------------------------------------------------
// 2B. HC Mix Epilogue Plan (AIV-only, paired-branch 3-Bank zero-conflict)
// ---------------------------------------------------------------------------
template <uint32_t HcCount, uint32_t HiddenSize> struct HcMixEpiloguePlan {
    static constexpr uint32_t kHc = HcCount;
    static constexpr uint32_t kD = HiddenSize;
    static constexpr uint32_t kDTile = (kD <= 2560u) ? kD : 2048u;
    static constexpr uint32_t kPairB = (kHc >= 2u) ? 2u : 1u;
    static constexpr uint32_t kPairBfBytes =
        align_up(kPairB * kDTile * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kOutBfBytes =
        align_up(kDTile * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kDF32Bytes = align_up(kDTile * uint32_t(sizeof(float)), kUbBgPeriod);

    // Bank 0: double-buffered MTE2 inputs (up_bf[2], hn_bf[2] of <=2*D) + resident inv_hc_f (BG1)
    static constexpr uint32_t up_bf_0 = 0u;
    static constexpr uint32_t up_bf_1 = up_bf_0 + kPairBfBytes;
    static constexpr uint32_t hn_bf_0 = up_bf_1 + kPairBfBytes;
    static constexpr uint32_t hn_bf_1 = hn_bf_0 + kPairBfBytes;
    static constexpr uint32_t inv_hc_f = align_bg1(hn_bf_1 + kPairBfBytes);
    static constexpr uint32_t bank0_end = inv_hc_f + kDF32Bytes;

    // Bank 1: up_f0/1 (BG0), acc_f (BG1), double-buffered MTE3 out_bf[0..1]
    static constexpr uint32_t up_f0 = kUbBankBytes;
    static constexpr uint32_t up_f1 = align_bg0(up_f0 + kDF32Bytes);
    static constexpr uint32_t acc_f = align_bg1(up_f1 + (kPairB == 2u ? kDF32Bytes : 0u));
    static constexpr uint32_t out_bf_0 = align_bg0(acc_f + kDF32Bytes);
    static constexpr uint32_t out_bf_1 = out_bf_0 + kOutBfBytes;
    static constexpr uint32_t bank1_end = out_bf_1 + kOutBfBytes;

    // Bank 2: hn_f0/1 (BG1) and sigmoid/product scratch tmp_f0/1 (BG0)
    static constexpr uint32_t hn_f0 = align_bg1(2u * kUbBankBytes);
    static constexpr uint32_t hn_f1 = align_bg1(hn_f0 + kDF32Bytes);
    static constexpr uint32_t tmp_f0 = align_bg0(hn_f1 + (kPairB == 2u ? kDF32Bytes : 0u));
    static constexpr uint32_t tmp_f1 = align_bg0(tmp_f0 + kDF32Bytes);
    static constexpr uint32_t bank2_end = tmp_f1 + (kPairB == 2u ? kDF32Bytes : 0u);

    static constexpr bool fits() {
        return (kHc >= 1u && kHc <= kMaxHc) && (kD >= 64u) && ((kD % kFp32VecElems) == 0u) &&
               ((kDTile / kFp32VecElems) <= 255u) && in_bank(up_bf_0, kPairBfBytes, 0u) &&
               in_bank(up_bf_1, kPairBfBytes, 0u) && in_bank(hn_bf_0, kPairBfBytes, 0u) &&
               in_bank(hn_bf_1, kPairBfBytes, 0u) && in_bank(inv_hc_f, kDF32Bytes, 0u) &&
               in_bank(up_f0, kDF32Bytes, 1u) &&
               (kPairB < 2u || in_bank(up_f1, kDF32Bytes, 1u)) && in_bank(acc_f, kDF32Bytes, 1u) &&
               in_bank(out_bf_0, kOutBfBytes, 1u) && in_bank(out_bf_1, kOutBfBytes, 1u) &&
               in_bank(hn_f0, kDF32Bytes, 2u) &&
               (kPairB < 2u || in_bank(hn_f1, kDF32Bytes, 2u)) && in_bank(tmp_f0, kDF32Bytes, 2u) &&
               (kPairB < 2u || in_bank(tmp_f1, kDF32Bytes, 2u)) && is_bg(inv_hc_f, 1u) &&
               is_bg(up_f0, 0u) && is_bg(up_f1, 0u) && is_bg(acc_f, 1u) && is_bg(hn_f0, 1u) &&
               is_bg(hn_f1, 1u) && is_bg(tmp_f0, 0u) && is_bg(tmp_f1, 0u);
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

// ---------------------------------------------------------------------------
// 2E. HC Mix Large-M Fused Up GEMM + Epilogue (1C2V, M > 64, D % 256 == 0)
// ---------------------------------------------------------------------------
// Eliminates writing & re-reading [M, HC*D] up_out to HBM; row-split AIVs read
// full 512 B HBM bursts (256 BF16) with paired-branch zero-barrier pipeline.
template <uint32_t HcCount, uint32_t HiddenSize, uint32_t LowRank> struct HcMixUpLargePlan {
    static constexpr uint32_t kHc = HcCount;
    static constexpr uint32_t kD = HiddenSize;
    static constexpr uint32_t kR = LowRank;
    static constexpr uint32_t kMTile = 64u;
    static constexpr uint32_t kDTile = 256u;
    static constexpr uint32_t kSubM = 32u;
    static constexpr uint32_t kChunkM = 8u;
    static constexpr uint32_t kChunkElems = kChunkM * kDTile; // 2048 elems = 32 reps
    static constexpr uint32_t kChunkReps = kChunkElems / kFp32VecElems;
    static constexpr uint32_t kPairB = (kHc >= 2u) ? 2u : 1u;
    static constexpr uint32_t kRPanel = (kR <= 256u) ? kR : 256u;
    static constexpr uint32_t kDotK = (kRPanel < 64u) ? kRPanel : 64u;
    static constexpr bool kCacheZL0A = (kR <= 256u);
    static constexpr bool kCache2W = (kR <= 256u) && (kHc >= 2u);

    // AIC L1: double-buffered z [64, kRPanel] + optional 2-branch W cache + streaming W
    static constexpr uint32_t l1_z_0 = 0u;
    static constexpr uint32_t l1_z_1 = align_up(l1_z_0 + kMTile * kRPanel * 2u, 512u);
    static constexpr uint32_t l1_w_0 = align_up(l1_z_1 + kMTile * kRPanel * 2u, 512u);
    static constexpr uint32_t l1_w_1 = align_up(l1_w_0 + kDTile * kRPanel * 2u, 512u);
    static constexpr uint32_t l1_w_2 =
        kCache2W ? align_up(l1_w_1 + kDTile * kRPanel * 2u, 512u) : l1_w_1;
    static constexpr uint32_t l1_end =
        (kCache2W ? l1_w_2 : l1_w_1) + kDTile * kRPanel * 2u;

    // AIC L0A / L0B / L0C double-buffered
    static constexpr uint32_t l0a_stride = kCacheZL0A ? (kMTile * kR * 2u) : (kMTile * kDotK * 2u);
    static constexpr uint32_t l0a_end = 2u * l0a_stride;
    static constexpr uint32_t l0b_stride = kDTile * kDotK * 2u;
    static constexpr uint32_t l0b_end = 2u * l0b_stride;
    static constexpr uint32_t l0c_stride = kMTile * kDTile * 4u;
    static constexpr uint32_t l0c_end = 2u * l0c_stride;

    // Per-AIC-core L2 workspace: 2 slots of [kPairB, 64, 256] FP32
    static constexpr uint32_t kBranchFloats = kMTile * kDTile;
    static constexpr uint32_t kSlotFloats = kPairB * kBranchFloats;
    static constexpr uint32_t kWsCoreBytes = hc_mix_up_large_ws_core_bytes(HcCount);
    static constexpr uint32_t kWsCoreFloats = kWsCoreBytes / uint32_t(sizeof(float));

    // AIV UB (3-Bank zero-conflict, kChunkElems = 2048 = 32 reps)
    static constexpr uint32_t kChunkF32Bytes = kChunkElems * uint32_t(sizeof(float));
    static constexpr uint32_t kChunkBfBytes = kChunkElems * uint32_t(sizeof(uint16_t));
    static constexpr uint32_t kAccF32Bytes = kSubM * kDTile * uint32_t(sizeof(float));

    // Bank 0: double-buffered u_f0/1 (BG0) + hn_bf0/1 + inv_hc_f (BG1)
    static constexpr uint32_t u_f0_0 = 0u;
    static constexpr uint32_t u_f1_0 = u_f0_0 + kChunkF32Bytes;
    static constexpr uint32_t u_f0_1 = u_f1_0 + (kPairB == 2u ? kChunkF32Bytes : 0u);
    static constexpr uint32_t u_f1_1 = u_f0_1 + kChunkF32Bytes;
    static constexpr uint32_t hn_bf0_0 = u_f1_1 + (kPairB == 2u ? kChunkF32Bytes : 0u);
    static constexpr uint32_t hn_bf1_0 = hn_bf0_0 + kChunkBfBytes;
    static constexpr uint32_t hn_bf0_1 = hn_bf1_0 + (kPairB == 2u ? kChunkBfBytes : 0u);
    static constexpr uint32_t hn_bf1_1 = hn_bf0_1 + kChunkBfBytes;
    static constexpr uint32_t inv_hc_f =
        align_bg1(hn_bf1_1 + (kPairB == 2u ? kChunkBfBytes : 0u));
    static constexpr uint32_t bank0_end = inv_hc_f + kChunkF32Bytes;

    // Bank 1: sig_f0/1 (BG0), acc_f [32, 256] (BG1), double-buffered out_bf[0..1]
    static constexpr uint32_t sig_f0 = kUbBankBytes;
    static constexpr uint32_t sig_f1 = align_bg0(sig_f0 + kChunkF32Bytes);
    static constexpr uint32_t acc_f = align_bg1(sig_f1 + (kPairB == 2u ? kChunkF32Bytes : 0u));
    static constexpr uint32_t out_bf_0 = align_bg0(acc_f + kAccF32Bytes);
    static constexpr uint32_t out_bf_1 = out_bf_0 + kChunkBfBytes;
    static constexpr uint32_t bank1_end = out_bf_1 + kChunkBfBytes;

    // Bank 2: hn_f0/1 (BG1) and tmp_f0/1 (BG0)
    static constexpr uint32_t hn_f0 = align_bg1(2u * kUbBankBytes);
    static constexpr uint32_t hn_f1 = align_bg1(hn_f0 + kChunkF32Bytes);
    static constexpr uint32_t tmp_f0 = align_bg0(hn_f1 + (kPairB == 2u ? kChunkF32Bytes : 0u));
    static constexpr uint32_t tmp_f1 = align_bg0(tmp_f0 + kChunkF32Bytes);
    static constexpr uint32_t bank2_end = tmp_f1 + (kPairB == 2u ? kChunkF32Bytes : 0u);

    static constexpr bool fits() {
        return (kHc >= 1u && kHc <= kMaxHc) && (kD >= kDTile && kD <= kMaxHidden) &&
               ((kD % kDTile) == 0u) && (kR >= 16u && kR <= kMaxLowrank) && ((kR % 16u) == 0u) &&
               l1_end <= kL1UsableBytes && l0a_end <= kL0ABytes && l0b_end <= kL0BBytes &&
               l0c_end <= kL0CBytes && in_bank(u_f0_0, kChunkF32Bytes, 0u) &&
               in_bank(inv_hc_f, kChunkF32Bytes, 0u) && in_bank(sig_f0, kChunkF32Bytes, 1u) &&
               in_bank(acc_f, kAccF32Bytes, 1u) && in_bank(out_bf_0, kChunkBfBytes, 1u) &&
               in_bank(out_bf_1, kChunkBfBytes, 1u) && in_bank(hn_f0, kChunkF32Bytes, 2u) &&
               in_bank(tmp_f0, kChunkF32Bytes, 2u) &&
               (kPairB < 2u ||
                (in_bank(u_f1_1, kChunkF32Bytes, 0u) && in_bank(sig_f1, kChunkF32Bytes, 1u) &&
                 in_bank(hn_f1, kChunkF32Bytes, 2u) && in_bank(tmp_f1, kChunkF32Bytes, 2u))) &&
               is_bg(u_f0_0, 0u) && is_bg(u_f1_0, 0u) && is_bg(u_f0_1, 0u) && is_bg(u_f1_1, 0u) &&
               is_bg(inv_hc_f, 1u) && is_bg(sig_f0, 0u) && is_bg(sig_f1, 0u) && is_bg(acc_f, 1u) &&
               is_bg(hn_f0, 1u) && is_bg(hn_f1, 1u) && is_bg(tmp_f0, 0u) && is_bg(tmp_f1, 0u);
    }
};

// ---------------------------------------------------------------------------
// 2F. HC Mix Small-M Single-Launch Fused (Down+SiLU -> SyncAll -> Up+Epilogue)
// ---------------------------------------------------------------------------
// Fuses both 1C2V stages into ONE kernel launch for M <= 64, eliminating inter-kernel
// launch overhead, redundant L1 zeroing, dcci flushes, and 4x per-branch CrossCore walls.
template <uint32_t HcCount, uint32_t HiddenSize, uint32_t LowRank> struct HcMixFusedPlan {
    static constexpr uint32_t kHc = HcCount;
    static constexpr uint32_t kD = HiddenSize;
    static constexpr uint32_t kK = HcCount * HiddenSize;
    static constexpr uint32_t kR = LowRank;
    static constexpr uint32_t kMaxM = kMixFusedMaxM;

    // Phase 1 (Down): NTile=16, dynamic wide-M16 KPanel=2048/DotK=512 vs 1024/256
    static constexpr uint32_t kNTile = 16u;
    static constexpr uint32_t kKPanel = (kK < 1024u) ? kK : 1024u;
    static constexpr uint32_t kDotK1 = (kKPanel < 256u) ? kKPanel : 256u;
    static constexpr uint32_t p1_l1_a_0 = 0u;
    static constexpr uint32_t p1_l1_a_1 = align_up(p1_l1_a_0 + kMaxM * kKPanel * 2u, 512u);
    static constexpr uint32_t p1_l1_b_0 = align_up(p1_l1_a_1 + kMaxM * kKPanel * 2u, 512u);
    static constexpr uint32_t p1_l1_b_1 = align_up(p1_l1_b_0 + kNTile * kKPanel * 2u, 512u);
    static constexpr uint32_t p1_l1_end = p1_l1_b_1 + kNTile * kKPanel * 2u;
    static constexpr uint32_t p1_l0a_stride = kMaxM * kDotK1 * 2u;
    static constexpr uint32_t p1_l0b_stride = kNTile * ((kK >= 2048u) ? 512u : kDotK1) * 2u;
    static constexpr uint32_t p1_l0c_stride = kMaxM * kNTile * 4u;
    static constexpr uint32_t kP1SlotFloats = kMaxM * kNTile;

    // Phase 2 (Up): DTile in {128, 64}, batched all-branch handoff (up to 4 branches/handoff)
    static constexpr uint32_t kDTile = hc_mix_up_dtile(HiddenSize);
    static constexpr uint32_t kSubD = kDTile / 2u;
    static constexpr uint32_t kDotK2 = (kR < 128u) ? kR : 128u;
    static constexpr uint32_t kBatchB = (kHc <= 4u) ? kHc : 4u;
    static constexpr uint32_t p2_l1_z = 0u;
    static constexpr uint32_t p2_l1_w_0 = align_up(p2_l1_z + kMaxM * kR * 2u, 512u);
    static constexpr uint32_t p2_l1_w_1 = align_up(p2_l1_w_0 + kDTile * kR * 2u, 512u);
    static constexpr uint32_t p2_l1_end = p2_l1_w_1 + kDTile * kR * 2u;
    static constexpr uint32_t p2_l0a_bytes = kMaxM * kR * 2u;
    static constexpr uint32_t p2_l0b_stride = kDTile * kDotK2 * 2u;
    static constexpr uint32_t p2_l0c_stride = kMaxM * kDTile * 4u;
    static constexpr uint32_t kP2SlotFloats = kBatchB * kMaxM * kDTile;

    // Shared L2 workspace: ws_z at 0, per-core buffers after kZBytes
    static constexpr uint32_t kZBytes = hc_mix_fused_z_bytes();
    static constexpr uint32_t kWsCoreBytes = hc_mix_fused_ws_core_bytes(HcCount, HiddenSize);
    static constexpr uint32_t kWsCoreFloats = kWsCoreBytes / uint32_t(sizeof(float));

    // AIV UB (reused cleanly across Phase 1 and Phase 2 after SyncAll)
    // Phase 2 AIV UB (also hosts Phase 1's tiny <= 2 KiB buffers cleanly)
    static constexpr uint32_t kTileElems = kMaxM * kSubD;
    static constexpr uint32_t kBfBytes =
        align_up(kTileElems * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kF32Bytes =
        align_up(kTileElems * uint32_t(sizeof(float)), kUbBgPeriod);

    // Bank 0: hn_bf_all [kBatchB][kMaxM, kSubD] BF16 (<= 32 KiB) + double-buffered u_f[2] (BG0)
    static constexpr uint32_t ub_hn_bf_all = 0u;
    static constexpr uint32_t ub_u_f_0 = align_bg0(ub_hn_bf_all + kBatchB * kBfBytes);
    static constexpr uint32_t ub_u_f_1 = ub_u_f_0 + kF32Bytes;
    static constexpr uint32_t ub_bank0_end = ub_u_f_1 + kF32Bytes;

    // Bank 1: acc_f (BG1), sig_f (BG0), double-buffered MTE3 out_bf[0..1]
    static constexpr uint32_t ub_acc_f = align_bg1(kUbBankBytes);
    static constexpr uint32_t ub_sig_f = align_bg0(ub_acc_f + kF32Bytes);
    static constexpr uint32_t ub_out_bf_0 = align_bg0(ub_sig_f + kF32Bytes);
    static constexpr uint32_t ub_out_bf_1 = ub_out_bf_0 + kBfBytes;
    static constexpr uint32_t ub_bank1_end = ub_out_bf_1 + kBfBytes;

    // Bank 2: hn_f (BG1), tmp_f (BG0), inv_hc_f (BG1, also ones for Phase 1)
    static constexpr uint32_t ub_hn_f = align_bg1(2u * kUbBankBytes);
    static constexpr uint32_t ub_tmp_f = align_bg0(ub_hn_f + kF32Bytes);
    static constexpr uint32_t ub_inv_hc_f = align_bg1(ub_tmp_f + kF32Bytes);
    static constexpr uint32_t ub_bank2_end = ub_inv_hc_f + kF32Bytes;

    static constexpr bool fits() {
        return (kHc >= 1u && kHc <= kMaxHc) && (kD >= 64u && kD <= kMaxHidden) &&
               ((kD % 64u) == 0u) && (kK <= 65535u) && (kR >= 16u && kR <= kMaxLowrank) &&
               ((kR % 16u) == 0u) && p1_l1_end <= kL1UsableBytes && p2_l1_end <= kL1UsableBytes &&
               (2u * p1_l0a_stride) <= kL0ABytes && p2_l0a_bytes <= kL0ABytes &&
               (2u * p1_l0b_stride) <= kL0BBytes && (2u * p2_l0b_stride) <= kL0BBytes &&
               (2u * p1_l0c_stride) <= kL0CBytes && (2u * p2_l0c_stride) <= kL0CBytes &&
               in_bank(ub_hn_bf_all, kBatchB * kBfBytes, 0u) &&
               in_bank(ub_u_f_0, kF32Bytes, 0u) && in_bank(ub_u_f_1, kF32Bytes, 0u) &&
               in_bank(ub_acc_f, kF32Bytes, 1u) && in_bank(ub_sig_f, kF32Bytes, 1u) &&
               in_bank(ub_out_bf_0, kBfBytes, 1u) && in_bank(ub_out_bf_1, kBfBytes, 1u) &&
               in_bank(ub_hn_f, kF32Bytes, 2u) && in_bank(ub_tmp_f, kF32Bytes, 2u) &&
               in_bank(ub_inv_hc_f, kF32Bytes, 2u) && is_bg(ub_u_f_0, 0u) && is_bg(ub_u_f_1, 0u) &&
               is_bg(ub_acc_f, 1u) && is_bg(ub_sig_f, 0u) && is_bg(ub_hn_f, 1u) &&
               is_bg(ub_tmp_f, 0u) && is_bg(ub_inv_hc_f, 1u);
    }
};

} // namespace qwen4_hc
