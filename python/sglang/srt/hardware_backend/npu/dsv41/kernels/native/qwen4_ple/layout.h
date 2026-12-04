#pragma once
#include <cstdint>
#include <qwen4_common/layout.h>

namespace qwen4_ple {
#if defined(__NPU_ARCH__)
#define QWEN4_PLE_API __aicore__
#else
#define QWEN4_PLE_API
#endif

using qwen4_common::align_up;
using qwen4_common::in_bank;
using qwen4_common::is_bg;
using qwen4_common::kDmaBlockBytes;
using qwen4_common::kFp16VecElems;
using qwen4_common::kFp32VecElems;
using qwen4_common::kFractalElems;
using qwen4_common::kRepeatBlocks;
using qwen4_common::kUbBankBytes;
using qwen4_common::kUbBytes;
using qwen4_common::kVecBlockBytes;

inline constexpr uint32_t kFp32BlockElems = kDmaBlockBytes / sizeof(float);
inline constexpr uint32_t kUbBgBytes = kVecBlockBytes;
inline constexpr uint32_t kUbBgPeriod = 2u * kUbBgBytes;

inline constexpr uint32_t kShortConvMaxDecodeW = 8u;
inline constexpr uint32_t kShortConvPrefillTileC = 32u;
inline constexpr uint32_t kShortConvPrefillTileW = 128u;

QWEN4_PLE_API inline constexpr uint32_t dev_align_up(uint32_t v, uint32_t a) {
    return ((v + a - 1u) / a) * a;
}

QWEN4_PLE_API inline constexpr uint32_t align_bg0(uint32_t off) {
    return dev_align_up(off, kUbBgPeriod);
}

QWEN4_PLE_API inline constexpr uint32_t align_bg1(uint32_t off) {
    const uint32_t base = dev_align_up(off, kUbBgBytes);
    return (base & (kUbBgPeriod - 1u)) == kUbBgBytes ? base : (base + kUbBgBytes);
}

QWEN4_PLE_API inline constexpr uint32_t short_conv_decode_tile_c(uint32_t kernel_size,
                                                                 uint32_t dilation) {
    const uint32_t max_l = (kernel_size - 1u) * dilation + kShortConvMaxDecodeW;
    return (max_l <= 36u) ? 256u : 128u;
}

// ---------------------------------------------------------------------------
// 1. Batched UVA BF16 Gather Plan (3-Bank ping-pong MTE2 <-> MTE3)
// ---------------------------------------------------------------------------
template <uint32_t Dim> struct GatherPlan {
    static constexpr uint32_t kDim = Dim;
    static constexpr uint32_t kRowBytes = Dim * uint32_t(sizeof(uint16_t));
    static constexpr bool kAligned32 = (kRowBytes % kDmaBlockBytes) == 0u;
    static constexpr uint32_t kUbRowBytes = align_up(kRowBytes, kDmaBlockBytes);
    static constexpr uint32_t kMaxBatchUb = kUbBankBytes / kUbRowBytes;
    static constexpr uint32_t kMaxBatchRows =
        kMaxBatchUb >= 32u ? 32u : (kMaxBatchUb >= 1u ? kMaxBatchUb : 1u);
    static constexpr uint32_t kSlotBytes = kMaxBatchRows * kUbRowBytes;

    // Bank 0: slot 0, Bank 1: slot 1, Bank 2: pre-zeroed fallback row
    static constexpr uint32_t slot0 = 0u;
    static constexpr uint32_t slot1 = kUbBankBytes;
    static constexpr uint32_t zero_buf = 2u * kUbBankBytes;

    static constexpr bool fits() {
        return in_bank(slot0, kSlotBytes, 0u) && in_bank(slot1, kSlotBytes, 1u) &&
               in_bank(zero_buf, kUbRowBytes, 2u);
    }
};

// ---------------------------------------------------------------------------
// 2. Grouped Gemma RMSNorm Plan (3-Bank double-buffered MTE2/V/MTE3, BG0xBG1)
// ---------------------------------------------------------------------------
template <uint32_t GroupSize> struct GroupedNormPlan {
    static constexpr uint32_t kGroup = GroupSize;
    static constexpr bool kSinglePass =
        (GroupSize <= 4096u) && ((GroupSize % kFp32VecElems) == 0u);
    static constexpr uint32_t kTileElems = kSinglePass ? GroupSize : 2048u;
    static constexpr uint32_t kBfBytes =
        align_up(kTileElems * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kF32Bytes =
        align_up(kTileElems * uint32_t(sizeof(float)), kUbBgPeriod);

    // Bank 0: MTE2 input buffers only (double-buffered x_bf[0..1] + w_bf)
    static constexpr uint32_t x_bf_0 = 0u;
    static constexpr uint32_t x_bf_1 = x_bf_0 + kBfBytes;
    static constexpr uint32_t w_bf = x_bf_1 + kBfBytes;
    static constexpr uint32_t bank0_end = w_bf + kBfBytes;

    // Bank 1: FP32 primary vector buffer (BG0), isolated from DMA banks
    static constexpr uint32_t x_f = kUbBankBytes;
    static constexpr uint32_t bank1_end = x_f + kF32Bytes;

    // Bank 2: FP32 scratch sq (BG0), cached (1+w) (BG1), stat/ones, MTE3 out_bf[0..1]
    static constexpr uint32_t sq_f = 2u * kUbBankBytes;
    static constexpr uint32_t w_f = align_bg1(sq_f + kF32Bytes);
    static constexpr uint32_t stat = align_bg0(w_f + kF32Bytes);
    static constexpr uint32_t ones = align_bg1(stat + kVecBlockBytes);
    static constexpr uint32_t out_bf_0 = align_bg0(ones + kVecBlockBytes);
    static constexpr uint32_t out_bf_1 = align_bg0(out_bf_0 + kBfBytes);
    static constexpr uint32_t bank2_end = out_bf_1 + kBfBytes;

    static constexpr bool fits() {
        return in_bank(x_bf_0, kBfBytes, 0u) && in_bank(x_bf_1, kBfBytes, 0u) &&
               in_bank(w_bf, kBfBytes, 0u) && in_bank(x_f, kF32Bytes, 1u) &&
               in_bank(sq_f, kF32Bytes, 2u) && in_bank(w_f, kF32Bytes, 2u) &&
               in_bank(stat, kVecBlockBytes, 2u) && in_bank(ones, kVecBlockBytes, 2u) &&
               in_bank(out_bf_0, kBfBytes, 2u) && in_bank(out_bf_1, kBfBytes, 2u) &&
               is_bg(x_f, 0u) && is_bg(sq_f, 0u) && is_bg(w_f, 1u) && is_bg(stat, 0u) &&
               is_bg(ones, 1u);
    }
};

// ---------------------------------------------------------------------------
// 3A. Dilated Depthwise Short Conv1d Prefill Plan (W > 8, W-vectorized + 16x16 transpose)
// ---------------------------------------------------------------------------
template <uint32_t KernelSize, uint32_t Dilation> struct ShortConvPrefillPlan {
    static constexpr uint32_t kK = KernelSize;
    static constexpr uint32_t kDil = Dilation;
    static constexpr uint32_t kState = (KernelSize - 1u) * Dilation;
    static constexpr uint32_t kTileC = kShortConvPrefillTileC;
    static constexpr uint32_t kTileW = kShortConvPrefillTileW;
    static constexpr uint32_t kWReps = kTileW / kFp32VecElems;
    static constexpr uint32_t kMaxL = kState + kTileW;
    static constexpr uint32_t kUbLStride = align_up(kMaxL, 16u);
    static constexpr uint32_t kXbfBytes =
        align_up(kTileC * kUbLStride * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kXfBytes =
        align_up(kTileC * kUbLStride * uint32_t(sizeof(float)), kUbBgPeriod);
    static constexpr uint32_t kTileF32Bytes = kTileC * kTileW * uint32_t(sizeof(float));
    static constexpr uint32_t kTileBfBytes = kTileC * kTileW * uint32_t(sizeof(uint16_t));
    static constexpr uint32_t kWbfBytes =
        align_up(kTileC * kK * uint32_t(sizeof(uint16_t)), kVecBlockBytes);
    static constexpr uint32_t kWfBytes =
        align_up(kTileC * kK * uint32_t(sizeof(float)), kVecBlockBytes);
    static constexpr uint32_t kRowOffBytes = kK * kTileW * uint32_t(sizeof(uint32_t));
    static constexpr uint32_t kTransTiles = kTileW / 16u;
    static constexpr uint32_t kTransScratchBytes =
        kTransTiles * kFractalElems * uint32_t(sizeof(uint16_t));

    // Bank 0: double-buffered MTE2 input x_bf[0..1], weights, precomputed 1D tap gather offsets
    static constexpr uint32_t x_bf_0 = 0u;
    static constexpr uint32_t x_bf_1 = x_bf_0 + kXbfBytes;
    static constexpr uint32_t w_bf = x_bf_1 + kXbfBytes;
    static constexpr uint32_t w_f = align_bg0(w_bf + kWbfBytes);
    static constexpr uint32_t row_tap_off = align_bg0(w_f + kWfBytes);
    static constexpr uint32_t bank0_end = row_tap_off + kRowOffBytes;

    // Bank 1: FP32 input patch, FP32 accumulator [kTileC, kTileW], 16x16 transpose scratch
    static constexpr uint32_t x_f = kUbBankBytes;
    static constexpr uint32_t acc_f = align_bg0(x_f + kXfBytes);
    static constexpr uint32_t t_in = align_bg0(acc_f + kTileF32Bytes);
    static constexpr uint32_t t_out = align_bg0(t_in + kTransScratchBytes);
    static constexpr uint32_t bank1_end = t_out + kTransScratchBytes;

    // Bank 2: gathered FP32 tap, pre-transpose BF16 [kTileC, kTileW], double-buffered MTE3 out
    static constexpr uint32_t tap_f = 2u * kUbBankBytes;
    static constexpr uint32_t out_bf_raw = align_bg0(tap_f + kTileF32Bytes);
    static constexpr uint32_t out_t_bf_0 = align_bg0(out_bf_raw + kTileBfBytes);
    static constexpr uint32_t out_t_bf_1 = align_bg0(out_t_bf_0 + kTileBfBytes);
    static constexpr uint32_t bank2_end = out_t_bf_1 + kTileBfBytes;

    static constexpr bool fits() {
        return in_bank(x_bf_0, kXbfBytes, 0u) && in_bank(x_bf_1, kXbfBytes, 0u) &&
               in_bank(w_bf, kWbfBytes, 0u) && in_bank(w_f, kWfBytes, 0u) &&
               in_bank(row_tap_off, kRowOffBytes, 0u) && in_bank(x_f, kXfBytes, 1u) &&
               in_bank(acc_f, kTileF32Bytes, 1u) && in_bank(t_in, kTransScratchBytes, 1u) &&
               in_bank(t_out, kTransScratchBytes, 1u) && in_bank(tap_f, kTileF32Bytes, 2u) &&
               in_bank(out_bf_raw, kTileBfBytes, 2u) && in_bank(out_t_bf_0, kTileBfBytes, 2u) &&
               in_bank(out_t_bf_1, kTileBfBytes, 2u);
    }
};

// ---------------------------------------------------------------------------
// 3B. Dilated Depthwise Short Conv1d Decode/Verify Plan (W <= 8, wide kTileC)
// ---------------------------------------------------------------------------
template <uint32_t KernelSize, uint32_t Dilation> struct ShortConvDecodePlan {
    static constexpr uint32_t kK = KernelSize;
    static constexpr uint32_t kDil = Dilation;
    static constexpr uint32_t kState = (KernelSize - 1u) * Dilation;
    static constexpr uint32_t kMaxW = kShortConvMaxDecodeW;
    static constexpr uint32_t kMaxL = kState + kMaxW;
    static constexpr uint32_t kTileC = short_conv_decode_tile_c(KernelSize, Dilation);
    static constexpr uint32_t kCReps = kTileC / kFp32VecElems;
    static constexpr uint32_t kXbfBytes =
        align_up(kTileC * kMaxL * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kXfBytes =
        align_up(kTileC * kMaxL * uint32_t(sizeof(float)), kUbBgPeriod);
    static constexpr uint32_t kWbfBytes =
        align_up(kTileC * kK * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kWfBytes =
        align_up(kTileC * kK * uint32_t(sizeof(float)), kUbBgPeriod);
    static constexpr uint32_t kVecF32Bytes =
        align_up(kTileC * uint32_t(sizeof(float)), kUbBgPeriod);
    static constexpr uint32_t kOutBfBytes =
        align_up(kMaxW * kTileC * uint32_t(sizeof(uint16_t)), kUbBgPeriod);

    // Bank 0: double-buffered MTE2 input x_bf[0..1], w_bf, gather index arrays
    static constexpr uint32_t x_bf_0 = 0u;
    static constexpr uint32_t x_bf_1 = x_bf_0 + kXbfBytes;
    static constexpr uint32_t w_bf = x_bf_1 + kXbfBytes;
    static constexpr uint32_t base_off = align_bg0(w_bf + kWbfBytes);
    static constexpr uint32_t tap_off = align_bg0(base_off + kVecF32Bytes);
    static constexpr uint32_t w_off = align_bg0(tap_off + kVecF32Bytes);
    static constexpr uint32_t bank0_end = w_off + kK * kVecF32Bytes;

    // Bank 1: FP32 input patch, raw weights, gathered tap (all BG0)
    static constexpr uint32_t x_f = kUbBankBytes;
    static constexpr uint32_t w_raw_f = align_bg0(x_f + kXfBytes);
    static constexpr uint32_t tap_f = align_bg0(w_raw_f + kWfBytes);
    static constexpr uint32_t bank1_end = tap_f + kVecF32Bytes;

    // Bank 2: FP32 acc (BG0), prod (BG1), deinterleaved weights (all BG1), MTE3 out_bf[0..1]
    static constexpr uint32_t acc_f = 2u * kUbBankBytes;
    static constexpr uint32_t prod_f = align_bg1(acc_f + kVecF32Bytes);
    static constexpr uint32_t w_tap_f = align_bg1(prod_f + kVecF32Bytes);
    static constexpr uint32_t out_bf_0 = align_bg0(w_tap_f + kK * kVecF32Bytes);
    static constexpr uint32_t out_bf_1 = align_bg0(out_bf_0 + kOutBfBytes);
    static constexpr uint32_t bank2_end = out_bf_1 + kOutBfBytes;

    static constexpr bool fits() {
        return in_bank(x_bf_0, kXbfBytes, 0u) && in_bank(x_bf_1, kXbfBytes, 0u) &&
               in_bank(w_bf, kWbfBytes, 0u) && in_bank(base_off, kVecF32Bytes, 0u) &&
               in_bank(tap_off, kVecF32Bytes, 0u) && in_bank(w_off, kK * kVecF32Bytes, 0u) &&
               in_bank(x_f, kXfBytes, 1u) && in_bank(w_raw_f, kWfBytes, 1u) &&
               in_bank(tap_f, kVecF32Bytes, 1u) && in_bank(acc_f, kVecF32Bytes, 2u) &&
               in_bank(prod_f, kVecF32Bytes, 2u) && in_bank(w_tap_f, kK * kVecF32Bytes, 2u) &&
               in_bank(out_bf_0, kOutBfBytes, 2u) && in_bank(out_bf_1, kOutBfBytes, 2u) &&
               is_bg(tap_f, 0u) && is_bg(acc_f, 0u) && is_bg(prod_f, 1u) && is_bg(w_tap_f, 1u);
    }
};

} // namespace qwen4_ple
