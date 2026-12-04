#pragma once
#include <cstdint>
#include <common/arch2201.h>

namespace qwen4_ple {
#if defined(__NPU_ARCH__)
#define QWEN4_PLE_API __aicore__
#else
#define QWEN4_PLE_API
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

QWEN4_PLE_API inline constexpr uint32_t align_up(uint32_t v, uint32_t a) {
    return (v + a - 1) / a * a;
}
QWEN4_PLE_API inline constexpr uint32_t align_bg0(uint32_t off) {
    return align_up(off, kUbBgPeriod);
}
QWEN4_PLE_API inline constexpr uint32_t align_bg1(uint32_t off) {
    const uint32_t base = align_up(off, kUbBgBytes);
    return (base & (kUbBgPeriod - 1)) == kUbBgBytes ? base : base + kUbBgBytes;
}

// ---------------------------------------------------------------------------
// 1. Batched UVA BF16 Gather Layout (3-Bank ping-pong MTE2 <-> MTE3)
// ---------------------------------------------------------------------------
template <uint32_t Dim> struct GatherLayout {
    static constexpr uint32_t kDim = Dim;
    static constexpr uint32_t kRowBytes = Dim * sizeof(uint16_t);
    static constexpr bool kAligned32 = (kRowBytes % kDmaBlockBytes) == 0;
    static constexpr uint32_t kUbRowBytes = align_up(kRowBytes, kDmaBlockBytes);
    static constexpr uint32_t kMaxBatch = kUbBankBytes / kUbRowBytes;
    static constexpr uint32_t kBatchRows =
        kMaxBatch >= 32 ? 32 : (kMaxBatch >= 1 ? kMaxBatch : 1);
    static constexpr uint32_t kSlotBytes = kBatchRows * kUbRowBytes;

    // Bank 0: slot 0, Bank 1: slot 1, Bank 2: pre-zeroed row buffer
    static constexpr uint32_t slot0 = 0;
    static constexpr uint32_t slot1 = kUbBankBytes;
    static constexpr uint32_t zero_buf = 2 * kUbBankBytes;
    static constexpr uint32_t total_bytes = zero_buf + kUbRowBytes;

    static constexpr bool fits() {
        return kSlotBytes <= kUbBankBytes && kUbRowBytes <= (kUbBank2Limit - 2 * kUbBankBytes);
    }
};

// ---------------------------------------------------------------------------
// 2. Grouped Gemma RMSNorm Layout (3-Bank, BG0 x BG1 zero-conflict)
// ---------------------------------------------------------------------------
template <uint32_t GroupSize> struct GroupedNormLayout {
    static constexpr uint32_t kGroup = GroupSize;
    static constexpr bool kSinglePass = (GroupSize <= 4096) && (GroupSize % 64 == 0);
    static constexpr uint32_t kTileElems = kSinglePass ? GroupSize : 2048;
    static constexpr uint32_t kBf16Bytes = align_up(kTileElems * sizeof(uint16_t), kUbBgPeriod);
    static constexpr uint32_t kF32Bytes = align_up(kTileElems * sizeof(float), kUbBgPeriod);

    // Bank 0: BF16 DMA buffers (x, w, out[0..1])
    static constexpr uint32_t x_bf16 = 0;
    static constexpr uint32_t w_bf16 = x_bf16 + kBf16Bytes;
    static constexpr uint32_t out_bf16_0 = w_bf16 + kBf16Bytes;
    static constexpr uint32_t out_bf16_1 = out_bf16_0 + kBf16Bytes;
    static constexpr uint32_t bank0_end = out_bf16_1 + kBf16Bytes;

    // Bank 1: FP32 input & output (BG0)
    static constexpr uint32_t x_f32 = kUbBankBytes;
    static constexpr uint32_t out_f32 = align_bg0(x_f32 + kF32Bytes);
    static constexpr uint32_t bank1_end = out_f32 + kF32Bytes;

    // Bank 2: FP32 scratch sq (BG0), cached (1 + w) (BG1!), stat/ones
    static constexpr uint32_t sq_f32 = 2 * kUbBankBytes;
    static constexpr uint32_t w_f32 = align_bg1(sq_f32 + kF32Bytes);
    static constexpr uint32_t stat = align_bg0(w_f32 + kF32Bytes);
    static constexpr uint32_t ones = align_bg1(stat + kVectorRepeatBytes);
    static constexpr uint32_t bank2_end = ones + kVectorRepeatBytes;

    static constexpr bool fits() {
        return bank0_end <= kUbBankBytes && bank1_end <= 2 * kUbBankBytes &&
               bank2_end <= kUbBank2Limit;
    }
};

// ---------------------------------------------------------------------------
// 3. Dilated Depthwise Short Conv1d Layout (3-Bank, K<=8, d<=8)
// ---------------------------------------------------------------------------
template <uint32_t KernelSize, uint32_t Dilation> struct ShortConvLayout {
    static constexpr uint32_t kK = KernelSize;
    static constexpr uint32_t kDil = Dilation;
    static constexpr uint32_t kState = (KernelSize - 1) * Dilation;
    static constexpr uint32_t kTileC = 64;
    static constexpr uint32_t kTileW = 64;
    static constexpr uint32_t kMaxL = kState + kTileW;
    static constexpr uint32_t kMaxLStride = align_up(kMaxL, 16); // multiple of 32B in BF16

    // Bank 0: BF16 DMA + gather index buffers
    static constexpr uint32_t w_bf16 = 0;
    static constexpr uint32_t x_bf16 = align_bg0(w_bf16 + align_up(kTileC * kK * 2, 256));
    static constexpr uint32_t out_bf16_0 =
        align_bg0(x_bf16 + align_up(kTileC * kMaxLStride * 2, 256));
    static constexpr uint32_t out_bf16_1 = out_bf16_0 + 256;
    static constexpr uint32_t base_off = out_bf16_1 + 256;
    static constexpr uint32_t tap_off = base_off + 256;
    static constexpr uint32_t w_off = tap_off + 256;
    static constexpr uint32_t bank0_end = w_off + kK * 256;

    // Bank 1: FP32 input patch, raw weight, gathered tap (BG0)
    static constexpr uint32_t x_f32 = kUbBankBytes;
    static constexpr uint32_t w_raw_f32 = align_bg0(x_f32 + kTileC * kMaxLStride * 4);
    static constexpr uint32_t tap_f32 = align_bg0(w_raw_f32 + align_up(kTileC * kK * 4, 256));
    static constexpr uint32_t bank1_end = tap_f32 + 256;

    // Bank 2: FP32 accumulator (BG0), prod (BG0), deinterleaved weight taps (BG1!)
    static constexpr uint32_t acc_f32 = 2 * kUbBankBytes;
    static constexpr uint32_t prod_f32 = acc_f32 + 512;
    static constexpr uint32_t w_tap_f32 = align_bg1(prod_f32 + 512); // stride 512B -> all BG1!
    static constexpr uint32_t bank2_end = w_tap_f32 + kK * 512;

    static constexpr bool fits() {
        return bank0_end <= kUbBankBytes && bank1_end <= 2 * kUbBankBytes &&
               bank2_end <= kUbBank2Limit;
    }
};

} // namespace qwen4_ple
