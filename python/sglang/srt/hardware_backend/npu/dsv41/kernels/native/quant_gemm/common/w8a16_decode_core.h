#pragma once
#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include <common/device.h>
#include <quant_gemm/common/w8a16_storage.h>

namespace w8a16 {
using namespace AscendC;
using native_device::ub_ptr;

inline constexpr int kVectorHalfElements = 128;
inline constexpr int kVectorFloatElements = 64;

template <bool kBf16, int kPanelK, int kRows, int kColumns> struct DecodeTraits {
    static constexpr Storage kMem{kRows, kColumns, kPanelK, kBf16};
};

// Shared 3-Bank zero-conflict AIV INT8 G256 -> FP16/BF16 dequantization chunk.
// Bank 0: double-buffered INT8 weights. Bank 1: double-buffered decoded half/bf16.
// Bank 2: 8192-elem FP32 ping-pong cast scratch (BF16 only) + odd-BG FP16 scales.
template <bool kBf16, int kPanelK, int kRows, int kColumns>
__aicore__ inline void decode_w8a16_chunk(int slot, int inner, int output_slot,
                                          bool wait_mte3, bool release_input) {
    constexpr Storage kMem = DecodeTraits<kBf16, kPanelK, kRows, kColumns>::kMem;
    constexpr int kScaleDepth = kPanelK < kGroup ? kPanelK : kGroup;
    constexpr bool kBarrierFree = kMem.chunk_elements >= kCastChunkElements;
    constexpr int kHalfCast = kCastChunkElements / 2;
    static_assert((kMem.decoded_offset & (2 * kUbBgStride - 1)) == 0 &&
                  (kMem.cast_offset & (2 * kUbBgStride - 1)) == 0 &&
                  (kMem.scale_offset & (2 * kUbBgStride - 1)) == kUbBgStride &&
                  kMem.scale_elements * 2 <= kUbBgStride);
    static_assert(!kBarrierFree || kMem.chunk_elements % kCastChunkElements == 0);
    const int first = inner * kMem.chunk_elements;
    if (wait_mte3)
        wait_flag(PIPE_MTE3, PIPE_V, ::event_t(output_slot));
    if (!inner) {
        wait_flag(PIPE_MTE2, PIPE_V, ::event_t(slot));
        wait_flag(PIPE_MTE2, PIPE_V, ::event_t(slot + kSlots));
    }
    auto decoded = ub_ptr<half>(kMem.decoded_offset + output_slot * kMem.chunk_elements * 2);
    asc_int82half(decoded, ub_ptr<int8_t>(slot * kMem.local_elements + first),
                  uint8_t(kMem.chunk_elements / kVectorHalfElements), 1, 1, 8, 4);
    if (release_input)
        set_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
    if constexpr (!kBarrierFree)
        pipe_barrier(PIPE_V);
    auto scale = ub_ptr<half>(kMem.scale_offset + slot * kMem.scale_stride) +
                 first / (kScaleDepth * kC0) * kC0;
#pragma unroll
    for (int group = 0; group < kMem.chunk_elements / (kScaleDepth * kC0); ++group)
        asc_mul(decoded + group * kScaleDepth * kC0, decoded + group * kScaleDepth * kC0,
                scale + group * kC0, uint8_t(kScaleDepth * kC0 / kVectorHalfElements),
                1, 1, 0, 8, 8, 0);
    if (release_input)
        set_flag(PIPE_V, PIPE_MTE2, ::event_t(slot + kSlots));
    if constexpr (kBf16) {
        auto fp32 = ub_ptr<float>(kMem.cast_offset);
        if constexpr (kBarrierFree) {
            // Ping-pong two 4096-elem (64-cycle) FP32 halves to space producer/consumer without barriers.
#pragma unroll
            for (int offset = 0; offset < kMem.chunk_elements; offset += kCastChunkElements) {
                asc_half2float(fp32, decoded + offset,
                               uint8_t(kHalfCast / kVectorFloatElements), 1, 1, 8, 4);
                asc_half2float(fp32 + kHalfCast, decoded + offset + kHalfCast,
                               uint8_t(kHalfCast / kVectorFloatElements), 1, 1, 8, 4);
                asc_float2bfloat16_rn(reinterpret_cast<__ubuf__ bfloat16_t *>(decoded + offset),
                                      fp32, uint8_t(kHalfCast / kVectorFloatElements), 1, 1, 4, 8);
                asc_float2bfloat16_rn(
                    reinterpret_cast<__ubuf__ bfloat16_t *>(decoded + offset + kHalfCast),
                    fp32 + kHalfCast, uint8_t(kHalfCast / kVectorFloatElements), 1, 1, 4, 8);
            }
        } else {
            pipe_barrier(PIPE_V);
            asc_half2float(fp32, decoded,
                           uint8_t(kMem.chunk_elements / kVectorFloatElements), 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            asc_float2bfloat16_rn(reinterpret_cast<__ubuf__ bfloat16_t *>(decoded), fp32,
                                  uint8_t(kMem.chunk_elements / kVectorFloatElements), 1, 1, 4, 8);
        }
    }
    set_flag(PIPE_V, PIPE_MTE3, ::event_t(output_slot));
}
} // namespace w8a16
