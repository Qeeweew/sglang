#pragma once
#include <cstdint>
#include <common/arch2201.h>

namespace elementwise {
#if defined(__NPU_ARCH__)
#define ELEMENTWISE_LAYOUT_API __aicore__
#else
#define ELEMENTWISE_LAYOUT_API
#endif
inline constexpr uint32_t kSlots = 2;
#if defined(ELEMENTWISE_SINGLE_TILE)
inline constexpr uint32_t kActiveSlots = 1;
#else
inline constexpr uint32_t kActiveSlots = kSlots;
#endif
// arch2201 public Vector/DMA widths, checked against SDK in row_pipeline.h.
inline constexpr uint32_t kVectorRepeatBytes = 256, kDmaBlockBytes = 32;
inline constexpr uint32_t kRepeatBlocks = kVectorRepeatBytes / kDmaBlockBytes;
inline constexpr uint32_t kOperandPhaseBytes = kDmaBlockBytes;
inline constexpr uint32_t kFp32BlockElements = kDmaBlockBytes / sizeof(float);
inline constexpr uint32_t kFp32VectorElements = kVectorRepeatBytes / sizeof(float);
inline constexpr uint32_t kUbBankBytes = uint32_t(arch2201::kUbBankBytes);
inline constexpr uint32_t kUbBgBytes = uint32_t(arch2201::kUbBankGroupBytes);
inline constexpr uint32_t kUbBgPeriod = 2 * kUbBgBytes;
inline constexpr uint32_t kUbBank2Limit = uint32_t(arch2201::kUbBytes);
inline constexpr uint32_t kRotaryDim = 64, kRotaryHalf = kRotaryDim / 2;
struct RmsStatistics {
    static constexpr uint32_t inverse = kFp32BlockElements;
};
inline constexpr uint32_t kReductionPanelElements = kFp32VectorElements * kFp32VectorElements;
ELEMENTWISE_LAYOUT_API inline constexpr uint32_t align_elements(uint32_t n) {
    return (n + kFp32VectorElements - 1) / kFp32VectorElements * kFp32VectorElements;
}
ELEMENTWISE_LAYOUT_API inline constexpr uint32_t align_up(uint32_t value, uint32_t align) {
    return (value + align - 1) / align * align;
}
ELEMENTWISE_LAYOUT_API inline constexpr uint32_t align_bg0(uint32_t offset) {
    return align_up(offset, kUbBgPeriod);
}
ELEMENTWISE_LAYOUT_API inline constexpr uint32_t align_bg1(uint32_t offset) {
    const uint32_t base = align_up(offset, kUbBgBytes);
    return (base & (kUbBgPeriod - 1)) == kUbBgBytes ? base : base + kUbBgBytes;
}
struct RmsLayout {
    uint32_t raw, packed, weight_raw, weight, value, work, scratch, stat, bytes;
    ELEMENTWISE_LAYOUT_API constexpr explicit RmsLayout(uint32_t width, uint32_t slots = kSlots)
        : raw(0), packed(raw + slots * width * sizeof(uint16_t)),
          weight_raw(packed + slots * width * sizeof(uint16_t)),
          // Independent FP32 operands occupy different DMA-block phases;
          // the resource arena stays fixed for all runtime row widths.
          weight(weight_raw + width * sizeof(uint16_t) + kOperandPhaseBytes),
          value(weight + width * sizeof(float) + kOperandPhaseBytes),
          work(value + width * sizeof(float) + kOperandPhaseBytes),
          scratch(work + width * sizeof(float) + kOperandPhaseBytes),
          stat(scratch + 2 * kFp32VectorElements * sizeof(float) + kOperandPhaseBytes),
          bytes(stat + 2 * kFp32VectorElements * sizeof(float)) {}
};
// 3-Bank (64 KiB each) zero-conflict layout for unified whole-row split/single
// RMSNorm + optional tail-64 KV RoPE.
//   Bank 0 [0x00000, 0x10000): double-buffered raw BF16 input, resident FP32
//     weights (BG1), broadcast inv_rms blocks (BG1), optional RoPE trig & LUTs.
//   Bank 1 [0x10000, 0x20000): FP32 value (BG0), reduction scratch (BG0),
//     stat (BG0), ones (BG1), optional RoPE FP32 working buffers.
//   Bank 2 [0x20000, 0x2FF00): FP32 work (BG0), double-buffered BF16 outputs.
struct WholeRowLayout {
    uint32_t raw, raw_slot_bytes;
    uint32_t w1, w2, brcb;
    uint32_t cos_raw, trig_slot_bytes, sin_raw, swap_ids, trig_ids;
    uint32_t bank0_end;

    uint32_t value, scratch, stat, ones;
    uint32_t rope_f, rope_sw, rope_cos, rope_sin;
    uint32_t bank1_end;

    uint32_t work, out_first, out_first_slot_bytes, out_second, out_second_slot_bytes;
    uint32_t bank2_end;

    ELEMENTWISE_LAYOUT_API constexpr WholeRowLayout(uint32_t first_width, uint32_t second_width,
                                                    uint32_t chunk_rows, bool with_rope)
        : raw(0),
          raw_slot_bytes(chunk_rows * (first_width + second_width) * sizeof(uint16_t)),
          w1(align_bg1(raw + kSlots * raw_slot_bytes)),
          w2(align_bg1(w1 + first_width * sizeof(float))),
          brcb(align_bg1(w2 + second_width * sizeof(float))),
          cos_raw(align_up(brcb + 3 * kVectorRepeatBytes, kDmaBlockBytes)),
          trig_slot_bytes(with_rope ? chunk_rows * kRotaryHalf * sizeof(float) : 0),
          sin_raw(cos_raw + kSlots * trig_slot_bytes),
          swap_ids(sin_raw + kSlots * trig_slot_bytes),
          trig_ids(swap_ids + (with_rope ? chunk_rows * kRotaryDim * sizeof(int32_t) : 0)),
          bank0_end(trig_ids + (with_rope ? chunk_rows * kRotaryDim * sizeof(int32_t) : 0)),

          value(kUbBankBytes),
          scratch(align_bg0(value + chunk_rows * (first_width + second_width) * sizeof(float))),
          stat(align_bg0(scratch + 2 * chunk_rows * kVectorRepeatBytes)),
          ones(align_bg1(stat + kVectorRepeatBytes)),
          rope_f(align_bg0(ones + kVectorRepeatBytes)),
          rope_sw(align_bg1(rope_f + (with_rope ? chunk_rows * kRotaryDim * sizeof(float) : 0))),
          rope_cos(align_bg0(rope_sw + (with_rope ? chunk_rows * kRotaryDim * sizeof(float) : 0))),
          rope_sin(align_bg1(rope_cos + (with_rope ? chunk_rows * kRotaryDim * sizeof(float) : 0))),
          bank1_end(rope_sin + (with_rope ? chunk_rows * kRotaryDim * sizeof(float) : 0)),

          work(2 * kUbBankBytes),
          out_first(align_bg0(work + chunk_rows * (first_width + second_width) * sizeof(float))),
          out_first_slot_bytes(chunk_rows * first_width * sizeof(uint16_t)),
          out_second(align_bg0(out_first + kSlots * out_first_slot_bytes)),
          out_second_slot_bytes(chunk_rows * second_width * sizeof(uint16_t)),
          bank2_end(out_second + kSlots * out_second_slot_bytes) {}

    ELEMENTWISE_LAYOUT_API constexpr bool fits() const {
        return bank0_end <= kUbBankBytes && bank1_end <= 2 * kUbBankBytes &&
               bank2_end <= kUbBank2Limit;
    }
};
ELEMENTWISE_LAYOUT_API inline constexpr uint32_t split_chunk_rows(uint32_t first_width,
                                                                  uint32_t second_width,
                                                                  bool with_rope) {
    for (uint32_t b = 8; b >= 1; b >>= 1) {
        if (WholeRowLayout(first_width, second_width, b, with_rope).fits())
            return b;
    }
    return 0;
}
ELEMENTWISE_LAYOUT_API inline constexpr uint32_t dual_scatter_chunk_rows(uint32_t width) {
    const uint32_t row_bytes = width * sizeof(uint16_t);
    const uint32_t fit = row_bytes ? kUbBankBytes / row_bytes : 0;
    return fit > 16 ? 16 : fit;
}
static_assert(split_chunk_rows(1280, 512, false) == 4);
static_assert(split_chunk_rows(1280, 512, true) == 4);
static_assert(split_chunk_rows(0, 512, true) == 8);
static_assert(dual_scatter_chunk_rows(512) == 16);
struct WholeRowArgs {
    uint64_t input, first_weight, second_weight;
    uint64_t cosine, sine, rope_tables;
    uint64_t first_out, second_out;
    uint64_t kv_cache, swa_slots;
    uint64_t ring_cache, commit_dst;
    int64_t rows, stride, kv_cache_cap, ring_cache_cap;
    float first_eps, second_eps;
};
struct DualScatterArgs {
    uint64_t values;
    uint64_t swa_slots, kv_cache;
    uint64_t commit_dst, ring_cache;
    int64_t rows, kv_cache_cap, ring_cache_cap;
};
static_assert(sizeof(WholeRowArgs) == 136);
static_assert(sizeof(DualScatterArgs) == 64);
struct SwiGluLayout {
    uint32_t gate_raw, up_raw, packed, gate, up, negative, work, ones, bytes;
    ELEMENTWISE_LAYOUT_API constexpr explicit SwiGluLayout(uint32_t tile_elements,
                                                           uint32_t slots = kSlots)
        : gate_raw(0), up_raw(gate_raw + slots * tile_elements * sizeof(uint16_t)),
          packed(up_raw + slots * tile_elements * sizeof(uint16_t)),
          gate(packed + slots * tile_elements * sizeof(uint16_t)),
          up(gate + tile_elements * sizeof(float)), negative(up + tile_elements * sizeof(float)),
          work(negative + tile_elements * sizeof(float)),
          ones(work + tile_elements * sizeof(float)),
          bytes(ones + kFp32VectorElements * sizeof(float)) {}
};
// One bounded arena covers all legal tiles; dimensions select active bytes.
// This is a resource capacity, not a model width or a JIT specialization.
inline constexpr uint32_t kSwiGluBytesPerElement =
    3 * kSlots * sizeof(uint16_t) + 4 * sizeof(float);
inline constexpr uint32_t kSwiGluTileCapacity =
    (arch2201::kUbBytes - kFp32VectorElements * sizeof(float)) / kSwiGluBytesPerElement /
    kFp32VectorElements * kFp32VectorElements;
static_assert(SwiGluLayout(kSwiGluTileCapacity).bytes <= arch2201::kUbBytes);
ELEMENTWISE_LAYOUT_API inline constexpr uint32_t tile_rows(uint64_t capacity, uint32_t width,
                                                           uint32_t cores) {
    return capacity >= uint64_t(kSlots) * cores &&
                   SwiGluLayout(kSlots * align_elements(width)).bytes <= arch2201::kUbBytes
               ? kSlots
               : 1;
}
#undef ELEMENTWISE_LAYOUT_API
} // namespace elementwise
