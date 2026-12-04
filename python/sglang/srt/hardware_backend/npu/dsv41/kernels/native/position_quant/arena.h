#pragma once
#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include <position_quant/params.h>

namespace position_quant {
// Private, fixed-capacity UB. Allocation is independent of runtime geometry;
// every user owns its dataflow events and explicitly drains consumer pipes.
// Reserve the last hardware ID for immediate tail drains; dataflow uses ID0.
inline constexpr AscendC::TEventID kTailDrainEvent = 7;
inline constexpr uint32_t kBlockFloats = AscendC::ONE_BLK_SIZE / sizeof(float);
inline constexpr uint32_t kVectorFloats = AscendC::ONE_REPEAT_BYTE_SIZE / sizeof(float);
inline constexpr uint32_t kVectorBlocks = AscendC::ONE_REPEAT_BYTE_SIZE / AscendC::ONE_BLK_SIZE;
static_assert(kDmaAlignmentBytes == AscendC::ONE_BLK_SIZE);
struct GatherArena {
    static constexpr uint32_t trig_columns = kRotaryCapacityElements / kRotaryPairElements;
    static constexpr uint32_t trig_bytes = kRotaryPairElements * trig_columns * sizeof(float);
    static constexpr uint32_t cosine = 0;
    static constexpr uint32_t mask = cosine + trig_bytes;
    static constexpr uint32_t mask_bytes = kGatherGroupRows * sizeof(int32_t);
    static constexpr uint32_t slots = mask + mask_bytes;
    static constexpr uint32_t slot_bytes = kGatherGroupRows * sizeof(int64_t);
    static constexpr uint32_t bytes = slots + slot_bytes;
    static_assert(bytes <= arch2201::kUbBytes);
};
struct ScatterArena {
    // Cast emits one full FP16 scale group. Two symmetric conversion slots
    // retain the qualified layout: FP32 source followed by FP16 destination.
    static constexpr uint32_t cast_elements = kScaleGroupRows;
    static constexpr uint32_t source_bytes = cast_elements * sizeof(float);
    static constexpr uint32_t result_bytes = source_bytes;
    static constexpr uint32_t scale_bytes = source_bytes + result_bytes;
};
struct QuantArena {
    static constexpr uint32_t width = kWidthCapacityElements;
    static constexpr uint32_t rotary = kRotaryCapacityElements;
    static constexpr uint32_t bf16_bytes = width * sizeof(bfloat16_t);
    static constexpr uint32_t fp32_bytes = width * sizeof(float);
    static constexpr uint32_t rotary_bytes = rotary * sizeof(float);
    static constexpr uint32_t trig_bytes = kRotaryPairElements * rotary_bytes;
    static constexpr uint32_t offset_bytes = kRotaryPairElements * rotary * sizeof(uint32_t);
    static constexpr uint32_t scale32_bytes = kScaleGroupRows * sizeof(float);
    static constexpr uint32_t scale16_bytes = kScaleGroupRows * sizeof(half);
    static constexpr uint32_t code_bytes = width * sizeof(int8_t);
    static constexpr uint32_t rounded_bytes = width * sizeof(int16_t);
    static constexpr uint32_t input = 0;
    static constexpr uint32_t output = input + bf16_bytes;
    static constexpr uint32_t floats = output + bf16_bytes;
    static constexpr uint32_t work = floats + fp32_bytes;
    static constexpr uint32_t absolute = work + fp32_bytes;
    static constexpr uint32_t reduction = absolute + fp32_bytes;
    static constexpr uint32_t rawtrig = reduction + fp32_bytes;
    static constexpr uint32_t trig = rawtrig + rotary_bytes;
    static constexpr uint32_t swapped = trig + trig_bytes;
    static constexpr uint32_t offsets = swapped + rotary_bytes;
    static constexpr uint32_t signs = offsets + offset_bytes;
    static constexpr uint32_t scale32 = signs + rotary_bytes;
    static constexpr uint32_t scale16 = scale32 + scale32_bytes;
    static constexpr uint32_t codes = scale16 + scale16_bytes;
    static constexpr uint32_t rounded = codes + code_bytes;
    static constexpr uint32_t bytes = rounded + rounded_bytes;
    static_assert(bytes <= arch2201::kUbBytes);
};
// 3-Bank (64 KiB) conflict-free UB layout with BG0/BG1 parity for batched fused
// Indexer K norm + tail RoPE + INT8 quant + destination-group-owned scatter.
struct IndexKScatterArena {
    static constexpr uint32_t kScanChunk = 1024;
    static constexpr uint32_t kMaxBatchRows = 16;
    static constexpr uint32_t kBg = arch2201::kUbBankGroupBytes;         // 256 B
    static constexpr uint32_t kBgPair = 2 * arch2201::kUbBankGroupBytes; // 512 B
    static constexpr uint32_t kWidth = kWidthCapacityElements;           // 2048 floats total batch
    static constexpr uint32_t kBf16Bytes = kWidth * sizeof(bfloat16_t);  // 4096 B
    static constexpr uint32_t kFp32Bytes = kWidth * sizeof(float);       // 8192 B
    static constexpr uint32_t kCodeBytes = kWidth * sizeof(int8_t);      // 2048 B
    static constexpr uint32_t kInt16Bytes = kWidth * sizeof(int16_t);    // 4096 B
    static constexpr uint32_t kBatchRotaryBytes =
        kMaxBatchRows * kRotaryCapacityElements * sizeof(float);         // 4096 B
    static constexpr uint32_t kScanInt32Bytes = kScanChunk * sizeof(int32_t); // 4096 B

    // Bank 0 [0x00000, 0x10000): chunk scan buffers, BF16/INT8 staging, main floats (BG0), stats
    static constexpr uint32_t slots_ub = 0;
    static constexpr uint32_t rope_pos_ub = slots_ub + kScanChunk * sizeof(int64_t);
    static constexpr uint32_t in_bf16 = rope_pos_ub + kScanChunk * sizeof(int64_t);
    static constexpr uint32_t out_bf16 = in_bf16 + kBf16Bytes;
    static constexpr uint32_t codes = out_bf16 + kBf16Bytes;
    static constexpr uint32_t ints = codes + kCodeBytes;
    static constexpr uint32_t floats = ((ints + kInt16Bytes + kBgPair - 1) / kBgPair) * kBgPair;
    static constexpr uint32_t weight_bf16 = floats + kFp32Bytes;
    static constexpr uint32_t stat = weight_bf16 + kBf16Bytes;           // 128 floats = 512 B
    static constexpr uint32_t scale32 = stat + kBgPair;                  // 64 floats = 256 B
    static constexpr uint32_t scale32_brcb = scale32 + kBg;              // 16*8 floats = 512 B
    static constexpr uint32_t scale16_aligned = scale32_brcb + kBgPair;  // 16*16 halves = 512 B
    static constexpr uint32_t kBank0End = scale16_aligned + kBgPair;
    static_assert(kBank0End <= arch2201::kUbBankBytes);
    static_assert((floats & (kBgPair - 1)) == 0);

    // Bank 1 [0x10000, 0x20000): weight_f32 (BG1), work (BG0), absolute (BG1), reduction (BG0)
    static constexpr uint32_t kBank1Base = arch2201::kUbBankBytes;
    static constexpr uint32_t weight_f32 = kBank1Base + kBg;
    static constexpr uint32_t work = weight_f32 + kFp32Bytes + kBg;
    static constexpr uint32_t absolute = work + kFp32Bytes + kBg;
    static constexpr uint32_t reduction = absolute + kFp32Bytes + kBg;
    static constexpr uint32_t kBank1End = reduction + kFp32Bytes;
    static_assert(kBank1End <= 2 * arch2201::kUbBankBytes);
    static_assert((weight_f32 & (kBgPair - 1)) == kBg);
    static_assert((work & (kBgPair - 1)) == 0);
    static_assert((absolute & (kBgPair - 1)) == kBg);
    static_assert((reduction & (kBgPair - 1)) == 0);

    // Bank 2 [0x20000, arch2201::kUbBytes): batched RoPE trig/tables (BG0), swapped (BG1),
    //                                       brcb (BG1), and Vector slot-filter buffers
    static constexpr uint32_t kBank2Base = 2 * arch2201::kUbBankBytes;
    static constexpr uint32_t rawtrig = kBank2Base;
    static constexpr uint32_t trig_cos = rawtrig + kBatchRotaryBytes;
    static constexpr uint32_t trig_sin = trig_cos + kBatchRotaryBytes;
    static constexpr uint32_t swapped = trig_sin + kBatchRotaryBytes + kBg;
    static constexpr uint32_t signs = swapped + kBatchRotaryBytes + kBg;
    static constexpr uint32_t swap_ids = signs + kBgPair;
    static constexpr uint32_t trig_ids = swap_ids + kBatchRotaryBytes;
    static constexpr uint32_t brcb_buf = trig_ids + kBatchRotaryBytes + kBg; // 512 B (BG1)
    static constexpr uint32_t scan_indices = brcb_buf + kBgPair + kBg;       // 4096 B (BG0)
    static constexpr uint32_t scan_selected = scan_indices + kScanInt32Bytes; // 4096 B (BG0)
    static constexpr uint32_t scan_mask = scan_selected + kScanInt32Bytes;   // 256 B (BG0)
    static constexpr uint32_t kBank2End = scan_mask + kBg;
    static_assert(kBank2End <= arch2201::kUbBytes);
    static_assert((trig_cos & (kBgPair - 1)) == 0);
    static_assert((trig_sin & (kBgPair - 1)) == 0);
    static_assert((swapped & (kBgPair - 1)) == kBg);
    static_assert((signs & (kBgPair - 1)) == 0);
    static_assert((brcb_buf & (kBgPair - 1)) == kBg);
};
// A block8 max tree followed by bounded repeat reductions. These basic APIs
// issue only Vector work; unlike ReduceMax(false), they never allocate hidden
// TPipe events or move a partial result through Scalar.
__aicore__ inline void maximum(__ubuf__ float *result, __ubuf__ float *input,
                               __ubuf__ float *partial, uint32_t width) {
    asc_set_mask_count();
    asc_set_vector_mask(0, width);
    asc_datablock_reduce_max(partial, input, uint8_t(1), 1, 1, kVectorBlocks);
    asc_set_mask_norm();
    pipe_barrier(PIPE_V);
    for (uint32_t offset = 0; offset < width / kBlockFloats; offset += kVectorFloats) {
        const uint32_t count = min(kVectorFloats, width / kBlockFloats - offset);
        asc_set_vector_mask(0, count == kVectorFloats ? ~uint64_t(0) : (uint64_t(1) << count) - 1);
        asc_repeat_reduce_max_only_value(offset ? result + kBlockFloats : result, partial + offset,
                                         uint8_t(1), 1, 1, kVectorBlocks);
        pipe_barrier(PIPE_V);
        if (offset) {
            asc_max(result, result, result + kBlockFloats, uint32_t(1));
            pipe_barrier(PIPE_V);
        }
    }
}
} // namespace position_quant
