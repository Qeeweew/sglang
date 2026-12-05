#pragma once
#include <cstdint>
#include <qwen4_common/layout.h>

namespace qwen4_sampling {

using namespace qwen4_common;

// 3-Bank zero-conflict UB layout for bare Ascend C top_p_renorm_probs (AIV).
// Bank 0 [0x00000, 0x10000): double-buffered FP32 input tiles (2 x 32 KiB = 64 KiB)
// Bank 1 [0x10000, 0x20000): compacted active buffer (32 KiB) + masked/tmp buffer (32 KiB)
// Bank 2 [0x20000, 0x30000): bitmask + zero block + reduce sums + output tile (<= 64 KiB)
struct TopPRenormPlan {
    static constexpr uint32_t kTileElems = 8192u;
    static constexpr uint32_t kTileReps = kTileElems / kFp32VecElems; // 128
    static constexpr uint32_t kTileBytes = kTileElems * uint32_t(sizeof(float)); // 32768
    static constexpr uint32_t kMaxCompact = 8192u;
    static constexpr uint32_t kMaskBytes = kTileElems / 8u; // 1024 B (1 bit per float)

    // Bank 0
    static constexpr uint32_t tile_0 = 0u;
    static constexpr uint32_t tile_1 = tile_0 + kTileBytes; // 32768
    static constexpr uint32_t bank0_end = tile_1 + kTileBytes; // 65536

    // Bank 1
    static constexpr uint32_t compact = kUbBankBytes; // 65536
    static constexpr uint32_t tmp = compact + kTileBytes; // 98304
    static constexpr uint32_t bank1_end = tmp + kTileBytes; // 131072

    // Bank 2
    static constexpr uint32_t mask_buf = 2u * kUbBankBytes; // 131072 (4 KiB aligned)
    static constexpr uint32_t zero_blk = mask_buf + 4096u;  // 135168 (256 B)
    static constexpr uint32_t rsum = zero_blk + 512u;       // 135680 (512 B = 128 floats)
    static constexpr uint32_t probe_acc = rsum + 512u;      // 136192 (7 * 512 B = 3584 B)
    static constexpr uint32_t out_tile = mask_buf + 12288u; // 143360 (32 KiB)
    static constexpr uint32_t bank2_end = out_tile + kTileBytes; // 176128

    static constexpr bool fits() {
        return in_bank(tile_0, kTileBytes, 0u) && in_bank(tile_1, kTileBytes, 0u) &&
               in_bank(compact, kTileBytes, 1u) && in_bank(tmp, kTileBytes, 1u) &&
               in_bank(mask_buf, kMaskBytes, 2u) && in_bank(zero_blk, kVecBlockBytes, 2u) &&
               in_bank(rsum, kTileReps * uint32_t(sizeof(float)), 2u) &&
               in_bank(probe_acc, 7u * kTileReps * uint32_t(sizeof(float)), 2u) &&
               (probe_acc + 7u * kTileReps * uint32_t(sizeof(float)) <= out_tile) &&
               in_bank(out_tile, kTileBytes, 2u) && (bank2_end <= kUbBytes);
    }
};

static_assert(TopPRenormPlan::fits(), "TopPRenormPlan exceeds 910B UB constraints");

// 3-Bank zero-conflict UB layout for bare Ascend C sample_from_probs (AIV).
// Bank 0: double-buffered FP32 input tiles (2 x 32 KiB)
// Bank 1: partial reduce sums (512 B) + scalar output staging (64 B)
struct SampleFromProbsPlan {
    static constexpr uint32_t kTileElems = 8192u;
    static constexpr uint32_t kTileReps = kTileElems / kFp32VecElems; // 128
    static constexpr uint32_t kTileBytes = kTileElems * uint32_t(sizeof(float)); // 32768

    static constexpr uint32_t tile_0 = 0u;
    static constexpr uint32_t tile_1 = tile_0 + kTileBytes;
    static constexpr uint32_t rsum = kUbBankBytes;
    static constexpr uint32_t out_i32 = rsum + 1024u;

    static constexpr bool fits() {
        return in_bank(tile_0, kTileBytes, 0u) && in_bank(tile_1, kTileBytes, 0u) &&
               in_bank(rsum, kTileReps * uint32_t(sizeof(float)), 1u) &&
               in_bank(out_i32, 64u, 1u);
    }
};

static_assert(SampleFromProbsPlan::fits(), "SampleFromProbsPlan exceeds 910B UB constraints");

} // namespace qwen4_sampling
