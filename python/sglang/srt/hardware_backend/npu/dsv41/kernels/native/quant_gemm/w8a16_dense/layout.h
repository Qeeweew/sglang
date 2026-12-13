#pragma once
#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include <quant_gemm/common/w8a16_storage.h>

namespace w8a16 {
using namespace AscendC;
constexpr int kLogicalK = W8A16_K, kLogicalN = W8A16_N, kBatches = W8A16_BATCHES;
constexpr int kRows = W8A16_BM, kColumns = W8A16_BN, kPanelK = W8A16_BK;
constexpr int kWorkers = W8A16_WORKERS, kPanels = kLogicalK / kPanelK;
constexpr bool kBf16 = W8A16_BF16;
#if W8A16_BF16
using Element = bfloat16_t;
#else
using Element = half;
#endif
constexpr Storage kMemory(kRows, kColumns, kPanelK, kBf16);
static_assert(kMemory.fits() && kLogicalK % kPanelK == 0);
static_assert((kMemory.decoded_offset & (2 * kUbBgStride - 1)) == 0 &&
              (kMemory.cast_offset & (2 * kUbBgStride - 1)) == 0 &&
              (kMemory.scale_offset & (2 * kUbBgStride - 1)) == kUbBgStride &&
              kMemory.scale_elements * 2 <= kUbBgStride);
constexpr int kPanelGroups = (kPanelK + kGroup - 1) / kGroup;
constexpr int kScaleDepth = kPanelK < kGroup ? kPanelK : kGroup;
constexpr int kOperandReuseEventBase = 3, kStateEvent = 6, kDrainEvent = 7;
constexpr int kWeightPanelEventBase = kSlots;
constexpr int kAccumulatorEvent = 0, kFootprintRetiredEvent = 5, kGroupFlagMode = 2;
constexpr int kAccumulatorContinue = 2, kAccumulatorPublish = 3;
// Each GM slot has one ready and one free flag (mode 2, IDs 0..15).
// AIV UB and AIC L1 stay double-buffered. Short, low-M dots benefit from
// letting the producer run ahead while AIC is still importing earlier panels.
constexpr int kDecodeSlots = 4;
static_assert(2 * kDecodeSlots <= 16 && (kDecodeSlots & (kDecodeSlots - 1)) == 0);
// A single wave of one-fractal row tiles can hide the credit wait on
// full UB panels. Keep the shorter panels on the compact pipeline and
// bound code size to two turns of the expanded ring.
constexpr int64_t kColumnTiles = int64_t(kLogicalN / kColumns) * kBatches;
constexpr bool kDeepBridge =
    kBf16 && kRows == kC0 && kColumnTiles <= kWorkers &&
    kSlots * kMemory.local_elements == kUbBankBytes &&
    kPanels >= kDecodeSlots && kPanels <= 2 * kDecodeSlots;

// With multiple N waves, pair full-UB panels on short M tiles. Keep
// the compact path for larger cube workloads and partial K pairs.
static_assert(kSlots == 2 && kDecodeSlots == 4);
constexpr bool kPairBridge =
    kBf16 && kRows <= 64 && kColumnTiles > kWorkers &&
    kSlots * kMemory.local_elements == kUbBankBytes &&
    kPanels >= kDecodeSlots && kPanels % 2 == 0;

__aicore__ inline int bridge_slots(int64_t rows, int64_t capacity) {
    constexpr int64_t active = kColumnTiles < kWorkers ? kColumnTiles : kWorkers;
    constexpr int64_t needed = active * kDecodeSlots * kPanelK * kColumns;
    return (kDeepBridge || kPairBridge) && rows <= kRows && capacity >= needed
               ? kDecodeSlots : kSlots;
}

// Publish panel 0 immediately, then [1,2], [3,4], ... . The last
// singleton can close [3] before a four-panel producer has ever waited
// for credit. Reserve its predecessor (panel 0) a distinct flag. All
// subsequent groups wait for the corresponding credit before reuse.
__aicore__ inline int pair_flag(int generation) {
    return generation == 0 ? 2 * kSlots : ((generation + 1) / 2) & 1;
}

struct Tile { int64_t row; int column, batch, valid, matrix_rows; };
__aicore__ inline Tile coordinates(int64_t job, int64_t rows) {
    Tile tile{};
    tile.batch = job % kBatches;
    const int64_t local = job / kBatches;
    constexpr int columns = kLogicalN / kColumns;
    int64_t row_tile = local / columns;
    int column_tile = local % columns;
    if constexpr (kRows >= 128) {
        // Same eight-by-eight locality swizzle as quantized grouped GEMM.
        // Interleave neighboring M/N tiles across persistent workers.
        constexpr int swizzle_tiles = 8;
        const int64_t row_tiles = (rows + kRows - 1) / kRows;
        const int64_t row_base = row_tile / swizzle_tiles * swizzle_tiles;
        const int height = int(min(int64_t(swizzle_tiles), row_tiles - row_base));
        const int64_t relative = local - row_base * columns;
        const int column_base = int(relative / (height * swizzle_tiles)) * swizzle_tiles;
        const int width = min(swizzle_tiles, columns - column_base);
        const int inner = int(relative % (height * swizzle_tiles));
        row_tile = row_base + inner % height;
        column_tile = column_base + (inner / height + inner % height) % width;
    }
    tile.column = column_tile * kColumns;
    tile.row = row_tile * kRows;
    tile.valid = min(int64_t(kRows), rows - tile.row);
    tile.matrix_rows = (tile.valid + kC0 - 1) / kC0 * kC0;
    return tile;
}

// A wide tile using all L0C cannot share its accumulator with another
// column tile. When at least half the workers would idle in the last wave,
// divide each remaining tile in two and give each half its own worker.
// Limit this to full UB panels with enough depth to amortize the restart.
constexpr int kTailTiles = kColumnTiles % kWorkers;
constexpr int kWholeTiles = kColumnTiles - kTailTiles;
constexpr bool kSplitWave =
    kBf16 && kBatches == 1 && kColumns > kRows &&
    kMemory.c0_bytes == arch2201::kL0CBytes && kSlots * kMemory.local_elements == kUbBankBytes &&
    kPanels >= 2 * kSlots && kWholeTiles && kTailTiles && kTailTiles * 2 <= kWorkers;
constexpr int64_t kWaveElements = int64_t(kWorkers) * kSlots * kPanelK * kColumns;
// Preserve the parent MMAD depth even when a narrower B operand could fit more K.
constexpr int kDotK = kMemory.dot_k;

template <bool Tail> struct ColumnPass {
    static constexpr int width = kColumns / (Tail ? 2 : 1);
    static constexpr Storage memory{kRows, width, kPanelK, kBf16};
    static_assert(memory.fits() && memory.dot_k >= kDotK);
    // Ready/free IDs and GM slots must be disjoint across passes. The
    // producer can enter the tail before the consumer finishes the last full tile.
    enum PanelFlag : uint16_t {
        kPanel0Ready = Tail ? 2 * kSlots : 0, kPanel1Ready, kPanel0Free, kPanel1Free
    };

    __aicore__ static inline Tile half_tile(int64_t job, int64_t rows) {
        return Tile{0, kWholeTiles * kColumns + int(job) * width, 0,
                    int(rows), int((rows + kC0 - 1) / kC0 * kC0)};
    }
};
} // namespace w8a16
