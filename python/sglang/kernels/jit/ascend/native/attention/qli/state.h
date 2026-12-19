#pragma once
#include <common/device.h>
#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include <qli/layout.h>

namespace qli {
using native_device::ub_ptr;
using namespace AscendC;
inline constexpr uint32_t kImmediateEvent = 0;

inline constexpr int kHeads = QLI_HEADS;
inline constexpr int kDepth = QLI_DEPTH;
inline constexpr int kQueries = QLI_QUERY_ROWS;
inline constexpr int kTopk = QLI_TOPK;
inline constexpr int kMode = QLI_MODE;
inline constexpr uint32_t kWorkers = QLI_WORKERS;
inline constexpr uint32_t kScoreWorkers = QLI_SCORE_WORKERS;
inline constexpr uint32_t kPageRows = QLI_PAGE_ROWS;
inline constexpr uint32_t kPageColumns = QLI_PAGE_COLUMNS;
inline constexpr uint32_t kKeyPageStride = QLI_KEY_PAGE_STRIDE;
inline constexpr uint32_t kScalePageStride = QLI_SCALE_PAGE_STRIDE;
inline constexpr uint32_t kRatio = QLI_RATIO;
inline constexpr uint32_t kKeySplits = QLI_KEY_SPLITS;
inline constexpr bool kBalanceTiles = QLI_BALANCE_TILES;
static_assert(!kBalanceTiles || (kQueries == 1 && kMode == kNoCandidates && kKeySplits == 1));
inline constexpr int kMatrixRows = kHeads * kQueries;
inline constexpr uint32_t kQueryOperandBytes = kMatrixRows * kDepth * sizeof(int8_t);
inline constexpr uint32_t kWeightOperandBytes = kCubeRows * kMatrixRows * sizeof(half);
inline constexpr bool kCachedLeftOperands =
    kQueryOperandBytes + kWeightOperandBytes <= arch2201::kL0ABytes;
inline constexpr uint32_t kWeightOperandOffset = kCachedLeftOperands ? kQueryOperandBytes : 0;
inline constexpr uint32_t kInt8KeyLimit = arch2201::kL0BBytes / (kDepth * sizeof(int8_t));
inline constexpr uint32_t kQkKeyLimit = kQkL0CBytes / (kMatrixRows * sizeof(int32_t));
inline constexpr uint32_t kWeightedKeyLimit = arch2201::kL0BBytes / (kMatrixRows * sizeof(half));
inline constexpr uint32_t kExportKeyLimit = kHeadL0CBytes / (kCubeRows * sizeof(float));
inline constexpr uint32_t kOperandKeyLimit =
    kInt8KeyLimit < kWeightedKeyLimit ? kInt8KeyLimit : kWeightedKeyLimit;
inline constexpr uint32_t kResultKeyLimit =
    kQkKeyLimit < kExportKeyLimit ? kQkKeyLimit : kExportKeyLimit;
inline constexpr uint32_t kBudgetKeyLimit =
    kOperandKeyLimit < kResultKeyLimit ? kOperandKeyLimit : kResultKeyLimit;
inline constexpr bool kPipelinedRightOperands = kCachedLeftOperands;
inline constexpr uint32_t kCombinedRightKeyLimit =
    arch2201::kL0BBytes / (kDepth * sizeof(int8_t) + kMatrixRows * sizeof(half));
inline constexpr uint32_t kPipelineKeyLimit =
    kPipelinedRightOperands && kCombinedRightKeyLimit < kBudgetKeyLimit ? kCombinedRightKeyLimit
                                                                        : kBudgetKeyLimit;
inline constexpr uint32_t kKeyRows =
    (kPipelineKeyLimit < kKeyTileCapacity ? kPipelineKeyLimit : kKeyTileCapacity) / kCubeRows *
    kCubeRows;
static_assert(kKeyRows >= kCubeRows);
inline constexpr uint32_t kHeadOperandOffset =
    kPipelinedRightOperands ? kKeyRows * kDepth * sizeof(int8_t) : 0;
static_assert(!kPipelinedRightOperands ||
              kHeadOperandOffset + kKeyRows * kMatrixRows * sizeof(half) <= arch2201::kL0BBytes);
inline constexpr uint64_t kScoreCoreBytes =
    kScoreSlots * kQueries * kKeyTileCapacity * sizeof(float);
inline constexpr uint64_t kWeightCoreBytes = kCubeRows * kMatrixRows * sizeof(half);
inline constexpr uint64_t kRankListWords =
    kRankFields * (align32(kTopk) + (kMode == kSourceCandidates ? kKeyTileCapacity : 0));
inline constexpr int kKeep = align32(kTopk);
inline constexpr int kLocalQueries = (kQueries + kVectorActors - 1) / kVectorActors;
inline constexpr uint32_t kUnionBlockCap =
    union_block_capacity(kQueries, uint64_t(kPageRows) * kPageColumns);
static_assert(kMatrixRows <= int(kQueryHeadCapacity));

// Private arenas use no TPipe, implicit scratch or framework-owned events.
struct UbLayout {
    static constexpr uint32_t kMergePairs = merge_buffer_pairs(kTopk, kMode);
    static constexpr uint32_t scores = 0;
    static constexpr uint32_t half_scales = scores + kKeyTileCapacity * sizeof(float);
    static constexpr uint32_t float_scales = half_scales + kKeyTileCapacity * sizeof(half);
    static constexpr uint32_t indices = float_scales + kKeyTileCapacity * sizeof(float);
    static constexpr uint32_t sort0 = indices + kKeyTileCapacity * sizeof(int32_t);
    static constexpr uint32_t sort1 = sort0 + 2 * kKeyTileCapacity * sizeof(float);
    static constexpr uint32_t merge = sort1 + 2 * kKeyTileCapacity * sizeof(float);
    static constexpr uint32_t tokens = merge + 2 * kMergePairs * sizeof(float);
    static constexpr uint32_t mode = tokens + kLocalQueries * 2 * kKeep * sizeof(float);
    static constexpr uint32_t aux =
        mode + (kMode == kSourceCandidates ? kLocalQueries * 2 * kKeyTileCapacity * sizeof(float) : 0);
    // aux (16 KiB): weight packing, dense consumer penalty, sparse block/mask staging, cmp_mask, block rank.
    static constexpr uint32_t aux_bytes = 2 * kKeyTileCapacity * sizeof(int32_t);
    static constexpr uint32_t sequence = aux + aux_bytes;
    static constexpr uint32_t bytes = sequence + kKeyTileCapacity * sizeof(int32_t);
};
static_assert(UbLayout::bytes == ub_required_bytes(kQueries, kTopk, kMode));
static_assert(UbLayout::bytes <= arch2201::kUbBytes);
static_assert((kCubeRows + 2) * kMatrixRows * sizeof(half) <= UbLayout::aux_bytes);
static_assert(kKeyTileCapacity * sizeof(int32_t) <= UbLayout::aux_bytes);

struct L1Layout {
    static constexpr uint32_t query = 0;
    static constexpr uint32_t weights = query + kMatrixRows * kDepth;
    static constexpr uint32_t key = weights + kCubeRows * kMatrixRows * sizeof(half);
    static constexpr uint32_t relu = key + kKeySlots * kKeyRows * kDepth;
    static constexpr uint32_t bytes = relu + kReluSlots * kMatrixRows * kKeyRows * sizeof(half);
};
static_assert(L1Layout::bytes <= arch2201::kL1Bytes);
static_assert(kMatrixRows * kKeyRows * sizeof(int32_t) <= kQkL0CBytes);
static_assert(kCubeRows * kKeyRows * sizeof(float) <= kHeadL0CBytes);

template <class T> __aicore__ inline __gm__ T *gm_pointer(uintptr_t address) {
    return reinterpret_cast<__gm__ T *>(address);
}
template <class T> __aicore__ inline __cbuf__ T *l1_pointer(uint32_t offset) {
    return reinterpret_cast<__cbuf__ T *>(uint64_t(offset));
}
template <class T> __aicore__ inline __ca__ T *l0a_pointer(uint32_t offset = 0) {
    return reinterpret_cast<__ca__ T *>(uint64_t(offset));
}
template <class T> __aicore__ inline __cb__ T *l0b_pointer(uint32_t offset = 0) {
    return reinterpret_cast<__cb__ T *>(uint64_t(offset));
}
template <class T> __aicore__ inline __cc__ T *l0c_pointer(uint32_t offset = 0) {
    return reinterpret_cast<__cc__ T *>(uint64_t(offset));
}

enum CrossFlag : uint16_t {
    WeightReady = 0,
    ScoreReady0 = 1,
    ScoreReady1 = 2,
    ScoreCredit0 = 3,
    ScoreCredit1 = 4,
    WeightCredit = 5
};

struct Workspace {
    const Sources &args;
    uint32_t core;
    __aicore__ __gm__ float *scores(int slot) const {
        return gm_pointer<float>(args.workspace) +
               ((uint64_t(core) * kScoreSlots + slot) * kQueries * kKeyTileCapacity);
    }
    __aicore__ __gm__ half *weights() const {
        return gm_pointer<half>(args.workspace + kScoreWorkers * kScoreCoreBytes) +
               (uint64_t(core) * kCubeRows * kMatrixRows);
    }
    __aicore__ __gm__ float *ranks(uint32_t row, uint32_t split) const {
        return gm_pointer<float>(args.workspace + kScoreWorkers * kScoreCoreBytes +
                                 kScoreWorkers * kWeightCoreBytes) +
               ((uint64_t(row) * kKeySplits + split) * kRankListWords);
    }
    __aicore__ uint64_t max_groups() const {
        return max_query_groups(args.rows, args.batch, kQueries);
    }
    __aicore__ __gm__ int32_t *union_count(uint32_t group_id) const {
        return gm_pointer<int32_t>(args.union_buffer) + uint64_t(group_id) * kUnionCountStride;
    }
    __aicore__ __gm__ int32_t *union_blocks(uint32_t group_id) const {
        const uint64_t off = union_counts_bytes(max_groups());
        return gm_pointer<int32_t>(args.union_buffer + off) + uint64_t(group_id) * kUnionBlockCap;
    }
    __aicore__ __gm__ uint16_t *union_masks(uint32_t group_id) const {
        const uint64_t off =
            union_counts_bytes(max_groups()) + union_blocks_bytes(max_groups(), kUnionBlockCap);
        return gm_pointer<uint16_t>(args.union_buffer + off) + uint64_t(group_id) * kUnionBlockCap;
    }
};
} // namespace qli
