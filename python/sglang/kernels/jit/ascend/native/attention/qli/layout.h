#pragma once
#include <cstdint>
#include <common/arch2201.h>
#include <qli/params.h>

#if defined(__CCE_AICORE__)
#define QLI_HOST_DEVICE __aicore__
#else
#define QLI_HOST_DEVICE
#endif
namespace qli {
// CANN9.1 arch2201: MMAD m0/n0=16, DMA block=32B, vector repeat=256B.
inline constexpr uint32_t kCubeRows = 16;
inline constexpr uint32_t kDmaBytes = 32;
inline constexpr uint32_t kVectorBytes = 256;
inline constexpr uint32_t kVectorWords = kVectorBytes / sizeof(uint32_t);
inline constexpr uint32_t kVectorBlocks = kVectorBytes / kDmaBytes;
inline constexpr uint32_t kDmaWords = kDmaBytes / sizeof(uint32_t);
inline constexpr uint32_t kSortRun = 32;
inline constexpr uint32_t kSortMergeInputs = 4;
inline constexpr uint32_t kRankMergeInputs = 2;
inline constexpr uint32_t kScoreSlots = 2;
inline constexpr uint32_t kKeySlots = 2;
inline constexpr uint32_t kReluSlots = 2;
inline constexpr uint32_t kVectorActors = 2;
inline constexpr uint32_t kRankFields = 2;
inline constexpr uint32_t kCandidateBlockTokens = 8;
inline constexpr uint32_t kKeyTileCapacity = 2048; // public source-candidate/rank-list contract
inline constexpr uint32_t kMaxBitmapBlocks = 65536; // 64 KiB UB byte-bitmap (covers up to 512K ctx)
inline constexpr int32_t kUseDenseUnion = -1;
inline constexpr uint32_t kUnionCountStride = 16; // 64B cache-line spacing per group

// Asymmetric L0C partition: weight_heads only writes [16, N] FP32 (<= 16 KiB for N<=256),
// leaving 112 KiB for QK INT32 so kQueries=6 (192 heads * 128 keys = 96 KiB) fits cleanly!
inline constexpr uint32_t kHeadL0CBytes = 16 * 1024;
inline constexpr uint32_t kQkL0CBytes = arch2201::kL0CBytes - kHeadL0CBytes;
inline constexpr uint32_t kHeadL0COffset = kQkL0CBytes;
inline constexpr uint32_t kAdmissionKeyRows = 8 * kCubeRows;
inline constexpr uint32_t kHeadCapacity = 128; // single-query head admission bound
inline constexpr uint32_t kQueryHeadCapacity =
    kQkL0CBytes / (kAdmissionKeyRows * sizeof(int32_t)); // 224 >= 6*32=192
inline constexpr uint32_t kDepthCapacity = arch2201::kL0BBytes / kAdmissionKeyRows / sizeof(int8_t);
inline constexpr uint32_t kInt8DepthAlignment = kDmaBytes / sizeof(int8_t);
inline constexpr uint32_t kMaxQueryTileRows = 6; // packs all 6 Verify draft tokens (3/AIV)
inline constexpr uint32_t kDefaultTopk = 512;
inline constexpr uint32_t kSourceCandidates = 1;
inline constexpr uint32_t kConsumerCandidates = 2;
inline constexpr uint32_t kNoCandidates = 3;

QLI_HOST_DEVICE constexpr uint64_t align32(uint64_t value) {
    return (value + kSortRun - 1) / kSortRun * kSortRun;
}
QLI_HOST_DEVICE constexpr uint64_t align_bytes(uint64_t value, uint64_t alignment = 128) {
    return (value + alignment - 1) / alignment * alignment;
}

QLI_HOST_DEVICE constexpr uint32_t merge_buffer_pairs(uint32_t topk, uint32_t mode) {
    const uint32_t keep = uint32_t(align32(topk));
    const uint32_t token_pairs = keep + kKeyTileCapacity;
    const uint32_t block_pairs = mode == kSourceCandidates ? (kKeyTileCapacity + 512) : 0;
    return token_pairs > block_pairs ? token_pairs : block_pairs;
}

QLI_HOST_DEVICE constexpr uint32_t ub_required_bytes(uint32_t queries, uint32_t topk,
                                                     uint32_t mode) {
    const uint32_t local_q = (queries + kVectorActors - 1) / kVectorActors;
    const uint32_t keep = uint32_t(align32(topk));
    const uint32_t fixed =
        kKeyTileCapacity * sizeof(float) +                // scores (8 KiB)
        kKeyTileCapacity * sizeof(uint16_t) +             // half_scales (4 KiB)
        kKeyTileCapacity * sizeof(float) +                // float_scales (8 KiB)
        kKeyTileCapacity * sizeof(int32_t) +              // ids (8 KiB)
        2 * kKeyTileCapacity * sizeof(float) +            // sort0 (16 KiB)
        2 * kKeyTileCapacity * sizeof(float) +            // sort1 (16 KiB, also filter staging)
        2 * merge_buffer_pairs(topk, mode) * sizeof(float) + // merge (20..32 KiB)
        2 * kKeyTileCapacity * sizeof(int32_t) +          // aux (16 KiB: weights/masks/blocks)
        kKeyTileCapacity * sizeof(int32_t);               // sequence (8 KiB)
    const uint32_t per_query_tokens = local_q * 2 * keep * sizeof(float);
    // Consumer no longer needs per-query sorted 2048-float candidate arrays in UB!
    const uint32_t per_query_mode =
        mode == kSourceCandidates ? local_q * 2 * kKeyTileCapacity * sizeof(float) : 0;
    return fixed + per_query_tokens + per_query_mode;
}

QLI_HOST_DEVICE constexpr uint32_t plan_query_rows(uint64_t rows, uint32_t workers, uint32_t heads,
                                                   uint64_t batch = 0,
                                                   uint32_t topk = kDefaultTopk,
                                                   uint32_t mode = kNoCandidates) {
    (void)workers;
    if (!rows)
        return 1;
    const uint64_t req_q = batch ? (rows + batch - 1) / batch : rows;
    constexpr uint32_t kChoices[4]{6, 4, 2, 1};
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t q = kChoices[i];
        if (q <= req_q && q * heads <= kQueryHeadCapacity &&
            ub_required_bytes(q, topk, mode) <= arch2201::kUbBytes)
            return q;
    }
    return 1;
}

// The final merge reuses the whole UB after all scores are consumed.
// Reserve one list per worker, two four-way outputs and the extracted IDs.
QLI_HOST_DEVICE constexpr uint64_t finish_bytes(uint32_t workers, uint32_t topk) {
    return (workers + 2 * kSortMergeInputs) * align32(topk) * kRankFields * sizeof(float) +
           align32(topk) * sizeof(int32_t);
}

// Long-table DSV4.1 decode can leave score workers idle even when one
// whole query per worker is too coarse for fixed K splits. Keep already
// saturated waves, packed queries and candidate modes on the regular path.
// The public workspace query lacks depth and physical page geometry, so
// zero depth requests an upper bound for all compatible bindings.
QLI_HOST_DEVICE constexpr bool balance_tiles(const Config &c, uint64_t key_capacity) {
    // Require eight tiles of capacity to amortize the extra workers and final merge.
    constexpr uint32_t kMinTableTiles = 8;
    const bool partial_wave = c.rows > c.cores / 2 && c.rows < c.cores;
    const bool decode = c.candidate_mode == kNoCandidates && c.rows == c.batch &&
                        c.heads == 32 && c.topk == kDefaultTopk;
    const bool compatible = !c.depth || (c.depth == 128 && uint64_t(c.page_rows) * c.ratio == 128);
    return decode && partial_wave && compatible && key_capacity >= kMinTableTiles * kKeyTileCapacity &&
           finish_bytes(c.cores, c.topk) <= arch2201::kUbBytes;
}

QLI_HOST_DEVICE constexpr bool balanced(const Config &c) {
    return balance_tiles(c, uint64_t(c.page_rows) * c.page_columns);
}

QLI_HOST_DEVICE constexpr uint32_t plan_key_splits(uint64_t rows, uint32_t workers, uint32_t heads,
                                                   uint64_t key_capacity, uint64_t batch = 0,
                                                   uint32_t topk = kDefaultTopk,
                                                   uint32_t mode = kNoCandidates) {
    const uint32_t queries = plan_query_rows(rows, workers, heads, batch, topk, mode);
    uint64_t groups = 1;
    if (rows) {
        if (batch) {
            const uint64_t req_q = (rows + batch - 1) / batch;
            groups = batch * ((req_q + queries - 1) / queries);
        } else {
            groups = (rows + queries - 1) / queries;
        }
    }
    const uint64_t chunks =
        key_capacity ? (key_capacity + kKeyTileCapacity - 1) / kKeyTileCapacity : 1;
    const uint64_t wave = workers / groups;
    const uint64_t splits = chunks < wave ? chunks : wave;
    return splits ? uint32_t(splits) : 1;
}

// Conservative upper bound on query groups for ANY runtime cu_q partition of `rows` across `batch`.
QLI_HOST_DEVICE constexpr uint64_t max_query_groups(uint64_t rows, uint64_t batch,
                                                    uint32_t query_tile_rows) {
    if (!rows)
        return 0;
    const uint64_t bound = batch ? (batch + rows / query_tile_rows) : ((rows + query_tile_rows - 1) / query_tile_rows);
    return bound < rows ? bound : rows;
}

QLI_HOST_DEVICE constexpr uint32_t union_block_capacity(uint32_t query_tile_rows,
                                                        uint64_t key_capacity) {
    const uint64_t total_blocks = (key_capacity + kCandidateBlockTokens - 1) / kCandidateBlockTokens;
    const uint64_t q_blocks = uint64_t(query_tile_rows) * kKeyTileCapacity;
    const uint64_t cap = total_blocks < q_blocks ? total_blocks : q_blocks;
    const uint64_t clamped = cap < kMaxBitmapBlocks ? cap : kMaxBitmapBlocks;
    return uint32_t(align32(clamped));
}

QLI_HOST_DEVICE constexpr uint64_t union_counts_bytes(uint64_t groups) {
    return align_bytes(groups * kUnionCountStride * sizeof(int32_t));
}
QLI_HOST_DEVICE constexpr uint64_t union_blocks_bytes(uint64_t groups, uint32_t cap) {
    return align_bytes(groups * cap * sizeof(int32_t));
}
QLI_HOST_DEVICE constexpr uint64_t union_masks_bytes(uint64_t groups, uint32_t cap) {
    return align_bytes(groups * cap * sizeof(uint16_t));
}
QLI_HOST_DEVICE constexpr uint64_t union_table_bytes(const Config &c) {
    if (c.candidate_mode != kConsumerCandidates || !c.rows)
        return 0;
    const uint64_t groups = max_query_groups(c.rows, c.batch, c.query_tile_rows);
    const uint32_t cap =
        union_block_capacity(c.query_tile_rows, uint64_t(c.page_rows) * c.page_columns);
    return union_counts_bytes(groups) + union_blocks_bytes(groups, cap) +
           union_masks_bytes(groups, cap);
}

QLI_HOST_DEVICE constexpr uint64_t score_bytes(const Config &c) {
    return uint64_t(c.cores) * kScoreSlots * c.query_tile_rows * kKeyTileCapacity * sizeof(float);
}
QLI_HOST_DEVICE constexpr uint64_t weight_bytes(const Config &c) {
    return uint64_t(c.cores) * kCubeRows * c.query_tile_rows * c.heads * sizeof(uint16_t);
}
QLI_HOST_DEVICE constexpr uint64_t rank_list_words(const Config &c) {
    return kRankFields *
           (align32(c.topk) + (c.candidate_mode == kSourceCandidates ? kKeyTileCapacity : 0));
}
QLI_HOST_DEVICE constexpr uint64_t workspace_bytes(const Config &c, uint64_t key_capacity) {
    // A worker intersecting row r owns list r + worker. Successive rows
    // may share a worker, but the corresponding lists remain disjoint.
    const uint64_t lists = balance_tiles(c, key_capacity)
                               ? uint64_t(c.rows) + c.cores - 1
                               : (c.key_splits > 1 ? uint64_t(c.rows) * c.key_splits : 0);
    return score_bytes(c) + weight_bytes(c) + lists * rank_list_words(c) * sizeof(float);
}
} // namespace qli
#undef QLI_HOST_DEVICE
