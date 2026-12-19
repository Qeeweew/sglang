#pragma once
#include <common/device.h>
#include <qli/rank_pipeline.h>
#include <qli/schedule.h>

namespace qli {
class VectorPipeline {
    const Sources &args_;
    Workspace workspace_;
    uint32_t lane_;
    __aicore__ __ubuf__ float *tokens(uint32_t local) const {
        return ub_ptr<float>(UbLayout::tokens) + (local * 2 * kKeep);
    }
    __aicore__ __ubuf__ float *blocks(uint32_t local) const {
        return ub_ptr<float>(UbLayout::mode) + (local * 2 * kKeyTileCapacity);
    }
    __aicore__ void weights(const Task &task) {
        if (lane_ == 0) {
            auto diagonal = ub_ptr<half>(UbLayout::aux);
            auto w = diagonal + (kCubeRows * kMatrixRows);
            auto s = w + kMatrixRows;
            asc_duplicate(diagonal, half(0), kCubeRows * kMatrixRows + 2 * kMatrixRows);
            pipe_barrier(PIPE_V);
            native_device::pipe_fence<PIPE_V, PIPE_MTE2, kImmediateEvent>();
            asc_copy_gm2ub(w, gm_pointer<half>(args_.weights) + (uint64_t(task.row) * kHeads),
                           uint32_t((task.queries * kHeads) * sizeof(half)));
            asc_copy_gm2ub(s, gm_pointer<half>(args_.q_scale) + (uint64_t(task.row) * kHeads),
                           uint32_t((task.queries * kHeads) * sizeof(half)));
            native_device::pipe_fence<PIPE_MTE2, PIPE_V, kImmediateEvent>();
            asc_mul(w, w, s, kMatrixRows); // explicit FP16 weight*scale rounding
            pipe_barrier(PIPE_V);
            for (uint32_t query = 0; query < task.queries; ++query)
                asc_add_scalar(diagonal + (query * kMatrixRows + query * kHeads),
                               w + (query * kHeads), half(0), kHeads);
            pipe_barrier(PIPE_V);
            native_device::pipe_fence<PIPE_V, PIPE_MTE3, kImmediateEvent>();
            asc_copy_ub2gm(workspace_.weights(), diagonal,
                           uint32_t((kCubeRows * kMatrixRows) * sizeof(half)));
        }
        CrossCoreSetFlag<2, PIPE_MTE3>(WeightReady);
    }
    __aicore__ void prefetch_weights(ScoreCursor &cursor, uint64_t &ordinal) {
        Task future{};
        while (cursor.locate(ordinal, future)) {
            ordinal += kScoreWorkers;
            if (future.key_begin >= future.key_end)
                continue;
            weights(future);
            native_device::pipe_fence<PIPE_MTE3, PIPE_V, kImmediateEvent>();
            return;
        }
    }
    // Vectorized dense-fallback consumer penalty: range-filters candidates in [first, first+256)
    // via asc_ge_scalar + asc_lt_scalar + vreducev2, avoiding the 2048-iteration scalar loop.
    __aicore__ void dense_candidate_penalty(uint32_t row, uint32_t base, uint32_t count) {
        constexpr uint32_t kTileBlocks = kKeyTileCapacity / kCandidateBlockTokens;
        const uint32_t first_block = base / kCandidateBlockTokens;
        auto cand = ub_ptr<int32_t>(UbLayout::aux);                         // [0..8 KiB)
        auto mask_lo = ub_ptr<uint8_t>(UbLayout::aux + 8192);               // [8..9 KiB)
        auto mask_hi = ub_ptr<uint8_t>(UbLayout::aux + 9216);               // [9..10 KiB)
        auto blk_mask = ub_ptr<float>(UbLayout::aux + 10240);               // [10..11 KiB)
        auto rel_f = ub_ptr<float>(UbLayout::sort0);                        // free before update_topk
        auto hits = ub_ptr<int32_t>(UbLayout::sort0 + kKeyTileCapacity * sizeof(float));
        auto expanded = ub_ptr<float>(UbLayout::sort1);
        auto bits = ub_ptr<int32_t>(UbLayout::scores);

        native_device::pipe_fence<PIPE_V, PIPE_MTE2, kImmediateEvent>();
        asc_copy_gm2ub(cand,
                       gm_pointer<int32_t>(args_.candidates) + uint64_t(row) * kKeyTileCapacity,
                       uint32_t(kKeyTileCapacity * sizeof(int32_t)));
        native_device::pipe_fence<PIPE_MTE2, PIPE_V, kImmediateEvent>();

        const uint32_t n_hits = RankPipeline::filter_int32_range(
            hits, cand, rel_f, mask_lo, mask_hi, kKeyTileCapacity, first_block,
            first_block + kTileBlocks);
        if (!n_hits) {
            asc_duplicate(bits, kNegativePenaltyBits, count);
            pipe_barrier(PIPE_V);
            return;
        }
        asc_duplicate(blk_mask, float(0), kTileBlocks);
        native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
        uint32_t i = 0;
        for (; i + 4 <= n_hits; i += 4) {
            blk_mask[uint32_t(hits[i]) - first_block] = float(1);
            blk_mask[uint32_t(hits[i + 1]) - first_block] = float(1);
            blk_mask[uint32_t(hits[i + 2]) - first_block] = float(1);
            blk_mask[uint32_t(hits[i + 3]) - first_block] = float(1);
        }
        for (; i < n_hits; ++i)
            blk_mask[uint32_t(hits[i]) - first_block] = float(1);
        native_device::pipe_fence<PIPE_S, PIPE_V, kImmediateEvent>();

        asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(expanded),
                 reinterpret_cast<__ubuf__ uint32_t *>(blk_mask), 1, 8, uint8_t(kTileBlocks / 8));
        pipe_barrier(PIPE_V);
        asc_add_scalar(expanded, expanded, float(-1), count);
        pipe_barrier(PIPE_V);
        asc_abs(expanded, expanded, count);
        pipe_barrier(PIPE_V);
        auto invalid = ub_ptr<int32_t>(UbLayout::aux);
        asc_float2int32_rn(invalid, expanded, count);
        pipe_barrier(PIPE_V);
        auto temporary = ub_ptr<int32_t>(UbLayout::aux + kKeyTileCapacity * sizeof(int32_t));
        asc_duplicate(temporary, kNegativePenaltyBits, count);
        pipe_barrier(PIPE_V);
        asc_sub(temporary, temporary, bits, count);
        pipe_barrier(PIPE_V);
        asc_mul(temporary, temporary, invalid, count);
        pipe_barrier(PIPE_V);
        asc_add(bits, bits, temporary, count);
        pipe_barrier(PIPE_V);
    }
    __aicore__ void load_scales_dense(const Task &task, uint32_t begin, uint32_t count) {
        auto scales = ub_ptr<half>(UbLayout::half_scales);
        uint32_t destination = 0;
        while (destination < count) {
            const uint32_t position = begin + destination;
            const uint32_t column = position / kPageRows;
            const uint32_t within = position - column * kPageRows;
            const uint32_t page =
                gm_pointer<int32_t>(args_.pages)[uint64_t(task.batch) * kPageColumns + column];
            const uint32_t rows = min(count - destination, kPageRows - within);
            asc_copy_gm2ub_align(
                scales + destination,
                gm_pointer<half>(args_.k_scale) + (uint64_t(page) * kScalePageStride + within), 1,
                rows * uint32_t(sizeof(half)), 0, 0, 0, 0);
            destination += rows;
        }
    }
    // Load sparse union block IDs + uint16 masks into aux[0..1536B) and coalesced K scales.
    __aicore__ void load_sparse_chunk_meta(const Task &task, uint32_t begin, uint32_t length) {
        constexpr uint32_t kTileBlocks = kKeyTileCapacity / kCandidateBlockTokens;
        const uint32_t blk_begin = begin / kCandidateBlockTokens;
        const uint32_t blk_count = length / kCandidateBlockTokens;
        auto ublocks = ub_ptr<int32_t>(UbLayout::aux);           // [0..1024B)
        auto umasks = ub_ptr<uint16_t>(UbLayout::aux + 1024);    // [1024..1536B)
        auto scales = ub_ptr<half>(UbLayout::half_scales);
        native_device::pipe_fence<PIPE_V, PIPE_MTE2, kImmediateEvent>();
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ uint8_t *>(ublocks),
            reinterpret_cast<__gm__ uint8_t *>(workspace_.union_blocks(task.group_id) + blk_begin),
            1, blk_count * uint32_t(sizeof(int32_t)), 0, 0, 0, 0);
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ uint8_t *>(umasks),
            reinterpret_cast<__gm__ uint8_t *>(workspace_.union_masks(task.group_id) + blk_begin),
            1, blk_count * uint32_t(sizeof(uint16_t)), 0, 0, 0, 0);
        native_device::pipe_fence<PIPE_MTE2, PIPE_S, kImmediateEvent>();
        for (uint32_t i = blk_count; i < kTileBlocks; ++i)
            umasks[i] = 0;
        auto pages = gm_pointer<int32_t>(args_.pages);
        auto kscale = gm_pointer<half>(args_.k_scale);
        // UB destination of asc_copy_gm2ub_align must be 32B-aligned; odd block indices are
        // 16B-aligned in half_scales, so stage odd-aligned runs at 32B-aligned float_scales
        // slots (non-overlapping: b_idx*32 + run*16 <= (b_idx+run)*32 <= 8 KiB) and copy back.
        auto stage = ub_ptr<half>(UbLayout::float_scales);
        auto odd_pairs = ub_ptr<uint16_t>(UbLayout::sort0);
        uint32_t n_odd = 0;
        uint32_t b_idx = 0;
        while (b_idx < blk_count) {
            const uint32_t b0 = uint32_t(ublocks[b_idx]);
            const uint32_t pos0 = b0 * kCandidateBlockTokens;
            const uint32_t page_col = pos0 / kPageRows;
            const uint32_t page_row = pos0 - page_col * kPageRows;
            uint32_t run = 1;
            while (b_idx + run < blk_count && uint32_t(ublocks[b_idx + run]) == b0 + run &&
                   page_row + (run + 1) * kCandidateBlockTokens <= kPageRows) {
                ++run;
            }
            const uint32_t page = pages[uint64_t(task.batch) * kPageColumns + page_col];
            const uint32_t rows = run * kCandidateBlockTokens;
            auto dst = (b_idx & 1u) ? (stage + b_idx * (2 * kCandidateBlockTokens))
                                    : (scales + b_idx * kCandidateBlockTokens);
            asc_copy_gm2ub_align(dst, kscale + (uint64_t(page) * kScalePageStride + page_row), 1,
                                 rows * uint32_t(sizeof(half)), 0, 0, 0, 0);
            if (b_idx & 1u) {
                odd_pairs[2 * n_odd] = uint16_t(b_idx);
                odd_pairs[2 * n_odd + 1] = uint16_t(run);
                ++n_odd;
            }
            b_idx += run;
        }
        if (n_odd) {
            native_device::pipe_fence<PIPE_MTE2, PIPE_S, kImmediateEvent>();
            auto dst64 = reinterpret_cast<__ubuf__ uint64_t *>(scales);
            auto src64 = reinterpret_cast<__ubuf__ uint64_t *>(stage);
            for (uint32_t k = 0; k < n_odd; ++k) {
                const uint32_t start = odd_pairs[2 * k];
                const uint32_t r = odd_pairs[2 * k + 1];
                for (uint32_t w = 0; w < r * 2; ++w)
                    dst64[start * 2 + w] = src64[start * 4 + w];
            }
            native_device::pipe_fence<PIPE_S, PIPE_V, kImmediateEvent>();
        } else {
            native_device::pipe_fence<PIPE_MTE2, PIPE_V, kImmediateEvent>();
        }
        asc_half2float(ub_ptr<float>(UbLayout::float_scales), scales, length);
        pipe_barrier(PIPE_V);
        // Generate exact token IDs = ublocks[i]*8 + [0..7] into UbLayout::indices!
        // Use aux+2048 (1KiB) for ublocks*8 and sort1 (free before update_topk) for [0..7] mod pattern.
        auto ublocks_x8 = ub_ptr<int32_t>(UbLayout::aux + 2048);
        auto ids = ub_ptr<int32_t>(UbLayout::indices);
        const uint32_t blk_pad = (blk_count + 7) / 8 * 8;
        asc_shiftleft(reinterpret_cast<__ubuf__ uint32_t *>(ublocks_x8),
                      reinterpret_cast<__ubuf__ uint32_t *>(ublocks), uint32_t(3), blk_pad);
        pipe_barrier(PIPE_V);
        asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(ids),
                 reinterpret_cast<__ubuf__ uint32_t *>(ublocks_x8), 1, 8, uint8_t(blk_pad / 8));
        pipe_barrier(PIPE_V);
        // Add [0..7] offset inside each 8-element block using pre-initialized sequence & 7!
        auto mod8 = ub_ptr<int32_t>(UbLayout::sort1);
        auto seq = ub_ptr<int32_t>(UbLayout::sequence);
        asc_shiftright(mod8, seq, int32_t(3), length);
        pipe_barrier(PIPE_V);
        asc_shiftleft(reinterpret_cast<__ubuf__ uint32_t *>(mod8),
                      reinterpret_cast<__ubuf__ uint32_t *>(mod8), uint32_t(3), length);
        pipe_barrier(PIPE_V);
        asc_sub(mod8, seq, mod8, length);
        pipe_barrier(PIPE_V);
        asc_add(ids, ids, mod8, length);
        pipe_barrier(PIPE_V);
    }
    // Fully vectorized sparse query masking (zero 256-iter scalar loop):
    // Masks non-member blocks and any partial last-block tail to -inf; RankPipeline::update_topk_sparse
    // always filters > -3.4e38f so -inf entries never enter the rank list.
    __aicore__ uint32_t apply_sparse_query_mask(uint32_t query, uint32_t valid, uint32_t length,
                                                uint32_t count) {
        constexpr uint32_t kTileBlocks = kKeyTileCapacity / kCandidateBlockTokens;
        const uint32_t blk_count = length / kCandidateBlockTokens;
        auto ublocks = ub_ptr<int32_t>(UbLayout::aux);             // [0..1024)
        auto umasks = ub_ptr<uint16_t>(UbLayout::aux + 1024);      // [1024..1536)
        auto bit_u16 = ub_ptr<uint16_t>(UbLayout::aux + 2048);     // [2048..2560)
        auto and_u16 = ub_ptr<uint16_t>(UbLayout::aux + 2560);     // [2560..3072)
        auto and_h = ub_ptr<half>(UbLayout::aux + 3072);           // [3072..3584)
        auto blk_f32 = ub_ptr<float>(UbLayout::aux + 4096);        // [4096..5120)
        auto red = ub_ptr<float>(UbLayout::aux + 5120);            // [5120..5376)
        auto inv_i32 = ub_ptr<int32_t>(UbLayout::aux + 8192);      // [8192..16384)
        auto expanded = ub_ptr<float>(UbLayout::sort1);

        const uint16_t bit = uint16_t(1u << query);
        asc_duplicate(bit_u16, bit, kTileBlocks);
        pipe_barrier(PIPE_V);
        asc_and(and_u16, umasks, bit_u16, kTileBlocks);
        pipe_barrier(PIPE_V);
        asc_int162half(and_h, reinterpret_cast<__ubuf__ int16_t *>(and_u16), kTileBlocks);
        pipe_barrier(PIPE_V);
        asc_half2float(blk_f32, and_h, kTileBlocks);
        pipe_barrier(PIPE_V);
        asc_mul_scalar(blk_f32, blk_f32, 1.0f / float(int32_t(bit)), kTileBlocks);
        pipe_barrier(PIPE_V);
        asc_set_vector_mask(0, ~uint64_t(0));
        asc_repeat_reduce_sum(red, blk_f32, uint8_t(kTileBlocks / kVectorWords), 1, 1,
                              kVectorBlocks);
        native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
        const uint32_t member_blocks =
            uint32_t(int32_t(red[0] + red[1] + red[2] + red[3] + 0.5f));
        if (!member_blocks)
            return 0;

        // blk_invalid = 1.0f - blk_f32 -> broadcast x8 -> mask scores to -inf.
        asc_mul_scalar(blk_f32, blk_f32, float(-1), kTileBlocks);
        pipe_barrier(PIPE_V);
        asc_add_scalar(blk_f32, blk_f32, float(1), kTileBlocks);
        pipe_barrier(PIPE_V);
        asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(expanded),
                 reinterpret_cast<__ubuf__ uint32_t *>(blk_f32), 1, 8, uint8_t(kTileBlocks / 8));
        pipe_barrier(PIPE_V);
        asc_float2int32_rn(inv_i32, expanded, count);
        pipe_barrier(PIPE_V);
        auto bits = ub_ptr<int32_t>(UbLayout::scores);
        auto tmp = ub_ptr<int32_t>(UbLayout::sort1);
        asc_duplicate(tmp, kNegativeInfinityBits, count);
        pipe_barrier(PIPE_V);
        asc_sub(tmp, tmp, bits, count);
        pipe_barrier(PIPE_V);
        asc_mul(tmp, tmp, inv_i32, count);
        pipe_barrier(PIPE_V);
        asc_add(bits, bits, tmp, count);
        pipe_barrier(PIPE_V);

        uint32_t member_tokens = member_blocks * kCandidateBlockTokens;
        // O(log 256) check only when valid is not 8-aligned and target block lies in this chunk.
        const uint32_t rem = valid & (kCandidateBlockTokens - 1);
        if (rem && blk_count) {
            const uint32_t target = valid / kCandidateBlockTokens;
            if (uint32_t(ublocks[0]) <= target && uint32_t(ublocks[blk_count - 1]) >= target) {
                uint32_t lo = 0, hi = blk_count;
                while (lo < hi) {
                    const uint32_t mid = (lo + hi) >> 1;
                    if (uint32_t(ublocks[mid]) < target)
                        lo = mid + 1;
                    else
                        hi = mid;
                }
                if (lo < blk_count && uint32_t(ublocks[lo]) == target && (umasks[lo] & bit)) {
                    native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
                    const uint32_t base_k = lo * kCandidateBlockTokens;
                    for (uint32_t j = rem; j < kCandidateBlockTokens; ++j)
                        bits[base_k + j] = kNegativeInfinityBits;
                    member_tokens -= (kCandidateBlockTokens - rem);
                    native_device::pipe_fence<PIPE_S, PIPE_V, kImmediateEvent>();
                }
            }
        }
        return member_tokens;
    }
    __aicore__ void rank_blocks(uint32_t local, uint32_t begin, uint32_t valid, uint32_t length,
                                uint32_t count, uint32_t &seen_blocks, float &tau_blk) {
        auto values = ub_ptr<float>(UbLayout::scores);
        auto block_scores = ub_ptr<float>(UbLayout::aux);
        auto block_ids = ub_ptr<int32_t>(
            UbLayout::aux +
            RankPipeline::sort_count(kKeyTileCapacity / kCandidateBlockTokens) * sizeof(float));
        const uint32_t block_count = RankPipeline::sort_count((count + 7) / 8);
        asc_duplicate(reinterpret_cast<__ubuf__ int32_t *>(block_scores), kNegativeInfinityBits,
                      block_count);
        pipe_barrier(PIPE_V);
        asc_set_vector_mask(0, ~uint64_t(0));
        asc_datablock_reduce_max(block_scores, values,
                                 uint8_t((count + kVectorWords - 1) / kVectorWords), 1, 1,
                                 kVectorBlocks);
        pipe_barrier(PIPE_V);
        const uint32_t latest = valid ? (valid - 1) / 8 : UINT32_MAX;
        const uint32_t first = begin / 8;
        if (latest >= first && latest < first + block_count) {
            native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
            reinterpret_cast<__ubuf__ int32_t *>(block_scores)[latest - first] = 0x7f800000;
            native_device::pipe_fence<PIPE_S, PIPE_V, kImmediateEvent>();
        }
        const uint32_t valid_blocks = (min(valid, begin + length) + 7) / 8;
        const uint32_t active_blocks =
            valid_blocks > first ? min(valid_blocks - first, block_count) : 0;
        RankPipeline::mask_invalid(block_scores, block_ids, first, valid_blocks, block_count);
        RankPipeline::update_topk(blocks(local), kKeyTileCapacity, block_scores, block_ids,
                                  active_blocks, block_count, active_blocks, seen_blocks, tau_blk);
    }
    __aicore__ void store(uint32_t row, uint32_t split, uint32_t local) {
        if (kKeySplits > 1 || (kBalanceTiles && split != kDirectOutput)) {
            native_device::pipe_fence<PIPE_V, PIPE_MTE3, kImmediateEvent>();
            asc_copy_ub2gm(workspace_.ranks(row, split), tokens(local),
                           uint32_t((kKeep * 2) * sizeof(float)));
            if constexpr (kMode == kSourceCandidates)
                asc_copy_ub2gm(workspace_.ranks(row, split) + (kKeep * 2), blocks(local),
                               uint32_t((kKeyTileCapacity * 2) * sizeof(float)));
        } else {
            auto ids = ub_ptr<int32_t>(UbLayout::indices);
            RankPipeline::extract_ids(ids, tokens(local), kTopk);
            native_device::pipe_fence<PIPE_V, PIPE_MTE3, kImmediateEvent>();
            asc_copy_ub2gm(gm_pointer<int32_t>(args_.indices) + (uint64_t(row) * kTopk), ids,
                           uint32_t(kTopk * sizeof(int32_t)));
            native_device::pipe_fence<PIPE_MTE3, PIPE_V, kImmediateEvent>();
            if constexpr (kMode == kSourceCandidates) {
                RankPipeline::extract_ids(ids, blocks(local), kKeyTileCapacity);
                native_device::pipe_fence<PIPE_V, PIPE_MTE3, kImmediateEvent>();
                asc_copy_ub2gm(
                    gm_pointer<int32_t>(args_.candidate_out) + (uint64_t(row) * kKeyTileCapacity),
                    ids, uint32_t(kKeyTileCapacity * sizeof(int32_t)));
            }
        }
        native_device::pipe_fence<PIPE_MTE3, PIPE_V, kImmediateEvent>();
    }

    // All mixed workers are resident. After the score ring is drained, one
    // vector lane per row combines consecutive lists in ascending tile order.
    __aicore__ void finish(const ScoreCursor &cursor) {
        const uint32_t row = GetBlockIdx();
        if (row >= args_.rows)
            return;
        const uint32_t first = cursor.merge_begin();
        const uint32_t stop = cursor.merge_end();
        constexpr uint32_t words = kKeep * kRankFields;
        constexpr uint32_t bytes = words * sizeof(float);
        static_assert(!kBalanceTiles || finish_bytes(kScoreWorkers, kTopk) <= arch2201::kUbBytes);
        auto lists = ub_ptr<float>(0);
        auto next = ub_ptr<float>(kScoreWorkers * bytes);
        auto tmp = next + kSortMergeInputs * words;
        auto ids = reinterpret_cast<__ubuf__ int32_t *>(tmp + kSortMergeInputs * words);
        if (first == stop) {
            asc_duplicate(ids, -1, uint32_t(kKeep));
        } else {
            const uint32_t count = stop - first;
            asc_copy_gm2ub(lists, workspace_.ranks(row, first), count * bytes);
            native_device::pipe_fence<PIPE_MTE2, PIPE_V, kImmediateEvent>();
            auto best = lists;
            for (uint32_t i = 1; i < count; i += kSortMergeInputs - 1) {
                const uint32_t n = min(count - i, uint32_t(kSortMergeInputs - 1));
                auto p = lists + i * words;
                __ubuf__ float *input[kSortMergeInputs]{best, p, n > 1 ? p + words : p,
                                                        n > 2 ? p + 2 * words : p};
                // All inputs are sorted and padded to kKeep. Exhausting
                // any one produces at least kKeep exact output pairs.
                if ASCEND_IS_AIV {
                    asc_mrgsort4(next, input, 1, kKeep, kKeep, kKeep, kKeep, true,
                                 (1u << (n + 1)) - 1);
                }
                pipe_barrier(PIPE_V);
                best = next;
                next = tmp;
                tmp = best;
            }
            RankPipeline::extract_ids(ids, best, kTopk);
        }
        native_device::pipe_fence<PIPE_V, PIPE_MTE3, kImmediateEvent>();
        asc_copy_ub2gm(gm_pointer<int32_t>(args_.indices) + uint64_t(row) * kTopk, ids,
                       uint32_t(kTopk * sizeof(int32_t)));
    }

  public:
    __aicore__ VectorPipeline(const Sources &args, uint32_t core, uint32_t lane)
        : args_(args), workspace_{args, core}, lane_(lane) {}
    __aicore__ void run() {
        dcci((__gm__ int64_t *)0, cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
        if constexpr (!kBalanceTiles)
            RankPipeline::initialize_sequence();
        ScoreCursor cursor(args_, workspace_.core);
        auto weight_cursor = cursor;
        uint64_t weight_ordinal = workspace_.core;
        prefetch_weights(weight_cursor, weight_ordinal);
        if (kBalanceTiles && !lane_)
            RankPipeline::initialize_sequence();
        Task task{};
        uint64_t consumed = 0;
        for (uint64_t ordinal = workspace_.core; cursor.locate(ordinal, task);
             ordinal += kScoreWorkers) {
            uint32_t seen_tokens[kLocalQueries]{};
            float tau_tokens[kLocalQueries]{};
            uint32_t seen_blocks[kLocalQueries]{};
            float tau_blocks[kLocalQueries]{};
            for (uint32_t local = 0, query = lane_; query < task.queries;
                 query += kVectorActors, ++local) {
                RankPipeline::empty(tokens(local), kKeep);
                seen_tokens[local] = 0;
                tau_tokens[local] = -3.4e38f;
                if constexpr (kMode == kSourceCandidates) {
                    RankPipeline::empty(blocks(local), kKeyTileCapacity);
                    seen_blocks[local] = 0;
                    tau_blocks[local] = -3.4e38f;
                }
            }
            if (task.key_begin < task.key_end) {
                CrossCoreWaitFlag<2, PIPE_MTE3>(WeightCredit);
                native_device::pipe_fence<PIPE_MTE3, PIPE_V, kImmediateEvent>();
                prefetch_weights(weight_cursor, weight_ordinal);
                for (uint32_t begin = task.key_begin; begin < task.key_end;
                     begin += kKeyTileCapacity, ++consumed) {
                    const uint32_t slot = consumed % kScoreSlots;
                    if constexpr (kBalanceTiles) {
                        if (lane_) {
                            // Only lane zero owns a query. Both lanes still
                            // participate in the per-slot readiness protocol.
                            CrossCoreWaitFlag<2, PIPE_MTE2>(slot ? ScoreReady1 : ScoreReady0);
                            CrossCoreSetFlag<2, PIPE_MTE2>(slot ? ScoreCredit1 : ScoreCredit0);
                            continue;
                        }
                    }
                    const uint32_t length = min(uint32_t(kKeyTileCapacity), task.key_end - begin);
                    const uint32_t count = RankPipeline::sort_count(length);
                    auto float_scales = ub_ptr<float>(UbLayout::float_scales);
                    if constexpr (kMode == kConsumerCandidates) {
                        if (task.use_sparse) {
                            load_sparse_chunk_meta(task, begin, length);
                        } else {
                            native_device::pipe_fence<PIPE_V, PIPE_MTE2, kImmediateEvent>();
                            load_scales_dense(task, begin, length);
                            native_device::pipe_fence<PIPE_MTE2, PIPE_V, kImmediateEvent>();
                            asc_half2float(float_scales, ub_ptr<half>(UbLayout::half_scales),
                                           length);
                            pipe_barrier(PIPE_V);
                        }
                    } else {
                        native_device::pipe_fence<PIPE_V, PIPE_MTE2, kImmediateEvent>();
                        load_scales_dense(task, begin, length);
                        native_device::pipe_fence<PIPE_MTE2, PIPE_V, kImmediateEvent>();
                        asc_half2float(float_scales, ub_ptr<half>(UbLayout::half_scales), length);
                        pipe_barrier(PIPE_V);
                    }
                    CrossCoreWaitFlag<2, PIPE_MTE2>(slot ? ScoreReady1 : ScoreReady0);
                    for (uint32_t local = 0, query = lane_; query < task.queries;
                         query += kVectorActors, ++local) {
                        const uint32_t valid = uint32_t(task.valid_keys(query, args_.positions));
                        auto scores = ub_ptr<float>(UbLayout::scores);
                        auto ids = ub_ptr<int32_t>(UbLayout::indices);
                        native_device::pipe_fence<PIPE_V, PIPE_MTE2, kImmediateEvent>();
                        asc_copy_gm2ub_align(scores,
                                             workspace_.scores(slot) + (query * kKeyTileCapacity),
                                             1, length * uint32_t(sizeof(float)), 0, 0, 0, 0);
                        native_device::pipe_fence<PIPE_MTE2, PIPE_V, kImmediateEvent>();
                        asc_mul(scores, scores, float_scales, length);
                        pipe_barrier(PIPE_V);
                        if constexpr (kMode == kConsumerCandidates) {
                            if (task.use_sparse) {
                                const uint32_t member_tokens =
                                    apply_sparse_query_mask(query, valid, length, count);
                                if (member_tokens) {
                                    RankPipeline::update_topk<true>(
                                        tokens(local), kKeep, scores, ids, length, count,
                                        member_tokens, seen_tokens[local], tau_tokens[local]);
                                }
                                continue;
                            }
                            dense_candidate_penalty(task.row + query, begin, count);
                        }
                        const uint32_t active = valid > begin ? min(valid - begin, length) : 0;
                        RankPipeline::mask_invalid(scores, ids, begin, min(valid, begin + length),
                                                   count);
                        if constexpr (kMode == kSourceCandidates)
                            rank_blocks(local, begin, valid, length, count, seen_blocks[local],
                                        tau_blocks[local]);
                        RankPipeline::update_topk(tokens(local), kKeep, scores, ids, active, count,
                                                  active, seen_tokens[local], tau_tokens[local]);
                    }
                    CrossCoreSetFlag<2, PIPE_MTE2>(slot ? ScoreCredit1 : ScoreCredit0);
                }
            }
            for (uint32_t local = 0, query = lane_; query < task.queries;
                 query += kVectorActors, ++local)
                store(task.row + query, task.split, local);
        }
        pipe_barrier(PIPE_ALL);
        if constexpr (kBalanceTiles) {
            if (cursor.partitioned()) {
                native_device::pipe_fence<PIPE_MTE3, PIPE_S, kImmediateEvent>();
                AscendC::SyncAll<false>();
                finish(cursor);
                pipe_barrier(PIPE_ALL);
            }
        }
    }
};
} // namespace qli
