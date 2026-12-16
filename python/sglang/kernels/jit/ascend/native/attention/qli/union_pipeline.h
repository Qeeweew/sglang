#pragma once
#include <common/device.h>
#include <qli/rank_pipeline.h>
#include <qli/schedule.h>

namespace qli {
// Builds per-query-group sorted deduplicated candidate block unions + per-block uint16 query masks.
// Uses a windowed 16-bit UB bitmap (65,536 blocks = 512K tokens per window):
//   - <= 512K context: single pass; 1M+ context: multi-window, bit-exact up to 16M blocks (128M ctx).
//   - Flags a group as kUseDenseUnion (-1) when short (<=16K), synthetic <topk candidate coverage,
//     or union covers >=75% of all visible blocks.
class UnionPipeline {
    const Sources &args_;
    Workspace workspace_;
    static constexpr uint32_t kMaxExactFp32Blocks = 1u << 24;

    struct Arena {
        static constexpr uint32_t bitmap = 0;                                            // 128 KiB (65536 uint16)
        static constexpr uint32_t cand = kMaxBitmapBlocks * sizeof(uint16_t);            // 8 KiB
        static constexpr uint32_t tmp_f32 = cand + kKeyTileCapacity * sizeof(int32_t);   // 8 KiB
        static constexpr uint32_t out_blocks = tmp_f32 + kKeyTileCapacity * sizeof(float); // 8 KiB
        static constexpr uint32_t out_masks_f32 = out_blocks + kKeyTileCapacity * sizeof(int32_t); // 8 KiB
        static constexpr uint32_t seq = out_masks_f32 + kKeyTileCapacity * sizeof(float); // 8 KiB
        static constexpr uint32_t blk_ids = seq + kKeyTileCapacity * sizeof(int32_t);    // 8 KiB
        static constexpr uint32_t mask_a = blk_ids + kKeyTileCapacity * sizeof(int32_t); // 1 KiB
        static constexpr uint32_t mask_b = mask_a + 1024;                                // 1 KiB
        static constexpr uint32_t tmp_h = mask_b + 1024;                                 // 4 KiB
        static constexpr uint32_t red = tmp_h + kKeyTileCapacity * sizeof(uint16_t);     // 1 KiB
        static constexpr uint32_t bytes = red + 1024;
        static_assert(bytes <= arch2201::kUbBytes);
    };

    __aicore__ static void init_sequence(__ubuf__ int32_t *s) {
        native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
        for (uint32_t lane = 0; lane < kDmaWords; ++lane)
            s[lane] = int32_t(lane);
        native_device::pipe_fence<PIPE_S, PIPE_V, kImmediateEvent>();
#pragma unroll
        for (uint32_t span = kDmaWords; span < kKeyTileCapacity; span *= 2) {
            asc_add_scalar(s + span, s, int32_t(span), span);
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ static void scatter_bitmap(__ubuf__ uint16_t *bitmap, __ubuf__ int32_t *indices,
                                          uint32_t count, uint16_t bit, bool pure_store) {
        uint32_t i = 0;
        if (pure_store) {
            for (; i + 8 <= count; i += 8) {
                const uint32_t b0 = uint32_t(indices[i]), b1 = uint32_t(indices[i + 1]);
                const uint32_t b2 = uint32_t(indices[i + 2]), b3 = uint32_t(indices[i + 3]);
                const uint32_t b4 = uint32_t(indices[i + 4]), b5 = uint32_t(indices[i + 5]);
                const uint32_t b6 = uint32_t(indices[i + 6]), b7 = uint32_t(indices[i + 7]);
                bitmap[b0] = bit; bitmap[b1] = bit; bitmap[b2] = bit; bitmap[b3] = bit;
                bitmap[b4] = bit; bitmap[b5] = bit; bitmap[b6] = bit; bitmap[b7] = bit;
            }
            for (; i < count; ++i)
                bitmap[uint32_t(indices[i])] = bit;
        } else {
            for (; i + 8 <= count; i += 8) {
                const uint32_t b0 = uint32_t(indices[i]), b1 = uint32_t(indices[i + 1]);
                const uint32_t b2 = uint32_t(indices[i + 2]), b3 = uint32_t(indices[i + 3]);
                const uint32_t b4 = uint32_t(indices[i + 4]), b5 = uint32_t(indices[i + 5]);
                const uint32_t b6 = uint32_t(indices[i + 6]), b7 = uint32_t(indices[i + 7]);
                const uint16_t v0 = bitmap[b0], v1 = bitmap[b1], v2 = bitmap[b2], v3 = bitmap[b3];
                const uint16_t v4 = bitmap[b4], v5 = bitmap[b5], v6 = bitmap[b6], v7 = bitmap[b7];
                bitmap[b0] = uint16_t(v0 | bit); bitmap[b1] = uint16_t(v1 | bit);
                bitmap[b2] = uint16_t(v2 | bit); bitmap[b3] = uint16_t(v3 | bit);
                bitmap[b4] = uint16_t(v4 | bit); bitmap[b5] = uint16_t(v5 | bit);
                bitmap[b6] = uint16_t(v6 | bit); bitmap[b7] = uint16_t(v7 | bit);
            }
            for (; i < count; ++i) {
                const uint32_t b = uint32_t(indices[i]);
                bitmap[b] = uint16_t(bitmap[b] | bit);
            }
        }
    }

    __aicore__ void store_count(uint32_t group_id, int32_t value) {
        auto slot = ub_ptr<int32_t>(Arena::red);
        native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
        slot[0] = value;
        native_device::pipe_fence<PIPE_S, PIPE_MTE3, kImmediateEvent>();
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t *>(workspace_.union_count(group_id)),
                             reinterpret_cast<__ubuf__ uint8_t *>(slot), 1,
                             uint32_t(sizeof(int32_t)), 0, 0, 0, 0);
        native_device::pipe_fence<PIPE_MTE3, PIPE_S, kImmediateEvent>();
    }

  public:
    __aicore__ explicit UnionPipeline(const Sources &args) : args_(args), workspace_{args, 0} {}
    __aicore__ void run() {
        if constexpr (kMode != kConsumerCandidates)
            return;
        dcci((__gm__ int64_t *)0, cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
        auto bitmap = ub_ptr<uint16_t>(Arena::bitmap);
        auto cand = ub_ptr<int32_t>(Arena::cand);
        auto tmp_f32 = ub_ptr<float>(Arena::tmp_f32);
        auto out_blocks = ub_ptr<int32_t>(Arena::out_blocks);
        auto out_masks_f32 = ub_ptr<float>(Arena::out_masks_f32);
        auto seq = ub_ptr<int32_t>(Arena::seq);
        auto blk_ids = ub_ptr<int32_t>(Arena::blk_ids);
        auto mask_a = ub_ptr<uint8_t>(Arena::mask_a);
        auto mask_b = ub_ptr<uint8_t>(Arena::mask_b);
        auto tmp_h = ub_ptr<half>(Arena::tmp_h);
        auto out_masks_u16 = reinterpret_cast<__ubuf__ uint16_t *>(tmp_h);
        auto red = ub_ptr<float>(Arena::red);
        init_sequence(seq);

        TaskCursor cursor(args_);
        Task task{};
        for (uint64_t g = GetBlockIdx(); cursor.locate_group(g, task); g += kWorkers) {
            const uint32_t visible = task.key_end;
            const uint32_t n_blocks = (visible + kCandidateBlockTokens - 1) / kCandidateBlockTokens;
            if (!visible) {
                store_count(task.group_id, 0);
                continue;
            }
            if (n_blocks <= kKeyTileCapacity || n_blocks > kMaxExactFp32Blocks) {
                store_count(task.group_id, kUseDenseUnion);
                continue;
            }

            uint32_t q_nblocks_arr[kQueries]{};
            uint32_t min_blocks[kQueries]{};
            uint32_t distinct_q[kQueries]{};
            for (uint32_t q = 0; q < task.queries; ++q) {
                const uint32_t q_valid = uint32_t(task.valid_keys(q, args_.positions));
                if (!q_valid)
                    continue;
                const uint32_t q_nb =
                    (q_valid + kCandidateBlockTokens - 1) / kCandidateBlockTokens;
                q_nblocks_arr[q] = q_nb;
                min_blocks[q] =
                    q_valid <= uint32_t(kTopk)
                        ? q_nb
                        : ((uint32_t(kTopk) + kCandidateBlockTokens - 1) / kCandidateBlockTokens +
                           1);
            }

            auto blocks_gm = workspace_.union_blocks(task.group_id);
            auto masks_gm = workspace_.union_masks(task.group_id);
            const uint32_t dense_limit = (n_blocks * 3) / 4;
            uint32_t total = 0;
            bool use_dense = false;

            for (uint32_t win_base = 0; win_base < n_blocks && !use_dense;
                 win_base += kMaxBitmapBlocks) {
                const uint32_t win_blocks = min(uint32_t(kMaxBitmapBlocks), n_blocks - win_base);
                asc_duplicate(bitmap, uint16_t(0), (win_blocks + 15) / 16 * 16);
                pipe_barrier(PIPE_V);

                bool bitmap_empty = true;
                for (uint32_t q = 0; q < task.queries; ++q) {
                    const uint32_t q_nb = q_nblocks_arr[q];
                    if (q_nb <= win_base)
                        continue;
                    native_device::pipe_fence<PIPE_S, PIPE_MTE2, kImmediateEvent>();
                    native_device::pipe_fence<PIPE_V, PIPE_MTE2, kImmediateEvent>();
                    asc_copy_gm2ub(
                        cand,
                        gm_pointer<int32_t>(args_.candidates) +
                            uint64_t(task.row + q) * kKeyTileCapacity,
                        uint32_t(kKeyTileCapacity * sizeof(int32_t)));
                    native_device::pipe_fence<PIPE_MTE2, PIPE_V, kImmediateEvent>();

                    const uint32_t n_valid = RankPipeline::filter_int32_range(
                        out_blocks, cand, tmp_f32, mask_a, mask_b, kKeyTileCapacity, win_base,
                        min(q_nb, win_base + win_blocks));
                    if (n_blocks <= kMaxBitmapBlocks && n_valid < min_blocks[q]) {
                        use_dense = true;
                        break;
                    }
                    if (!n_valid)
                        continue;
                    if (win_base) {
                        asc_add_scalar(out_blocks, out_blocks, -int32_t(win_base), n_valid);
                        native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
                    }
                    scatter_bitmap(bitmap, out_blocks, n_valid, uint16_t(1u << q), bitmap_empty);
                    bitmap_empty = false;
                }
                if (use_dense || bitmap_empty)
                    continue;

                // Compact non-zero entries in 2048-block chunks directly to GM.
                native_device::pipe_fence<PIPE_S, PIPE_V, kImmediateEvent>();
                for (uint32_t local_base = 0; local_base < win_blocks;
                     local_base += kKeyTileCapacity) {
                    const uint32_t chunk =
                        min(uint32_t(kKeyTileCapacity), win_blocks - local_base);
                    const uint32_t aligned =
                        (chunk + kVectorWords - 1) / kVectorWords * kVectorWords;
                    asc_int162half(tmp_h,
                                   reinterpret_cast<__ubuf__ int16_t *>(bitmap + local_base),
                                   chunk);
                    pipe_barrier(PIPE_V);
                    asc_half2float(tmp_f32, tmp_h, chunk);
                    pipe_barrier(PIPE_V);
                    if (aligned > chunk) {
                        const uint32_t tail_base = (chunk / kVectorWords) * kVectorWords;
                        const uint32_t lane = chunk - tail_base;
                        uint64_t suffix[2]{~uint64_t(0) << lane, 0};
                        asc_set_vector_mask(suffix[1], suffix[0]);
                        asc_duplicate(tmp_f32 + tail_base, float(0), 1, 1, kVectorBlocks);
                        pipe_barrier(PIPE_V);
                    }
                    asc_set_vector_mask(0, ~uint64_t(0));
                    asc_gt_scalar(mask_a, tmp_f32, float(0), uint8_t(aligned / kVectorWords), 1, 1,
                                  kVectorBlocks, kVectorBlocks);
                    asc_add_scalar(blk_ids, seq, int32_t(win_base + local_base), chunk);
                    pipe_barrier(PIPE_V);

                    uint32_t n_nz = 0;
                    if ASCEND_IS_AIV {
                        asc_set_mask_count();
                        asc_set_vector_mask(0, chunk);
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(out_blocks),
                                  reinterpret_cast<__ubuf__ uint32_t *>(blk_ids),
                                  reinterpret_cast<__ubuf__ uint32_t *>(mask_a), 1, 1, 0,
                                  kVectorBlocks, 1);
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(out_masks_f32),
                                  reinterpret_cast<__ubuf__ uint32_t *>(tmp_f32),
                                  reinterpret_cast<__ubuf__ uint32_t *>(mask_a), 1, 1, 0,
                                  kVectorBlocks, 1);
                        native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
                        n_nz = uint32_t(get_rsvd_cnt());
                        asc_set_mask_norm();
                        asc_set_vector_mask(0, ~uint64_t(0));
                    }
                    if (!n_nz)
                        continue;
                    if (total + n_nz >= dense_limit || total + n_nz > kUnionBlockCap) {
                        use_dense = true;
                        break;
                    }
                    asc_float2int16_rn(reinterpret_cast<__ubuf__ int16_t *>(out_masks_u16),
                                       out_masks_f32, n_nz);
                    pipe_barrier(PIPE_V);
                    native_device::pipe_fence<PIPE_V, PIPE_MTE3, kImmediateEvent>();
                    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t *>(blocks_gm + total),
                                         reinterpret_cast<__ubuf__ uint8_t *>(out_blocks), 1,
                                         n_nz * uint32_t(sizeof(int32_t)), 0, 0, 0, 0);
                    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t *>(masks_gm + total),
                                         reinterpret_cast<__ubuf__ uint8_t *>(out_masks_u16), 1,
                                         n_nz * uint32_t(sizeof(uint16_t)), 0, 0, 0, 0);

                    bool need_check = false;
                    for (uint32_t q = 0; q < task.queries; ++q)
                        need_check |= (distinct_q[q] < min_blocks[q]);
                    native_device::pipe_fence<PIPE_MTE3, PIPE_V, kImmediateEvent>();
                    if (need_check) {
                        const uint32_t n_pad =
                            (n_nz + kVectorWords - 1) / kVectorWords * kVectorWords;
                        const uint32_t reps = n_pad / kVectorWords;
                        auto bit_u16 = reinterpret_cast<__ubuf__ uint16_t *>(cand);
                        auto and_u16 = bit_u16 + kKeyTileCapacity;
                        auto and_h = reinterpret_cast<__ubuf__ half *>(blk_ids);
                        if (n_pad > n_nz) {
                            native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
                            for (uint32_t j = n_nz; j < n_pad; ++j)
                                out_masks_u16[j] = 0;
                            native_device::pipe_fence<PIPE_S, PIPE_V, kImmediateEvent>();
                        }
                        for (uint32_t q = 0; q < task.queries; ++q) {
                            if (distinct_q[q] >= min_blocks[q])
                                continue;
                            const uint16_t bit = uint16_t(1u << q);
                            asc_duplicate(bit_u16, bit, n_pad);
                            pipe_barrier(PIPE_V);
                            asc_and(and_u16, out_masks_u16, bit_u16, n_pad);
                            pipe_barrier(PIPE_V);
                            asc_int162half(and_h, reinterpret_cast<__ubuf__ int16_t *>(and_u16),
                                           n_pad);
                            pipe_barrier(PIPE_V);
                            asc_half2float(tmp_f32, and_h, n_pad);
                            pipe_barrier(PIPE_V);
                            asc_set_vector_mask(0, ~uint64_t(0));
                            asc_repeat_reduce_sum(red, tmp_f32, uint8_t(reps), 1, 1, kVectorBlocks);
                            native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
                            float sum = 0.0f;
                            for (uint32_t r = 0; r < reps; ++r)
                                sum += red[r];
                            distinct_q[q] += uint32_t(
                                int32_t(sum * (1.0f / float(int32_t(bit))) + 0.5f));
                            native_device::pipe_fence<PIPE_S, PIPE_V, kImmediateEvent>();
                        }
                    }
                    total += n_nz;
                }
            }

            if (!use_dense) {
                for (uint32_t q = 0; q < task.queries; ++q) {
                    if (distinct_q[q] < min_blocks[q]) {
                        use_dense = true;
                        break;
                    }
                }
            }
            store_count(task.group_id, use_dense ? kUseDenseUnion : int32_t(total));
        }
        pipe_barrier(PIPE_ALL);
    }
};
} // namespace qli
