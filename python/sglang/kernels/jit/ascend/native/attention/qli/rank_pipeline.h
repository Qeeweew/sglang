#pragma once
#include <common/device.h>
#include <qli/state.h>

namespace qli {
inline constexpr int32_t kNegativeInfinityBits = int32_t(0xff800000u);
inline constexpr int32_t kNegativePenaltyBits = int32_t(0xf149f2cau); // FP32 -1e30

// SDK sorting primitives allocate no private scratch or events here.
// Rank pairs store FP32 scores and bit-preserved INT32 IDs.
class RankPipeline {
  public:
    __aicore__ static void initialize_sequence() {
        auto sequence = ub_ptr<int32_t>(UbLayout::sequence);
        native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
        for (uint32_t lane = 0; lane < kDmaWords; ++lane)
            sequence[lane] = lane;
        native_device::pipe_fence<PIPE_S, PIPE_V, kImmediateEvent>();
#pragma unroll
        for (uint32_t span = kDmaWords; span < kKeyTileCapacity; span *= 2) {
            asc_add_scalar(sequence + span, sequence, int32_t(span), span);
            pipe_barrier(PIPE_V);
        }
    }
    __aicore__ static void sequence(__ubuf__ int32_t *ids, int32_t first, uint32_t count) {
        asc_add_scalar(ids, ub_ptr<int32_t>(UbLayout::sequence), first, count);
    }
    __aicore__ static constexpr uint32_t sort_count(uint32_t count) {
        uint32_t result = kSortRun;
        while (result < count)
            result *= kSortMergeInputs;
        return result;
    }
    __aicore__ static void empty(__ubuf__ float *pairs, uint32_t count) {
        uint64_t even[2]{0x5555555555555555ULL, 0};
        uint64_t odd[2]{0xaaaaaaaaaaaaaaaaULL, 0};
        asc_set_vector_mask(even[1], even[0]);
        asc_duplicate(reinterpret_cast<__ubuf__ int32_t *>(pairs), kNegativeInfinityBits,
                      uint8_t(count * kRankFields / kVectorWords), 1, kVectorBlocks);
        asc_set_vector_mask(odd[1], odd[0]);
        asc_duplicate(reinterpret_cast<__ubuf__ int32_t *>(pairs), -1,
                      uint8_t(count * kRankFields / kVectorWords), 1, kVectorBlocks);
        pipe_barrier(PIPE_V);
        asc_set_vector_mask(0, ~uint64_t(0));
    }

    // Vectorized range filter: compacts elements `lo <= src[i] < hi` from `src[0..count)`
    // into `dst`, returning the survivor count. Bit-exact in FP32 for |lo|, |hi| <= 2^24.
    __aicore__ static uint32_t filter_int32_range(__ubuf__ int32_t *dst, __ubuf__ int32_t *src,
                                                  __ubuf__ float *tmp_f32, __ubuf__ uint8_t *mask_a,
                                                  __ubuf__ uint8_t *mask_b, uint32_t count,
                                                  uint32_t lo, uint32_t hi) {
        asc_int322float(tmp_f32, src, count);
        pipe_barrier(PIPE_V);
        asc_set_vector_mask(0, ~uint64_t(0));
        const uint8_t reps = uint8_t(count / kVectorWords);
        asc_ge_scalar(mask_a, tmp_f32, float(int32_t(lo)), reps, 1, 1, kVectorBlocks,
                      kVectorBlocks);
        asc_lt_scalar(mask_b, tmp_f32, float(int32_t(hi)), reps, 1, 1, kVectorBlocks,
                      kVectorBlocks);
        pipe_barrier(PIPE_V);
        asc_and(reinterpret_cast<__ubuf__ uint16_t *>(mask_a),
                reinterpret_cast<__ubuf__ uint16_t *>(mask_a),
                reinterpret_cast<__ubuf__ uint16_t *>(mask_b), count / 16);
        pipe_barrier(PIPE_V);
        uint32_t kept = 0;
        if ASCEND_IS_AIV {
            asc_set_mask_count();
            asc_set_vector_mask(0, count);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(dst),
                      reinterpret_cast<__ubuf__ uint32_t *>(src),
                      reinterpret_cast<__ubuf__ uint32_t *>(mask_a), 1, 1, 0, kVectorBlocks, 1);
            native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
            kept = uint32_t(get_rsvd_cnt());
            asc_set_mask_norm();
            asc_set_vector_mask(0, ~uint64_t(0));
        }
        return kept;
    }

    __aicore__ static __ubuf__ float *sort(__ubuf__ float *values, __ubuf__ uint32_t *indices,
                                           uint32_t count) {
        auto current = ub_ptr<float>(UbLayout::sort0),
             next = ub_ptr<float>(UbLayout::sort1);
        if ASCEND_IS_AIV {
            vbitsort(current, values, indices, uint8_t(count / kSortRun));
        }
        pipe_barrier(PIPE_V);
        for (uint32_t run = kSortRun; run < count; run *= kSortMergeInputs) {
            __ubuf__ float *input[kSortMergeInputs]{current, current + 2 * run, current + 4 * run,
                                                    current + 6 * run};
            constexpr uint32_t kLengthBits = 16, kValidListShift = 8;
            const uint64_t lengths = uint64_t(run) | (uint64_t(run) << kLengthBits) |
                                     (uint64_t(run) << (2 * kLengthBits)) |
                                     (uint64_t(run) << (3 * kLengthBits));
            const uint64_t control = count / (kSortMergeInputs * run) |
                                     (uint64_t((1u << kSortMergeInputs) - 1) << kValidListShift);
            if ASCEND_IS_AIV {
                vmrgsort4(next, input, lengths, control);
            }
            pipe_barrier(PIPE_V);
            auto temporary = current;
            current = next;
            next = temporary;
        }
        return current;
    }

    __aicore__ static void merge(__ubuf__ float *accumulator, uint32_t keep,
                                 __ubuf__ float *incoming, uint32_t count,
                                 __ubuf__ float *result = ub_ptr<float>(UbLayout::merge)) {
        __ubuf__ float *input[kSortMergeInputs]{accumulator, incoming, incoming, incoming};
        constexpr uint32_t kLengthBits = 16, kValidListShift = 8;
        const uint64_t lengths = uint64_t(keep) | (uint64_t(count) << kLengthBits);
        constexpr uint64_t kControl =
            1 | (uint64_t((1u << kRankMergeInputs) - 1) << kValidListShift);
        if ASCEND_IS_AIV {
            vmrgsort4(result, input, lengths, kControl);
        }
        pipe_barrier(PIPE_V);
        // Integer V copy preserves index bits, including -1's NaN bit pattern.
        asc_add_scalar(reinterpret_cast<__ubuf__ int32_t *>(accumulator),
                       reinterpret_cast<__ubuf__ int32_t *>(result), 0, keep * 2);
        pipe_barrier(PIPE_V);
    }

    // Exact zero-loss threshold top-k update (dense and sparse unified):
    // - Once `seen_valid >= keep`, only items strictly > `tau` can enter the top-k (preserving
    //   ascending-ID tie order). Compacts survivors via asc_gt_scalar + vreducev2 into sort1.
    // - With AlwaysFilter=true (sparse consumer), always filters > -3.4e38f even before
    //   `seen_valid >= keep` so -inf non-member/tail slots never enter the rank list.
    template <bool AlwaysFilter = false>
    __aicore__ static void update_topk(__ubuf__ float *accumulator, uint32_t keep,
                                       __ubuf__ float *scores, __ubuf__ int32_t *ids,
                                       uint32_t scan_len, uint32_t count, uint32_t valid_inc,
                                       uint32_t &seen_valid, float &tau) {
        if (!scan_len || !valid_inc)
            return;
        const bool have_tau = (seen_valid >= keep && tau < 3.4e38f);
        seen_valid += valid_inc;
        if constexpr (!AlwaysFilter) {
            if (!have_tau) {
                auto sorted = sort(scores, reinterpret_cast<__ubuf__ uint32_t *>(ids), count);
                if (kBalanceTiles && seen_valid == valid_inc && count >= keep) {
                    // The first sorted tile already includes any padding.
                    asc_add_scalar(reinterpret_cast<__ubuf__ int32_t *>(accumulator),
                                   reinterpret_cast<__ubuf__ int32_t *>(sorted), 0, keep * 2);
                    pipe_barrier(PIPE_V);
                } else {
                    merge(accumulator, keep, sorted, count < keep ? count : keep);
                }
                if (seen_valid >= keep) {
                    native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
                    tau = accumulator[2 * (keep - 1)];
                    native_device::pipe_fence<PIPE_S, PIPE_V, kImmediateEvent>();
                }
                return;
            }
        }
        const float thresh = have_tau ? tau : -3.4e38f;
        auto mask_u8 = ub_ptr<uint8_t>(UbLayout::aux + kKeyTileCapacity * sizeof(int32_t));
        auto mask_u32 = reinterpret_cast<__ubuf__ uint32_t *>(mask_u8);
        auto filt_scores = ub_ptr<float>(UbLayout::sort1);
        auto filt_ids =
            reinterpret_cast<__ubuf__ int32_t *>(UbLayout::sort1 + kKeyTileCapacity * sizeof(float));
        const uint32_t aligned = (scan_len + kVectorWords - 1) / kVectorWords * kVectorWords;
        if (aligned > scan_len) {
            const uint32_t tail_base = (scan_len / kVectorWords) * kVectorWords;
            const uint32_t lane = scan_len - tail_base;
            uint64_t suffix[2]{~uint64_t(0) << lane, 0};
            asc_set_vector_mask(suffix[1], suffix[0]);
            asc_duplicate(reinterpret_cast<__ubuf__ int32_t *>(scores) + tail_base,
                          kNegativeInfinityBits, 1, 1, kVectorBlocks);
            pipe_barrier(PIPE_V);
        }
        asc_set_vector_mask(0, ~uint64_t(0));
        asc_gt_scalar(mask_u8, scores, thresh, uint8_t(aligned / kVectorWords), 1, 1,
                      kVectorBlocks, kVectorBlocks);
        pipe_barrier(PIPE_V);
        uint32_t n_surv = 0;
        if ASCEND_IS_AIV {
            asc_set_mask_count();
            asc_set_vector_mask(0, scan_len);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(filt_scores),
                      reinterpret_cast<__ubuf__ uint32_t *>(scores), mask_u32, 1, 1, 0,
                      kVectorBlocks, 1);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(filt_ids),
                      reinterpret_cast<__ubuf__ uint32_t *>(ids), mask_u32, 1, 1, 0,
                      kVectorBlocks, 1);
            native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
            n_surv = uint32_t(get_rsvd_cnt());
            asc_set_mask_norm();
            asc_set_vector_mask(0, ~uint64_t(0));
        }
        if (!n_surv)
            return;
        const uint32_t n_sort = sort_count(n_surv);
        if (n_sort > n_surv) {
            uint32_t first = (n_surv / kVectorWords) * kVectorWords;
            const uint32_t lane = n_surv % kVectorWords;
            if (lane) {
                const uint32_t lanes = min(kVectorWords, n_sort - first);
                const uint64_t high =
                    lanes == kVectorWords ? ~uint64_t(0) : (uint64_t(1) << lanes) - 1;
                uint64_t suffix[2]{high & (~uint64_t(0) << lane), 0};
                asc_set_vector_mask(suffix[1], suffix[0]);
                asc_duplicate(reinterpret_cast<__ubuf__ int32_t *>(filt_scores) + first,
                              kNegativeInfinityBits, 1, 1, kVectorBlocks);
                asc_set_vector_mask(suffix[1], suffix[0]);
                asc_duplicate(filt_ids + first, -1, 1, 1, kVectorBlocks);
                pipe_barrier(PIPE_V);
                first += lanes;
            }
            if (first < n_sort) {
                asc_set_vector_mask(0, ~uint64_t(0));
                asc_duplicate(reinterpret_cast<__ubuf__ int32_t *>(filt_scores) + first,
                              kNegativeInfinityBits, n_sort - first);
                asc_duplicate(filt_ids + first, -1, n_sort - first);
                pipe_barrier(PIPE_V);
            }
            asc_set_vector_mask(0, ~uint64_t(0));
        }
        auto sorted = sort(filt_scores, reinterpret_cast<__ubuf__ uint32_t *>(filt_ids), n_sort);
        merge(accumulator, keep, sorted, n_sort < keep ? n_sort : keep);
        if (seen_valid >= keep) {
            native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
            tau = accumulator[2 * (keep - 1)];
            native_device::pipe_fence<PIPE_S, PIPE_V, kImmediateEvent>();
        }
    }

    __aicore__ static void extract_ids(__ubuf__ int32_t *destination, __ubuf__ float *pairs,
                                       uint32_t count) {
        if ASCEND_IS_AIV {
            asc_set_mask_norm();
            asc_set_vector_mask(0, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(destination),
                      reinterpret_cast<__ubuf__ uint32_t *>(pairs),
                      reinterpret_cast<__ubuf__ uint32_t *>(pairs) +
                          kVectorBytes * sizeof(uint32_t),
                      uint16_t((count * kRankFields + kVectorWords - 1) / kVectorWords), 1,
                      uint8_t(2), kVectorBlocks, 0);
            (void)asc_get_rsvd_count();
            asc_set_mask_norm();
            asc_set_vector_mask(0, ~uint64_t(0));
        }
        pipe_barrier(PIPE_V);
    }

    __aicore__ static void extract_values(__ubuf__ float *destination, __ubuf__ float *pairs,
                                          uint32_t count) {
        if ASCEND_IS_AIV {
            asc_set_mask_norm();
            asc_set_vector_mask(0, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(destination),
                      reinterpret_cast<__ubuf__ uint32_t *>(pairs),
                      reinterpret_cast<__ubuf__ uint32_t *>(pairs) +
                          kVectorBytes * sizeof(uint32_t),
                      uint16_t((count * kRankFields + kVectorWords - 1) / kVectorWords), 1,
                      uint8_t(1), kVectorBlocks, 0);
            (void)asc_get_rsvd_count();
            asc_set_mask_norm();
            asc_set_vector_mask(0, ~uint64_t(0));
        }
        pipe_barrier(PIPE_V);
    }

    __aicore__ static void mask_invalid(__ubuf__ float *scores, __ubuf__ int32_t *ids,
                                        uint32_t base, uint32_t valid, uint32_t count) {
        sequence(ids, int32_t(base), count);
        pipe_barrier(PIPE_V);
        const uint32_t active = valid > base ? min(valid - base, count) : 0;
        if (active == count)
            return;
        uint32_t first = active / kVectorWords * kVectorWords;
        const uint32_t lane = active % kVectorWords;
        if (lane) {
            const uint32_t lanes = min(kVectorWords, count - first);
            const uint64_t high = lanes == kVectorWords ? ~uint64_t(0) : (uint64_t(1) << lanes) - 1;
            uint64_t suffix[2]{high & (~uint64_t(0) << lane), 0};
            asc_set_vector_mask(suffix[1], suffix[0]);
            asc_duplicate(reinterpret_cast<__ubuf__ int32_t *>(scores) + first,
                          kNegativeInfinityBits, 1, 1, kVectorBlocks);
            asc_set_vector_mask(suffix[1], suffix[0]);
            asc_duplicate(ids + first, -1, 1, 1, kVectorBlocks);
            pipe_barrier(PIPE_V);
            first += lanes;
        }
        if (first < count) {
            asc_set_vector_mask(0, ~uint64_t(0));
            asc_duplicate(reinterpret_cast<__ubuf__ int32_t *>(scores) + first,
                          kNegativeInfinityBits, count - first);
            asc_duplicate(ids + first, -1, count - first);
            pipe_barrier(PIPE_V);
        }
        asc_set_vector_mask(0, ~uint64_t(0));
    }
};
} // namespace qli
