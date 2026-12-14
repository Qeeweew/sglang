#pragma once
// AIV epilogue for the 4-head, ratio-4, Top512 packed indexer.
#include <qwen4_qsa/physical_lookup.h>

namespace qwen4_qsa::physical {
template <typename Rank> struct Writer {
    using Shape = ExpandToPhysicalPlan<512, 2048, 4>;
    static constexpr uint32_t kTokens = Shape::kN;
    static constexpr uint32_t kRepeats = kTokens / kFp32VecElems;

    // Bank 0: reuse the retired score tile for page DMA and expansion offsets.
    // Keep 4096 page bases resident across all groups owned by this AIV. Move
    // filter IDs to the unused end of bank 2 so scoring cannot clobber them.
    static constexpr uint32_t kStage = 0u;
    static constexpr uint32_t kGather = kStage + Shape::kStageBytes;
    static constexpr uint32_t kLane = kGather + Shape::kNBytes;
    static constexpr uint32_t kStride = Rank::ub_filt_ids;
    static constexpr uint32_t kPages = kUbBankBytes - 4096u * sizeof(int32_t);
    static_assert(kLane + Shape::kNBytes <= Rank::ub_ids);
    static_assert(kStride + Shape::kStride8OffBytes <= kPages);
    static_assert(Rank::ub_bank2_end + Rank::kScan * 4u <= kUbBytes);
    static_assert(Shape::kBlkBytes <= Rank::ub_seq - Rank::ub_ids);

    // Bank 1: sums and sorting scratch are dead after the final merge. Never
    // overlap a rank slot, including the spare used by mask_nonfinite_ids.
    static constexpr uint32_t kLogical = Rank::ub_sum;
    static constexpr uint32_t kPageIndex = kLogical + Shape::kNBytes;
    static constexpr uint32_t kPhysical = kPageIndex + Shape::kNBytes;
    static constexpr uint32_t kCompare = kPhysical + Shape::kNBytes + kVecBlockBytes;
    static constexpr uint32_t kResult = kCompare + Shape::kNBytes;
    static constexpr uint32_t kValid = kResult + Shape::kOutBytes;
    static constexpr uint32_t kMask = kValid + Shape::kMaskBytes;
    static_assert(kMask + Shape::kMaskBytes <= Rank::ub_merge);
    static_assert(is_bg(kLogical, 0) && is_bg(kCompare, 1));
    static_assert(is_bg(kLane, 0) && is_bg(kResult, 1));

    GM_ADDR positions;
    GM_ADDR sequence_ids;
    GM_ADDR lengths;
    GM_ADDR row_map;
    GM_ADDR table;
    int64_t batch, rows, width, page_size;
    int64_t cached_row = -1;
    uint32_t cached_pages = 0;

    __aicore__ inline void prepare_group() {
        // Rank::ub_seq already holds 0..1023. For a four-token block the
        // gather byte offset is i & ~3 and the lane is i % 4. The upper
        // half adds 1024 bytes to every gather offset and repeats the lanes.
        constexpr uint32_t half_count = Rank::kScan;
        static_assert(2u * half_count == kTokens && Shape::kPageLoadChunk <= half_count);
        auto seq = native_device::ub_ptr<uint32_t>(Rank::ub_seq);
        auto gather = native_device::ub_ptr<uint32_t>(kGather);
        auto offsets = reinterpret_cast<__ubuf__ int32_t *>(gather);
        auto lanes = native_device::ub_ptr<int32_t>(kLane);
        reset_mask_full();
        if (cached_row < 0)
            asc_shiftleft(native_device::ub_ptr<uint32_t>(kStride), seq, uint32_t(5),
                          Shape::kPageLoadChunk);
        asc_shiftright(gather, seq, uint32_t(2), half_count);
        pipe_barrier(PIPE_V);
        asc_shiftleft(gather, gather, uint32_t(2), half_count);
        pipe_barrier(PIPE_V);
        asc_sub(lanes, reinterpret_cast<__ubuf__ int32_t *>(seq), offsets, half_count);
        asc_add_scalar(offsets + half_count, offsets, int32_t(half_count), half_count);
        pipe_barrier(PIPE_V);
        asc_add_scalar(lanes + half_count, lanes, int32_t(0), half_count);
        pipe_barrier(PIPE_V);
        reset_mask_full();
    }

    // If every selected block fits the request and its lookup row, compact
    // the 512 block bases once before replicating each into four slot IDs.
    // Out-of-range and partial blocks use the token-wise fallback below.
    __aicore__ inline uint32_t expand_full(__ubuf__ int32_t *ids, __ubuf__ int32_t *dst,
                                          uint32_t shift) {
        constexpr uint32_t blocks = Shape::kBlockTopK;
        constexpr uint8_t repeats = uint8_t(blocks / kFp32VecElems);
        auto base = native_device::ub_ptr<int32_t>(kLogical);
        auto index = native_device::ub_ptr<uint32_t>(kPageIndex);
        auto compact = native_device::ub_ptr<int32_t>(kPhysical);
        auto tmp = native_device::ub_ptr<int32_t>(kCompare);
        auto valid = native_device::ub_ptr<uint8_t>(kValid);
        auto values = reinterpret_cast<__ubuf__ float *>(tmp);
        reset_mask_full();
        asc_max_scalar(base, ids, int32_t(0), blocks);
        asc_int322float(values, ids, blocks);
        pipe_barrier(PIPE_V);
        asc_ge_scalar(valid, values, 0.0f, repeats, 1, 1, kRepeatBlocks, kRepeatBlocks);
        asc_shiftright(index, reinterpret_cast<__ubuf__ uint32_t *>(base), shift - 2u, blocks);
        pipe_barrier(PIPE_V);
        asc_mul_scalar(base, base, int32_t(4), blocks);
        asc_shiftleft(reinterpret_cast<__ubuf__ uint32_t *>(tmp), index, shift, blocks);
        pipe_barrier(PIPE_V);
        asc_sub(base, base, tmp, blocks);
        asc_shiftleft(index, index, uint32_t(2), blocks);
        pipe_barrier(PIPE_V);
        asc_gather(tmp, native_device::ub_ptr<int32_t>(kPages), index, blocks);
        pipe_barrier(PIPE_V);
        asc_add(base, base, tmp, blocks);
        pipe_barrier(PIPE_V);

        uint32_t written = 0;
        if ASCEND_IS_AIV {
            asc_set_mask_count();
            asc_set_vector_mask(0, blocks);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(compact),
                      reinterpret_cast<__ubuf__ uint32_t *>(base),
                      reinterpret_cast<__ubuf__ uint32_t *>(valid), 1, 1, 0, kRepeatBlocks, 1);
            native_device::pipe_fence<PIPE_V, PIPE_S, 2>();
            written = uint32_t(get_rsvd_cnt()) * 4u;
            reset_mask_full();
        }
        if (written) {
            asc_gather(dst, compact, native_device::ub_ptr<uint32_t>(kGather), written);
            pipe_barrier(PIPE_V);
            asc_add(dst, dst, native_device::ub_ptr<int32_t>(kLane), written);
            native_device::pipe_fence<PIPE_V, PIPE_S, 2>();
            reset_mask_full();
        }
        return written;
    }

    __aicore__ inline uint32_t expand(__ubuf__ int32_t *ids, __ubuf__ int32_t *dst,
                                     int32_t seq_len, int32_t limit, uint32_t shift) {
        auto logical = native_device::ub_ptr<int32_t>(kLogical);
        auto phys = native_device::ub_ptr<int32_t>(kPhysical);
        auto index = native_device::ub_ptr<uint32_t>(kPageIndex);
        auto tmp = native_device::ub_ptr<int32_t>(kCompare);
        auto values = reinterpret_cast<__ubuf__ float *>(tmp);
        auto valid = native_device::ub_ptr<uint8_t>(kValid);
        auto mask = native_device::ub_ptr<uint8_t>(kMask);
        auto gather = native_device::ub_ptr<uint32_t>(kGather);
        auto lanes = native_device::ub_ptr<int32_t>(kLane);

        // Compute one physical base per sorted block, as in standalone
        // expansion. Power-of-two pages contain whole four-token blocks.
        constexpr uint32_t blocks = Shape::kBlockTopK;
        auto block = native_device::ub_ptr<int32_t>(kPageIndex + Shape::kBlkBytes);
        static_assert(2u * Shape::kBlkBytes <= Shape::kNBytes);
        reset_mask_full();
        asc_mul_scalar(tmp, ids, int32_t(4), blocks);
        asc_min_scalar(block, ids, (limit - 1) / 4, blocks);
        pipe_barrier(PIPE_V);
        asc_gather(logical, tmp, gather, kTokens);
        asc_max_scalar(block, block, int32_t(0), blocks);
        pipe_barrier(PIPE_V);
        asc_add(logical, logical, lanes, kTokens);
        asc_mul_scalar(block, block, int32_t(4), blocks);
        pipe_barrier(PIPE_V);
        asc_shiftright(index, reinterpret_cast<__ubuf__ uint32_t *>(block), shift, blocks);
        pipe_barrier(PIPE_V);
        asc_shiftleft(reinterpret_cast<__ubuf__ uint32_t *>(tmp), index, shift, blocks);
        pipe_barrier(PIPE_V);
        asc_sub(block, block, tmp, blocks);
        asc_shiftleft(index, index, uint32_t(2), blocks);
        pipe_barrier(PIPE_V);
        asc_gather(tmp, native_device::ub_ptr<int32_t>(kPages), index, blocks);
        pipe_barrier(PIPE_V);
        asc_add(block, block, tmp, blocks);
        pipe_barrier(PIPE_V);
        asc_gather(phys, block, gather, kTokens);
        asc_int322float(values, logical, kTokens);
        pipe_barrier(PIPE_V);
        asc_add(phys, phys, lanes, kTokens);
        reset_mask_full();
        asc_ge_scalar(valid, values, 0.0f, uint8_t(kRepeats), 1, 1, kRepeatBlocks, kRepeatBlocks);
        asc_lt_scalar(mask, values, float(seq_len), uint8_t(kRepeats), 1, 1, kRepeatBlocks,
                      kRepeatBlocks);
        pipe_barrier(PIPE_V);
        asc_and(reinterpret_cast<__ubuf__ uint16_t *>(valid),
                reinterpret_cast<__ubuf__ uint16_t *>(valid),
                reinterpret_cast<__ubuf__ uint16_t *>(mask), kTokens / 16u);
        pipe_barrier(PIPE_V);
        if (seq_len > limit) {
            reset_mask_full();
            asc_ge_scalar(mask, values, float(limit), uint8_t(kRepeats), 1, 1, kRepeatBlocks,
                          kRepeatBlocks);
            native_device::pipe_fence<PIPE_V, PIPE_S, 2>();
            auto oob = reinterpret_cast<__ubuf__ uint64_t *>(mask);
            for (uint32_t r = 0; r < kRepeats; ++r) {
                if (oob[r]) {
                    asc_set_mask_norm();
                    asc_set_vector_mask(0, oob[r]);
                    asc_duplicate(phys + r * kFp32VecElems, int32_t(-1), uint8_t(1), 1, kRepeatBlocks);
                }
            }
            pipe_barrier(PIPE_V);
            reset_mask_full();
        }
        uint32_t written = 0;
        if ASCEND_IS_AIV {
            asc_set_mask_count();
            asc_set_vector_mask(0, kTokens);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(dst),
                      reinterpret_cast<__ubuf__ uint32_t *>(phys),
                      reinterpret_cast<__ubuf__ uint32_t *>(valid), 1, 1, 0, kRepeatBlocks, 1);
            native_device::pipe_fence<PIPE_V, PIPE_S, 2>();
            written = uint32_t(get_rsvd_cnt());
            reset_mask_full();
        }
        return written;
    }

    __aicore__ inline void emit(int64_t row, __ubuf__ int32_t *ids, __gm__ int32_t *out,
                                int64_t nblocks) {
        auto dst = native_device::ub_ptr<int32_t>(kResult);
        auto pages = native_device::ub_ptr<int32_t>(kPages);
        const int32_t sid = reinterpret_cast<__gm__ int32_t *>(sequence_ids)[row];
        uint32_t written = 0;
        if (sid >= 0 && int64_t(sid) < batch) {
            const int32_t len = reinterpret_cast<__gm__ int32_t *>(lengths)[sid];
            const int32_t rid = row_map ? reinterpret_cast<__gm__ int32_t *>(row_map)[sid] : sid;
            if (len > 0 && rid >= 0 && int64_t(rid) < rows) {
                const int32_t limit = int64_t(len) < width ? len : int32_t(width);
                const uint32_t shift = runtime_pow2_shift(page_size);
                const uint32_t need = uint32_t((limit + page_size - 1) >> shift);
                if (rid != cached_row || need > cached_pages) {
                    // Previous V gathers and scalar tail reads must retire
                    // before a different request can replace the cache.
                    native_device::pipe_fence<PIPE_S, PIPE_MTE2, 6>();
                    native_device::pipe_fence<PIPE_V, PIPE_MTE2, 6>();
                    load_pages_single<Shape>(
                        pages, native_device::ub_ptr<int32_t>(kStage),
                        native_device::ub_ptr<uint32_t>(kStride),
                        reinterpret_cast<__gm__ int32_t *>(table) + int64_t(rid) * width,
                        width, page_size, 0u, need);
                    cached_row = rid;
                    cached_pages = need;
                }
                if (nblocks > 0)
                    written = 4 * nblocks <= limit ? expand_full(ids, dst, shift)
                                                   : expand(ids, dst, len, limit, shift);
                else
                    // Empty rows can still have a scalar tail. Wait for the
                    // page lookup and the previous output before writing it.
                    native_device::pipe_fence<PIPE_V, PIPE_S, 2>();
                const int64_t visible = int64_t(reinterpret_cast<__gm__ int32_t *>(positions)[row]) + 1;
                const int64_t start = visible > 0 ? visible / 4 * 4 : 0;
                for (int64_t tok = start; tok < visible && tok < len; ++tok) {
                    dst[written++] = tok < limit
                                         ? pages[tok >> shift] + int32_t(tok & (page_size - 1))
                                         : -1;
                }
            }
        }
        if (written < Shape::kFinalTopK) {
            native_device::pipe_fence<PIPE_S, PIPE_V, 2>();
            pad_output_neg1<Shape>(dst, written);
            native_device::pipe_fence<PIPE_V, PIPE_MTE3, 4>();
        } else {
            native_device::pipe_fence<PIPE_S, PIPE_MTE3, 4>();
        }
        copy_i32_ub2gm_safe(out + row * Shape::kFinalTopK, dst, Shape::kFinalTopK);
        native_device::pipe_fence<PIPE_MTE3, PIPE_V, 4>();
    }
};
} // namespace qwen4_qsa::physical
