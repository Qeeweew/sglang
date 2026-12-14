#pragma once
// AIV epilogue for the 4-head, ratio-4, Top512 packed indexer.
#include <qwen4_qsa/physical_lookup.h>

namespace qwen4_qsa::physical {
template <typename Rank> struct Writer {
    using Shape = ExpandToPhysicalPlan<512, 2048, 4>;
    static constexpr uint32_t kBlocks = PhysicalBlocks::kTop;
    static constexpr uint32_t kStage = 0u;
    static constexpr uint32_t kStride = Rank::ub_filt_ids;
    static constexpr uint32_t kPages = kUbBankBytes - 4096u * sizeof(int32_t);
    static_assert(Shape::kStageBytes <= Rank::ub_ids);
    static_assert(kStride + Shape::kStride8OffBytes <= kPages);
    static_assert(Rank::ub_bank2_end + Rank::kScan * 4u <= kUbBytes);

    // Reuse retired score scratch, leaving all eight sorted rows intact.
    static constexpr uint32_t kBase = Rank::ub_sum;
    static constexpr uint32_t kPageIndex = kBase + Shape::kBlkBytes;
    static constexpr uint32_t kCompare = kPageIndex + Shape::kBlkBytes + kVecBlockBytes;
    static constexpr uint32_t kResult = kCompare + Shape::kBlkBytes;
    static constexpr uint32_t kValid = kResult + Shape::kBlkBytes + kVecBlockBytes;
    static_assert(kValid + kVecBlockBytes <= Rank::ub_merge);
    static_assert(is_bg(kBase, 0) && is_bg(kCompare, 1));

    GM_ADDR positions;
    GM_ADDR sequence_ids;
    GM_ADDR lengths;
    GM_ADDR row_map;
    GM_ADDR table;
    int64_t batch, rows, width, page_size;
    int64_t cached_row = -1;
    uint32_t cached_pages = 0;

    __aicore__ inline void prepare_group() {
        static_assert(Shape::kPageLoadChunk <= Rank::kScan);
        if (cached_row < 0) {
            auto seq = native_device::ub_ptr<uint32_t>(Rank::ub_seq);
            reset_mask_full();
            asc_shiftleft(native_device::ub_ptr<uint32_t>(kStride), seq, uint32_t(5),
                          Shape::kPageLoadChunk);
            pipe_barrier(PIPE_V);
        }
    }

    // One aligned block fits entirely within one page. Compact finite IDs
    // in ranking order. The row ranges only cover completed compression groups.
    __aicore__ inline uint32_t select_bases(__ubuf__ int32_t *ids, __ubuf__ int32_t *dst,
                                           uint32_t shift, int32_t limit, int64_t nblocks) {
        auto base = native_device::ub_ptr<int32_t>(kBase);
        auto index = native_device::ub_ptr<uint32_t>(kPageIndex);
        auto tmp = native_device::ub_ptr<int32_t>(kCompare);
        auto valid = native_device::ub_ptr<uint8_t>(kValid);
        auto values = reinterpret_cast<__ubuf__ float *>(tmp);
        constexpr uint8_t reps = kBlocks / kFp32VecElems;
        reset_mask_full();
        asc_int322float(values, ids, kBlocks);
        asc_max_scalar(base, ids, int32_t(0), kBlocks);
        pipe_barrier(PIPE_V);
        asc_ge_scalar(valid, values, 0.0f, reps, 1, 1, kRepeatBlocks, kRepeatBlocks);
        if (4 * nblocks > limit) {
            // A shorter table must never cause an out-of-bounds page lookup.
            auto fits = valid + 64;
            asc_lt_scalar(fits, values, float(limit / 4), reps, 1, 1, kRepeatBlocks, kRepeatBlocks);
            asc_min_scalar(base, base, limit / 4 - 1, kBlocks);
            pipe_barrier(PIPE_V);
            asc_and(reinterpret_cast<__ubuf__ uint16_t *>(valid),
                    reinterpret_cast<__ubuf__ uint16_t *>(valid),
                    reinterpret_cast<__ubuf__ uint16_t *>(fits), kBlocks / 16u);
            reset_mask_full();
        }
        asc_shiftright(index, reinterpret_cast<__ubuf__ uint32_t *>(base), shift - 2u, kBlocks);
        pipe_barrier(PIPE_V);
        asc_mul_scalar(base, base, int32_t(4), kBlocks);
        asc_shiftleft(reinterpret_cast<__ubuf__ uint32_t *>(tmp), index, shift, kBlocks);
        pipe_barrier(PIPE_V);
        asc_sub(base, base, tmp, kBlocks);
        asc_shiftleft(index, index, uint32_t(2), kBlocks);
        pipe_barrier(PIPE_V);
        asc_gather(tmp, native_device::ub_ptr<int32_t>(kPages), index, kBlocks);
        pipe_barrier(PIPE_V);
        asc_add(base, base, tmp, kBlocks);
        pipe_barrier(PIPE_V);
        if ASCEND_IS_AIV {
            asc_set_mask_count();
            asc_set_vector_mask(0, kBlocks);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(dst),
                      reinterpret_cast<__ubuf__ uint32_t *>(base),
                      reinterpret_cast<__ubuf__ uint32_t *>(valid), 1, 1, 0, kRepeatBlocks, 1);
            native_device::pipe_fence<PIPE_V, PIPE_S, 2>();
            const uint32_t count = uint32_t(get_rsvd_cnt());
            reset_mask_full();
            return count;
        }
        return 0;
    }

    __aicore__ inline void emit(int64_t row, __ubuf__ int32_t *ids, __gm__ int32_t *out,
                                int64_t nblocks) {
        auto dst = native_device::ub_ptr<int32_t>(kResult);
        auto pages = native_device::ub_ptr<int32_t>(kPages);
        const int32_t sid = reinterpret_cast<__gm__ int32_t *>(sequence_ids)[row];
        uint32_t blocks = 0;
        uint32_t tail = 0;
        int32_t tail_base = -1;
        reset_mask_full();
        asc_duplicate(dst, int32_t(-1), PhysicalBlocks::kStride);
        pipe_barrier(PIPE_V);
        reset_mask_full();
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
                if (nblocks > 0 && limit >= 4)
                    blocks = select_bases(ids, dst, shift, limit, nblocks);
                const int64_t visible =
                    int64_t(reinterpret_cast<__gm__ int32_t *>(positions)[row]) + 1;
                const int64_t start = visible & ~int64_t(3);
                if (visible > start && start >= 0 && start < limit) {
                    native_device::pipe_fence<PIPE_V, PIPE_S, 2>();
                    tail = uint32_t((visible < limit ? visible : limit) - start);
                    tail_base = pages[start >> shift] + int32_t(start & (page_size - 1));
                }
            }
        }
        native_device::pipe_fence<PIPE_V, PIPE_S, 2>();
        dst[blocks] = tail_base;
        dst[PhysicalBlocks::kLength] = int32_t(4 * blocks + tail);
        native_device::pipe_fence<PIPE_S, PIPE_MTE3, 4>();
        copy_i32_ub2gm_safe(out + row * PhysicalBlocks::kStride, dst, PhysicalBlocks::kStride);
        native_device::pipe_fence<PIPE_MTE3, PIPE_V, 4>();
    }
};
} // namespace qwen4_qsa::physical
