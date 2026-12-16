#pragma once
// Shared table loading and expansion primitives for standalone and packed QSA.
#include <qwen4_common/vec_ops.h>
#include <qwen4_qsa/layout.h>

namespace qwen4_qsa::physical {
using namespace AscendC;
using namespace qwen4_common;

__aicore__ inline uint32_t runtime_pow2_shift(int64_t v) {
    uint32_t s = 0u;
    uint64_t u = uint64_t(v);
    while (u > 1ull) {
        u >>= 1u;
        ++s;
    }
    return s;
}

__aicore__ inline void copy_i32_gm2ub_safe(__ubuf__ int32_t *dst, __gm__ int32_t *src,
                                           uint32_t elems) {
    const uint32_t bytes = elems * uint32_t(sizeof(int32_t));
    const uint64_t addr = reinterpret_cast<uint64_t>(src);
    if (((addr | uint64_t(bytes)) & uint64_t(kDmaBlockBytes - 1u)) == 0ull) {
        asc_copy_gm2ub(dst, src, bytes);
    } else {
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t *>(dst),
                             reinterpret_cast<__gm__ uint8_t *>(src), bytes);
    }
}

__aicore__ inline void copy_i32_ub2gm_safe(__gm__ int32_t *dst, __ubuf__ int32_t *src,
                                           uint32_t elems) {
    const uint32_t bytes = elems * uint32_t(sizeof(int32_t));
    const uint64_t addr = reinterpret_cast<uint64_t>(dst);
    if (((addr | uint64_t(bytes)) & uint64_t(kDmaBlockBytes - 1u)) == 0ull) {
        asc_copy_ub2gm(dst, src, bytes);
    } else {
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t *>(dst),
                             reinterpret_cast<__ubuf__ uint8_t *>(src), bytes);
    }
}

template <typename Shape>
__aicore__ inline void load_pages_single(__ubuf__ int32_t *dst_ub, __ubuf__ int32_t *ub_stage,
                                         __ubuf__ uint32_t *stride8_off, __gm__ int32_t *table_row,
                                         int64_t W, int64_t page_size, uint32_t p_begin,
                                         uint32_t p_end) {
    if (p_begin >= p_end)
        return;
    const uint32_t cnt_total = p_end - p_begin;
    if (page_size == 1) {
        copy_i32_gm2ub_safe(dst_ub, table_row + int64_t(p_begin), cnt_total);
        native_device::pipe_fence<PIPE_MTE2, PIPE_V, 6>();
        return;
    }

    const uint64_t row_addr = reinterpret_cast<uint64_t>(table_row);
    const bool can_dma_strided =
        ((row_addr & uint64_t(kDmaBlockBytes - 1u)) == 0ull) && ((page_size & 7) == 0) &&
        (page_size >= 8) && ((page_size / 8 - 1) <= 65535);
    if (can_dma_strided) {
        const uint16_t src_gap = uint16_t(page_size / 8 - 1);
        uint32_t dma_end = p_end;
        while (dma_end > p_begin && int64_t(dma_end - 1u) * page_size + 8 > W)
            --dma_end;
        for (uint32_t p0 = p_begin; p0 < dma_end; p0 += Shape::kPageLoadChunk) {
            const uint32_t cnt =
                (p0 + Shape::kPageLoadChunk <= dma_end) ? Shape::kPageLoadChunk : (dma_end - p0);
            asc_copy_gm2ub(ub_stage, table_row + int64_t(p0) * page_size, uint16_t(cnt),
                           uint16_t(1), src_gap, uint16_t(0));
            native_device::pipe_fence<PIPE_MTE2, PIPE_V, 6>();
            reset_mask_full();
            asc_gather(dst_ub + (p0 - p_begin), ub_stage, stride8_off, cnt);
            pipe_barrier(PIPE_V);
            reset_mask_full();
            native_device::pipe_fence<PIPE_V, PIPE_MTE2, 6>();
        }
        if (dma_end < p_end) {
            native_device::pipe_fence<PIPE_V, PIPE_S, 2>();
            for (uint32_t p = dma_end; p < p_end; ++p)
                dst_ub[p - p_begin] = table_row[int64_t(p) * page_size];
            native_device::pipe_fence<PIPE_S, PIPE_V, 2>();
        }
    } else {
        native_device::pipe_fence<PIPE_V, PIPE_S, 2>();
        for (uint32_t p = p_begin; p < p_end; ++p)
            dst_ub[p - p_begin] = table_row[int64_t(p) * page_size];
        native_device::pipe_fence<PIPE_S, PIPE_V, 2>();
    }
}

template <typename Shape>
__aicore__ inline void pad_output_neg1(__ubuf__ int32_t *dst, uint32_t w) {
    uint32_t first = (w / kFp32VecElems) * kFp32VecElems;
    const uint32_t lane = w & (kFp32VecElems - 1u);
    if (lane != 0u) {
        const uint64_t suffix = ~uint64_t(0) << lane;
        asc_set_mask_norm();
        asc_set_vector_mask(0, suffix);
        asc_duplicate(dst + first, int32_t(-1), uint8_t(1), 1, kRepeatBlocks);
        pipe_barrier(PIPE_V);
        first += kFp32VecElems;
    }
    if (first < Shape::kOutPad) {
        reset_mask_full();
        asc_duplicate(dst + first, int32_t(-1), Shape::kOutPad - first);
        pipe_barrier(PIPE_V);
    }
    reset_mask_full();
}
} // namespace qwen4_qsa::physical
