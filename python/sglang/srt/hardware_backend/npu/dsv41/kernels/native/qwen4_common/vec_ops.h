#pragma once
// Shared bare Ascend C (arch2201) AIV vector & DMA primitives for Qwen4 kernels.
// Never uses asc_copy (vcopy is unsupported on dav-c220-cube); resets vector mask
// explicitly after any count-based instruction.
#include <c_api/asc_simd.h>
#include <common/device.h>
#include <kernel_operator.h>
#include <qwen4_common/layout.h>

namespace qwen4_common {

__aicore__ inline void reset_mask_full() {
    asc_set_mask_norm();
    asc_set_vector_mask(0, ~uint64_t(0));
}

__aicore__ inline void copy_bf16_gm2ub(__ubuf__ bfloat16_t *dst, __gm__ bfloat16_t *src,
                                       uint32_t elems) {
    const uint32_t bytes = elems * uint32_t(sizeof(uint16_t));
    if ((bytes % kDmaBlockBytes) == 0u) {
        asc_copy_gm2ub(dst, src, bytes);
    } else {
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t *>(dst),
                             reinterpret_cast<__gm__ uint8_t *>(src), bytes);
    }
}

__aicore__ inline void copy_bf16_ub2gm(__gm__ bfloat16_t *dst, __ubuf__ bfloat16_t *src,
                                       uint32_t elems) {
    const uint32_t bytes = elems * uint32_t(sizeof(uint16_t));
    if ((bytes % kDmaBlockBytes) == 0u) {
        asc_copy_ub2gm(dst, src, bytes);
    } else {
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t *>(dst),
                             reinterpret_cast<__ubuf__ uint8_t *>(src), bytes);
    }
}

__aicore__ inline void copy_f32_gm2ub(__ubuf__ float *dst, __gm__ float *src, uint32_t elems) {
    const uint32_t bytes = elems * uint32_t(sizeof(float));
    if ((bytes % kDmaBlockBytes) == 0u) {
        asc_copy_gm2ub(dst, src, bytes);
    } else {
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t *>(dst),
                             reinterpret_cast<__gm__ uint8_t *>(src), bytes);
    }
}

__aicore__ inline void copy_f32_ub2gm(__gm__ float *dst, __ubuf__ float *src, uint32_t elems) {
    const uint32_t bytes = elems * uint32_t(sizeof(float));
    if ((bytes % kDmaBlockBytes) == 0u) {
        asc_copy_ub2gm(dst, src, bytes);
    } else {
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t *>(dst),
                             reinterpret_cast<__ubuf__ uint8_t *>(src), bytes);
    }
}

__aicore__ inline void copy_i32_gm2ub(__ubuf__ int32_t *dst, __gm__ int32_t *src, uint32_t elems) {
    const uint32_t bytes = elems * uint32_t(sizeof(int32_t));
    if ((bytes % kDmaBlockBytes) == 0u) {
        asc_copy_gm2ub(dst, src, bytes);
    } else {
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t *>(dst),
                             reinterpret_cast<__gm__ uint8_t *>(src), bytes);
    }
}

__aicore__ inline void copy_i32_ub2gm(__gm__ int32_t *dst, __ubuf__ int32_t *src, uint32_t elems) {
    const uint32_t bytes = elems * uint32_t(sizeof(int32_t));
    if ((bytes % kDmaBlockBytes) == 0u) {
        asc_copy_ub2gm(dst, src, bytes);
    } else {
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t *>(dst),
                             reinterpret_cast<__ubuf__ uint8_t *>(src), bytes);
    }
}

// Safe FP32 sigmoid(src) -> dst using clamped -src in [-88, 88].
// Caller guarantees ones_64 contains 64x 1.0f; dst may alias tmp (not src when used by silu).
__aicore__ inline void vec_sigmoid_f32(__ubuf__ float *dst, __ubuf__ float *tmp,
                                       __ubuf__ float *src, __ubuf__ float *ones_64,
                                       uint8_t reps) {
    asc_mul_scalar(tmp, src, -1.0f, reps, 1, 1, kRepeatBlocks, kRepeatBlocks);
    pipe_barrier(PIPE_V);
    asc_min_scalar(tmp, tmp, 88.0f, reps, 1, 1, kRepeatBlocks, kRepeatBlocks);
    pipe_barrier(PIPE_V);
    asc_max_scalar(tmp, tmp, -88.0f, reps, 1, 1, kRepeatBlocks, kRepeatBlocks);
    pipe_barrier(PIPE_V);
    asc_exp(tmp, tmp, reps, 1, 1, kRepeatBlocks, kRepeatBlocks);
    pipe_barrier(PIPE_V);
    asc_add_scalar(tmp, tmp, 1.0f, reps, 1, 1, kRepeatBlocks, kRepeatBlocks);
    pipe_barrier(PIPE_V);
    asc_div(dst, ones_64, tmp, reps, 1, 1, 1, kRepeatBlocks, 0, kRepeatBlocks);
    pipe_barrier(PIPE_V);
}

// Safe FP32 silu(src) = src * sigmoid(src) -> dst (safe even when dst == src, tmp != src).
__aicore__ inline void vec_silu_f32(__ubuf__ float *dst, __ubuf__ float *tmp, __ubuf__ float *src,
                                    __ubuf__ float *ones_64, uint8_t reps) {
    vec_sigmoid_f32(tmp, tmp, src, ones_64, reps);
    asc_mul(dst, src, tmp, reps, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
    pipe_barrier(PIPE_V);
}

// In-place FP32 L2Norm on [valid_rows, 128] with optional scale factor.
// stat needs >= 192 floats (0..127 hold 2*valid_rows partial sums; 128..191 hold row rsqrt).
// ones_64 contains 64x 1.0f.
__aicore__ inline void vec_l2norm_rows_128(__ubuf__ float *x_f, __ubuf__ float *tmp_f,
                                           __ubuf__ float *stat, __ubuf__ float *ones_64,
                                           uint32_t valid_rows, float extra_scale,
                                           float eps = 1e-6f) {
    if (valid_rows == 0u)
        return;
    const uint8_t reps = uint8_t(valid_rows * 2u);
    asc_mul(tmp_f, x_f, x_f, reps, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
    pipe_barrier(PIPE_V);
    asc_repeat_reduce_sum(stat, tmp_f, reps, 1, 1, kRepeatBlocks);
    native_device::pipe_fence<PIPE_V, PIPE_S, 1>();
    for (uint32_t r = 0; r < valid_rows; ++r) {
        stat[128u + r] = stat[r * 2u] + stat[r * 2u + 1u] + eps;
    }
    for (uint32_t r = valid_rows; r < kFp32VecElems; ++r)
        stat[128u + r] = 1.0f;
    native_device::pipe_fence<PIPE_S, PIPE_V, 1>();
    asc_sqrt(stat + 128u, stat + 128u, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    pipe_barrier(PIPE_V);
    asc_div(stat + 128u, ones_64, stat + 128u, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks,
            kRepeatBlocks);
    native_device::pipe_fence<PIPE_V, PIPE_S, 1>();
    for (uint32_t r = 0; r < valid_rows; ++r) {
        const float mul = stat[128u + r] * extra_scale;
        asc_mul_scalar(x_f + r * 128u, x_f + r * 128u, mul, 2, 1, 1, kRepeatBlocks, kRepeatBlocks);
    }
    pipe_barrier(PIPE_V);
}

// Fast 64x64 BF16 transpose using 4 batched 16x16 tiles (12 barriers vs 48).
// t_in and t_out each need 4 * 256 uint16 = 2 KiB in UB.
__aicore__ inline void aiv_transpose_64x64_bf16(__ubuf__ bfloat16_t *dst_t,
                                                __ubuf__ bfloat16_t *src,
                                                __ubuf__ uint16_t *t_in,
                                                __ubuf__ uint16_t *t_out) {
    auto s16 = reinterpret_cast<__ubuf__ uint16_t *>(src);
    auto d16 = reinterpret_cast<__ubuf__ uint16_t *>(dst_t);
    asc_set_mask_norm();
    asc_set_vector_mask(0, uint64_t(0xFFFF)); // 16 uint16 elems = 1 block per repeat
    for (uint32_t br = 0; br < 4u; ++br) {
        for (uint32_t bc = 0; bc < 4u; ++bc) {
            auto tile_src = s16 + (br * 16u) * 64u + bc * 16u;
            auto tin = t_in + bc * 256u;
            asc_or(tin, tile_src, tile_src, 16, 1, 1, 1, 1, 4, 4);
        }
        pipe_barrier(PIPE_V);
        for (uint32_t bc = 0; bc < 4u; ++bc) {
            asc_transpose(t_out + bc * 256u, t_in + bc * 256u);
        }
        pipe_barrier(PIPE_V);
        for (uint32_t bc = 0; bc < 4u; ++bc) {
            auto tout = t_out + bc * 256u;
            asc_or(d16 + (bc * 16u) * 64u + br * 16u, tout, tout, 16, 1, 1, 1, 4, 1, 1);
        }
        pipe_barrier(PIPE_V);
    }
    reset_mask_full();
}

} // namespace qwen4_common
