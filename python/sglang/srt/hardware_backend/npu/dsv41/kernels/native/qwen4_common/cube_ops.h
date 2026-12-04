#pragma once
// Shared bare Ascend C (arch2201) AIC Cube GEMM primitives for Qwen4 1C2V kernels.
// Assumes caller configured set_l3d_rpt(1<<16), set_fmatrix(M | (1<<16)), set_fmatrix_b(K | (1<<16))
// where M and K match the tile dimensions below.
#include <c_api/asc_simd.h>
#include <common/cube.h>
#include <common/device.h>
#include <qwen4_common/layout.h>

namespace qwen4_common {

// Computes C[M, N] = A[M, K] @ B[N, K]^T in L0C FP32 (A, B in L1 NZ format; K multiple of 64).
__aicore__ inline void aic_mmad_ab_t(__cc__ float *l0c, __cbuf__ bfloat16_t *l1_a,
                                     __cbuf__ bfloat16_t *l1_b, __ca__ bfloat16_t *l0a,
                                     __cb__ bfloat16_t *l0b, uint32_t M, uint32_t N, uint32_t K,
                                     bool init_c) {
    constexpr uint32_t kDot = 64u;
    for (uint32_t k0 = 0; k0 < K; k0 += kDot) {
        native_device::load_a16_3d(l0a, l1_a + k0 * M, int(M), int(kDot));
        asc_copy_l12l0b(l0b, l1_b + k0 * N, 0, uint8_t(N * kDot / kFractalElems), 1, 0);
        native_device::pipe_fence<PIPE_MTE1, PIPE_M, 2>();
        native_device::mmad(l0c, l0a, l0b, M, uint16_t(kDot), N, 0, init_c && (k0 == 0u));
        native_device::pipe_fence<PIPE_M, PIPE_MTE1, 2>();
    }
}

// Computes C[M, N] = A[M, K] @ B[K, N] in L0C FP32 (A, B in L1 NZ format; K = 64).
__aicore__ inline void aic_mmad_ab(__cc__ float *l0c, __cbuf__ bfloat16_t *l1_a,
                                   __cbuf__ bfloat16_t *l1_b, __ca__ bfloat16_t *l0a,
                                   __cb__ bfloat16_t *l0b, uint32_t M, uint32_t N, uint32_t K,
                                   bool init_c) {
    native_device::load_a16_3d(l0a, l1_a, int(M), int(K));
    native_device::load_b16_transposed(l0b, l1_b, int(N), int(K));
    native_device::pipe_fence<PIPE_MTE1, PIPE_M, 2>();
    native_device::mmad(l0c, l0a, l0b, M, uint16_t(K), N, 0, init_c);
    native_device::pipe_fence<PIPE_M, PIPE_MTE1, 2>();
}

} // namespace qwen4_common
