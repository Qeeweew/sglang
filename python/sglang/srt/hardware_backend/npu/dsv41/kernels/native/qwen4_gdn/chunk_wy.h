#pragma once
// Block triangular solve including the ordered BF16 Schur products.
#include <common/cube.h>
#include <common/device.h>
#include <qwen4_common/vec_ops.h>
#include <qwen4_gdn/layout.h>

namespace qwen4_gdn::wy {
using namespace qwen4_common;
using Plan = PreparePlan;

// L0C has four 64x128 accumulators, two per head. Use the first of
// each pair for B, B^2 and B^4 until the initial W product needs it.
template <bool First>
__aicore__ inline void schur_power(__cbuf__ bfloat16_t *a, __cbuf__ bfloat16_t *b,
                                   __cbuf__ bfloat16_t *next, bool pair) {
    auto la = reinterpret_cast<__ca__ bfloat16_t *>(uint64_t(0));
    auto lb = reinterpret_cast<__cb__ bfloat16_t *>(uint64_t(0));
    auto lc = reinterpret_cast<__cc__ float *>(uint64_t(0));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        if (i == 1 && !pair)
            break;
        if constexpr (!First)
            wait_flag(PIPE_FIX, PIPE_MTE1, ::event_t(i + 4));
        native_device::load_a16_3d(la + i * 8192, a + i * 4096, 64, 64);
        native_device::load_b16_transposed(lb + i * 16384, b + i * 4096, 64, 64);
        native_device::pipe_fence<PIPE_MTE1, PIPE_M, 2>();
        native_device::mmad(lc + i * 16384, la + i * 8192, lb + i * 16384, 64u, 64, 64u, 0, true);
        native_device::pipe_fence<PIPE_M, PIPE_FIX, 1>();
        asc_copy_l0c2l1(next + i * 4096, lc + i * 16384, 64, 64, 64, 64, 0,
                        uint64_t(QuantMode_t::F322BF16), 0, false, false);
        set_flag(PIPE_FIX, PIPE_MTE1, ::event_t(i + 4));
    }
}

// Keep four independent 64x128 products in flight through the RHS chain.
// A slot is reusable by MTE1 once FIX has published its rounded operand.
template <bool Init, bool Last = false, uint32_t Start = 0, uint32_t Bank = 0>
__aicore__ inline void rhs_step(__cbuf__ bfloat16_t *a, __cbuf__ bfloat16_t *b,
                                __cbuf__ bfloat16_t *tmp, bool pair, __gm__ bfloat16_t *w,
                                __gm__ bfloat16_t *u) {
    auto la = reinterpret_cast<__ca__ bfloat16_t *>(uint64_t(0));
    auto lb = reinterpret_cast<__cb__ bfloat16_t *>(uint64_t(0));
    auto lc = reinterpret_cast<__cc__ float *>(uint64_t(0));
#pragma unroll
    for (uint32_t i = Start; i < 4; i += Init ? 2 : 1) {
        if (!pair && i >= 2)
            break;
        const uint32_t h = i / 2;
        if constexpr (!Init)
            wait_flag(PIPE_FIX, PIPE_MTE1, ::event_t(i));
        else if ((i & 1) == 0)
            wait_flag(PIPE_FIX, PIPE_MTE1, ::event_t(h + 4));
        // W and U have the same left operand. Alternate banks for successive
        // powers so the next load can start before both MMADs retire.
        auto lhs = la + (Init ? i * 4096 : 16384 + Bank * 8192 + h * 4096);
        if (Init || (i & 1) == 0)
            native_device::load_a16_3d(lhs, a + h * 4096, 64, 64);
        native_device::load_b16_transposed(lb + i * 8192, b + i * 8192, 128, 64);
        native_device::pipe_fence<PIPE_MTE1, PIPE_M, 2>();
        native_device::mmad(lc + i * 8192, lhs, lb + i * 8192, 64u, 64, 128u, 0, Init);
        native_device::pipe_fence<PIPE_M, PIPE_FIX, 1>();
        if constexpr (Last) {
            asc_copy_l0c2gm(((i & 1) ? u : w) + h * 8192, lc + i * 8192, 128, 64, 128, 64, 0,
                            uint64_t(QuantMode_t::F322BF16), 0, false, true);
        } else {
            asc_copy_l0c2l1(tmp + i * 8192, lc + i * 8192, 128, 64, 64, 64, 0,
                            uint64_t(QuantMode_t::F322BF16), 0, false, false);
            set_flag(PIPE_FIX, PIPE_MTE1, ::event_t(i));
        }
    }
    if constexpr (Last) {
        native_device::pipe_fence<PIPE_M, PIPE_MTE1, 2>();
        native_device::pipe_fence<PIPE_FIX, PIPE_M, 1>();
    }
}

__aicore__ inline void apply_schur_wy(__cbuf__ bfloat16_t *d, __cbuf__ bfloat16_t *off,
                                      __cbuf__ bfloat16_t *x, bool pair, __gm__ bfloat16_t *w,
                                      __gm__ bfloat16_t *u) {
    auto b = reinterpret_cast<__cbuf__ bfloat16_t *>(uint64_t(Plan::l1_b));
    auto b2 = reinterpret_cast<__cbuf__ bfloat16_t *>(uint64_t(Plan::l1_b2));
    auto b4 = reinterpret_cast<__cbuf__ bfloat16_t *>(uint64_t(Plan::l1_b4));
    auto tmp = reinterpret_cast<__cbuf__ bfloat16_t *>(uint64_t(Plan::l1_tmp));
    // Each multiplication rounds its next operand to BF16 via FIX. The
    // ordered residual additions (B^4, B^2, B) stay in FP32 in L0C.
    schur_power<true>(d, off, b, pair);
    // D @ V is independent of the power chain and uses the odd slots.
    rhs_step<true, false, 1>(d, x, tmp, pair, w, u);
    schur_power<false>(b, b, b2, pair);
    schur_power<false>(b2, b2, b4, pair);
    rhs_step<true>(d, x, tmp, pair, w, u);
    // Last MTE1 reads of D, off and X. MTE2 can refill them while the
    // remaining products use only the Schur powers and local temporaries.
    native_device::pipe_fence<PIPE_MTE1, PIPE_MTE2, 1>();
    rhs_step<false>(b4, tmp, tmp, pair, w, u);
    rhs_step<false, false, 0, 1>(b2, tmp, tmp, pair, w, u);
    rhs_step<false, true>(b, tmp, tmp, pair, w, u);
}

// The solve starts with the same identity for every task. A single 8x8
// bit mask clears the coefficients gathered from each diagonal block.
__aicore__ inline void init_diagonal() {
    auto keep = native_device::ub_ptr<uint32_t>(Plan::ub_keep);
    for (uint32_t row = 0; row < 8; ++row)
        for (uint32_t col = 0; col < 8; ++col)
            keep[row * 8 + col] = row > col ? 0u : 0xffffffffu;
    native_device::pipe_fence<PIPE_S, PIPE_V, 4>();
    auto identity = native_device::ub_ptr<float>(Plan::ub_identity);
    asc_duplicate(identity, 0.0f, 4096u);
    reset_mask_full();
    pipe_barrier(PIPE_V);
    for (uint32_t i = 0; i < 8; ++i) {
        asc_set_vector_mask(0, uint64_t(1) << i);
        asc_duplicate(identity + i * 64, 1.0f, 8, 1, 65);
    }
    reset_mask_full();
    pipe_barrier(PIPE_V);
}

__aicore__ inline void solve_diagonal(__ubuf__ float *ub_l_f, __ubuf__ float *ub_a_f,
                                      __ubuf__ float *diag, __ubuf__ uint32_t *diag_idx,
                                      __ubuf__ float *coeff) {
    asc_add_scalar(ub_l_f, native_device::ub_ptr<float>(Plan::ub_identity), 0.0f, 64, 1, 1, 8, 8);
    asc_gather(diag, ub_a_f, diag_idx, 448u);
    reset_mask_full();
    pipe_barrier(PIPE_V);
    asc_mul_scalar(diag, diag, -1.0f, 7, 1, 1, 8, 8);
    // One repeat spans eight rows, each 8 blocks apart. Consecutive
    // diagonal blocks start 8 * 8 + 1 blocks apart. AND preserves all
    // non-cleared FP32 bits and produces +0 before the sign change.
    auto bits = reinterpret_cast<__ubuf__ uint16_t *>(ub_a_f);
    auto keep = native_device::ub_ptr<uint16_t>(Plan::ub_keep);
    asc_set_vector_mask(~uint64_t(0), ~uint64_t(0));
    asc_and(bits, bits, keep, 8, 8, 8, 1, 65, 65, 0);
    reset_mask_full();
    pipe_barrier(PIPE_V);
    asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(coeff),
             reinterpret_cast<__ubuf__ uint32_t *>(diag), 1, 8, 56);
    asc_mul_scalar(ub_a_f, ub_a_f, -1.0f, 64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    // Each repeat updates one row of all eight diagonal blocks.
    // Zero-padded K gives zero coefficients in the inactive rows.
    for (uint32_t j = 0; j < 7; ++j) {
        asc_fma(ub_l_f + (j + 1) * 64, ub_l_f + j * 64, coeff + j * 512 + (j + 1) * 64, 7 - j, 65, 65,
                1, 8, 0, 8);
        pipe_barrier(PIPE_V);
    }
}
} // namespace qwen4_gdn::wy
