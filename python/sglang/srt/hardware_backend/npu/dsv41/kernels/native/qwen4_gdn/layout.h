#pragma once
#include <cstdint>
#include <qwen4_common/layout.h>

namespace qwen4_gdn {

using qwen4_common::align_up;
using qwen4_common::in_bank;
using qwen4_common::is_bg;
using qwen4_common::kDmaBlockBytes;
using qwen4_common::kFp16VecElems;
using qwen4_common::kFp32VecElems;
using qwen4_common::kFractalElems;
using qwen4_common::kL0ABytes;
using qwen4_common::kL0BBytes;
using qwen4_common::kL0CBytes;
using qwen4_common::kL1Bytes;
using qwen4_common::kRepeatBlocks;
using qwen4_common::kUbBankBytes;
using qwen4_common::kUbBytes;
using qwen4_common::kVecBlockBytes;
using qwen4_common::odd_16k_stride;

// ---------------------------------------------------------------------------
// 1. Gated RMSNorm (3-bank separated, double-buffered x_bf/z_bf prefetch)
// ---------------------------------------------------------------------------
template <uint32_t kG> struct GatedRmsNormPlan {
    static constexpr uint32_t kTileRows = (kG <= 128u) ? 32u : (kG <= 256u ? 16u : 8u);
    static constexpr uint32_t kTileElems = kTileRows * kG;
    static constexpr uint32_t kBfBytes = align_up(kTileElems * 2u, kVecBlockBytes);
    static constexpr uint32_t kF32Bytes = align_up(kTileElems * 4u, kVecBlockBytes);
    static constexpr uint32_t kGroupF32Bytes = align_up(kG * 4u, kVecBlockBytes);

    // Bank 0: double-buffered inputs + weight/consts
    static constexpr uint32_t x_bf_0 = 0u;
    static constexpr uint32_t x_bf_1 = align_up(x_bf_0 + kBfBytes, kVecBlockBytes);
    static constexpr uint32_t z_bf_0 = align_up(x_bf_1 + kBfBytes, kVecBlockBytes);
    static constexpr uint32_t z_bf_1 = align_up(z_bf_0 + kBfBytes, kVecBlockBytes);
    static constexpr uint32_t w_f = align_up(z_bf_1 + kBfBytes, kVecBlockBytes);
    static constexpr uint32_t ones_f = align_up(w_f + kGroupF32Bytes, kVecBlockBytes);
    static constexpr uint32_t stat_f = align_up(ones_f + kVecBlockBytes, kVecBlockBytes);
    static constexpr uint32_t bank0_end = stat_f + 4u * kVecBlockBytes;

    // Bank 1: x_f (BG0), y_f, double-buffered out_bf
    static constexpr uint32_t x_f = kUbBankBytes;
    static constexpr uint32_t y_f = align_up(x_f + kF32Bytes, kVecBlockBytes);
    static constexpr uint32_t out_bf_0 = align_up(y_f + kF32Bytes, kVecBlockBytes);
    static constexpr uint32_t out_bf_1 = align_up(out_bf_0 + kBfBytes, kVecBlockBytes);
    static constexpr uint32_t bank1_end = out_bf_1 + kBfBytes;

    // Bank 2: z_f, tmp_f, gate_f (disjoint from Bank 1 x_f/y_f)
    static constexpr uint32_t z_f = 2u * kUbBankBytes;
    static constexpr uint32_t tmp_f = align_up(z_f + kF32Bytes, kVecBlockBytes);
    static constexpr uint32_t gate_f = align_up(tmp_f + kF32Bytes, kVecBlockBytes);
    static constexpr uint32_t bank2_end = gate_f + kF32Bytes;

    static constexpr bool fits() {
        return bank0_end <= kUbBankBytes && bank1_end <= 2u * kUbBankBytes && bank2_end <= kUbBytes;
    }
};

// ---------------------------------------------------------------------------
// 2. Causal Conv1D (3-bank zero-conflict, strided input support, 40-AIV L-split)
// ---------------------------------------------------------------------------
template <uint32_t kK, bool kPrefill = false> struct CausalConv1dPlan {
    static constexpr uint32_t kTileC = 128u;
    // In prefill, three groups of 16 rows amortize vector fences while keeping both
    // BF16 windows, outputs and K <= 8 weights within the first UB bank.
    static constexpr uint32_t kTileT = kPrefill ? 48u : 32u;
    static constexpr uint32_t kWinT = kTileT + (kK - 1u);
    static constexpr uint32_t kWinBfBytes = align_up(kWinT * kTileC * 2u, kVecBlockBytes);
    static constexpr uint32_t kWinF32Bytes = align_up(kWinT * kTileC * 4u, kVecBlockBytes);
    static constexpr uint32_t kOutBfBytes = align_up(kTileT * kTileC * 2u, kVecBlockBytes);
    static constexpr uint32_t kOutF32Bytes = align_up(kTileT * kTileC * 4u, kVecBlockBytes);

    // Bank 0: weights + bias + ones + double-buffered BF16 IO
    static constexpr uint32_t w_f = 0u;
    static constexpr uint32_t bias_f = align_up(w_f + kK * kTileC * 4u, kVecBlockBytes);
    static constexpr uint32_t ones_f = align_up(bias_f + kTileC * 4u, kVecBlockBytes);
    static constexpr uint32_t win_bf_0 = align_up(ones_f + kVecBlockBytes, kVecBlockBytes);
    static constexpr uint32_t win_bf_1 = align_up(win_bf_0 + kWinBfBytes, kVecBlockBytes);
    static constexpr uint32_t out_bf_0 = align_up(win_bf_1 + kWinBfBytes, kVecBlockBytes);
    static constexpr uint32_t out_bf_1 = align_up(out_bf_0 + kOutBfBytes, kVecBlockBytes);
    static constexpr uint32_t hist_bf = align_up(out_bf_1 + kOutBfBytes, kVecBlockBytes);
    static constexpr uint32_t bank0_end =
        hist_bf + align_up((kK > 1u ? (kK - 1u) : 1u) * kTileC * 2u, kVecBlockBytes);

    // Bank 1: win_f + acc_f (never dual-src together: mul reads Bank1+Bank0->Bank2)
    static constexpr uint32_t win_f = kUbBankBytes;
    static constexpr uint32_t acc_f = align_up(win_f + kWinF32Bytes, kVecBlockBytes);
    static constexpr uint32_t bank1_end = acc_f + kOutF32Bytes;

    // Bank 2: tmp_f (BG1 offset to avoid BG collision with Bank 1 acc_f)
    static constexpr uint32_t tmp_f = 2u * kUbBankBytes + kVecBlockBytes;
    static constexpr uint32_t bank2_end = tmp_f + kOutF32Bytes;

    static constexpr bool fits() {
        return bank0_end <= kUbBankBytes && bank1_end <= 2u * kUbBankBytes && bank2_end <= kUbBytes;
    }
};

// ---------------------------------------------------------------------------
// 3. Unified Recurrent Decode + MTP Verify (always fused gating + L2Norm)
//    Supports VBlock=64 (primary, 16 KiB BF16 / 32 KiB FP32 state tiles) and VBlock=32.
//    Strict 3-bank 0%-BG-conflict UB layout (kStepBatch=4, zero aliasing):
//      Bank 0: prologue + batched step IO (q/k at BG1) + tmp_sum + s_bf_in + s_bf_0 (61.5 KiB)
//      Bank 1: s_f_0 (32 KiB, BG0) + s_f_1 (32 KiB, BG0, FP32 mode only)
//      Bank 2: tmp_lo (BG0) + tmp_hi (BG1) + s_bf_1 (16 KiB) + red8_f (2 KiB) (50.5 KiB)
// ---------------------------------------------------------------------------
template <uint32_t kDk, uint32_t kVBlock> struct RecurrentPlan {
    static constexpr uint32_t kStepBatch = 4u;
    static constexpr uint32_t kStateElems = kVBlock * kDk;
    static constexpr uint32_t kStateF32Bytes = align_up(kStateElems * 4u, kVecBlockBytes);
    static constexpr uint32_t kStateBfBytes = align_up(kStateElems * 2u, kVecBlockBytes);
    static constexpr uint32_t kHalfBytes = align_up(kVBlock * kFp32VecElems * 4u, kVecBlockBytes);
    static constexpr uint32_t kDkF32Bytes = align_up(kDk * 4u, kVecBlockBytes);
    static constexpr uint32_t kDkBfBytes = align_up(kDk * 2u, kVecBlockBytes);
    static constexpr uint32_t kRed8Bytes = align_up(kVBlock * 8u * 4u, kVecBlockBytes);

    // Bank 0: prologue params + batched step IO + tmp_sum + s_bf_in + s_bf_0
    static constexpr uint32_t neg_exp_a_f = 0u;
    static constexpr uint32_t dt_bias_f = neg_exp_a_f + kVecBlockBytes;
    static constexpr uint32_t ones_f = dt_bias_f + kVecBlockBytes;
    static constexpr uint32_t q_bf = ones_f + kVecBlockBytes;
    static constexpr uint32_t k_bf = q_bf + kStepBatch * kDkBfBytes;
    static constexpr uint32_t v_bf = k_bf + kStepBatch * kDkBfBytes;
    static constexpr uint32_t ab_bf = v_bf + kStepBatch * kDkBfBytes; // 512 B (256 B a + 256 B b)
    static constexpr uint32_t o_bf_0 = ab_bf + 2u * kVecBlockBytes;
    static constexpr uint32_t o_bf_1 = o_bf_0 + kVecBlockBytes;
    static constexpr uint32_t o_f = o_bf_1 + kVecBlockBytes;
    static constexpr uint32_t kv_f = o_f + kVecBlockBytes;
    static constexpr uint32_t delta_f = kv_f + kVecBlockBytes;
    static constexpr uint32_t exp_g_f = delta_f + kVecBlockBytes;
    static constexpr uint32_t beta_f = exp_g_f + kVecBlockBytes;
    static constexpr uint32_t gate_u_f = beta_f + kVecBlockBytes;
    static constexpr uint32_t gate_sp_f = gate_u_f + kVecBlockBytes;
    static constexpr uint32_t norm_stat = gate_sp_f + kVecBlockBytes; // 3 x 256 B = 768 B
    static constexpr uint32_t q_f_raw = align_up(norm_stat + 3u * kVecBlockBytes, kVecBlockBytes);
    // Lock q_f and k_f to BG1 ((off & 511) == 256) so s_f (BG0) * q_f/k_f (BG1) has 0% BG conflict!
    static constexpr uint32_t q_f = is_bg(q_f_raw, 1u) ? q_f_raw : (q_f_raw + kVecBlockBytes);
    static constexpr uint32_t k_f = q_f + kStepBatch * kDkF32Bytes;
    static constexpr uint32_t v_f = k_f + kStepBatch * kDkF32Bytes;
    static constexpr uint32_t tmp_sum_raw = align_up(v_f + kStepBatch * kDkF32Bytes, kVecBlockBytes);
    static constexpr uint32_t tmp_sum =
        is_bg(tmp_sum_raw, 0u) ? tmp_sum_raw : (tmp_sum_raw + kVecBlockBytes);
    static constexpr uint32_t s_bf_in = align_up(tmp_sum + kHalfBytes, 512u);
    static constexpr uint32_t s_bf_0 = align_up(s_bf_in + kStateBfBytes, 512u);
    static constexpr uint32_t bank0_end = s_bf_0 + kStateBfBytes;

    // Bank 1: primary FP32 state s_f_0 (BG0) + s_f_1 (BG0, FP32 mode only)
    static constexpr uint32_t s_f_0 = kUbBankBytes;
    static constexpr uint32_t s_f_1 = s_f_0 + kStateF32Bytes;
    static constexpr uint32_t bank1_end = s_f_1 + kStateF32Bytes;

    // Bank 2: tmp_lo (BG0) + tmp_hi (BG1) + s_bf_1 (BG0) + red8_f (BG0)
    static constexpr uint32_t tmp_lo = 2u * kUbBankBytes;
    static constexpr uint32_t tmp_hi_raw = align_up(tmp_lo + kHalfBytes, kVecBlockBytes);
    static constexpr uint32_t tmp_hi =
        is_bg(tmp_hi_raw, 1u) ? tmp_hi_raw : (tmp_hi_raw + kVecBlockBytes);
    static constexpr uint32_t s_bf_1 = align_up(tmp_hi + kHalfBytes, 512u);
    static constexpr uint32_t red8_f = align_up(s_bf_1 + kStateBfBytes, 512u);
    static constexpr uint32_t bank2_end = red8_f + kRed8Bytes;

    static constexpr bool fits() {
        return bank0_end <= kUbBankBytes && bank1_end <= 2u * kUbBankBytes &&
               bank2_end <= kUbBytes && is_bg(q_f, 1u) && is_bg(k_f, 1u) && is_bg(s_f_0, 0u) &&
               is_bg(s_f_1, 0u) && is_bg(tmp_lo, 0u) && is_bg(tmp_hi, 1u) && is_bg(tmp_sum, 0u);
    }
};

// ---------------------------------------------------------------------------
// 4. Option 2 — 3-Stage 1C2V Chunk Prefill Plans (BT=64, D=128)
//    All three stages reuse the original 208 KiB per core.
// ---------------------------------------------------------------------------
struct ChunkIntraPlan {
    static constexpr uint32_t kC = 64u;
    static constexpr uint32_t kD = 128u;
    // Per-core GM workspace (2 slots: sub=0 owns slot 0, sub=1 owns slot 1)
    static constexpr uint32_t ws_k_norm = 0u;                         // 2 x 64x128 BF16 = 32 KiB
    static constexpr uint32_t ws_k_w_in = ws_k_norm + 32768u;         // 2 x 64x128 BF16 = 32 KiB
    static constexpr uint32_t ws_v_u_in = ws_k_w_in + 32768u;         // 2 x 64x128 BF16 = 32 KiB
    static constexpr uint32_t ws_kkt = ws_v_u_in + 32768u;            // 2 x 64x64  FP32 = 32 KiB
    static constexpr uint32_t ws_ainv = ws_kkt + 32768u;              // 2 x 64x64  BF16 = 16 KiB (D)
    static constexpr uint32_t ws_aoff = ws_ainv + 16384u;             // 2 x 64x64  BF16 = 16 KiB (-A_off)
    // Preserve the original workspace partition, including the former
    // 32 KiB Schur temporary, so every downstream offset stays unchanged.
    static constexpr uint32_t kWsCoreBytes = odd_16k_stride(ws_aoff + 16384u + 32768u);

    // L1 holds both heads. The RHS panels alternate W and U per head.
    static constexpr uint32_t l1_k = 0u;
    static constexpr uint32_t l1_kw = l1_k + 32768u;
    static constexpr uint32_t l1_ainv = l1_kw + 65536u;
    static constexpr uint32_t l1_aoff = l1_ainv + 16384u;
    static constexpr uint32_t l1_b = l1_aoff + 16384u;
    static constexpr uint32_t l1_b2 = l1_b + 16384u;
    static constexpr uint32_t l1_b4 = l1_b2 + 16384u;
    static constexpr uint32_t l1_tmp = l1_b4 + 16384u;
    static constexpr uint32_t l1_end = l1_tmp + 65536u;
    static constexpr uint32_t l0c_0 = 0u;
    static constexpr uint32_t l0c_1 = 32768u;

    // AIV UB (each AIV handles 1 full 64x128 chunk independently)
    // Bank 0 holds BF16 I/O, masks, gate parameters and gather indices.
    static constexpr uint32_t ub_in_bf = 0u;                 // 64x128 BF16 = 16 KiB
    static constexpr uint32_t ub_out_bf = 16384u;            // 64x128 BF16 = 16 KiB
    static constexpr uint32_t ub_tri_mask = 32768u;          // 64x64  FP32 = 16 KiB (prologue init)
    static constexpr uint32_t ub_g_f = 49152u;               // 64 FP32 = 256 B
    static constexpr uint32_t ub_beta_f = 49408u;            // 64 FP32 = 256 B
    static constexpr uint32_t ub_gcum_f = 49664u;            // 64 FP32 = 256 B
    static constexpr uint32_t ub_neg_gcum_f = 49920u;        // 64 FP32 = 256 B
    static constexpr uint32_t ub_scale_f = 50176u;           // 64 FP32 = 256 B
    static constexpr uint32_t ub_ones_f = 50432u;            // 64 FP32 = 256 B
    static constexpr uint32_t ub_stat_f = 50688u;            // 192 FP32 = 768 B (128 sums + 64 rsqrt)
    static constexpr uint32_t ub_ab_bf = 51456u;             // 256 BF16 = 512 B
    static constexpr uint32_t ub_neg_exp_a = 51968u;         // 64 FP32 = 256 B
    static constexpr uint32_t ub_dt_bias = 52224u;           // 64 FP32 = 256 B
    static constexpr uint32_t ub_expanded = 53248u;
    static constexpr uint32_t ub_diag_idx = 55808u;
    static constexpr uint32_t ub_diag = ub_diag_idx + 2048u;
    static constexpr uint32_t ub_strides = ub_diag + 2048u;
    static constexpr uint32_t ub_indices = ub_strides + 512u;
    static constexpr uint32_t ub_threshold = ub_indices + 512u;
    static constexpr uint32_t bank0_end = ub_threshold + 256u;

    // K/V preparation uses the entire first 32 KiB of each bank. The
    // diagonal solve only uses 16 KiB, leaving room for the next A/B.
    static constexpr uint32_t ub_mat_a = kUbBankBytes;
    static constexpr uint32_t ub_coeff = ub_mat_a;
    static constexpr uint32_t ub_gate_a = ub_mat_a + 16384u;
    static constexpr uint32_t ub_a_f = ub_mat_a + 32768u;
    static constexpr uint32_t ub_v = ub_mat_a + 49152u;
    static constexpr uint32_t ub_mat_b = 2u * kUbBankBytes;
    static constexpr uint32_t ub_l_f = ub_mat_b;
    static constexpr uint32_t ub_gate_b = ub_mat_b + 16384u;
    static constexpr uint32_t ub_ke = ub_mat_b + 32768u;

    static constexpr bool fits() {
        return bank0_end <= kUbBankBytes && ub_v + 16384u <= ub_mat_b &&
               ub_ke + 16384u <= kUbBytes && l1_end <= kL1Bytes &&
               4u * 64 * 128 * 4 <= kL0CBytes && 4u * 64 * 128 * 2 <= kL0BBytes &&
               8u * 64 * 64 * 2 <= kL0ABytes;
    }
};

struct ChunkHPlan {
    // H and V_new are the actual AIV -> AIC handoffs. Only the FP32
    // products require private scratch (two independent heads per core).
    static constexpr uint32_t ws_ws = 0u;
    static constexpr uint32_t ws_ds = 65536u;
    static constexpr uint32_t kWsCoreBytes = odd_16k_stride(ws_ds + 131072u);

    static constexpr uint32_t l1_s = 0u;
    static constexpr uint32_t l1_w = 65536u;
    static constexpr uint32_t l1_ke = 98304u;
    static constexpr uint32_t l1_v = 131072u;

    static constexpr uint32_t ub_u_bf = 0u;
    static constexpr uint32_t ub_unew_bf = 16384u;
    static constexpr uint32_t ub_s_bf = 32768u;
    static constexpr uint32_t ub_s_f = kUbBankBytes;
    static constexpr uint32_t ub_ds_f = 2u * kUbBankBytes + 256u;
    static constexpr uint32_t ub_u_f = ub_ds_f + 32768u + 256u;
    static constexpr uint32_t ub_ws_f = ub_ds_f + 16384u;
    static constexpr uint32_t ub_glast = ub_u_f + 16384u;

    static constexpr bool fits() {
        return kWsCoreBytes <= ChunkIntraPlan::kWsCoreBytes &&
               ub_glast + 1024u <= kUbBytes && l1_v + 32768u <= kL1Bytes;
    }
};

struct ChunkOPlan {
    static constexpr uint32_t kC = 64u;
    static constexpr uint32_t kD = 128u;
    // Per-core GM workspace for two heads.
    static constexpr uint32_t ws_q_norm = 0u;                // 2 x 64x128 BF16 = 32 KiB
    static constexpr uint32_t ws_k_norm = 32768u;            // 2 x 64x128 BF16 = 32 KiB
    static constexpr uint32_t ws_q_decay = 65536u;           // 2 x 64x128 BF16 = 32 KiB
    static constexpr uint32_t ws_qkt = 98304u;               // 2 x 64x64  FP32 = 32 KiB
    static constexpr uint32_t ws_p = 131072u;                // 2 x 64x64  BF16 = 16 KiB
    static constexpr uint32_t kWsCoreBytes = odd_16k_stride(ws_p + 16384u);

    // AIC L1 (208 KiB of 512 KiB) & L0C (96 KiB of 128 KiB)
    static constexpr uint32_t l1_q = 0u;                     // 2 x 16 KiB = 32 KiB
    static constexpr uint32_t l1_k = 32768u;                 // 2 x 16 KiB = 32 KiB
    static constexpr uint32_t l1_qd = 65536u;                // 2 x 16 KiB = 32 KiB
    static constexpr uint32_t l1_h = 98304u;                 // 2 x 32 KiB = 64 KiB
    static constexpr uint32_t l1_p = 163840u;                // 2 x  8 KiB = 16 KiB
    static constexpr uint32_t l1_vnew = 180224u;             // 2 x 16 KiB = 32 KiB
    static constexpr uint32_t l0c_o0 = 0u;                   // 32 KiB (O_inter[0] + O_intra[0])
    static constexpr uint32_t l0c_o1 = 32768u;               // 32 KiB (O_inter[1] + O_intra[1])
    static constexpr uint32_t l0c_tmp = 65536u;              // 32 KiB (QKT)

    // AIV UB (each AIV handles 1 full 64x128 chunk independently)
    static constexpr uint32_t ub_in_bf = 0u;                 // 64x128 BF16 = 16 KiB
    static constexpr uint32_t ub_out_bf = 16384u;            // 64x128 BF16 = 16 KiB
    static constexpr uint32_t ub_causal_mask = 32768u;       // 64x64  FP32 = 16 KiB (prologue init)
    static constexpr uint32_t ub_gcum_f = 49152u;            // 64 FP32 = 256 B
    static constexpr uint32_t ub_neg_gcum_f = 49408u;        // 64 FP32 = 256 B
    static constexpr uint32_t ub_ones_f = 49664u;            // 64 FP32 = 256 B
    static constexpr uint32_t ub_stat_f = 49920u;            // 192 FP32 = 768 B (128 sums + 64 rsqrt)
    static constexpr uint32_t ub_expanded = 53248u;
    static constexpr uint32_t bank0_end = ub_expanded + 2048u;

    static constexpr uint32_t ub_mat_a = kUbBankBytes;       // 32 KiB
    static constexpr uint32_t ub_mat_b = 2u * kUbBankBytes;  // 32 KiB

    static constexpr uint32_t ub_q = ub_mat_a + 32768u;
    static constexpr uint32_t ub_qd = ub_q + 16384u;
    static constexpr uint32_t ub_scores = ub_mat_b + 33024u;

    static constexpr bool fits() {
        return bank0_end <= kUbBankBytes && ub_qd + 16384u <= ub_mat_b &&
               ub_scores + 16384u <= kUbBytes && (l1_vnew + 32768u) <= kL1Bytes &&
               (l0c_tmp + 32768u) <= kL0CBytes;
    }
};

constexpr uint32_t kChunkWsCoreBytes = ChunkIntraPlan::kWsCoreBytes;


#ifdef QWEN4_GDN_DO_L2NORM
// Device-only helpers shared by intra and output. x is a zero-padded
// [64,128] matrix. Broadcast one FP32 scalar to each 32-byte block, then
// reuse the block for all eight lanes of each vector repeat.
__aicore__ inline void broadcast_rows(__ubuf__ float *dst, __ubuf__ float *scales) {
    asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(dst),
             reinterpret_cast<__ubuf__ uint32_t *>(scales), 1, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void scale_rows(__ubuf__ float *dst, __ubuf__ float *x,
                                  __ubuf__ float *scales, __ubuf__ float *expanded) {
    broadcast_rows(expanded, scales);
    asc_mul(dst, x, expanded, 64, 1, 1, 0, 16, 16, 1);
    asc_mul(dst + 64, x + 64, expanded, 64, 1, 1, 0, 16, 16, 1);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void normalize_rows(__ubuf__ float *x, __ubuf__ float *tmp,
                                      __ubuf__ float *stat, __ubuf__ float *ones, float scale) {
    // Preserve the two independent 64-lane sums and their final pairwise addition.
    asc_mul(tmp, x, x, 128, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    asc_repeat_reduce_sum(stat, tmp, 128, 1, 1, 8);
    pipe_barrier(PIPE_V);
    auto inv = stat + 128;
    asc_pair_reduce_sum(inv, stat, 2, 1, 1, 8);
    pipe_barrier(PIPE_V);
    asc_add_scalar(inv, inv, 1e-6f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    asc_sqrt(inv, inv, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    asc_div(inv, ones, inv, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    asc_mul_scalar(inv, inv, scale, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    scale_rows(x, x, inv, tmp);
}

template <bool Strict>
__aicore__ inline void causal_mask(__ubuf__ float *mask) {
    asc_duplicate(mask, -1e9f, 4096);
    qwen4_common::reset_mask_full();
    pipe_barrier(PIPE_V);
    for (uint32_t i = 0; i < 64; ++i) {
        const uint32_t count = Strict ? i : i + 1;
        if (count) {
            asc_set_vector_mask(0, ~uint64_t(0) >> (64 - count));
            asc_duplicate(mask + i * 64, 0.0f, 1, 1, 8);
        }
    }
    qwen4_common::reset_mask_full();
    pipe_barrier(PIPE_V);
}

__aicore__ inline void decay_matrix(__ubuf__ float *dst, __ubuf__ float *neg,
                                    __ubuf__ float *cum, __ubuf__ float *expanded,
                                    __ubuf__ float *mask, uint32_t rows) {
    broadcast_rows(expanded, cum);
    asc_add(dst, neg, expanded, 64, 1, 1, 0, 8, 0, 1);
    pipe_barrier(PIPE_V);
    if (rows < 64) {
        asc_add_scalar(dst + rows * 64, neg, -1e9f, 64 - rows, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    }
    asc_add(dst, dst, mask, 64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    asc_min_scalar(dst, dst, 80.0f, 64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    asc_max_scalar(dst, dst, -100.0f, 64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    asc_exp(dst, dst, 64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}
#endif

} // namespace qwen4_gdn
