#pragma once
#include <cstdint>

namespace qwen4_gdn {

constexpr uint32_t kUbBytes = 192u * 1024u;
constexpr uint32_t kL1Bytes = 512u * 1024u;
constexpr uint32_t kL0ABytes = 64u * 1024u;
constexpr uint32_t kL0BBytes = 64u * 1024u;
constexpr uint32_t kL0CBytes = 128u * 1024u;
constexpr uint32_t kBankBytes = 64u * 1024u;
constexpr uint32_t kDmaBlockBytes = 32u;
constexpr uint32_t kFp32VecElems = 64u;
constexpr uint32_t kRepeatBlocks = 8u;
constexpr uint32_t kFractal = 16u;
constexpr uint32_t kFractalElems = kFractal * kFractal;

constexpr uint32_t align_up(uint32_t v, uint32_t a) {
    return (v + a - 1u) / a * a;
}

constexpr uint32_t odd_16k_stride(uint32_t nbytes) {
    const uint32_t blocks = (nbytes + 16383u) / 16384u;
    return ((blocks & 1u) == 0u ? (blocks + 1u) : blocks) * 16384u;
}

// ---------------------------------------------------------------------------
// 1. Fused QKVZ/BA split-reshape-cat (AIV-only)
// ---------------------------------------------------------------------------
struct SplitQkvzbaPlan {
    static constexpr uint32_t kChunkElems = 1024u; // 2 KiB BF16 per chunk
    static constexpr uint32_t kChunkBytes = kChunkElems * 2u;
    static constexpr uint32_t kBaMaxElems = 256u; // supports HV up to 256
    static constexpr uint32_t kBaBytes = kBaMaxElems * 2u;

    // Bank 0: double-buffered qkvz chunk + ba
    static constexpr uint32_t buf_0 = 0u;
    static constexpr uint32_t buf_1 = align_up(buf_0 + kChunkBytes, 256u);
    static constexpr uint32_t ba_b_0 = align_up(buf_1 + kChunkBytes, 256u);
    static constexpr uint32_t ba_a_0 = align_up(ba_b_0 + kBaBytes, 256u);
    static constexpr uint32_t ub_end = align_up(ba_a_0 + kBaBytes, 256u);

    static constexpr bool fits() { return ub_end <= kUbBytes; }
};

// ---------------------------------------------------------------------------
// 2. Fused Gated RMSNorm (AIV-only, 3-Bank zero-conflict)
// ---------------------------------------------------------------------------
template <uint32_t H, uint32_t G, uint32_t WShared> struct GatedRmsNormPlan {
    static constexpr bool kFastBatch = (G <= 256u) && ((G % kFp32VecElems) == 0u);
    static constexpr uint32_t kBatchRows = kFastBatch ? (4096u / G) : 1u; // 32 rows for G=128
    static constexpr uint32_t kTileElems = kBatchRows * G;                // <= 4096 elems
    static constexpr uint32_t kWeightElems = WShared ? G : H;
    static constexpr uint32_t kWeightBytes = align_up(kWeightElems * 4u, 256u);

    // Bank 0 [0, 64 KiB): BF16 I/O staging + weight cache + reduction scratch
    static constexpr uint32_t x_bf16_0 = 0u;
    static constexpr uint32_t x_bf16_1 = align_up(x_bf16_0 + kTileElems * 2u, 256u);
    static constexpr uint32_t z_bf16_0 = align_up(x_bf16_1 + kTileElems * 2u, 256u);
    static constexpr uint32_t z_bf16_1 = align_up(z_bf16_0 + kTileElems * 2u, 256u);
    static constexpr uint32_t out_bf16_0 = align_up(z_bf16_1 + kTileElems * 2u, 256u);
    static constexpr uint32_t out_bf16_1 = align_up(out_bf16_0 + kTileElems * 2u, 256u);
    static constexpr uint32_t w_bf16 = align_up(out_bf16_1 + kTileElems * 2u, 256u);
    static constexpr uint32_t ones = align_up(w_bf16 + align_up(kWeightElems * 2u, 256u), 256u);
    static constexpr uint32_t red_partial = align_up(ones + 256u, 256u);
    static constexpr uint32_t red_rows = align_up(red_partial + 1024u, 256u);
    static constexpr uint32_t bank0_end = align_up(red_rows + 512u, 256u);

    // Bank 1 [64 KiB, 128 KiB): FP32 activations (x_f, z_f, y_f)
    static constexpr uint32_t x_f = kBankBytes;
    static constexpr uint32_t z_f = align_up(x_f + kTileElems * 4u, 256u);
    static constexpr uint32_t y_f = align_up(z_f + kTileElems * 4u, 256u);
    static constexpr uint32_t bank1_end = align_up(y_f + kTileElems * 4u, 256u);

    // Bank 2 [128 KiB, 192 KiB): FP32 gate/tmp + FP32 weight cache
    static constexpr uint32_t tmp_f = 2u * kBankBytes;
    static constexpr uint32_t gate_f = align_up(tmp_f + kTileElems * 4u, 256u);
    static constexpr uint32_t w_f = align_up(gate_f + kTileElems * 4u, 256u);
    static constexpr uint32_t bank2_end = align_up(w_f + kWeightBytes, 256u);

    static constexpr bool fits() {
        return bank0_end <= kBankBytes && bank1_end <= 2u * kBankBytes && bank2_end <= kUbBytes;
    }
};

// ---------------------------------------------------------------------------
// 3. Fused GDN Gating (AIV-only)
// ---------------------------------------------------------------------------
template <uint32_t HV> struct FusedGatingPlan {
    static constexpr uint32_t kHvPad = align_up(HV, kFp32VecElems);
    static constexpr uint32_t kTileRows = (4096u / HV) > 64u ? 64u : ((4096u / HV) > 0u ? (4096u / HV) : 1u);
    static constexpr uint32_t kTileElems = align_up(kTileRows * HV, kFp32VecElems);

    // Bank 0: parameters + BF16 inputs
    static constexpr uint32_t a_log_f = 0u;
    static constexpr uint32_t neg_exp_a = align_up(a_log_f + kHvPad * 4u, 256u);
    static constexpr uint32_t dt_raw = align_up(neg_exp_a + kHvPad * 4u, 256u);
    static constexpr uint32_t dt_f = align_up(dt_raw + kHvPad * 4u, 256u);
    static constexpr uint32_t ones = align_up(dt_f + kHvPad * 4u, 256u);
    static constexpr uint32_t a_in = align_up(ones + 256u, 256u);
    static constexpr uint32_t b_in = align_up(a_in + kTileElems * 4u, 256u);
    static constexpr uint32_t bank0_end = align_up(b_in + kTileElems * 4u, 256u);

    // Bank 1: FP32 compute (u, sp, g_out)
    static constexpr uint32_t u_f = kBankBytes;
    static constexpr uint32_t tmp_f = align_up(u_f + kTileElems * 4u, 256u);
    static constexpr uint32_t g_out = align_up(tmp_f + kTileElems * 4u, 256u);
    static constexpr uint32_t bank1_end = align_up(g_out + kTileElems * 4u, 256u);

    // Bank 2: beta_out + broadcast tiles
    static constexpr uint32_t beta_out = 2u * kBankBytes;
    static constexpr uint32_t neg_a_rep = align_up(beta_out + kTileElems * 4u, 256u);
    static constexpr uint32_t dt_rep = align_up(neg_a_rep + kTileElems * 4u, 256u);
    static constexpr uint32_t bank2_end = align_up(dt_rep + kTileElems * 4u, 256u);

    static constexpr bool fits() {
        return bank0_end <= kBankBytes && bank1_end <= 2u * kBankBytes && bank2_end <= kUbBytes;
    }
};

// ---------------------------------------------------------------------------
// 4. Causal Conv1D (AIV-only, both run_mode=1 decode/verify and run_mode=0 prefill)
// ---------------------------------------------------------------------------
template <uint32_t K> struct CausalConv1dPlan {
    static constexpr uint32_t kTileC = 128u; // 256 B BF16 = 8 blocks, 2 FP32 repeats
    static constexpr uint32_t kTileT = 16u;  // max output tokens per streaming tile
    static constexpr uint32_t kMaxStateW = 16u;
    static constexpr uint32_t kMaxWinRows = kMaxStateW + kTileT; // 32 rows

    // Bank 0: BF16 weights, bias, rolling window, output buffer
    static constexpr uint32_t w_bf16 = 0u; // K * 128 * 2
    static constexpr uint32_t b_bf16 = align_up(w_bf16 + K * kTileC * 2u, 256u);
    static constexpr uint32_t win_bf16 = align_up(b_bf16 + kTileC * 2u, 256u);
    static constexpr uint32_t hist_bf16 = align_up(win_bf16 + kMaxWinRows * kTileC * 2u, 256u);
    static constexpr uint32_t out_bf16_0 = align_up(hist_bf16 + kMaxStateW * kTileC * 2u, 256u);
    static constexpr uint32_t out_bf16_1 = align_up(out_bf16_0 + kTileT * kTileC * 2u, 256u);
    static constexpr uint32_t ones = align_up(out_bf16_1 + kTileT * kTileC * 2u, 256u);
    static constexpr uint32_t bank0_end = align_up(ones + 256u, 256u);

    // Bank 1: FP32 window + FP32 output accumulator
    static constexpr uint32_t win_f = kBankBytes; // 32 * 128 * 4 = 16 KiB
    static constexpr uint32_t acc_f = align_up(win_f + kMaxWinRows * kTileC * 4u, 256u);
    static constexpr uint32_t bank1_end = align_up(acc_f + kTileT * kTileC * 4u, 256u);

    // Bank 2: FP32 weights, bias, silu scratch
    static constexpr uint32_t w_f = 2u * kBankBytes;
    static constexpr uint32_t b_f = align_up(w_f + K * kTileC * 4u, 256u);
    static constexpr uint32_t tmp_f = align_up(b_f + kTileC * 4u, 256u);
    static constexpr uint32_t bank2_end = align_up(tmp_f + kTileT * kTileC * 4u, 256u);

    static constexpr bool fits() {
        return bank0_end <= kBankBytes && bank1_end <= 2u * kBankBytes && bank2_end <= kUbBytes;
    }
};

// ---------------------------------------------------------------------------
// 5. L2Norm (AIV-only, fast batched D=128)
// ---------------------------------------------------------------------------
template <uint32_t D> struct L2NormPlan {
    static constexpr uint32_t kBatchRows = (D <= 256u) ? (4096u / D) : 1u;
    static constexpr uint32_t kTileElems = kBatchRows * D;

    static constexpr uint32_t x_bf16_0 = 0u;
    static constexpr uint32_t x_bf16_1 = align_up(x_bf16_0 + kTileElems * 2u, 256u);
    static constexpr uint32_t out_bf16_0 = align_up(x_bf16_1 + kTileElems * 2u, 256u);
    static constexpr uint32_t out_bf16_1 = align_up(out_bf16_0 + kTileElems * 2u, 256u);
    static constexpr uint32_t ones = align_up(out_bf16_1 + kTileElems * 2u, 256u);
    static constexpr uint32_t red_partial = align_up(ones + 256u, 256u);
    static constexpr uint32_t red_rows = align_up(red_partial + 1024u, 256u);
    static constexpr uint32_t bank0_end = align_up(red_rows + 512u, 256u);

    static constexpr uint32_t x_f = kBankBytes;
    static constexpr uint32_t bank1_end = align_up(x_f + kTileElems * 4u, 256u);

    static constexpr uint32_t sq_f = 2u * kBankBytes;
    static constexpr uint32_t y_f = align_up(sq_f + kTileElems * 4u, 256u);
    static constexpr uint32_t bank2_end = align_up(y_f + kTileElems * 4u, 256u);

    static constexpr bool fits() {
        return bank0_end <= kBankBytes && bank1_end <= 2u * kBankBytes && bank2_end <= kUbBytes;
    }
};

// ---------------------------------------------------------------------------
// 6. Recurrent GDN (AIV-only, Split-V Bank-1 resident, decode + MTP verify)
// ---------------------------------------------------------------------------
template <uint32_t DK, uint32_t VBlock> struct RecurrentPlan {
    static constexpr uint32_t kSElems = VBlock * DK; // 32 * 128 = 4096 floats = 16 KiB
    static constexpr uint32_t kSBytesF32 = kSElems * 4u;
    static constexpr uint32_t kSBytesBf16 = kSElems * 2u;

    // Bank 0: Q, K, V, out vectors, small gating/reduction scalars, half_sum
    static constexpr uint32_t q_bf16 = 0u;
    static constexpr uint32_t k_bf16 = align_up(q_bf16 + DK * 2u, 256u);
    static constexpr uint32_t v_bf16 = align_up(k_bf16 + DK * 2u, 256u);
    static constexpr uint32_t o_bf16 = align_up(v_bf16 + VBlock * 2u, 256u);
    static constexpr uint32_t q_f = align_up(o_bf16 + VBlock * 2u, 256u);
    static constexpr uint32_t k_f = align_up(q_f + DK * 4u, 256u);
    static constexpr uint32_t v_f = align_up(k_f + DK * 4u, 256u);
    static constexpr uint32_t kv_mem_f = align_up(v_f + align_up(VBlock, 64u) * 4u, 256u);
    static constexpr uint32_t delta_f = align_up(kv_mem_f + align_up(VBlock, 64u) * 4u, 256u);
    static constexpr uint32_t o_f = align_up(delta_f + align_up(VBlock, 64u) * 4u, 256u);
    static constexpr uint32_t norm_sq = align_up(o_f + align_up(VBlock, 64u) * 4u, 256u);
    static constexpr uint32_t norm_stat = align_up(norm_sq + DK * 4u, 256u);
    static constexpr uint32_t ones = align_up(norm_stat + 512u, 256u);
    static constexpr uint32_t gate_vec = align_up(ones + 256u, 256u);
    static constexpr uint32_t half_sum = align_up(gate_vec + 768u, 256u); // VBlock * 64 * 4 = 8 KiB
    static constexpr uint32_t bank0_end = align_up(half_sum + VBlock * kFp32VecElems * 4u, 256u);

    // Bank 1: Ping-pong state buffers S[0], S[1] + BF16 conversion buffer
    static constexpr uint32_t s_f = kBankBytes;                                // 16 KiB
    static constexpr uint32_t s_stage_f = align_up(s_f + kSBytesF32, 256u);    // 16 KiB (for async inter write)
    static constexpr uint32_t s_bf16 = align_up(s_stage_f + kSBytesF32, 256u); // 8 KiB (when STATE_IS_BF16)
    static constexpr uint32_t bank1_end = align_up(s_bf16 + kSBytesBf16, 256u);

    // Bank 2: Vector matvec product scratch (zero bank conflict with Bank 1 S & Bank 0 k_f/q_f!)
    static constexpr uint32_t prod_f = 2u * kBankBytes; // 16 KiB
    static constexpr uint32_t bank2_end = align_up(prod_f + kSBytesF32, 256u);

    static constexpr bool fits() {
        return bank0_end <= kBankBytes && bank1_end <= 2u * kBankBytes && bank2_end <= kUbBytes;
    }
};

// ---------------------------------------------------------------------------
// 7. WY-Chunked GDN Prefill (1C2V Mixed Cube + Vector, C=64, D=128)
// ---------------------------------------------------------------------------
struct ChunkPrefillPlan {
    static constexpr uint32_t kC = 64u;
    static constexpr uint32_t kD = 128u;
    static constexpr uint32_t kHalfC = 32u;
    static constexpr uint32_t kHalfD = 64u;

    // L2-hot per-AIC-core workspace (disjoint across active phases; odd-16KiB stride)
    // Persistent across phases of one chunk:
    static constexpr uint32_t ws_s_bf16 = 0u;                                  // [128, 128] BF16 = 32 KiB
    static constexpr uint32_t ws_k_scaled = align_up(ws_s_bf16 + 32768u, 512u); // [64, 128] BF16 = 16 KiB
    static constexpr uint32_t ws_v_scaled = align_up(ws_k_scaled + 16384u, 512u); // 16 KiB
    static constexpr uint32_t ws_q_decay = align_up(ws_v_scaled + 16384u, 512u);  // 16 KiB
    static constexpr uint32_t ws_k_end = align_up(ws_q_decay + 16384u, 512u);     // 16 KiB
    // Phase 1 buffers (reused in Phase 3):
    static constexpr uint32_t ws_k = align_up(ws_k_end + 16384u, 512u);       // 16 KiB
    static constexpr uint32_t ws_q = align_up(ws_k + 16384u, 512u);           // 16 KiB
    static constexpr uint32_t ws_kkt = align_up(ws_q + 16384u, 512u);         // [64, 64] FP32 = 16 KiB
    static constexpr uint32_t ws_qkt = align_up(ws_kkt + 16384u, 512u);       // [64, 64] FP32 = 16 KiB
    // Phase 2 buffers:
    static constexpr uint32_t ws_m_inv = align_up(ws_qkt + 16384u, 512u);     // [64, 64] BF16 = 8 KiB
    static constexpr uint32_t ws_attn = align_up(ws_m_inv + 8192u, 512u);     // [64, 64] BF16 = 8 KiB
    static constexpr uint32_t ws_w = align_up(ws_attn + 8192u, 512u);         // [64, 128] BF16 = 16 KiB
    static constexpr uint32_t ws_u = align_up(ws_w + 16384u, 512u);           // [64, 128] FP32 = 32 KiB
    static constexpr uint32_t ws_ws = align_up(ws_u + 32768u, 512u);          // [64, 128] FP32 = 32 KiB
    // Phase 3 buffers (alias Phase 1+2 after Phase 2 completes):
    static constexpr uint32_t ws_u_new = ws_k;                                // [64, 128] BF16 = 16 KiB
    static constexpr uint32_t ws_u_new_t = ws_q;                              // [128, 64] BF16 = 16 KiB
    static constexpr uint32_t ws_ds = ws_u;                                   // [128, 128] FP32 = 64 KiB (covers ws_u + ws_ws!)

    static constexpr uint32_t kWsRawBytes = ws_ws + 32768u;                   // 256 KiB
    static constexpr uint32_t kWsCoreBytes = odd_16k_stride(kWsRawBytes);     // 272 KiB (17 * 16 KiB)

    // AIC L1 layout (512 KiB total, non-overlapping within a chunk!)
    static constexpr uint32_t l1_s = 0u;                                      // [128, 128] BF16 = 32 KiB
    static constexpr uint32_t l1_k = align_up(l1_s + 32768u, 512u);           // 16 KiB
    static constexpr uint32_t l1_q = align_up(l1_k + 16384u, 512u);           // 16 KiB
    static constexpr uint32_t l1_q_decay = align_up(l1_q + 16384u, 512u);     // 16 KiB
    static constexpr uint32_t l1_m = align_up(l1_q_decay + 16384u, 512u);     // 8 KiB
    static constexpr uint32_t l1_ks = align_up(l1_m + 8192u, 512u);           // 16 KiB
    static constexpr uint32_t l1_vs = align_up(l1_ks + 16384u, 512u);         // 16 KiB
    static constexpr uint32_t l1_w = align_up(l1_vs + 16384u, 512u);          // 16 KiB
    static constexpr uint32_t l1_attn = align_up(l1_w + 16384u, 512u);        // 8 KiB
    static constexpr uint32_t l1_k_end = align_up(l1_attn + 8192u, 512u);     // 16 KiB
    static constexpr uint32_t l1_u_new = align_up(l1_k_end + 16384u, 512u);   // 16 KiB
    static constexpr uint32_t l1_u_new_t = align_up(l1_u_new + 16384u, 512u); // 16 KiB
    static constexpr uint32_t l1_end = align_up(l1_u_new_t + 16384u, 512u);   // ~196 KiB

    // AIC L0C layout (128 KiB total)
    static constexpr uint32_t l0c_o = 0u;      // [64, 128] FP32 = 32 KiB (holds O_inter + O_intra!)
    static constexpr uint32_t l0c_tmp = 32768u; // [64, 128] FP32 = 32 KiB (all other GEMMs)
    static constexpr uint32_t l0c_end = 65536u;

    // AIV UB layout (192 KiB total; S_half [64, 128] FP32 = 32 KiB ALWAYS resident in Bank 1!)
    // Bank 0 [0, 64 KiB): small vectors + BF16 staging + transpose tiles
    static constexpr uint32_t ub_g = 0u;                                      // 64 * 4 = 256 B
    static constexpr uint32_t ub_beta = align_up(ub_g + 256u, 256u);          // 256 B
    static constexpr uint32_t ub_gcum = align_up(ub_beta + 256u, 256u);       // 256 B
    static constexpr uint32_t ub_ones = align_up(ub_gcum + 256u, 256u);       // 256 B
    static constexpr uint32_t ub_stat = align_up(ub_ones + 256u, 256u);       // 1 KiB
    static constexpr uint32_t ub_bf16_a = align_up(ub_stat + 1024u, 256u);    // 16 KiB ([64, 128] or [32, 128])
    static constexpr uint32_t ub_bf16_b = align_up(ub_bf16_a + 16384u, 256u); // 16 KiB
    static constexpr uint32_t ub_bf16_c = align_up(ub_bf16_b + 16384u, 256u); // 8 KiB
    static constexpr uint32_t ub_t_in = align_up(ub_bf16_c + 8192u, 256u);    // 512 B (16x16 BF16)
    static constexpr uint32_t ub_t_out = align_up(ub_t_in + 512u, 256u);      // 512 B (16x16 BF16)
    static constexpr uint32_t ub_bank0_end = align_up(ub_t_out + 512u, 256u);

    // Bank 1 [64 KiB, 128 KiB): S_half [64, 128] FP32 (32 KiB, RESIDENT!) + work_a (32 KiB)
    static constexpr uint32_t ub_s_half = kBankBytes;                         // 32 KiB
    static constexpr uint32_t ub_work_a = align_up(ub_s_half + 32768u, 256u); // 32 KiB
    static constexpr uint32_t ub_bank1_end = ub_work_a + 32768u;              // exact 128 KiB

    // Bank 2 [128 KiB, 192 KiB): work_b (32 KiB) + work_c (32 KiB)
    static constexpr uint32_t ub_work_b = 2u * kBankBytes;                    // 32 KiB
    static constexpr uint32_t ub_work_c = ub_work_b + 32768u;                 // 32 KiB
    static constexpr uint32_t ub_bank2_end = ub_work_c + 32768u;              // exact 192 KiB

    static constexpr bool fits() {
        return l1_end <= kL1Bytes && l0c_end <= kL0CBytes && ub_bank0_end <= kBankBytes &&
               ub_bank1_end <= 2u * kBankBytes && ub_bank2_end <= kUbBytes;
    }
};

// ---------------------------------------------------------------------------
// 8. Multi-layer MTP State Commit & Conv State Rollback (AIV-only)
// ---------------------------------------------------------------------------
struct StateMovePlan {
    static constexpr uint32_t kChunkBytes = 32768u; // 32 KiB ping-pong
    static constexpr uint32_t buf_0 = 0u;
    static constexpr uint32_t buf_1 = kBankBytes;
    static constexpr bool fits() { return buf_1 + kChunkBytes <= kUbBytes; }
};

} // namespace qwen4_gdn
