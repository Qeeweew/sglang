#include "launch.h"
#include "layout.h"
#include "actual_entry.h"
#include "torch.h"

namespace {

native_jit::Kernel &split_qkvzba_entry(uint32_t qkv_dim, uint32_t z_dim, uint32_t hv,
                                       uint32_t workers) {
    static thread_local native_jit::ActualEntries<4> entries;
    const native_jit::ActualEntries<4>::Key key{qkv_dim, z_dim, hv, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_gdn_split_" + std::to_string(qkv_dim) + "_" +
                          std::to_string(z_dim) + "_" + std::to_string(hv) + "_" +
                          std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_GDN_SPLIT_QKVZBA=1",
                                       "-DQWEN4_GDN_QKV_DIM=" + std::to_string(qkv_dim),
                                       "-DQWEN4_GDN_Z_DIM=" + std::to_string(z_dim),
                                       "-DQWEN4_GDN_HV=" + std::to_string(hv),
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/qwen4_gdn.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &gated_rmsnorm_entry(uint32_t H, uint32_t G, uint32_t w_shared,
                                        uint32_t act_mode, uint32_t norm_before, uint32_t workers) {
    static thread_local native_jit::ActualEntries<6> entries;
    const native_jit::ActualEntries<6>::Key key{H, G, w_shared, act_mode, norm_before, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_gdn_gnorm_" + std::to_string(H) + "_" + std::to_string(G) + "_" +
                          std::to_string(w_shared) + "_" + std::to_string(act_mode) + "_" +
                          std::to_string(norm_before) + "_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_GDN_GATED_RMSNORM=1",
                                       "-DQWEN4_GDN_NORM_H=" + std::to_string(H),
                                       "-DQWEN4_GDN_NORM_G=" + std::to_string(G),
                                       "-DQWEN4_GDN_NORM_W_SHARED=" + std::to_string(w_shared),
                                       "-DQWEN4_GDN_NORM_ACT=" + std::to_string(act_mode),
                                       "-DQWEN4_GDN_NORM_BEFORE=" + std::to_string(norm_before),
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/qwen4_gdn.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &fused_gating_entry(uint32_t hv, uint32_t apply_sigmoid, uint32_t dt_bf16,
                                       uint32_t ab_bf16, uint32_t workers) {
    static thread_local native_jit::ActualEntries<5> entries;
    const native_jit::ActualEntries<5>::Key key{hv, apply_sigmoid, dt_bf16, ab_bf16, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_gdn_gate_" + std::to_string(hv) + "_" +
                          std::to_string(apply_sigmoid) + "_" + std::to_string(dt_bf16) + "_" +
                          std::to_string(ab_bf16) + "_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_GDN_FUSED_GATING=1",
                                       "-DQWEN4_GDN_HV=" + std::to_string(hv),
                                       "-DQWEN4_GDN_APPLY_SIGMOID=" + std::to_string(apply_sigmoid),
                                       "-DQWEN4_GDN_DT_BF16=" + std::to_string(dt_bf16),
                                       "-DQWEN4_GDN_AB_BF16=" + std::to_string(ab_bf16),
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/qwen4_gdn.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &causal_conv1d_entry(uint32_t C, uint32_t K, uint32_t act_mode,
                                        uint32_t has_bias, uint32_t run_mode, uint32_t workers) {
    static thread_local native_jit::ActualEntries<6> entries;
    const native_jit::ActualEntries<6>::Key key{C, K, act_mode, has_bias, run_mode, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_gdn_conv_" + std::to_string(C) + "_" + std::to_string(K) + "_" +
                          std::to_string(act_mode) + "_" + std::to_string(has_bias) + "_" +
                          std::to_string(run_mode) + "_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_GDN_CAUSAL_CONV1D=1",
                                       "-DQWEN4_GDN_CONV_C=" + std::to_string(C),
                                       "-DQWEN4_GDN_CONV_K=" + std::to_string(K),
                                       "-DQWEN4_GDN_CONV_ACT=" + std::to_string(act_mode),
                                       "-DQWEN4_GDN_CONV_BIAS=" + std::to_string(has_bias),
                                       "-DQWEN4_GDN_CONV_RUN_MODE=" + std::to_string(run_mode),
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/qwen4_gdn.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &l2norm_entry(uint32_t D, uint32_t workers) {
    static thread_local native_jit::ActualEntries<2> entries;
    const native_jit::ActualEntries<2>::Key key{D, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_gdn_l2_" + std::to_string(D) + "_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_GDN_L2NORM=1",
                                       "-DQWEN4_GDN_L2_D=" + std::to_string(D),
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/qwen4_gdn.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &recurrent_entry(uint32_t hk, uint32_t hv, uint32_t dk, uint32_t dv,
                                    uint32_t state_bf16, uint32_t fused_gate, uint32_t write_inter,
                                    uint32_t use_l2norm, uint32_t dt_bf16, uint32_t workers) {
    static thread_local native_jit::ActualEntries<7> entries;
    const uint32_t flags_pack = (state_bf16 & 1u) | ((fused_gate & 1u) << 1) |
                                ((write_inter & 1u) << 2) | ((use_l2norm & 1u) << 3) |
                                ((dt_bf16 & 1u) << 4);
    const native_jit::ActualEntries<7>::Key key{hk, hv, dk, dv, 32u, flags_pack, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_gdn_rec_" + std::to_string(hk) + "_" + std::to_string(hv) + "_" +
                          std::to_string(dk) + "_" + std::to_string(dv) + "_" +
                          std::to_string(flags_pack) + "_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_GDN_RECURRENT=1",
                                       "-DQWEN4_GDN_HK=" + std::to_string(hk),
                                       "-DQWEN4_GDN_HV=" + std::to_string(hv),
                                       "-DQWEN4_GDN_DK=" + std::to_string(dk),
                                       "-DQWEN4_GDN_DV=" + std::to_string(dv),
                                       "-DQWEN4_GDN_VBLOCK=32",
                                       "-DQWEN4_GDN_STATE_BF16=" + std::to_string(state_bf16),
                                       "-DQWEN4_GDN_FUSED_GATE=" + std::to_string(fused_gate),
                                       "-DQWEN4_GDN_WRITE_INTER=" + std::to_string(write_inter),
                                       "-DQWEN4_GDN_USE_L2NORM=" + std::to_string(use_l2norm),
                                       "-DQWEN4_GDN_DT_BF16=" + std::to_string(dt_bf16),
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/qwen4_gdn.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &chunk_prefill_entry(uint32_t hk, uint32_t hv, uint32_t state_bf16,
                                        uint32_t cstate_bf16, uint32_t has_init,
                                        uint32_t has_cstate, uint32_t do_l2norm,
                                        uint32_t cube_cores) {
    static thread_local native_jit::ActualEntries<4> entries;
    const uint32_t flags_pack = (state_bf16 & 1u) | ((cstate_bf16 & 1u) << 1) |
                                ((has_init & 1u) << 2) | ((has_cstate & 1u) << 3) |
                                ((do_l2norm & 1u) << 4);
    const native_jit::ActualEntries<4>::Key key{hk, hv, flags_pack, cube_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_gdn_chunk_" + std::to_string(hk) + "_" + std::to_string(hv) +
                          "_" + std::to_string(flags_pack) + "_" + std::to_string(cube_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_GDN_CHUNK_PREFILL=1",
                                       "-DQWEN4_GDN_HK=" + std::to_string(hk),
                                       "-DQWEN4_GDN_HV=" + std::to_string(hv),
                                       "-DQWEN4_GDN_STATE_BF16=" + std::to_string(state_bf16),
                                       "-DQWEN4_GDN_CSTATE_BF16=" + std::to_string(cstate_bf16),
                                       "-DQWEN4_GDN_HAS_INIT=" + std::to_string(has_init),
                                       "-DQWEN4_GDN_HAS_CSTATE=" + std::to_string(has_cstate),
                                       "-DQWEN4_GDN_DO_L2NORM=" + std::to_string(do_l2norm),
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(cube_cores)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/qwen4_gdn.asc",
                                                    std::move(flags), cube_cores);
    });
}

native_jit::Kernel &move_inter_entry(uint32_t workers) {
    static thread_local native_jit::ActualEntries<1> entries;
    const native_jit::ActualEntries<1>::Key key{workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_gdn_move_inter_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off", "-DQWEN4_GDN_MOVE_INTER=1",
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/qwen4_gdn.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &conv_rollback_entry(uint32_t workers) {
    static thread_local native_jit::ActualEntries<1> entries;
    const native_jit::ActualEntries<1>::Key key{workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_gdn_conv_rb_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off", "-DQWEN4_GDN_CONV_ROLLBACK=1",
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/qwen4_gdn.asc",
                                                    std::move(flags), workers);
    });
}

} // namespace

extern "C" void qwen4_gdn_split_qkvzba_launch(void *stream, uint32_t blocks, uint8_t *qkvz,
                                              uint8_t *ba, uint8_t *qkv_out, uint8_t *z_out,
                                              uint8_t *b_out, uint8_t *a_out, int64_t rows,
                                              uint32_t qkv_dim, uint32_t z_dim, uint32_t hv) {
    const uint32_t chunks = (qkv_dim + 1023u) / 1024u + (z_dim + 1023u) / 1024u;
    split_qkvzba_entry(qkv_dim, z_dim, hv, blocks)
        .launch_persistent(stream, uint64_t(rows) * uint64_t(chunks), qkvz, ba, qkv_out, z_out,
                           b_out, a_out, rows);
}

extern "C" void qwen4_gdn_gated_rmsnorm_launch(void *stream, uint32_t blocks, uint8_t *x,
                                               uint8_t *w, uint8_t *z, uint8_t *out, int64_t rows,
                                               uint32_t H, uint32_t G, uint32_t w_shared,
                                               uint32_t act_mode, uint32_t norm_before, float eps) {
    const uint64_t total_groups = uint64_t(rows) * uint64_t(H / G);
    gated_rmsnorm_entry(H, G, w_shared, act_mode, norm_before, blocks)
        .launch_persistent(stream, total_groups, x, w, z, out, rows, eps);
}

extern "C" void qwen4_gdn_fused_gating_launch(void *stream, uint32_t blocks, uint8_t *a_log,
                                              uint8_t *a, uint8_t *b, uint8_t *dt_bias,
                                              uint8_t *g_out, uint8_t *beta_out, int64_t rows,
                                              uint32_t hv, uint32_t apply_sigmoid, uint32_t dt_bf16,
                                              uint32_t ab_bf16) {
    fused_gating_entry(hv, apply_sigmoid, dt_bf16, ab_bf16, blocks)
        .launch_persistent(stream, uint64_t(rows), a_log, a, b, dt_bias, g_out, beta_out, rows);
}

extern "C" void qwen4_gdn_causal_conv1d_launch(void *stream, uint32_t blocks, uint8_t *x,
                                               uint8_t *w, uint8_t *bias, uint8_t *conv_states,
                                               uint8_t *qsl, uint8_t *cache_idx, uint8_t *has_init,
                                               uint8_t *out, int64_t bs, int64_t tokens_per_seq,
                                               int64_t state_w, int32_t pad_slot_id,
                                               int32_t has_init_flag, uint32_t C, uint32_t K,
                                               uint32_t act_mode, uint32_t has_bias,
                                               uint32_t run_mode) {
    const uint64_t num_c_tiles = (uint64_t(C) + 127u) / 128u;
    causal_conv1d_entry(C, K, act_mode, has_bias, run_mode, blocks)
        .launch_persistent(stream, uint64_t(bs) * num_c_tiles, x, w, bias, conv_states, qsl,
                           cache_idx, has_init, out, bs, tokens_per_seq, state_w, pad_slot_id,
                           has_init_flag);
}

extern "C" void qwen4_gdn_l2norm_launch(void *stream, uint32_t blocks, uint8_t *x, uint8_t *out,
                                        int64_t rows, uint32_t D, float eps) {
    l2norm_entry(D, blocks).launch_persistent(stream, uint64_t(rows), x, out, rows, eps);
}

extern "C" void qwen4_gdn_recurrent_launch(
    void *stream, uint32_t blocks, uint8_t *q_or_mix, uint8_t *k, uint8_t *v, uint8_t *g_or_a,
    uint8_t *beta_or_b, uint8_t *a_log, uint8_t *dt_bias, uint8_t *ssm_states, uint8_t *cache_idx,
    uint8_t *inter_state, uint8_t *ssm_state_idx, uint8_t *out, int64_t bs, int64_t seq_w,
    int64_t slot_stride_elems, float scale, uint32_t hk, uint32_t hv, uint32_t dk, uint32_t dv,
    uint32_t state_bf16, uint32_t fused_gate, uint32_t write_inter, uint32_t use_l2norm,
    uint32_t dt_bf16) {
    const uint64_t v_tiles = uint64_t(dv) / 32u;
    recurrent_entry(hk, hv, dk, dv, state_bf16, fused_gate, write_inter, use_l2norm, dt_bf16,
                    blocks)
        .launch_persistent(stream, uint64_t(bs) * uint64_t(hv) * v_tiles, q_or_mix, k, v, g_or_a,
                           beta_or_b, a_log, dt_bias, ssm_states, cache_idx, inter_state,
                           ssm_state_idx, out, bs, seq_w, slot_stride_elems, scale);
}

extern "C" void qwen4_gdn_chunk_prefill_launch(
    void *stream, uint32_t cube_cores, uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *g,
    uint8_t *beta, uint8_t *init_s, uint8_t *final_s, uint8_t *chunk_s, uint8_t *cu_seqlens,
    uint8_t *chunk_offsets, uint8_t *out, uint8_t *ws, int64_t bs, int64_t max_nt, float scale,
    uint32_t hk, uint32_t hv, uint32_t state_bf16, uint32_t cstate_bf16, uint32_t has_init,
    uint32_t has_cstate, uint32_t do_l2norm) {
    chunk_prefill_entry(hk, hv, state_bf16, cstate_bf16, has_init, has_cstate, do_l2norm,
                        cube_cores)
        .launch_persistent(stream, uint64_t(bs) * uint64_t(hv), q, k, v, g, beta, init_s, final_s,
                           chunk_s, cu_seqlens, chunk_offsets, out, ws, bs, max_nt, scale);
}

extern "C" void qwen4_gdn_move_inter_launch(void *stream, uint32_t blocks, uint8_t *ssm,
                                            uint8_t *inter, uint8_t *dst_idx, uint8_t *src_idx,
                                            uint8_t *step_idx, int64_t num_layers, int64_t num_reqs,
                                            int64_t pool_size, int64_t inter_reqs,
                                            int64_t draft_steps, int64_t state_bytes) {
    const uint64_t chunks = (uint64_t(state_bytes) + 32767u) / 32768u;
    move_inter_entry(blocks).launch_persistent(
        stream, uint64_t(num_layers) * uint64_t(num_reqs) * chunks, ssm, inter, dst_idx, src_idx,
        step_idx, num_layers, num_reqs, pool_size, inter_reqs, draft_steps, state_bytes);
}

extern "C" void qwen4_gdn_conv_rollback_launch(void *stream, uint32_t blocks, uint8_t *conv_states,
                                               uint8_t *slots, uint8_t *last_steps,
                                               int64_t num_layers, int64_t num_reqs,
                                               int64_t pool_size, int64_t w_ext, int64_t w_state,
                                               int64_t draft_token_num, int64_t row_bytes) {
    conv_rollback_entry(blocks).launch_persistent(
        stream, uint64_t(num_layers) * uint64_t(num_reqs), conv_states, slots, last_steps,
        num_layers, num_reqs, pool_size, w_ext, w_state, draft_token_num, row_bytes);
}
