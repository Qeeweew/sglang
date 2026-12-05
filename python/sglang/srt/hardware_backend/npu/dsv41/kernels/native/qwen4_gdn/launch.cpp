#include "launch.h"
#include "layout.h"
#include "actual_entry.h"
#include "torch.h"

namespace {

native_jit::Kernel &gated_rmsnorm_entry(uint32_t H, uint32_t G, uint32_t w_shared,
                                        uint32_t act_mode, uint32_t norm_before, uint32_t workers) {
    static thread_local native_jit::ActualEntries<6> entries;
    const native_jit::ActualEntries<6>::Key key{H, G, w_shared, act_mode, norm_before, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_gdn_gnorm_" + std::to_string(H) + "_" + std::to_string(G) + "_" +
                          std::to_string(w_shared) + "_" + std::to_string(act_mode) + "_" +
                          std::to_string(norm_before) + "_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_GDN_NORM_H=" + std::to_string(H),
                                       "-DQWEN4_GDN_NORM_G=" + std::to_string(G),
                                       "-DQWEN4_GDN_NORM_W_SHARED=" + std::to_string(w_shared),
                                       "-DQWEN4_GDN_NORM_ACT=" + std::to_string(act_mode),
                                       "-DQWEN4_GDN_NORM_BEFORE=" + std::to_string(norm_before),
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/gated_rmsnorm.asc",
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
                                       "-DQWEN4_GDN_CONV_C=" + std::to_string(C),
                                       "-DQWEN4_GDN_CONV_K=" + std::to_string(K),
                                       "-DQWEN4_GDN_CONV_ACT=" + std::to_string(act_mode),
                                       "-DQWEN4_GDN_CONV_BIAS=" + std::to_string(has_bias),
                                       "-DQWEN4_GDN_CONV_RUN_MODE=" + std::to_string(run_mode),
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/conv1d.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &recurrent_entry(uint32_t hk, uint32_t hv, uint32_t dk, uint32_t dv,
                                    uint32_t vblock, uint32_t state_bf16, uint32_t write_inter,
                                    uint32_t use_l2norm, uint32_t dt_bf16, uint32_t ab_bf16,
                                    uint32_t packed_qkv, uint32_t workers) {
    static thread_local native_jit::ActualEntries<6> entries;
    const uint32_t flags_pack = (state_bf16 & 1u) | ((write_inter & 1u) << 1) |
                                ((use_l2norm & 1u) << 2) | ((dt_bf16 & 1u) << 3) |
                                ((ab_bf16 & 1u) << 4) | ((packed_qkv & 1u) << 5) |
                                (((vblock == 64u) ? 1u : 0u) << 6);
    const native_jit::ActualEntries<6>::Key key{hk, hv, dk, dv, flags_pack, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_gdn_rec_" + std::to_string(hk) + "_" + std::to_string(hv) + "_" +
                          std::to_string(dk) + "_" + std::to_string(dv) + "_" +
                          std::to_string(flags_pack) + "_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_GDN_HK=" + std::to_string(hk),
                                       "-DQWEN4_GDN_HV=" + std::to_string(hv),
                                       "-DQWEN4_GDN_DK=" + std::to_string(dk),
                                       "-DQWEN4_GDN_DV=" + std::to_string(dv),
                                       "-DQWEN4_GDN_VBLOCK=" + std::to_string(vblock),
                                       "-DQWEN4_GDN_STATE_BF16=" + std::to_string(state_bf16),
                                       "-DQWEN4_GDN_WRITE_INTER=" + std::to_string(write_inter),
                                       "-DQWEN4_GDN_USE_L2NORM=" + std::to_string(use_l2norm),
                                       "-DQWEN4_GDN_DT_BF16=" + std::to_string(dt_bf16),
                                       "-DQWEN4_GDN_AB_BF16=" + std::to_string(ab_bf16),
                                       "-DQWEN4_GDN_PACKED_QKV=" + std::to_string(packed_qkv),
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/recurrent.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &chunk_intra_entry(uint32_t hk, uint32_t hv, uint32_t fused_gate,
                                      uint32_t dt_bf16, uint32_t ab_bf16, uint32_t do_l2norm,
                                      uint32_t cube_cores) {
    static thread_local native_jit::ActualEntries<4> entries;
    const uint32_t pack = (fused_gate & 1u) | ((dt_bf16 & 1u) << 1) | ((ab_bf16 & 1u) << 2) |
                          ((do_l2norm & 1u) << 3);
    const native_jit::ActualEntries<4>::Key key{hk, hv, pack, cube_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_gdn_cintra_" + std::to_string(hk) + "_" + std::to_string(hv) +
                          "_" + std::to_string(pack) + "_" + std::to_string(cube_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_GDN_HK=" + std::to_string(hk),
                                       "-DQWEN4_GDN_HV=" + std::to_string(hv),
                                       "-DQWEN4_GDN_FUSED_GATE=" + std::to_string(fused_gate),
                                       "-DQWEN4_GDN_DT_BF16=" + std::to_string(dt_bf16),
                                       "-DQWEN4_GDN_AB_BF16=" + std::to_string(ab_bf16),
                                       "-DQWEN4_GDN_DO_L2NORM=" + std::to_string(do_l2norm),
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(cube_cores)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/chunk_intra.asc",
                                                    std::move(flags), cube_cores);
    });
}

native_jit::Kernel &chunk_h_entry(uint32_t hv, uint32_t state_bf16, uint32_t has_init,
                                  uint32_t use_state_idx, uint32_t cube_cores) {
    static thread_local native_jit::ActualEntries<3> entries;
    const uint32_t pack =
        (state_bf16 & 1u) | ((has_init & 1u) << 1) | ((use_state_idx & 1u) << 2);
    const native_jit::ActualEntries<3>::Key key{hv, pack, cube_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_gdn_ch_" + std::to_string(hv) + "_" + std::to_string(pack) + "_" +
                          std::to_string(cube_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_GDN_HV=" + std::to_string(hv),
                                       "-DQWEN4_GDN_STATE_BF16=" + std::to_string(state_bf16),
                                       "-DQWEN4_GDN_HAS_INIT=" + std::to_string(has_init),
                                       "-DQWEN4_GDN_USE_STATE_IDX=" + std::to_string(use_state_idx),
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(cube_cores)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/chunk_h.asc",
                                                    std::move(flags), cube_cores);
    });
}

native_jit::Kernel &chunk_o_entry(uint32_t hk, uint32_t hv, uint32_t do_l2norm,
                                  uint32_t cube_cores) {
    static thread_local native_jit::ActualEntries<4> entries;
    const native_jit::ActualEntries<4>::Key key{hk, hv, do_l2norm, cube_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_gdn_co_" + std::to_string(hk) + "_" + std::to_string(hv) + "_" +
                          std::to_string(do_l2norm) + "_" + std::to_string(cube_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_GDN_HK=" + std::to_string(hk),
                                       "-DQWEN4_GDN_HV=" + std::to_string(hv),
                                       "-DQWEN4_GDN_DO_L2NORM=" + std::to_string(do_l2norm),
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(cube_cores)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/chunk_o.asc",
                                                    std::move(flags), cube_cores);
    });
}

native_jit::Kernel &move_inter_entry(uint32_t workers) {
    static thread_local native_jit::ActualEntries<1> entries;
    return entries.get({workers}, [&] {
        std::string tag = "qwen4_gdn_move_inter_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off", "-DQWEN4_GDN_MOVE_INTER=1",
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/state_commit.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &copy_slots_entry(uint32_t workers) {
    static thread_local native_jit::ActualEntries<1> entries;
    return entries.get({workers}, [&] {
        std::string tag = "qwen4_gdn_copy_slots_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off", "-DQWEN4_GDN_COPY_SLOTS=1",
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/state_commit.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &conv_rollback_entry(uint32_t workers) {
    static thread_local native_jit::ActualEntries<1> entries;
    return entries.get({workers}, [&] {
        std::string tag = "qwen4_gdn_conv_rb_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off", "-DQWEN4_GDN_CONV_ROLLBACK=1",
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/state_commit.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &track_mamba_entry(uint32_t workers) {
    static thread_local native_jit::ActualEntries<1> entries;
    return entries.get({workers}, [&] {
        std::string tag = "qwen4_gdn_track_mamba_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off", "-DQWEN4_GDN_TRACK_MAMBA=1",
                                       "-DQWEN4_GDN_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/state_commit.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &commit_track_indices_entry() {
    static thread_local native_jit::ActualEntries<1> entries;
    return entries.get({1u}, [&] {
        std::string tag = "qwen4_gdn_commit_track_idx_1";
        std::vector<std::string> flags{"--cce-auto-sync=off", "-DQWEN4_GDN_COMMIT_TRACK_INDICES=1",
                                       "-DQWEN4_GDN_WORKERS=1"};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_gdn/state_commit.asc",
                                                    std::move(flags), 1u);
    });
}

} // namespace

extern "C" void qwen4_gdn_gated_rmsnorm_launch(void *stream, uint32_t blocks, uint8_t *x,
                                               uint8_t *w, uint8_t *z, uint8_t *out, int64_t rows,
                                               int64_t z_row_stride, uint32_t H, uint32_t G,
                                               uint32_t w_shared, uint32_t act_mode,
                                               uint32_t norm_before, float eps) {
    const uint32_t tile_rows = (G <= 128u) ? 32u : (G <= 256u ? 16u : 8u);
    const uint64_t total_groups = uint64_t(rows) * uint64_t(H / G);
    const uint64_t tiles = (total_groups + tile_rows - 1u) / tile_rows;
    gated_rmsnorm_entry(H, G, w_shared, act_mode, norm_before, blocks)
        .launch_persistent(stream, tiles, x, w, z, out, rows, z_row_stride, eps);
}

extern "C" void qwen4_gdn_causal_conv1d_launch(void *stream, uint32_t blocks, uint8_t *x,
                                               uint8_t *w, uint8_t *bias, uint8_t *conv_states,
                                               uint8_t *qsl, uint8_t *cache_idx, uint8_t *has_init,
                                               uint8_t *out, int64_t bs, int64_t tokens_per_seq,
                                               int64_t x_row_stride, int64_t state_w,
                                               int32_t pad_slot_id, int32_t has_init_flag,
                                               uint32_t C, uint32_t K, uint32_t act_mode,
                                               uint32_t has_bias, uint32_t run_mode) {
    const uint64_t c_tiles = (uint64_t(C) + 127u) / 128u;
    const uint64_t l_mul = (run_mode == 0u && tokens_per_seq > 1) ? uint64_t(tokens_per_seq) : 1u;
    const uint64_t jobs = uint64_t(bs) * c_tiles * l_mul;
    causal_conv1d_entry(C, K, act_mode, has_bias, run_mode, blocks)
        .launch_persistent(stream, jobs, x, w, bias, conv_states, qsl, cache_idx, has_init, out, bs,
                           tokens_per_seq, x_row_stride, state_w, pad_slot_id, has_init_flag);
}

extern "C" void qwen4_gdn_recurrent_launch(void *stream, uint32_t blocks, uint8_t *q_or_mix,
                                           uint8_t *k, uint8_t *v, uint8_t *a, uint8_t *b,
                                           uint8_t *a_log, uint8_t *dt_bias, uint8_t *ssm_states,
                                           uint8_t *cache_idx, uint8_t *inter_state,
                                           uint8_t *inter_idx, uint8_t *out, int64_t bs,
                                           int64_t seq_w, int64_t slot_stride_elems,
                                           int64_t q_row_stride, int64_t a_row_stride,
                                           int64_t b_row_stride, float scale, uint32_t hk,
                                           uint32_t hv, uint32_t dk, uint32_t dv,
                                           uint32_t state_bf16, uint32_t write_inter,
                                           uint32_t use_l2norm, uint32_t dt_bf16, uint32_t ab_bf16,
                                           uint32_t packed_qkv) {
    const uint32_t vblock = ((dv % 64u) == 0u) ? 64u : 32u;
    const bool group_v = (dv == 128u) && (uint64_t(bs) * uint64_t(hv) >= uint64_t(blocks));
    const uint64_t jobs = group_v ? (uint64_t(bs) * uint64_t(hv))
                                  : (uint64_t(bs) * uint64_t(hv) * uint64_t(dv / vblock));
    recurrent_entry(hk, hv, dk, dv, vblock, state_bf16, write_inter, use_l2norm, dt_bf16, ab_bf16,
                    packed_qkv, blocks)
        .launch_persistent(stream, jobs, q_or_mix, k, v, a, b, a_log, dt_bias, ssm_states,
                           cache_idx, inter_state, inter_idx, out, bs, seq_w, slot_stride_elems,
                           q_row_stride, a_row_stride, b_row_stride, scale);
}

extern "C" void qwen4_gdn_chunk_prefill_launch(
    void *stream, uint32_t cube_cores, uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *g_or_a,
    uint8_t *beta_or_b, uint8_t *a_log, uint8_t *dt_bias, uint8_t *init_s, uint8_t *final_s,
    uint8_t *state_idx, uint8_t *h_buf, uint8_t *cu_seqlens, uint8_t *chunk_indices,
    uint8_t *chunk_offsets, uint8_t *out, uint8_t *w_buf, uint8_t *u_buf, uint8_t *ke_buf,
    uint8_t *vnew_buf, uint8_t *gcum_buf, uint8_t *glast_buf, uint8_t *ws_core, int64_t bs,
    int64_t total_chunks, int64_t slot_stride_elems, int64_t a_row_stride, int64_t b_row_stride,
    float scale, uint32_t hk, uint32_t hv, uint32_t fused_gate, uint32_t dt_bf16, uint32_t ab_bf16,
    uint32_t state_bf16, uint32_t has_init, uint32_t use_state_idx, uint32_t do_l2norm) {
    const uint64_t chunk_pairs = (uint64_t(total_chunks) * uint64_t(hv) + 1u) / 2u;
    const uint64_t seq_heads = uint64_t(bs) * uint64_t(hv);

    // Stage 1: Intra-chunk WY prep (NT x HV parallel)
    chunk_intra_entry(hk, hv, fused_gate, dt_bf16, ab_bf16, do_l2norm, cube_cores)
        .launch_persistent(stream, chunk_pairs, k, v, g_or_a, beta_or_b, a_log, dt_bias, cu_seqlens,
                           chunk_indices, w_buf, u_buf, ke_buf, gcum_buf, glast_buf, ws_core,
                           total_chunks, a_row_stride, b_row_stride);
    // Stage 2: Inter-chunk state recurrence (B x HV; reads g_last from gcum_buf[cid, 63] via MTE2)
    chunk_h_entry(hv, state_bf16, has_init, use_state_idx, cube_cores)
        .launch_persistent(stream, seq_heads, w_buf, u_buf, ke_buf, gcum_buf, init_s, final_s,
                           state_idx, h_buf, vnew_buf, cu_seqlens, chunk_offsets, ws_core, bs,
                           slot_stride_elems);
    // Stage 3: Output accumulation (NT x HV parallel)
    chunk_o_entry(hk, hv, do_l2norm, cube_cores)
        .launch_persistent(stream, chunk_pairs, q, k, vnew_buf, h_buf, gcum_buf, cu_seqlens,
                           chunk_indices, out, ws_core, total_chunks, scale);
}

extern "C" void qwen4_gdn_move_inter_launch(
    void *stream, uint32_t blocks, uint8_t *ssm, uint8_t *inter, uint8_t *dst_idx, uint8_t *src_idx,
    uint8_t *step_idx, int64_t num_layers, int64_t num_reqs, int64_t pool_size, int64_t inter_reqs,
    int64_t draft_steps, int64_t state_bytes, int64_t dst_layer_stride_bytes,
    int64_t dst_row_stride_bytes, int64_t src_layer_stride_bytes, int64_t src_req_stride_bytes,
    int64_t src_step_stride_bytes, int32_t dst_is_i64, int32_t src_is_i64, int32_t step_is_i64,
    int32_t has_src_idx) {
    const uint64_t chunks_per_state = (uint64_t(state_bytes) + 65535u) / 65536u;
    const uint64_t jobs = (state_bytes < 32)
                              ? 1u
                              : (uint64_t(num_layers) * uint64_t(num_reqs) * chunks_per_state);
    move_inter_entry(blocks).launch_persistent(
        stream, jobs, ssm, inter, dst_idx, src_idx, step_idx, num_layers, num_reqs, pool_size,
        inter_reqs, draft_steps, state_bytes, dst_layer_stride_bytes, dst_row_stride_bytes,
        src_layer_stride_bytes, src_req_stride_bytes, src_step_stride_bytes, dst_is_i64, src_is_i64,
        step_is_i64, has_src_idx);
}

extern "C" void qwen4_gdn_copy_slots_launch(void *stream, uint32_t blocks, uint8_t *state,
                                            uint8_t *dst_idx, uint8_t *src_idx, uint8_t *step_idx,
                                            int64_t num_layers, int64_t num_reqs, int64_t pool_size,
                                            int64_t state_bytes, int64_t layer_stride_bytes,
                                            int64_t row_stride_bytes, int32_t dst_is_i64,
                                            int32_t src_is_i64, int32_t step_is_i64) {
    const uint64_t chunks_per_state = (uint64_t(state_bytes) + 65535u) / 65536u;
    const uint64_t jobs = (state_bytes < 32)
                              ? 1u
                              : (uint64_t(num_layers) * uint64_t(num_reqs) * chunks_per_state);
    copy_slots_entry(blocks).launch_persistent(stream, jobs, state, dst_idx, src_idx, step_idx,
                                               num_layers, num_reqs, pool_size, state_bytes,
                                               layer_stride_bytes, row_stride_bytes, dst_is_i64,
                                               src_is_i64, step_is_i64);
}

extern "C" void qwen4_gdn_conv_rollback_launch(void *stream, uint32_t blocks, uint8_t *conv_states,
                                               uint8_t *slots, uint8_t *last_steps,
                                               int64_t num_layers, int64_t num_reqs,
                                               int64_t pool_size, int64_t w_ext, int64_t w_state,
                                               int64_t draft_token_num, int64_t row_bytes,
                                               int32_t slot_is_i64, int32_t step_is_i64) {
    const uint64_t jobs = uint64_t(num_layers) * uint64_t(num_reqs);
    conv_rollback_entry(blocks).launch_persistent(stream, jobs, conv_states, slots, last_steps,
                                                  num_layers, num_reqs, pool_size, w_ext, w_state,
                                                  draft_token_num, row_bytes, slot_is_i64,
                                                  step_is_i64);
}

extern "C" void qwen4_gdn_track_mamba_state_launch(
    void *stream, uint32_t blocks, uint8_t *conv, uint8_t *ssm, uint8_t *src_idx, uint8_t *mask,
    uint8_t *dst_idx, int64_t num_layers, int64_t batch_size, int64_t conv_pool_size,
    int64_t ssm_pool_size, int64_t conv_layer_stride_bytes, int64_t conv_row_stride_bytes,
    int64_t conv_bytes, int64_t ssm_layer_stride_bytes, int64_t ssm_row_stride_bytes,
    int64_t ssm_bytes, int32_t src_is_i64, int32_t dst_is_i64, int32_t mask_elem_bytes,
    int32_t check_bounds) {
    const uint64_t conv_chunks = (conv_bytes > 0) ? ((uint64_t(conv_bytes) + 65535u) / 65536u) : 0u;
    const uint64_t ssm_chunks = (ssm_bytes > 0) ? ((uint64_t(ssm_bytes) + 65535u) / 65536u) : 0u;
    const uint64_t chunks = conv_chunks + ssm_chunks;
    const uint64_t jobs = (chunks == 0u) ? 1u : (uint64_t(num_layers) * uint64_t(batch_size) * chunks);
    track_mamba_entry(blocks).launch_persistent(
        stream, jobs, conv, ssm, src_idx, mask, dst_idx, num_layers, batch_size, conv_pool_size,
        ssm_pool_size, conv_layer_stride_bytes, conv_row_stride_bytes, conv_bytes,
        ssm_layer_stride_bytes, ssm_row_stride_bytes, ssm_bytes, src_is_i64, dst_is_i64,
        mask_elem_bytes, check_bounds);
}

extern "C" void qwen4_gdn_commit_track_indices_launch(
    void *stream, uint8_t *accept_index, uint8_t *accept_lens, uint8_t *seq_lens,
    uint8_t *last_correct_out, uint8_t *track_steps_out, int64_t bs, int64_t dtn,
    int64_t accept_stride, int64_t interval, int32_t has_accept_index, int32_t has_track,
    int32_t accept_index_is_i64, int32_t accept_lens_is_i64, int32_t seq_lens_is_i64) {
    commit_track_indices_entry().launch_persistent(
        stream, 1u, accept_index, accept_lens, seq_lens, last_correct_out, track_steps_out, bs, dtn,
        accept_stride, interval, has_accept_index, has_track, accept_index_is_i64,
        accept_lens_is_i64, seq_lens_is_i64);
}
