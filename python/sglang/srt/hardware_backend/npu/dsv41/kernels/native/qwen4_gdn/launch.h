#pragma once
#include <cstdint>

extern "C" {

void qwen4_gdn_gated_rmsnorm_launch(void *stream, uint32_t blocks, uint8_t *x, uint8_t *w,
                                    uint8_t *z, uint8_t *out, int64_t rows, int64_t z_row_stride,
                                    uint32_t H, uint32_t G, uint32_t w_shared, uint32_t act_mode,
                                    uint32_t norm_before, float eps);

void qwen4_gdn_causal_conv1d_launch(void *stream, uint32_t blocks, uint8_t *x, uint8_t *w,
                                    uint8_t *bias, uint8_t *conv_states, uint8_t *qsl,
                                    uint8_t *cache_idx, uint8_t *has_init, uint8_t *out,
                                    int64_t bs, int64_t tokens_per_seq, int64_t x_row_stride,
                                    int64_t state_w, int32_t pad_slot_id, int32_t has_init_flag,
                                    uint32_t C, uint32_t K, uint32_t act_mode, uint32_t has_bias,
                                    uint32_t run_mode);

void qwen4_gdn_recurrent_launch(void *stream, uint32_t blocks, uint8_t *q_or_mix, uint8_t *k,
                                uint8_t *v, uint8_t *a, uint8_t *b, uint8_t *a_log,
                                uint8_t *dt_bias, uint8_t *ssm_states, uint8_t *cache_idx,
                                uint8_t *inter_state, uint8_t *inter_idx, uint8_t *out, int64_t bs,
                                int64_t seq_w, int64_t slot_stride_elems, int64_t q_row_stride,
                                int64_t a_row_stride, int64_t b_row_stride, float scale,
                                uint32_t hk, uint32_t hv, uint32_t dk, uint32_t dv,
                                uint32_t state_bf16, uint32_t write_inter, uint32_t use_l2norm,
                                uint32_t dt_bf16, uint32_t ab_bf16, uint32_t packed_qkv);

void qwen4_gdn_chunk_prefill_launch(
    void *stream, uint32_t cube_cores, uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *g_or_a,
    uint8_t *beta_or_b, uint8_t *a_log, uint8_t *dt_bias, uint8_t *init_s, uint8_t *final_s,
    uint8_t *state_idx, uint8_t *h_buf, uint8_t *cu_seqlens, uint8_t *chunk_indices,
    uint8_t *chunk_offsets, uint8_t *out, uint8_t *w_buf, uint8_t *u_buf, uint8_t *ke_buf,
    uint8_t *vnew_buf, uint8_t *gcum_buf, uint8_t *glast_buf, uint8_t *ws_core, int64_t bs,
    int64_t total_chunks, int64_t slot_stride_elems, int64_t a_row_stride, int64_t b_row_stride,
    float scale, uint32_t hk, uint32_t hv, uint32_t fused_gate, uint32_t dt_bf16, uint32_t ab_bf16,
    uint32_t state_bf16, uint32_t has_init, uint32_t use_state_idx, uint32_t do_l2norm);

void qwen4_gdn_move_inter_launch(void *stream, uint32_t blocks, uint8_t *ssm, uint8_t *inter,
                                 uint8_t *dst_idx, uint8_t *src_idx, uint8_t *step_idx,
                                 int64_t num_layers, int64_t num_reqs, int64_t pool_size,
                                 int64_t inter_reqs, int64_t draft_steps, int64_t state_bytes,
                                 int64_t dst_layer_stride_bytes, int64_t dst_row_stride_bytes,
                                 int64_t src_layer_stride_bytes, int64_t src_req_stride_bytes,
                                 int64_t src_step_stride_bytes, int32_t dst_is_i64,
                                 int32_t src_is_i64, int32_t step_is_i64, int32_t has_src_idx);

void qwen4_gdn_copy_slots_launch(void *stream, uint32_t blocks, uint8_t *state, uint8_t *dst_idx,
                                 uint8_t *src_idx, uint8_t *step_idx, int64_t num_layers,
                                 int64_t num_reqs, int64_t pool_size, int64_t state_bytes,
                                 int64_t layer_stride_bytes, int64_t row_stride_bytes,
                                 int32_t dst_is_i64, int32_t src_is_i64, int32_t step_is_i64);

void qwen4_gdn_conv_rollback_launch(void *stream, uint32_t blocks, uint8_t *conv_states,
                                    uint8_t *slots, uint8_t *last_steps, int64_t num_layers,
                                    int64_t num_reqs, int64_t pool_size, int64_t w_ext,
                                    int64_t w_state, int64_t draft_token_num, int64_t row_bytes,
                                    int32_t slot_is_i64, int32_t step_is_i64);

void qwen4_gdn_track_mamba_state_launch(
    void *stream, uint32_t blocks, uint8_t *conv, uint8_t *ssm, uint8_t *src_idx, uint8_t *mask,
    uint8_t *dst_idx, int64_t num_layers, int64_t batch_size, int64_t conv_pool_size,
    int64_t ssm_pool_size, int64_t conv_layer_stride_bytes, int64_t conv_row_stride_bytes,
    int64_t conv_bytes, int64_t ssm_layer_stride_bytes, int64_t ssm_row_stride_bytes,
    int64_t ssm_bytes, int32_t src_is_i64, int32_t dst_is_i64, int32_t mask_elem_bytes,
    int32_t check_bounds);

void qwen4_gdn_commit_track_indices_launch(
    void *stream, uint8_t *accept_index, uint8_t *accept_lens, uint8_t *seq_lens,
    uint8_t *last_correct_out, uint8_t *track_steps_out, int64_t bs, int64_t dtn,
    int64_t accept_stride, int64_t interval, int32_t has_accept_index, int32_t has_track,
    int32_t accept_index_is_i64, int32_t accept_lens_is_i64, int32_t seq_lens_is_i64);

} // extern "C"
