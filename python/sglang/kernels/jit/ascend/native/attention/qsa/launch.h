#pragma once
#include <cstdint>

extern "C" {
void qwen4_qsa_relative_indices_launch(void *stream, uint32_t workers, uint8_t *values,
                                       uint8_t *indices, uint8_t *lengths, uint8_t *starts,
                                       uint8_t *out, int64_t rows, uint32_t k);

void qwen4_qsa_expand_blocks_launch(void *stream, uint32_t blocks, uint8_t *blk, uint8_t *qpos,
                                    uint8_t *seqlens, uint8_t *out, int64_t rows, uint32_t ratio,
                                    uint32_t token_topk, uint32_t block_topk);

void qwen4_qsa_mqa_packed_launch(void *stream, uint32_t cube_cores, uint8_t *q, uint8_t *k,
                                 uint8_t *row_starts, uint8_t *row_ends, uint8_t *out,
                                 uint8_t *ws, int64_t M, int64_t N, uint32_t Hq, uint32_t D);

void qwen4_qsa_mqa_paged_launch(void *stream, uint32_t cube_cores, uint8_t *q, uint8_t *k_cache,
                                uint8_t *page_table, uint8_t *context_lens, uint8_t *out,
                                uint8_t *ws, int64_t M, int64_t max_pages, int64_t max_model_len,
                                int64_t total_slots, int64_t rows_per_request, uint32_t Hq,
                                uint32_t D, uint32_t page_size);

void qwen4_qsa_mqa_packed_topk_launch(void *stream, uint32_t cube_cores, uint8_t *q, uint8_t *k,
                                      uint8_t *row_starts, uint8_t *row_ends, uint8_t *out,
                                      uint8_t *ws, int64_t M, int64_t N);

void qwen4_qsa_mqa_packed_topk_physical_blocks_launch(
    void *stream, uint32_t cube_cores, uint8_t *q, uint8_t *k, uint8_t *row_starts,
    uint8_t *row_ends, uint8_t *out, uint8_t *ws, uint8_t *qpos, uint8_t *sids, uint8_t *slens,
    uint8_t *row_map, uint8_t *table, int64_t M, int64_t N, int64_t B, int64_t R, int64_t W,
    int64_t page_size);

void qwen4_qsa_mqa_paged_topk_launch(void *stream, uint32_t cube_cores, uint32_t vector_cores,
                                     uint8_t *q, uint8_t *k_cache, uint8_t *page_table,
                                     uint8_t *context_lens, uint8_t *out, uint8_t *ws, int64_t M,
                                     int64_t max_pages, int64_t max_model_len, int64_t total_slots,
                                     int64_t rows_per_request, uint32_t Hq, uint32_t D,
                                     uint32_t page_size, uint32_t topk);

void qwen4_qsa_sparse_attn_launch(void *stream, uint32_t cube_cores, uint32_t vector_cores,
                                  uint8_t *q, uint8_t *k_cache, uint8_t *v_cache,
                                  uint8_t *token_slots, uint8_t *gate, uint8_t *out, uint8_t *ws,
                                  int64_t M, int64_t H_kv, int64_t S, uint32_t G, uint32_t D,
                                  float softmax_scale, int64_t gate_stride_row,
                                  int64_t gate_stride_head, bool block_rows, int64_t num_slots,
                                  bool fp4_kv);

void qwen4_qsa_fp4_store_launch(void *stream, uint32_t workers, uint8_t *k, uint8_t *v,
                                uint8_t *loc, uint8_t *kc, uint8_t *vc, uint8_t *offsets,
                                int64_t rows, int64_t capacity);

void qwen4_qsa_fp4_fake_quant_kv_launch(void *stream, uint32_t vector_cores, uint8_t *x,
                                        uint8_t *out, int64_t total_blocks);

void qwen4_qsa_logical_to_physical_launch(void *stream, uint32_t vector_cores,
                                          uint8_t *logical_indices, uint8_t *sequence_ids,
                                          uint8_t *sequence_lengths, uint8_t *row_map,
                                          uint8_t *table, uint8_t *out, int64_t M, int64_t S,
                                          int64_t B, int64_t R, int64_t W, int64_t page_size);

void qwen4_qsa_expand_blocks_to_physical_launch(void *stream, uint32_t vector_cores, uint8_t *blk,
                                                uint8_t *qpos, uint8_t *sids, uint8_t *seqlens,
                                                uint8_t *rmap, uint8_t *table, uint8_t *out,
                                                int64_t M, int64_t B, int64_t R, int64_t W,
                                                int64_t page_size, uint32_t ratio,
                                                uint32_t token_topk, uint32_t block_topk);

void qwen4_qsa_graph_metadata_launch(
    void *stream, uint32_t vector_cores, uint8_t *seq_lens, uint8_t *req_pool,
    uint8_t *extend_lens, uint8_t *req_to_token, uint8_t *row_seq_lens, uint8_t *row_req_pool,
    uint8_t *row_prefix_lens, uint8_t *compressed_lens, uint8_t *write_locs, uint8_t *page_table,
    uint8_t *logical_positions, uint8_t *state_slots, uint8_t *ring_locs, int64_t bs,
    int64_t num_rows, int64_t num_padding, int64_t extend_len, int64_t seq_offset, int64_t mode,
    int64_t num_req_slots, int64_t row_stride, int64_t max_pages, int64_t ratio, int64_t ring,
    int64_t full_page, uint32_t flags);

void qwen4_qsa_gather_compressed_keys_launch(void *stream, uint32_t vector_cores,
                                             uint8_t *compressed, uint8_t *token_slot_table,
                                             uint8_t *cu_blocks, uint8_t *out,
                                             int64_t total_blocks, int64_t bs,
                                             int64_t table_stride, int64_t cap,
                                             int64_t compress_ratio, int64_t row_bytes);

void qwen4_qsa_index_q_norm_rope_store_launch(
    void *stream, uint32_t vector_cores, uint8_t *qk, uint8_t *positions, uint8_t *cos_sin_cache,
    uint8_t *axis_map, uint8_t *weight, uint8_t *cache_loc, uint8_t *q_out,
    uint8_t *key_state_buffer, uint8_t *rope_position_buffer, int64_t num_tokens,
    int64_t num_q_heads, int64_t q_heads_padded, int64_t rotary_dim, int64_t num_axes,
    int64_t pos_stride, int64_t cap_pos, int64_t num_slots, uint32_t D, uint32_t is_neox,
    uint32_t cs_is_bf16, float eps);

void qwen4_qsa_index_k_compress_store_launch(
    void *stream, uint32_t vector_cores, uint8_t *key_state_buffer, uint8_t *group_locs,
    uint8_t *rope_position_buffer, uint8_t *cos_sin_cache, uint8_t *axis_map, uint8_t *weight,
    uint8_t *write_locs, uint8_t *compressed_k_buffer, int64_t num_groups, int64_t compress_ratio,
    int64_t rotary_dim, int64_t cap_pos, int64_t num_src_slots, int64_t num_dst_slots, uint32_t D,
    uint32_t is_neox, uint32_t cs_is_bf16, float eps);
}
