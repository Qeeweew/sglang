#pragma once
#include <cstdint>

extern "C" {
void qwen4_qsa_expand_blocks_launch(void *stream, uint32_t blocks, uint8_t *blk, uint8_t *qpos,
                                    uint8_t *seqlens, uint8_t *out, int64_t rows, uint32_t ratio,
                                    uint32_t token_topk, uint32_t block_topk);

void qwen4_qsa_mqa_packed_launch(void *stream, uint32_t cube_cores, uint8_t *q, uint8_t *k,
                                 uint8_t *row_starts, uint8_t *row_ends, uint8_t *out,
                                 uint8_t *ws, int64_t M, int64_t N, uint32_t Hq, uint32_t D,
                                 float inv_sqrt_d);

void qwen4_qsa_mqa_paged_launch(void *stream, uint32_t cube_cores, uint8_t *q, uint8_t *k_cache,
                                uint8_t *page_table, uint8_t *context_lens, uint8_t *out,
                                uint8_t *ws, int64_t M, int64_t max_pages, int64_t max_model_len,
                                int64_t total_slots, uint32_t Hq, uint32_t D, uint32_t page_size,
                                float inv_sqrt_d);

void qwen4_qsa_sparse_attn_launch(void *stream, uint32_t cube_cores, uint32_t vector_cores,
                                  uint8_t *q, uint8_t *k_cache, uint8_t *v_cache,
                                  uint8_t *token_slots, uint8_t *out, uint8_t *ws, int64_t M,
                                  int64_t H_kv, int64_t S, uint32_t G, uint32_t D,
                                  float softmax_scale);

void qwen4_qsa_fp4_fake_quant_kv_launch(void *stream, uint32_t vector_cores, uint8_t *x,
                                        uint8_t *out, int64_t total_blocks);

void qwen4_qsa_logical_to_physical_launch(void *stream, uint32_t vector_cores,
                                          uint8_t *logical_indices, uint8_t *sequence_ids,
                                          uint8_t *sequence_lengths, uint8_t *row_map,
                                          uint8_t *table, uint8_t *out, int64_t M, int64_t S,
                                          int64_t B, int64_t R, int64_t W);
}
