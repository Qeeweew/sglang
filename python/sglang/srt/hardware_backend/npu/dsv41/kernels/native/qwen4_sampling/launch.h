#pragma once
#include <cstdint>

extern "C" {
void qwen4_renorm_topk_launch(void *stream, uint32_t workers, uint8_t *weights, uint8_t *out,
                               int64_t rows);

void qwen4_top_p_renorm_probs_launch(void *stream, uint32_t vector_cores, uint8_t *probs,
                                     uint8_t *top_p, uint8_t *out, int64_t M, int64_t V);

void qwen4_sample_from_probs_launch(void *stream, uint32_t vector_cores, uint8_t *probs,
                                    uint8_t *uniform, uint8_t *out_tok, int64_t bs, int64_t V);

void qwen4_lm_head_launch(void *stream, uint32_t cores, uint8_t *x, uint8_t *w, uint8_t *out,
                          uint32_t m, uint32_t n, uint32_t k);
}
