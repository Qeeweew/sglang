#pragma once
#include <cstdint>

extern "C" {
void qwen4_ple_gather_bf16_launch(void *stream, uint32_t blocks, uint8_t *table, uint8_t *ids,
                                  uint8_t *out, int64_t rows, uint32_t dim, bool id_is_i32,
                                  int64_t vocab_start, int64_t vocab_end);

void qwen4_grouped_gemma_rmsnorm_launch(void *stream, uint32_t blocks, uint8_t *x, uint8_t *weight,
                                        uint8_t *out, int64_t rows, uint32_t hidden,
                                        uint32_t group_size, float eps);

void qwen4_ple_short_conv_launch(void *stream, uint32_t blocks, uint8_t *x, uint8_t *weight,
                                 uint8_t *out, int64_t batch, uint32_t channels, int64_t out_width,
                                 int64_t in_len, uint32_t kernel_size, uint32_t dilation);
}
