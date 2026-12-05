#pragma once
#include <cstdint>

extern "C" {
void qwen4_hc_combine_norm_launch(void *stream, uint32_t vector_cores, uint8_t *block_output,
                                  uint8_t *hyper_input, uint8_t *hyper_input_normed,
                                  uint8_t *inject_weight, uint8_t *norm_weight,
                                  uint8_t *out_residual, uint8_t *out_normed, int64_t rows,
                                  uint32_t hc_count, uint32_t hidden_size, uint32_t with_norm,
                                  float eps);

void qwen4_hc_combine_norm_1c2v_launch(void *stream, uint32_t cube_cores, uint8_t *block_output,
                                       uint8_t *hyper_input, uint8_t *hyper_input_normed,
                                       uint8_t *inject_weight, uint8_t *norm_weight,
                                       uint8_t *out_residual, uint8_t *out_normed,
                                       uint8_t *workspace, int64_t rows, uint32_t hc_count,
                                       uint32_t hidden_size, uint32_t with_norm, float eps);

void qwen4_hc_mix_silu_div_launch(void *stream, uint32_t vector_cores, uint8_t *down_out,
                                  uint8_t *out, int64_t total_elems, uint32_t hc_count);

void qwen4_hc_mix_epilogue_launch(void *stream, uint32_t vector_cores, uint8_t *up_out,
                                  uint8_t *hyper_input_normed, uint8_t *out, int64_t rows,
                                  uint32_t hc_count, uint32_t hidden_size);

void qwen4_hc_mix_down_silu_launch(void *stream, uint32_t cube_cores, uint8_t *hyper_input_normed,
                                   uint8_t *weight_down, uint8_t *out, uint8_t *workspace,
                                   int64_t rows, uint32_t hc_count, uint32_t hidden_size,
                                   uint32_t lowrank);

void qwen4_hc_mix_up_epilogue_launch(void *stream, uint32_t cube_cores, uint8_t *z,
                                     uint8_t *weight_up, uint8_t *hyper_input_normed, uint8_t *out,
                                     uint8_t *workspace, int64_t rows, uint32_t hc_count,
                                     uint32_t hidden_size, uint32_t lowrank);

void qwen4_hc_mix_up_large_launch(void *stream, uint32_t cube_cores, uint8_t *z, uint8_t *weight_up,
                                  uint8_t *hyper_input_normed, uint8_t *out, uint8_t *workspace,
                                  int64_t rows, uint32_t hc_count, uint32_t hidden_size,
                                  uint32_t lowrank);

void qwen4_hc_mix_fused_launch(void *stream, uint32_t cube_cores, uint8_t *hyper_input_normed,
                               uint8_t *weight_down, uint8_t *weight_up, uint8_t *out,
                               uint8_t *workspace, int64_t rows, uint32_t hc_count,
                               uint32_t hidden_size, uint32_t lowrank);
}
