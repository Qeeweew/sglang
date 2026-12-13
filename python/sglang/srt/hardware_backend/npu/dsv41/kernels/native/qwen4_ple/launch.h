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

void qwen4_ple_short_conv_decode_fused_launch(void *stream, uint32_t blocks, uint8_t *x,
                                              uint8_t *res, uint8_t *weight, uint8_t *state,
                                              uint8_t *state_idx, uint8_t *track_idx, uint8_t *out,
                                              int64_t batch, uint32_t channels,
                                              uint32_t kernel_size, uint32_t dilation,
                                              bool state_is_f32, bool apply_silu, int64_t flags);

void qwen4_ple_short_conv_verify_fused_launch(
    void *stream, uint32_t blocks, uint8_t *x, uint8_t *res, uint8_t *weight, uint8_t *state,
    uint8_t *state_idx, uint8_t *valid, uint8_t *inter, uint8_t *inter_idx, uint8_t *out,
    int64_t batch, int64_t width, uint32_t channels, uint32_t kernel_size, uint32_t dilation,
    bool state_is_f32, bool inter_is_f32, int64_t state_stride0, int64_t cache_stride0,
    int64_t cache_stride1, int64_t flags);

void qwen4_ple_short_conv_state_launch(void *stream, uint32_t blocks, uint8_t *state,
                                       uint8_t *state_idx, uint8_t *x, uint8_t *conv_in,
                                       int64_t batch, uint32_t channels, uint32_t state_len);

void qwen4_ple_short_conv_varlen_fused_launch(
    void *stream, uint32_t blocks, uint8_t *x, uint8_t *res, uint8_t *weight, uint8_t *state,
    uint8_t *state_idx, uint8_t *qsl, uint8_t *valid, uint8_t *track_idx, uint8_t *track_off,
    uint8_t *out, int64_t num_reqs, uint32_t channels, uint32_t kernel_size, uint32_t dilation,
    bool state_is_f32, bool apply_silu, int64_t flags);

void qwen4_ple_gate_reduce_launch(void *stream, uint32_t blocks, uint8_t *key, uint8_t *query,
                                  uint8_t *value, uint8_t *out, int64_t num_tokens,
                                  int64_t hc_count, uint32_t hidden_size, float inv_sqrt_d);

void qwen4_ple_gate_value_launch(void *stream, uint32_t blocks, uint8_t *gate, uint8_t *value,
                                 uint8_t *out, int64_t num_tokens, int64_t hc_count,
                                 uint32_t hidden_size);

void qwen4_sigmoid_mul_launch(void *stream, uint32_t blocks, uint8_t *attn, uint8_t *gate,
                              uint8_t *out, int64_t num_tokens, int64_t num_heads, int64_t head_dim,
                              int64_t gate_stride_row, int64_t gate_stride_head, bool is_fp16,
                              bool round_sigmoid, uint32_t layout_mode);

void qwen4_shared_gate_linear_launch(void *stream, uint8_t *input, uint8_t *weight, uint8_t *out,
                                     uint32_t rows, uint32_t k);

void qwen4_shared_expert_gate_launch(void *stream, uint32_t workers, uint8_t *x, uint8_t *gate,
                                      uint8_t *out, int64_t rows, int64_t width);

void qwen4_sigmoid_gate_mul_broadcast_launch(void *stream, uint32_t blocks, uint8_t *x,
                                             uint8_t *gate, uint8_t *out, int64_t num_rows,
                                             int64_t hidden_dim, bool is_fp16, uint32_t gate_dtype);
}
