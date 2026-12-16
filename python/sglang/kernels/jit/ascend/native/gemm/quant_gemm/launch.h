#pragma once
#include <cstdint>
#include <quant_gemm/common/w8a16_storage.h>
#include <quant_gemm/int4_g32_grouped/plan.h>
#include <quant_gemm/mxfp4_grouped/tiling.h>
#include <quant_gemm/w8a16_dense/quantize_params.h>
#include <quant_gemm/w8a16_grouped/tiling.h>

namespace quant_gemm {
void w8a16_dense_launch(void *stream, const w8a16::Arguments &args);
void w8a16_quantize_launch(void *stream, const w8a16::QuantizeSources &sources,
                           int k, int workers, bool fp16);
void w8a16_grouped_launch(const w8a16_grouped::Arguments &args);
void build_grouped_metadata_prepare();
void build_grouped_metadata_launch(void *stream, uintptr_t expert_tokens, uintptr_t metadata,
                                   int experts, int group_list_type, bool is_int64);
void mxfp4_grouped_launch(const quant_gmm::Arguments &args);
void int4_g32_grouped_launch(void *stream, int depth, int width, int workers,
                             const int4_g32_a8::Inputs &inputs, bool bf16);
} // namespace quant_gemm
