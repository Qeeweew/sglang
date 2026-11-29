#pragma once
#include <grouped_gemm/int4_g32/plan.h>
#include <grouped_gemm/mxfp4/tiling.h>

namespace grouped_gemm {
void mxfp4_launch(const quant_gmm::Arguments &args);
void int4_g32_launch(void *stream, int depth, int width, int workers,
                     const int4_g32_a8::Inputs &inputs, bool bf16);
} // namespace grouped_gemm
