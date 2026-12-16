#include "launch.h"
#include "torch.h"
#include <cmath>

namespace h32_quant {
using namespace native_host;
void run(const at::Tensor &input, const at::Tensor &codes, const at::Tensor &scales,
         bool interleaved, const std::optional<at::Tensor> &count, int64_t hadamard_size) {
    const auto device = input.device();
    TORCH_CHECK_VALUE(input.dim() == 2 && (input.scalar_type() == at::kHalf ||
                                           input.scalar_type() == at::kBFloat16),
                      "expected FP16/BF16 matrix");
    const auto rows = input.size(0), width = input.size(1);
    TORCH_CHECK_VALUE(valid_width(width, interleaved, hadamard_size), "invalid H32/H128 width");
    check(input, input.scalar_type(), device);
    check(codes, at::kChar, device, {rows, width});
    check(scales, at::kFloat, device, {rows});
    if (count)
        check(*count, at::kInt, device, {1});
    disjoint({codes, scales}, {input, count});
    if (!rows)
        return;
    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    for (const auto &tensor : {input, codes, scales})
        record(tensor, stream);
    track(count, stream);
    const uint64_t workers = core_count(device.index());
    const bool bf16 = input.scalar_type() == at::kBFloat16;
    launch(stream.stream(), uint32_t(workers), uint32_t(width), bf16, interleaved, ptr(input),
           ptr(codes), ptr(scales), ptr(count), rows, uint32_t(hadamard_size));
}

void run_swiglu(const at::Tensor &gate_up, const at::Tensor &codes, const at::Tensor &scales,
                double limit, const std::optional<at::Tensor> &count, bool interleaved,
                int64_t hadamard_size) {
    const auto device = gate_up.device();
    TORCH_CHECK_VALUE(gate_up.dim() == 2 && (gate_up.scalar_type() == at::kHalf ||
                                             gate_up.scalar_type() == at::kBFloat16),
                      "expected FP16/BF16 packed gate_up matrix");
    TORCH_CHECK_VALUE(gate_up.size(1) % 2 == 0, "packed gate_up width must be even");
    const auto rows = gate_up.size(0), width = gate_up.size(1) / 2;
    TORCH_CHECK_VALUE(valid_swiglu_width(width, interleaved, hadamard_size),
                      "invalid fused SwiGLU+H32/H128 width");
    TORCH_CHECK_VALUE(!std::isnan(limit), "SwiGLU limit must not be NaN");
    check(gate_up, gate_up.scalar_type(), device);
    check(codes, at::kChar, device, {rows, width});
    check(scales, at::kFloat, device, {rows});
    if (count)
        check(*count, at::kInt, device, {1});
    disjoint({codes, scales}, {gate_up, count});
    if (!rows)
        return;
    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    for (const auto &tensor : {gate_up, codes, scales})
        record(tensor, stream);
    track(count, stream);
    const uint64_t workers = core_count(device.index());
    const bool bf16 = gate_up.scalar_type() == at::kBFloat16;
    launch_swiglu(stream.stream(), uint32_t(workers), uint32_t(width), bf16, interleaved,
                  ptr(gate_up), ptr(codes), ptr(scales), ptr(count), float(limit), rows,
                  uint32_t(hadamard_size));
}

TORCH_LIBRARY_FRAGMENT(sglang_ascend, m) {
    m.def("h32_quant(Tensor input, Tensor(a!) codes, Tensor(b!) scales, bool "
          "interleaved, Tensor? count=None, int hadamard_size=32) -> ()",
          &run);
    m.def("swiglu_h32_quant(Tensor gate_up, Tensor(a!) codes, Tensor(b!) scales, float "
          "limit, Tensor? count=None, bool interleaved=True, int hadamard_size=32) -> ()",
          &run_swiglu);
}
} // namespace h32_quant
