#include "torch.h"
#include "launch.h"
#include "jit.h"

namespace native_host {
namespace {

void qwen4_ple_gather_bf16(const at::Tensor &table, const at::Tensor &ids, const at::Tensor &out,
                           int64_t vocab_start, int64_t vocab_end) {
    TORCH_CHECK_VALUE(ids.device().type() == c10::DeviceType::PrivateUse1 && ids.is_contiguous() &&
                          (ids.scalar_type() == at::kLong || ids.scalar_type() == at::kInt),
                      "ids must be contiguous int64 or int32 NPU tensor");
    TORCH_CHECK_VALUE(table.dim() == 2 && table.size(0) > 0 && table.size(1) > 0 &&
                          table.scalar_type() == at::kBFloat16 && table.is_contiguous(),
                      "table must be contiguous bfloat16 [vocab, dim]");
    TORCH_CHECK_VALUE(table.device().is_cpu() || table.device() == ids.device(),
                      "PLE table belongs to another NPU");
    TORCH_CHECK_VALUE(vocab_end >= vocab_start && (vocab_end - vocab_start) <= table.size(0),
                      "invalid vocab_start/vocab_end range for PLE table");

    auto shape = ids.sizes().vec();
    shape.push_back(table.size(1));
    check(out, at::kBFloat16, ids.device(), shape);
    disjoint({out}, {ids, table});
    if (!ids.numel())
        return;

    const int64_t rows = ids.numel();
    const uint32_t dim = u32(table.size(1));
    const bool id_is_i32 = ids.scalar_type() == at::kInt;
    const uint32_t blocks = u32(core_count(ids.get_device()));

    c10_npu::NPUGuard guard(ids.device());
    auto stream = c10_npu::getCurrentNPUStream(ids.get_device());
    track(ids, stream);
    track(out, stream);
    if (!table.device().is_cpu())
        track(table, stream);

    qwen4_ple_gather_bf16_launch(stream.stream(), blocks, mapped(table), ptr(ids), ptr(out), rows,
                                 dim, id_is_i32, vocab_start, vocab_end);
}

void qwen4_grouped_gemma_rmsnorm(const at::Tensor &x, const at::Tensor &weight,
                                 const at::Tensor &out, int64_t group_size, double eps) {
    check(x, at::kBFloat16, x.device());
    TORCH_CHECK_VALUE(x.dim() == 2, "x must be 2D [M, H]");
    const int64_t rows = x.size(0);
    const int64_t hidden = x.size(1);
    TORCH_CHECK_VALUE(hidden > 0 && group_size > 0 && (hidden % group_size) == 0,
                      "hidden must be a positive multiple of group_size");
    check(weight, at::kBFloat16, x.device(), {hidden});
    check(out, at::kBFloat16, x.device(), {rows, hidden});
    disjoint({out}, {x, weight});
    if (rows == 0)
        return;

    const uint32_t blocks = u32(core_count(x.get_device()));
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(weight, stream);
    track(out, stream);

    qwen4_grouped_gemma_rmsnorm_launch(stream.stream(), blocks, ptr(x), ptr(weight), ptr(out), rows,
                                       u32(hidden), u32(group_size), f32(eps));
}

void qwen4_ple_short_conv(const at::Tensor &conv_input, const at::Tensor &weight,
                          const at::Tensor &out, int64_t dilation) {
    check(conv_input, at::kBFloat16, conv_input.device());
    TORCH_CHECK_VALUE(conv_input.dim() == 3, "conv_input must be 3D [B, C, L_in]");
    const int64_t B = conv_input.size(0);
    const int64_t C = conv_input.size(1);
    const int64_t L_in = conv_input.size(2);
    TORCH_CHECK_VALUE(weight.dim() == 2 || weight.dim() == 3, "weight must be [C, 1, K] or [C, K]");
    const int64_t K = weight.size(weight.dim() - 1);
    TORCH_CHECK_VALUE(weight.size(0) == C && K >= 1 && K <= 8 && dilation >= 1 && dilation <= 8,
                      "invalid short_conv weight/dilation");
    at::Tensor w_flat = weight.dim() == 3 ? weight.reshape({C, K}) : weight;
    check(w_flat, at::kBFloat16, conv_input.device(), {C, K});
    const int64_t state_len = (K - 1) * dilation;
    const int64_t W = L_in - state_len;
    TORCH_CHECK_VALUE(W >= 0, "conv_input too short for kernel_size and dilation");
    if (out.dim() == 2) {
        TORCH_CHECK_VALUE(W == 1, "2D output requires W == 1");
        check(out, at::kBFloat16, conv_input.device(), {B, C});
    } else {
        check(out, at::kBFloat16, conv_input.device(), {B, W, C});
    }
    disjoint({out}, {conv_input, w_flat});
    if (B == 0 || W == 0 || C == 0)
        return;

    const uint32_t blocks = u32(core_count(conv_input.get_device()));
    c10_npu::NPUGuard guard(conv_input.device());
    auto stream = c10_npu::getCurrentNPUStream(conv_input.get_device());
    track(conv_input, stream);
    track(w_flat, stream);
    track(out, stream);

    qwen4_ple_short_conv_launch(stream.stream(), blocks, ptr(conv_input), ptr(w_flat), ptr(out), B,
                                u32(C), W, L_in, u32(K), u32(dilation));
}

} // namespace

TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("qwen4_ple_gather_bf16(Tensor table, Tensor ids, Tensor(a!) out, int vocab_start, int "
          "vocab_end) -> ()",
          &qwen4_ple_gather_bf16);
    m.def("prepare_qwen4_ple_gather_bf16(Tensor table, Tensor ids, Tensor out, int vocab_start, "
          "int vocab_end) -> ()",
          [](const at::Tensor &table, const at::Tensor &ids, const at::Tensor &out,
             int64_t vocab_start, int64_t vocab_end) {
              native_jit::PrepareOnlyScope prepare;
              qwen4_ple_gather_bf16(table, ids, out, vocab_start, vocab_end);
          });
    m.def("qwen4_grouped_gemma_rmsnorm(Tensor x, Tensor weight, Tensor(a!) out, int group_size, "
          "float eps) -> ()",
          &qwen4_grouped_gemma_rmsnorm);
    m.def("qwen4_ple_short_conv(Tensor conv_input, Tensor weight, Tensor(a!) out, int dilation) -> "
          "()",
          &qwen4_ple_short_conv);
}
} // namespace native_host
