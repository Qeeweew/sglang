#include "torch.h"
#include "launch.h"
#include "l2_bypass.h"
#include "arch2201.h"

namespace native_host {
namespace {

at::Tensor qwen4_renorm_topk(const at::Tensor &weights) {
    TORCH_CHECK_VALUE(weights.dim() == 2 && weights.size(1) == 8,
                      "expected one FP32 block per TopK row");
    check(weights, at::kBFloat16, weights.device());
    c10_npu::NPUGuard guard(weights.device());
    auto out = at::empty(weights.sizes(), weights.options().dtype(at::kFloat));
    if (!weights.numel()) return out;
    auto stream = c10_npu::getCurrentNPUStream(weights.get_device());
    track(weights, stream);
    qwen4_renorm_topk_launch(stream.stream(), u32(core_count(weights.get_device())),
                             ptr(weights), ptr(out), weights.size(0));
    return out;
}

void qwen4_top_p_renorm_probs(const at::Tensor &probs, const at::Tensor &top_p,
                              const at::Tensor &out) {
    check(probs, at::kFloat, probs.device());
    TORCH_CHECK_VALUE(probs.dim() == 2, "probs must be 2D [M, V]");
    const int64_t M = probs.size(0);
    const int64_t V = probs.size(1);
    check(top_p, at::kFloat, probs.device(), {M});
    check(out, at::kFloat, probs.device(), {M, V});
    disjoint({out}, {probs, top_p});
    if (M == 0 || V == 0)
        return;

    const uint32_t vector_cores = u32(core_count(probs.get_device()));
    c10_npu::NPUGuard guard(probs.device());
    auto stream = c10_npu::getCurrentNPUStream(probs.get_device());
    track(probs, stream);
    track(top_p, stream);
    track(out, stream);

    qwen4_top_p_renorm_probs_launch(stream.stream(), vector_cores, ptr(probs), ptr(top_p),
                                    ptr(out), M, V);
}

void qwen4_sample_from_probs(const at::Tensor &probs, const at::Tensor &uniform,
                             const at::Tensor &out_tok) {
    check(probs, at::kFloat, probs.device());
    TORCH_CHECK_VALUE(probs.dim() == 2, "probs must be 2D [bs, V]");
    const int64_t bs = probs.size(0);
    const int64_t V = probs.size(1);
    check(uniform, at::kFloat, probs.device(), {bs});
    check(out_tok, at::kInt, probs.device(), {bs});
    disjoint({out_tok}, {probs, uniform});
    if (bs == 0 || V == 0)
        return;

    const uint32_t vector_cores = u32(core_count(probs.get_device()));
    c10_npu::NPUGuard guard(probs.device());
    auto stream = c10_npu::getCurrentNPUStream(probs.get_device());
    track(probs, stream);
    track(uniform, stream);
    track(out_tok, stream);

    qwen4_sample_from_probs_launch(stream.stream(), vector_cores, ptr(probs), ptr(uniform),
                                   ptr(out_tok), bs, V);
}

void qwen4_lm_head(const at::Tensor &x, const at::Tensor &weight, const at::Tensor &out) {
    check(x, at::kBFloat16, x.device());
    TORCH_CHECK_VALUE(x.dim() == 2 && weight.dim() == 2, "lm_head expects matrices");
    const auto m = x.size(0), k = x.size(1), n = weight.size(0);
    TORCH_CHECK_VALUE(m <= 64 && k > 0 && k <= 2048 && k % 512 == 0 && n > 0 && n <= INT32_MAX &&
                          n % 16 == 0,
                      "unsupported lm_head shape");
    check(weight, at::kBFloat16, x.device(), {n, k});
    check(out, at::kBFloat16, x.device(), {m, n});
    disjoint({out}, {x, weight});
    if (m == 0)
        return;
    c10_npu::NPUGuard guard(x.device());
    const auto dev = x.get_device();
    auto stream = c10_npu::getCurrentNPUStream(dev);
    track(x, stream);
    track(weight, stream);
    track(out, stream);
    const uint64_t alias = n * k * 2 >= arch2201::kOutputBypassBytes ? l2_bypass_alias(dev) : 0u;
    auto w = reinterpret_cast<uint8_t *>(reinterpret_cast<uintptr_t>(ptr(weight)) + alias);
    qwen4_lm_head_launch(stream.stream(), u32(core_count(dev, true)), ptr(x), w, ptr(out), u32(m),
                         u32(n), u32(k));
}

} // namespace

TORCH_LIBRARY_FRAGMENT(sglang_ascend, m) {
    m.def("qwen4_renorm_topk(Tensor weights) -> Tensor", &qwen4_renorm_topk);
    m.def("qwen4_top_p_renorm_probs(Tensor probs, Tensor top_p, Tensor(a!) out) -> ()",
          &qwen4_top_p_renorm_probs);
    m.def("qwen4_sample_from_probs(Tensor probs, Tensor uniform, Tensor(a!) out_tok) -> ()",
          &qwen4_sample_from_probs);
    m.def("qwen4_lm_head(Tensor x, Tensor weight, Tensor(a!) out) -> ()", &qwen4_lm_head);
}
} // namespace native_host
