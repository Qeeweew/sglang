#include "torch.h"
#include "launch.h"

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

} // namespace

TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("qwen4_renorm_topk(Tensor weights) -> Tensor", &qwen4_renorm_topk);
    m.def("qwen4_top_p_renorm_probs(Tensor probs, Tensor top_p, Tensor(a!) out) -> ()",
          &qwen4_top_p_renorm_probs);
    m.def("qwen4_sample_from_probs(Tensor probs, Tensor uniform, Tensor(a!) out_tok) -> ()",
          &qwen4_sample_from_probs);
}
} // namespace native_host
