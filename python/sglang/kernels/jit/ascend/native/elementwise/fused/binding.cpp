#include "torch.h"
#include "launch.h"
#include "layout.h"
#include "jit.h"
namespace native_host {
namespace {
void check_row_strided_bf16(const at::Tensor &input, const at::Device &device) {
    TORCH_CHECK_VALUE(input.device() == device && device.type() == c10::DeviceType::PrivateUse1 &&
                          input.dim() == 2 && input.scalar_type() == at::kBFloat16 &&
                          input.stride(1) == 1 && input.stride(0) >= input.size(1),
                      "expected row-strided BF16 NPU matrix");
    const auto format = at_npu::native::get_npu_format(input);
    TORCH_CHECK_VALUE(format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW, "expected ND input");
}
int64_t check_cache_bf16(const at::Tensor &cache, const at::Device &device, int64_t width) {
    check(cache, at::kBFloat16, device);
    TORCH_CHECK_VALUE((cache.dim() == 2 || cache.dim() == 3) && cache.size(-1) == width,
                      "expected 2D/3D contiguous BF16 cache matching width");
    return cache.numel() / width;
}
std::tuple<at::Tensor, at::Tensor> split_rms_norm(const at::Tensor &input, const at::Tensor &first,
                                                  const at::Tensor &second, double first_eps,
                                                  double second_eps) {
    const auto device = input.device();
    check_row_strided_bf16(input, device);
    for (const auto &weight : {first, second}) {
        check(weight, at::kBFloat16, device);
        TORCH_CHECK_VALUE(weight.dim() == 1 && weight.numel() > 0 &&
                              weight.numel() <= elementwise::kReductionPanelElements &&
                              weight.numel() % elementwise::kFp32VectorElements == 0,
                          "expected RMSNorm weight covering complete vector repeats");
    }
    TORCH_CHECK_VALUE(
        first.numel() + second.numel() == input.size(1) &&
            elementwise::split_chunk_rows(u32(first.numel()), u32(second.numel()), false) > 0 &&
            std::isfinite(first_eps) && first_eps > 0 && std::isfinite(second_eps) &&
            second_eps > 0,
        "invalid split/epsilons");
    c10_npu::NPUGuard guard(device);
    const auto rows = input.size(0);
    auto first_out = at::empty({rows, first.numel()}, input.options());
    auto second_out = at::empty({rows, second.numel()}, input.options());
    if (rows || native_jit::preparing_only()) {
        auto stream = c10_npu::getCurrentNPUStream(input.get_device());
        for (const auto &tensor : {input, first, second, first_out, second_out})
            record(tensor, stream);
        split_rms_norm_launch(stream.stream(), u32(core_count(input.get_device())), ptr(input),
                              ptr(first), ptr(second), ptr(first_out), ptr(second_out),
                              u32(first.numel()), u32(second.numel()), f32(first_eps),
                              f32(second_eps), rows, input.stride(0));
    }
    return {first_out, second_out};
}
void launch_kv_rope_store(const at::Tensor &input, const std::optional<at::Tensor> &first_weight,
                          const at::Tensor &second_weight, const at::Tensor &cos,
                          const at::Tensor &sin, const at::Tensor &rope_tables, double first_eps,
                          double second_eps, const std::optional<at::Tensor> &first_out,
                          const std::optional<at::Tensor> &kv_out,
                          const std::optional<at::Tensor> &kv_cache,
                          const std::optional<at::Tensor> &swa_slots,
                          const std::optional<at::Tensor> &ring_cache,
                          const std::optional<at::Tensor> &commit_dst) {
    const auto device = input.device();
    check_row_strided_bf16(input, device);
    const int64_t w1 = first_weight ? first_weight->numel() : 0;
    const int64_t w2 = second_weight.numel();
    if (first_weight) {
        check(*first_weight, at::kBFloat16, device);
        TORCH_CHECK_VALUE(first_weight->dim() == 1 && w1 > 0 &&
                              w1 <= elementwise::kReductionPanelElements &&
                              w1 % elementwise::kFp32VectorElements == 0,
                          "invalid first RMSNorm weight");
        TORCH_CHECK_VALUE(std::isfinite(first_eps) && first_eps > 0, "invalid first epsilon");
    }
    check(second_weight, at::kBFloat16, device);
    TORCH_CHECK_VALUE(second_weight.dim() == 1 && w2 >= elementwise::kRotaryDim &&
                          w2 <= elementwise::kReductionPanelElements &&
                          w2 % elementwise::kFp32VectorElements == 0,
                      "invalid KV RMSNorm weight");
    TORCH_CHECK_VALUE(w1 + w2 == input.size(1) &&
                          elementwise::split_chunk_rows(u32(w1), u32(w2), true) > 0 &&
                          std::isfinite(second_eps) && second_eps > 0,
                      "invalid fused KV norm geometry/epsilon");
    const auto rows = input.size(0);
    check(cos, at::kFloat, device, {rows, elementwise::kRotaryHalf});
    check(sin, at::kFloat, device, {rows, elementwise::kRotaryHalf});
    check(rope_tables, at::kInt, device, {3 * elementwise::kRotaryDim});
    TORCH_CHECK_VALUE(bool(kv_cache) == bool(swa_slots), "kv_cache requires swa_slots");
    TORCH_CHECK_VALUE(bool(ring_cache) == bool(commit_dst), "ring_cache requires commit_dst");
    if (kv_out)
        check(*kv_out, at::kBFloat16, device, {rows, w2});
    int64_t kv_cap = 0, ring_cap = 0;
    if (kv_cache) {
        kv_cap = check_cache_bf16(*kv_cache, device, w2);
        check(*swa_slots, at::kLong, device, {rows});
    }
    if (ring_cache) {
        ring_cap = check_cache_bf16(*ring_cache, device, w2);
        check(*commit_dst, at::kInt, device, {rows});
    }
    disjoint({first_out, kv_out, kv_cache, ring_cache},
             {input, first_weight, second_weight, cos, sin, rope_tables, swa_slots, commit_dst});
    if (!rows && !native_jit::preparing_only())
        return;
    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(input.get_device());
    track(input, stream);
    track(first_weight, stream);
    track(second_weight, stream);
    track(cos, stream);
    track(sin, stream);
    track(rope_tables, stream);
    track(first_out, stream);
    track(kv_out, stream);
    track(kv_cache, stream);
    track(swa_slots, stream);
    track(ring_cache, stream);
    track(commit_dst, stream);
    elementwise::WholeRowArgs args{};
    args.input = reinterpret_cast<uint64_t>(ptr(input));
    args.first_weight = reinterpret_cast<uint64_t>(ptr(first_weight));
    args.second_weight = reinterpret_cast<uint64_t>(ptr(second_weight));
    args.cosine = reinterpret_cast<uint64_t>(ptr(cos));
    args.sine = reinterpret_cast<uint64_t>(ptr(sin));
    args.rope_tables = reinterpret_cast<uint64_t>(ptr(rope_tables));
    args.first_out = reinterpret_cast<uint64_t>(ptr(first_out));
    args.second_out = reinterpret_cast<uint64_t>(ptr(kv_out));
    args.kv_cache = reinterpret_cast<uint64_t>(ptr(kv_cache));
    args.swa_slots = reinterpret_cast<uint64_t>(ptr(swa_slots));
    args.ring_cache = reinterpret_cast<uint64_t>(ptr(ring_cache));
    args.commit_dst = reinterpret_cast<uint64_t>(ptr(commit_dst));
    args.rows = rows;
    args.stride = input.stride(0);
    args.kv_cache_cap = kv_cap;
    args.ring_cache_cap = ring_cap;
    args.first_eps = f32(first_eps);
    args.second_eps = f32(second_eps);
    whole_row_rms_launch(stream.stream(), u32(core_count(input.get_device())), u32(w1), u32(w2),
                         true, args);
}
at::Tensor split_rms_norm_kv_rope_store(const at::Tensor &input, const at::Tensor &first_weight,
                                        const at::Tensor &second_weight, const at::Tensor &cos,
                                        const at::Tensor &sin, const at::Tensor &rope_tables,
                                        double first_eps, double second_eps,
                                        const std::optional<at::Tensor> &kv_out,
                                        const std::optional<at::Tensor> &kv_cache,
                                        const std::optional<at::Tensor> &swa_slots,
                                        const std::optional<at::Tensor> &ring_cache,
                                        const std::optional<at::Tensor> &commit_dst) {
    c10_npu::NPUGuard guard(input.device());
    auto first_out = at::empty({input.size(0), first_weight.numel()}, input.options());
    launch_kv_rope_store(input, first_weight, second_weight, cos, sin, rope_tables, first_eps,
                         second_eps, first_out, kv_out, kv_cache, swa_slots, ring_cache,
                         commit_dst);
    return first_out;
}
void rms_norm_kv_rope_store(const at::Tensor &input, const at::Tensor &weight,
                            const at::Tensor &cos, const at::Tensor &sin,
                            const at::Tensor &rope_tables, double eps,
                            const std::optional<at::Tensor> &kv_out,
                            const std::optional<at::Tensor> &kv_cache,
                            const std::optional<at::Tensor> &swa_slots,
                            const std::optional<at::Tensor> &ring_cache,
                            const std::optional<at::Tensor> &commit_dst) {
    launch_kv_rope_store(input, std::nullopt, weight, cos, sin, rope_tables, eps, eps, std::nullopt,
                         kv_out, kv_cache, swa_slots, ring_cache, commit_dst);
}
void dual_scatter_bf16(const at::Tensor &values, const at::Tensor &swa_slots,
                       const at::Tensor &kv_cache, const std::optional<at::Tensor> &commit_dst,
                       const std::optional<at::Tensor> &ring_cache) {
    const auto device = values.device();
    check(values, at::kBFloat16, device);
    TORCH_CHECK_VALUE((values.dim() == 2 || (values.dim() == 3 && values.size(1) == 1)) &&
                          values.size(-1) > 0 && values.size(-1) % 16 == 0 &&
                          elementwise::dual_scatter_chunk_rows(u32(values.size(-1))) > 0,
                      "invalid dual_scatter_bf16 values");
    const auto rows = values.size(0);
    const auto width = values.size(-1);
    check(swa_slots, at::kLong, device, {rows});
    const int64_t kv_cap = check_cache_bf16(kv_cache, device, width);
    TORCH_CHECK_VALUE(bool(commit_dst) == bool(ring_cache), "ring_cache requires commit_dst");
    int64_t ring_cap = 0;
    if (ring_cache) {
        ring_cap = check_cache_bf16(*ring_cache, device, width);
        check(*commit_dst, at::kInt, device, {rows});
    }
    disjoint({kv_cache, ring_cache}, {values, swa_slots, commit_dst});
    if (!rows && !native_jit::preparing_only())
        return;
    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(values.get_device());
    track(values, stream);
    track(swa_slots, stream);
    track(kv_cache, stream);
    track(commit_dst, stream);
    track(ring_cache, stream);
    elementwise::DualScatterArgs args{};
    args.values = reinterpret_cast<uint64_t>(ptr(values));
    args.swa_slots = reinterpret_cast<uint64_t>(ptr(swa_slots));
    args.kv_cache = reinterpret_cast<uint64_t>(ptr(kv_cache));
    args.commit_dst = reinterpret_cast<uint64_t>(ptr(commit_dst));
    args.ring_cache = reinterpret_cast<uint64_t>(ptr(ring_cache));
    args.rows = rows;
    args.kv_cache_cap = kv_cap;
    args.ring_cache_cap = ring_cap;
    dual_scatter_bf16_launch(stream.stream(), u32(core_count(values.get_device())), u32(width),
                             args);
}
void rms_norm(const at::Tensor &x, const at::Tensor &weight, const at::Tensor &out, double eps) {
    auto device = x.device();
    check(x, at::kBFloat16, device);
    TORCH_CHECK_VALUE(x.dim() == 2 && x.size(1) > 0 &&
                          x.size(1) <= 2 * elementwise::kReductionPanelElements &&
                          x.size(1) % elementwise::kFp32VectorElements == 0 &&
                          (x.size(1) <= elementwise::kReductionPanelElements ||
                           x.size(1) % (2 * elementwise::kFp32VectorElements) == 0) &&
                          elementwise::RmsLayout(x.size(1)).bytes <= arch2201::kUbBytes &&
                          std::isfinite(eps) && eps > 0,
                      "invalid RMSNorm geometry/epsilon");
    check(weight, at::kBFloat16, device, {x.size(1)});
    check(out, at::kBFloat16, device, x.sizes());
    disjoint({out}, {x, weight});
    if (!x.size(0))
        return;
    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(weight, stream);
    track(out, stream);
    dsv41_rms_norm_launch(stream.stream(), u32(core_count(x.get_device())), ptr(x), ptr(weight),
                          ptr(out), x.size(0), u32(x.size(1)), f32(eps));
}
void swiglu(const at::Tensor &gate, const at::Tensor &up, const std::optional<at::Tensor> &count,
            const at::Tensor &out, double limit, bool packed) {
    auto device = gate.device();
    auto type = gate.scalar_type();
    check(gate, type, device);
    TORCH_CHECK_VALUE(type == at::kBFloat16 || type == at::kHalf, "SwiGLU requires BF16/FP16");
    TORCH_CHECK_VALUE(gate.dim() == 2 && gate.size(1) % (packed ? 64 : 32) == 0 &&
                          gate.size(1) > 0 && std::isfinite(limit) && limit > 0,
                      "invalid SwiGLU geometry/clamp");
    int64_t d = gate.size(1) / (packed ? 2 : 1);
    TORCH_CHECK_VALUE(
        d <= int64_t((arch2201::kUbBytes - elementwise::kFp32VectorElements * sizeof(float)) /
                     (3 * elementwise::kSlots * sizeof(uint16_t) + 4 * sizeof(float))) &&
            elementwise::SwiGluLayout(elementwise::align_elements(u32(d))).bytes <=
                arch2201::kUbBytes,
        "SwiGLU row exceeds arch22 UB capacity");
    check(up, type, device, gate.sizes());
    const auto rows = gate.size(0);
    check(out, type, device, {rows, d});
    if (count)
        check(*count, at::kInt, device, {1});
    disjoint({out}, {gate, up, count});
    if (!rows)
        return;
    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(gate.get_device());
    track(gate, stream);
    track(up, stream);
    track(count, stream);
    track(out, stream);
    dsv41_swiglu_launch(stream.stream(), u32(core_count(gate.get_device())), ptr(gate), ptr(up),
                        ptr(count), ptr(out), rows, u32(d), f32(limit), packed,
                        type == at::kHalf);
}
} // namespace
TORCH_LIBRARY_FRAGMENT(sglang_ascend, m) {
    m.def("split_rms_norm(Tensor input, Tensor first_weight, Tensor second_weight, float first_eps, "
          "float second_eps) -> (Tensor, Tensor)",
          &split_rms_norm);
    m.def("prepare_split_rms_norm(Tensor input, Tensor first_weight, Tensor second_weight, float "
          "first_eps, float second_eps) -> ()",
          [](const at::Tensor &input, const at::Tensor &first, const at::Tensor &second,
             double first_eps, double second_eps) {
              native_jit::PrepareOnlyScope prepare;
              split_rms_norm(input, first, second, first_eps, second_eps);
          });
    m.def("split_rms_norm_kv_rope_store(Tensor input, Tensor first_weight, Tensor second_weight, "
          "Tensor cos, Tensor sin, Tensor rope_tables, float first_eps, float second_eps, "
          "Tensor(a!)? kv_out=None, Tensor(b!)? kv_cache=None, Tensor? swa_slots=None, "
          "Tensor(c!)? ring_cache=None, Tensor? commit_dst=None) -> Tensor",
          &split_rms_norm_kv_rope_store);
    m.def("prepare_split_rms_norm_kv_rope_store(Tensor input, Tensor first_weight, Tensor "
          "second_weight, Tensor cos, Tensor sin, Tensor rope_tables, float first_eps, float "
          "second_eps, Tensor(a!)? kv_out=None, Tensor(b!)? kv_cache=None, Tensor? swa_slots=None, "
          "Tensor(c!)? ring_cache=None, Tensor? commit_dst=None) -> ()",
          [](const at::Tensor &input, const at::Tensor &first_weight,
             const at::Tensor &second_weight, const at::Tensor &cos, const at::Tensor &sin,
             const at::Tensor &rope_tables, double first_eps, double second_eps,
             const std::optional<at::Tensor> &kv_out, const std::optional<at::Tensor> &kv_cache,
             const std::optional<at::Tensor> &swa_slots,
             const std::optional<at::Tensor> &ring_cache,
             const std::optional<at::Tensor> &commit_dst) {
              native_jit::PrepareOnlyScope prepare;
              split_rms_norm_kv_rope_store(input, first_weight, second_weight, cos, sin,
                                           rope_tables, first_eps, second_eps, kv_out, kv_cache,
                                           swa_slots, ring_cache, commit_dst);
          });
    m.def("rms_norm_kv_rope_store(Tensor input, Tensor weight, Tensor cos, Tensor sin, Tensor "
          "rope_tables, float eps, Tensor(a!)? kv_out=None, Tensor(b!)? kv_cache=None, Tensor? "
          "swa_slots=None, Tensor(c!)? ring_cache=None, Tensor? commit_dst=None) -> ()",
          &rms_norm_kv_rope_store);
    m.def("prepare_rms_norm_kv_rope_store(Tensor input, Tensor weight, Tensor cos, Tensor sin, "
          "Tensor rope_tables, float eps, Tensor(a!)? kv_out=None, Tensor(b!)? kv_cache=None, "
          "Tensor? swa_slots=None, Tensor(c!)? ring_cache=None, Tensor? commit_dst=None) -> ()",
          [](const at::Tensor &input, const at::Tensor &weight, const at::Tensor &cos,
             const at::Tensor &sin, const at::Tensor &rope_tables, double eps,
             const std::optional<at::Tensor> &kv_out, const std::optional<at::Tensor> &kv_cache,
             const std::optional<at::Tensor> &swa_slots,
             const std::optional<at::Tensor> &ring_cache,
             const std::optional<at::Tensor> &commit_dst) {
              native_jit::PrepareOnlyScope prepare;
              rms_norm_kv_rope_store(input, weight, cos, sin, rope_tables, eps, kv_out, kv_cache,
                                     swa_slots, ring_cache, commit_dst);
          });
    m.def("dual_scatter_bf16(Tensor values, Tensor swa_slots, Tensor(a!) kv_cache, Tensor? "
          "commit_dst=None, Tensor(b!)? ring_cache=None) -> ()",
          &dual_scatter_bf16);
    m.def("prepare_dual_scatter_bf16(Tensor values, Tensor swa_slots, Tensor(a!) kv_cache, "
          "Tensor? commit_dst=None, Tensor(b!)? ring_cache=None) -> ()",
          [](const at::Tensor &values, const at::Tensor &swa_slots, const at::Tensor &kv_cache,
             const std::optional<at::Tensor> &commit_dst,
             const std::optional<at::Tensor> &ring_cache) {
              native_jit::PrepareOnlyScope prepare;
              dual_scatter_bf16(values, swa_slots, kv_cache, commit_dst, ring_cache);
          });
    m.def("rms_norm(Tensor x, Tensor weight, Tensor(a!) out, float epsilon) -> ()", &rms_norm);
    m.def("swiglu(Tensor gate, Tensor up, Tensor? count, Tensor(a!) out, float limit, bool packed) "
          "-> ()",
          &swiglu);
    m.def("prepare_rms_norm(Tensor x, Tensor weight, Tensor out, float epsilon) -> ()",
          [](const at::Tensor &x, const at::Tensor &weight, const at::Tensor &out, double eps) {
              native_jit::PrepareOnlyScope prepare;
              rms_norm(x, weight, out, eps);
          });
    m.def("prepare_swiglu(Tensor gate, Tensor up, Tensor? count, Tensor out, float limit, bool "
          "packed) -> ()",
          [](const at::Tensor &gate, const at::Tensor &up, const std::optional<at::Tensor> &count,
             const at::Tensor &out, double limit, bool packed) {
              native_jit::PrepareOnlyScope prepare;
              swiglu(gate, up, count, out, limit, packed);
          });
}
} // namespace native_host
