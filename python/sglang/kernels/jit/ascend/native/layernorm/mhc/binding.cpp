#include "launch.h"
#include "stats_resident.h"
#include "torch.h"
#include "jit.h"
#include "l2_bypass.h"
#include "workspace.h"
namespace native_host {
namespace {
using namespace mhc;
struct Shape {
    int64_t rows;
    uint32_t branches, width;
};
Shape residual(const at::Tensor &r) {
    check(r, at::kBFloat16, r.device());
    TORCH_CHECK_VALUE(r.dim() == 3, "residual requires BF16 [rows,branches,width]");
    const uint32_t b = u32(r.size(1)), h = u32(r.size(2));
    TORCH_CHECK_VALUE(b > 0 && b <= kBranchCapacity && h > 0 && h % (2 * kRepeatFloats) == 0 &&
                          h <= 2 * kRepeatFloats * kRepeatFloats,
                      "mHC branches must fit one FP32 block; width must be positive,128-aligned "
                      "and <=8192 (two r64 reduction panels)");
    TORCH_CHECK_VALUE(CombineLayout(b, h, kRepeatFloats).bytes <= arch2201::kUbBytes &&
                          PostLayout(b, kRepeatFloats).bytes <= arch2201::kUbBytes,
                      "mHC state does not fit arch2201 UB");
    return {r.size(0), b, h};
}
StateParams state(const Shape &s, uint32_t tile) {
    return {uint64_t(s.rows), s.width, s.branches, tile, (s.width + tile - 1) / tile, 0, 0};
}
void stats(const at::Tensor &r, const at::Tensor &fn, const at::Tensor &scale,
           const at::Tensor &base, const at::Tensor &pre, const at::Tensor &post,
           const at::Tensor &comb, double epsilon) {
    const auto s = residual(r);
    TORCH_CHECK_VALUE(s.branches == kMegaBranches && s.width == kMegaWidth,
                      "mhc_stats requires B=4, H=5120");
    auto device = r.device();
    check(fn, at::kFloat, device, {kMegaProjCols, kMegaInputWidth});
    check(scale, at::kFloat, device, {3});
    check(base, at::kFloat, device, {kMegaProjCols});
    check(pre, at::kFloat, device, {s.rows, s.branches});
    check(post, at::kFloat, device, {s.rows, s.branches});
    check(comb, at::kFloat, device, {s.rows, s.branches, s.branches});
    TORCH_CHECK_VALUE(std::isfinite(epsilon) && epsilon > 0,
                      "mHC epsilon must be positive and finite");
    disjoint({pre, post, comb}, {r, fn, scale, base});
    if (!s.rows)
        return;
    const int dev_idx = r.get_device();
    const auto plan =
        mega_plan(uint64_t(s.rows), u32(core_count(dev_idx, true)), u32(core_count(dev_idx)),
                  f32(epsilon));
    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(dev_idx);
    const auto acl_stream = stream.stream();
    const LaunchWorkspace ws(std::nullopt, resident::workspace_bytes(plan), acl_stream);
    for (auto &t : {r, fn, scale, base, pre, post, comb})
        track(t, stream);
    const uint64_t r_bytes = uint64_t(s.rows) * kMegaInputWidth * kBf16Bytes;
    const uint64_t stream_alias =
        (plan.splits == 1 || r_bytes >= arch2201::kOutputBypassBytes)
            ? l2_bypass_alias(dev_idx)
            : 0;
    auto *r_ptr = reinterpret_cast<uint8_t *>(reinterpret_cast<uintptr_t>(ptr(r)) + stream_alias);
    dsv41_mhc_stats_launch(acl_stream, r_ptr, ptr(fn), ptr(scale), ptr(base), ptr(pre), ptr(post),
                           ptr(comb), ws.data(), plan);
}
void combine(const at::Tensor &r, const at::Tensor &pre, const std::optional<at::Tensor> &weight,
             const at::Tensor &out, bool initial) {
    const auto s = residual(r);
    auto device = r.device();
    const bool normalize = weight.has_value();
    TORCH_CHECK_VALUE(!initial || normalize, "initial mHC combine requires RMSNorm weight");
    check(pre, at::kFloat, device, {s.rows, s.branches});
    if (weight)
        check(*weight, at::kFloat, device, {s.width});
    check(out, at::kBFloat16, device, {s.rows, s.width});
    disjoint({out}, {r, pre, weight});
    if (!s.rows)
        return;
    auto parameters = state(s, combine_tile(s.branches, s.width));
    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(r.get_device());
    for (auto &t : {r, pre, out})
        track(t, stream);
    if (weight)
        track(*weight, stream);
    dsv41_mhc_combine_launch(stream.stream(), u32(core_count(r.get_device())), ptr(r), ptr(pre),
                             ptr(weight), ptr(out), parameters, initial, normalize);
}
void post_call(const at::Tensor &x, const at::Tensor &r, const at::Tensor &post,
               const at::Tensor &comb, const at::Tensor &out) {
    const auto s = residual(r);
    auto device = r.device();
    check(x, at::kBFloat16, device, {s.rows, s.width});
    check(post, at::kFloat, device, {s.rows, s.branches});
    check(comb, at::kFloat, device, {s.rows, s.branches, s.branches});
    check(out, at::kBFloat16, device, r.sizes());
    disjoint({out}, {x, r, post, comb});
    if (!s.rows)
        return;
    auto parameters =
        state(s, post_tile(s.rows, s.branches, s.width, u32(core_count(r.get_device()))));
    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(r.get_device());
    for (auto &t : {x, r, post, comb, out})
        track(t, stream);
    dsv41_mhc_post_launch(stream.stream(), u32(core_count(r.get_device())), ptr(x), ptr(r),
                          ptr(post), ptr(comb), ptr(out), parameters);
}
void mega(const at::Tensor &x, const at::Tensor &r, const at::Tensor &pre,
          const at::Tensor &post, const at::Tensor &comb, const at::Tensor &weight,
          const at::Tensor &fn, const at::Tensor &scale, const at::Tensor &base,
          const at::Tensor &updated, const at::Tensor &out, const at::Tensor &next_pre,
          const at::Tensor &next_post, const at::Tensor &next_comb, double epsilon) {
    const auto s = residual(r);
    TORCH_CHECK_VALUE(s.branches == kMegaBranches && s.width == kMegaWidth,
                      "mhc_mega requires B=4, H=5120");
    auto device = r.device();
    check(x, at::kBFloat16, device, {s.rows, s.width});
    check(pre, at::kFloat, device, {s.rows, s.branches});
    check(post, at::kFloat, device, {s.rows, s.branches});
    check(comb, at::kFloat, device, {s.rows, s.branches, s.branches});
    check(weight, at::kFloat, device, {s.width});
    check(fn, at::kFloat, device, {kMegaProjCols, kMegaInputWidth});
    check(scale, at::kFloat, device, {3});
    check(base, at::kFloat, device, {kMegaProjCols});
    check(updated, at::kBFloat16, device, r.sizes());
    check(out, at::kBFloat16, device, {s.rows, s.width});
    check(next_pre, at::kFloat, device, {s.rows, s.branches});
    check(next_post, at::kFloat, device, {s.rows, s.branches});
    check(next_comb, at::kFloat, device, {s.rows, s.branches, s.branches});
    TORCH_CHECK_VALUE(std::isfinite(epsilon) && epsilon > 0,
                      "mHC epsilon must be positive and finite");
    disjoint({updated, out, next_pre, next_post, next_comb},
             {x, r, pre, post, comb, weight, fn, scale, base});
    if (!s.rows)
        return;
    const int dev_idx = r.get_device();
    const auto plan =
        mega_plan(uint64_t(s.rows), u32(core_count(dev_idx, true)), u32(core_count(dev_idx)),
                  f32(epsilon));
    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(dev_idx);
    const auto acl_stream = stream.stream();
    const LaunchWorkspace ws(std::nullopt, mega_workspace_bytes(plan), acl_stream);
    for (auto &t : {x, r, pre, post, comb, weight, fn, scale, base, updated, out, next_pre,
                    next_post, next_comb})
        track(t, stream);
    const uint64_t updated_bytes = uint64_t(s.rows) * kMegaInputWidth * kBf16Bytes;
    const uint64_t stream_alias =
        (plan.splits == 1 || updated_bytes >= arch2201::kOutputBypassBytes)
            ? l2_bypass_alias(dev_idx)
            : 0;
    auto *x_ptr = reinterpret_cast<uint8_t *>(reinterpret_cast<uintptr_t>(ptr(x)) + stream_alias);
    auto *r_ptr = reinterpret_cast<uint8_t *>(reinterpret_cast<uintptr_t>(ptr(r)) + stream_alias);
    auto *updated_ptr =
        reinterpret_cast<uint8_t *>(reinterpret_cast<uintptr_t>(ptr(updated)) + stream_alias);
    dsv41_mhc_mega_launch(acl_stream, x_ptr, r_ptr, ptr(pre), ptr(post), ptr(comb), ptr(weight),
                          ptr(fn), ptr(scale), ptr(base), updated_ptr, ptr(out), ptr(next_pre),
                          ptr(next_post), ptr(next_comb), ws.data(), plan);
}
void mean(const at::Tensor &r, const at::Tensor &out, int64_t column) {
    const auto s = residual(r);
    auto device = r.device();
    check(out, at::kBFloat16, device);
    TORCH_CHECK_VALUE(out.dim() == 2 && out.size(0) == s.rows && out.size(1) % s.width == 0 &&
                          column >= 0 && column < out.size(1) / s.width,
                      "invalid packed mHC capture column");
    disjoint({out}, {r});
    if (!s.rows)
        return;
    const uint32_t tile = mean_tile(s.branches, s.width);
    auto parameters = state(s, tile);
    parameters.column = u32(column);
    parameters.output_columns = u32(out.size(1) / s.width);
    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(r.get_device());
    track(r, stream);
    track(out, stream);
    dsv41_mhc_mean_launch(
        stream.stream(), u32(core_count(r.get_device())), ptr(r), ptr(out), parameters);
}
// Offline preparation uses the same actual planners and launch selectors as tensor binding.
void precompile(const std::string &stage, int64_t rows, int64_t branches, int64_t width,
                int64_t output_columns, bool initial, bool normalize) {
    TORCH_CHECK_VALUE(rows > 0 && branches > 0 && branches <= kBranchCapacity && width > 0 &&
                          width % kHiddenWidthAlignment == 0 && width <= kHiddenWidthCapacity,
                      "invalid actual mHC geometry");
    const int device = c10_npu::current_device();
    const Shape shape{rows, u32(branches), u32(width)};
    const auto workers = u32(core_count(device));
    native_jit::PrepareOnlyScope scope;
    if (stage == "stats" || stage == "mega") {
        TORCH_CHECK_VALUE(shape.branches == kMegaBranches && shape.width == kMegaWidth,
                          "mhc_" + stage + " requires B=4, H=5120");
        const auto plan =
            mega_plan(uint64_t(rows), u32(core_count(device, true)), workers, kMegaNormEps);
        if (stage == "stats") {
            dsv41_mhc_stats_launch(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                   nullptr, nullptr, plan);
        } else {
            dsv41_mhc_mega_launch(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr, plan);
        }
    } else if (stage == "combine" || stage == "collapse") {
        const bool collapse = stage == "collapse";
        TORCH_CHECK_VALUE(!collapse || (!initial && !normalize),
                          "collapse precompile uses initial=False, normalize=False");
        TORCH_CHECK_VALUE(!initial || normalize, "initial combine requires normalize=True");
        dsv41_mhc_combine_launch(nullptr, workers, nullptr, nullptr, nullptr, nullptr,
                                 state(shape, combine_tile(shape.branches, shape.width)), initial,
                                 normalize);
    } else if (stage == "post") {
        dsv41_mhc_post_launch(nullptr, workers, nullptr, nullptr, nullptr, nullptr, nullptr,
                              state(shape, post_tile(shape.rows, shape.branches, shape.width,
                                                     workers)));
    } else if (stage == "mean") {
        TORCH_CHECK_VALUE(output_columns > 0, "mean precompile requires positive output_columns");
        auto parameters = state(shape, mean_tile(shape.branches, shape.width));
        parameters.output_columns = u32(output_columns);
        dsv41_mhc_mean_launch(nullptr, workers, nullptr, nullptr, parameters);
    } else {
        TORCH_CHECK_VALUE(false, "unknown mHC precompile stage: " + stage);
    }
}
} // namespace
TORCH_LIBRARY_FRAGMENT(sglang_ascend, m) {
    m.def("precompile_mhc(str stage, int rows, int branches, int width, int output_columns=1, "
          "bool initial=False, bool normalize=True) -> ()",
          &precompile);
    m.def("mhc_stats(Tensor residual, Tensor fn, Tensor scale, Tensor base, Tensor(a!) pre, "
          "Tensor(a!) post, Tensor(a!) comb, float epsilon) -> ()",
          &stats);
    m.def("prepare_mhc_stats(Tensor residual, Tensor fn, Tensor scale, Tensor base, Tensor(a!) "
          "pre, Tensor(a!) post, Tensor(a!) comb, float epsilon) -> ()",
          [](const at::Tensor &r, const at::Tensor &fn, const at::Tensor &scale,
             const at::Tensor &base, const at::Tensor &pre, const at::Tensor &post,
             const at::Tensor &comb, double epsilon) {
              native_jit::PrepareOnlyScope scope;
              stats(r, fn, scale, base, pre, post, comb, epsilon);
          });
    m.def("mhc_combine(Tensor residual, Tensor pre, Tensor? weight, Tensor(a!) out, bool initial) "
          "-> ()",
          &combine);
    m.def("prepare_mhc_combine(Tensor residual, Tensor pre, Tensor? weight, Tensor(a!) out, bool "
          "initial) -> ()",
          [](const at::Tensor &r, const at::Tensor &pre, const std::optional<at::Tensor> &weight,
             const at::Tensor &out, bool initial) {
              native_jit::PrepareOnlyScope scope;
              combine(r, pre, weight, out, initial);
          });
    m.def("mhc_post(Tensor x, Tensor residual, Tensor post, Tensor comb, Tensor(a!) out) -> ()",
          &post_call);
    m.def("prepare_mhc_post(Tensor x, Tensor residual, Tensor post, Tensor comb, Tensor(a!) out) "
          "-> ()",
          [](const at::Tensor &x, const at::Tensor &r, const at::Tensor &post,
             const at::Tensor &comb, const at::Tensor &out) {
              native_jit::PrepareOnlyScope scope;
              post_call(x, r, post, comb, out);
          });
    m.def("mhc_mega(Tensor x, Tensor residual, Tensor pre, Tensor post, Tensor comb, "
          "Tensor weight, Tensor fn, Tensor scale, Tensor base, Tensor(a!) updated, Tensor(a!) "
          "out, Tensor(a!) next_pre, Tensor(a!) next_post, Tensor(a!) next_comb, float epsilon) "
          "-> ()",
          &mega);
    m.def("prepare_mhc_mega(Tensor x, Tensor residual, Tensor pre, Tensor post, Tensor comb, "
          "Tensor weight, Tensor fn, Tensor scale, Tensor base, Tensor(a!) updated, Tensor(a!) "
          "out, Tensor(a!) next_pre, Tensor(a!) next_post, Tensor(a!) next_comb, float epsilon) "
          "-> ()",
          [](const at::Tensor &x, const at::Tensor &r, const at::Tensor &pre,
             const at::Tensor &post, const at::Tensor &comb, const at::Tensor &weight,
             const at::Tensor &fn, const at::Tensor &scale, const at::Tensor &base,
             const at::Tensor &updated, const at::Tensor &out, const at::Tensor &next_pre,
             const at::Tensor &next_post, const at::Tensor &next_comb, double epsilon) {
              native_jit::PrepareOnlyScope scope;
              mega(x, r, pre, post, comb, weight, fn, scale, base, updated, out, next_pre,
                   next_post, next_comb, epsilon);
          });
    m.def("mhc_mean(Tensor residual, Tensor(a!) packed, int column) -> ()", &mean);
    m.def("prepare_mhc_mean(Tensor residual, Tensor(a!) packed, int column) -> ()",
          [](const at::Tensor &r, const at::Tensor &out, int64_t column) {
              native_jit::PrepareOnlyScope scope;
              mean(r, out, column);
          });
}
} // namespace native_host
