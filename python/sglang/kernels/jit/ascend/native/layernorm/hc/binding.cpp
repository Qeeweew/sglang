#include "torch.h"
#include "l2_bypass.h"
#include "launch.h"
#include "layout.h"

namespace native_host {
namespace {

inline uint8_t *with_alias(uint8_t *p, uint64_t alias) {
    return p ? reinterpret_cast<uint8_t *>(reinterpret_cast<uintptr_t>(p) + alias) : nullptr;
}

void qwen4_hc_combine_norm(const at::Tensor &block_output, const at::Tensor &hyper_input,
                           const at::Tensor &hyper_input_normed, const at::Tensor &inject_weight,
                           const std::optional<at::Tensor> &norm_weight,
                           const at::Tensor &out_residual,
                           const std::optional<at::Tensor> &out_normed, int64_t hc_count,
                           int64_t hidden_size, double eps) {
    check(block_output, at::kBFloat16, block_output.device());
    TORCH_CHECK_VALUE(block_output.dim() == 2, "block_output must be 2D [M, D]");
    const int64_t rows = block_output.size(0);
    TORCH_CHECK_VALUE(hc_count >= 1 && hc_count <= int64_t(qwen4_hc::kMaxHc),
                      "hc_count must be in [1, 8]");
    TORCH_CHECK_VALUE(hidden_size >= 64 && hidden_size <= int64_t(qwen4_hc::kMaxHidden) &&
                          (hidden_size % 64) == 0,
                      "hidden_size must be a multiple of 64 in [64, 4096]");
    TORCH_CHECK_VALUE(block_output.size(1) == hidden_size,
                      "block_output second dim must match hidden_size");
    const int64_t hc_dim = hc_count * hidden_size;
    check(hyper_input, at::kBFloat16, block_output.device(), {rows, hc_dim});
    check(hyper_input_normed, at::kBFloat16, block_output.device(), {rows, hc_dim});
    check(inject_weight, at::kBFloat16, block_output.device(), {hc_count, hc_dim});
    check(out_residual, at::kBFloat16, block_output.device(), {rows, hc_dim});
    TORCH_CHECK_VALUE(norm_weight.has_value() == out_normed.has_value(),
                      "norm_weight and out_normed must be both present or both None");
    const bool with_norm = norm_weight.has_value();
    if (with_norm) {
        check(*norm_weight, at::kBFloat16, block_output.device(), {hc_dim});
        check(*out_normed, at::kBFloat16, block_output.device(), {rows, hc_dim});
    }
    disjoint({out_residual, out_normed},
             {block_output, hyper_input, hyper_input_normed, inject_weight, norm_weight});
    if (rows == 0)
        return;

    const uint32_t vector_cores = u32(core_count(block_output.get_device()));
    c10_npu::NPUGuard guard(block_output.device());
    auto stream = c10_npu::getCurrentNPUStream(block_output.get_device());
    track(block_output, stream);
    track(hyper_input, stream);
    track(hyper_input_normed, stream);
    track(inject_weight, stream);
    track(norm_weight, stream);
    track(out_residual, stream);
    track(out_normed, stream);

    qwen4_hc_combine_norm_launch(stream.stream(), vector_cores, ptr(block_output), ptr(hyper_input),
                                 ptr(hyper_input_normed), ptr(inject_weight), ptr(norm_weight),
                                 ptr(out_residual), ptr(out_normed), rows, u32(hc_count),
                                 u32(hidden_size), with_norm ? 1u : 0u, f32(eps));
}

void qwen4_hc_combine_norm_1c2v(const at::Tensor &block_output, const at::Tensor &hyper_input,
                                const at::Tensor &hyper_input_normed,
                                const at::Tensor &inject_weight,
                                const std::optional<at::Tensor> &norm_weight,
                                const at::Tensor &out_residual,
                                const std::optional<at::Tensor> &out_normed,
                                const at::Tensor &workspace, int64_t hc_count, int64_t hidden_size,
                                double eps) {
    check(block_output, at::kBFloat16, block_output.device());
    TORCH_CHECK_VALUE(block_output.dim() == 2, "block_output must be 2D [M, D]");
    const int64_t rows = block_output.size(0);
    TORCH_CHECK_VALUE(qwen4_hc::hc_combine_1c2v_supported(u32(hc_count), u32(hidden_size)),
                      "qwen4_hc_combine_norm_1c2v unsupported (hc_count, hidden_size)");
    TORCH_CHECK_VALUE(block_output.size(1) == hidden_size,
                      "block_output second dim must match hidden_size");
    const int64_t hc_dim = hc_count * hidden_size;
    check(hyper_input, at::kBFloat16, block_output.device(), {rows, hc_dim});
    check(hyper_input_normed, at::kBFloat16, block_output.device(), {rows, hc_dim});
    check(inject_weight, at::kBFloat16, block_output.device(), {hc_count, hc_dim});
    check(out_residual, at::kBFloat16, block_output.device(), {rows, hc_dim});
    check(workspace, at::kByte, block_output.device());
    TORCH_CHECK_VALUE(norm_weight.has_value() == out_normed.has_value(),
                      "norm_weight and out_normed must be both present or both None");
    const bool with_norm = norm_weight.has_value();
    if (with_norm) {
        check(*norm_weight, at::kBFloat16, block_output.device(), {hc_dim});
        check(*out_normed, at::kBFloat16, block_output.device(), {rows, hc_dim});
    }
    const int dev_idx = block_output.get_device();
    const uint32_t cube_cores = u32(core_count(dev_idx, true));
    const uint64_t needed_ws =
        uint64_t(cube_cores) * uint64_t(qwen4_hc::hc_combine_1c2v_ws_core_bytes());
    TORCH_CHECK_VALUE(uint64_t(workspace.numel()) >= needed_ws,
                      "qwen4_hc_combine_norm_1c2v workspace too small: need ", needed_ws, " bytes");
    disjoint({out_residual, out_normed, workspace},
             {block_output, hyper_input, hyper_input_normed, inject_weight, norm_weight});
    if (rows == 0)
        return;

    c10_npu::NPUGuard guard(block_output.device());
    auto stream = c10_npu::getCurrentNPUStream(dev_idx);
    track(block_output, stream);
    track(hyper_input, stream);
    track(hyper_input_normed, stream);
    track(inject_weight, stream);
    track(norm_weight, stream);
    track(out_residual, stream);
    track(out_normed, stream);
    track(workspace, stream);

    const uint64_t stream_bytes = uint64_t(rows) * uint64_t(hc_dim) * 2u;
    const uint64_t alias =
        (stream_bytes >= arch2201::kOutputBypassBytes) ? l2_bypass_alias(dev_idx) : 0u;
    qwen4_hc_combine_norm_1c2v_launch(
        stream.stream(), cube_cores, ptr(block_output), with_alias(ptr(hyper_input), alias),
        with_alias(ptr(hyper_input_normed), alias), ptr(inject_weight), ptr(norm_weight),
        with_alias(ptr(out_residual), alias), with_alias(ptr(out_normed), alias), ptr(workspace),
        rows, u32(hc_count), u32(hidden_size), with_norm ? 1u : 0u, f32(eps));
}

void qwen4_hc_mix_silu_div(const at::Tensor &down_out, const at::Tensor &out, int64_t hc_count) {
    check(down_out, at::kBFloat16, down_out.device());
    check(out, at::kBFloat16, down_out.device(), down_out.sizes());
    TORCH_CHECK_VALUE(hc_count >= 1, "hc_count must be >= 1");
    TORCH_CHECK_VALUE(!overlaps(out, down_out) || out.data_ptr() == down_out.data_ptr(),
                      "out partially overlaps down_out");
    const int64_t total_elems = down_out.numel();
    if (total_elems == 0)
        return;

    const uint32_t vector_cores = u32(core_count(down_out.get_device()));
    c10_npu::NPUGuard guard(down_out.device());
    auto stream = c10_npu::getCurrentNPUStream(down_out.get_device());
    track(down_out, stream);
    track(out, stream);

    qwen4_hc_mix_silu_div_launch(stream.stream(), vector_cores, ptr(down_out), ptr(out),
                                 total_elems, u32(hc_count));
}

void qwen4_hc_mix_epilogue(const at::Tensor &up_out, const at::Tensor &hyper_input_normed,
                           const at::Tensor &out, int64_t hc_count, int64_t hidden_size) {
    check(up_out, at::kBFloat16, up_out.device());
    TORCH_CHECK_VALUE(up_out.dim() == 2, "up_out must be 2D [M, HC*D]");
    const int64_t rows = up_out.size(0);
    TORCH_CHECK_VALUE(hc_count >= 1 && hc_count <= int64_t(qwen4_hc::kMaxHc),
                      "hc_count must be in [1, 8]");
    TORCH_CHECK_VALUE(hidden_size >= 64 && (hidden_size % 64) == 0 &&
                          (hidden_size / 16) <= 65535,
                      "hidden_size must be a positive multiple of 64");
    const int64_t hc_dim = hc_count * hidden_size;
    TORCH_CHECK_VALUE(up_out.size(1) == hc_dim, "up_out second dim must match hc_count * hidden");
    check(hyper_input_normed, at::kBFloat16, up_out.device(), {rows, hc_dim});
    check(out, at::kBFloat16, up_out.device(), {rows, hidden_size});
    disjoint({out}, {up_out, hyper_input_normed});
    if (rows == 0)
        return;

    const int dev_idx = up_out.get_device();
    const uint32_t vector_cores = u32(core_count(dev_idx));
    c10_npu::NPUGuard guard(up_out.device());
    auto stream = c10_npu::getCurrentNPUStream(dev_idx);
    track(up_out, stream);
    track(hyper_input_normed, stream);
    track(out, stream);

    const uint64_t stream_bytes = uint64_t(rows) * uint64_t(hc_dim) * 2u;
    const uint64_t alias =
        (stream_bytes >= arch2201::kOutputBypassBytes) ? l2_bypass_alias(dev_idx) : 0u;
    qwen4_hc_mix_epilogue_launch(stream.stream(), vector_cores, with_alias(ptr(up_out), alias),
                                 with_alias(ptr(hyper_input_normed), alias),
                                 with_alias(ptr(out), alias), rows, u32(hc_count),
                                 u32(hidden_size));
}

void qwen4_hc_mix_down_silu(const at::Tensor &hyper_input_normed, const at::Tensor &weight_down,
                            const at::Tensor &out, const at::Tensor &workspace, int64_t hc_count,
                            int64_t hidden_size) {
    check(hyper_input_normed, at::kBFloat16, hyper_input_normed.device());
    TORCH_CHECK_VALUE(hyper_input_normed.dim() == 2, "hyper_input_normed must be 2D [M, HC*D]");
    const int64_t rows = hyper_input_normed.size(0);
    TORCH_CHECK_VALUE(rows <= int64_t(qwen4_hc::kMixFusedMaxM),
                      "qwen4_hc_mix_down_silu supports M <= 64");
    TORCH_CHECK_VALUE(hc_count >= 1 && hc_count <= int64_t(qwen4_hc::kMaxHc),
                      "hc_count must be in [1, 8]");
    TORCH_CHECK_VALUE(hidden_size >= 64 && hidden_size <= int64_t(qwen4_hc::kMaxHidden) &&
                          (hidden_size % 64) == 0,
                      "hidden_size must be a multiple of 64 in [64, 4096]");
    const int64_t hc_dim = hc_count * hidden_size;
    TORCH_CHECK_VALUE(hc_dim <= 65535 && hyper_input_normed.size(1) == hc_dim,
                      "hyper_input_normed second dim must match hc_count * hidden <= 65535");
    check(weight_down, at::kBFloat16, hyper_input_normed.device());
    TORCH_CHECK_VALUE(weight_down.dim() == 2 && weight_down.size(1) == hc_dim,
                      "weight_down must be [R, HC*D]");
    const int64_t lowrank = weight_down.size(0);
    TORCH_CHECK_VALUE(lowrank >= 16 && lowrank <= int64_t(qwen4_hc::kMaxLowrank) &&
                          (lowrank % 16) == 0,
                      "lowrank must be a multiple of 16 in [16, 512]");
    check(out, at::kBFloat16, hyper_input_normed.device(), {rows, lowrank});
    check(workspace, at::kByte, hyper_input_normed.device());

    const uint32_t cube_cores = u32(core_count(hyper_input_normed.get_device(), true));
    const uint64_t needed_ws =
        uint64_t(cube_cores) * uint64_t(qwen4_hc::hc_mix_down_ws_core_bytes());
    TORCH_CHECK_VALUE(uint64_t(workspace.numel()) >= needed_ws,
                      "qwen4_hc_mix_down_silu workspace too small: need ", needed_ws, " bytes");
    disjoint({out, workspace}, {hyper_input_normed, weight_down});
    if (rows == 0)
        return;

    c10_npu::NPUGuard guard(hyper_input_normed.device());
    auto stream = c10_npu::getCurrentNPUStream(hyper_input_normed.get_device());
    track(hyper_input_normed, stream);
    track(weight_down, stream);
    track(out, stream);
    track(workspace, stream);

    qwen4_hc_mix_down_silu_launch(stream.stream(), cube_cores, ptr(hyper_input_normed),
                                  ptr(weight_down), ptr(out), ptr(workspace), rows, u32(hc_count),
                                  u32(hidden_size), u32(lowrank));
}

void qwen4_hc_mix_up_epilogue(const at::Tensor &z, const at::Tensor &weight_up,
                              const at::Tensor &hyper_input_normed, const at::Tensor &out,
                              const at::Tensor &workspace, int64_t hc_count, int64_t hidden_size) {
    check(z, at::kBFloat16, z.device());
    TORCH_CHECK_VALUE(z.dim() == 2, "z must be 2D [M, R]");
    const int64_t rows = z.size(0);
    const int64_t lowrank = z.size(1);
    TORCH_CHECK_VALUE(rows <= int64_t(qwen4_hc::kMixFusedMaxM),
                      "qwen4_hc_mix_up_epilogue supports M <= 64");
    TORCH_CHECK_VALUE(hc_count >= 1 && hc_count <= int64_t(qwen4_hc::kMaxHc),
                      "hc_count must be in [1, 8]");
    TORCH_CHECK_VALUE(hidden_size >= 64 && hidden_size <= int64_t(qwen4_hc::kMaxHidden) &&
                          (hidden_size % 64) == 0,
                      "hidden_size must be a multiple of 64 in [64, 4096]");
    TORCH_CHECK_VALUE(lowrank >= 16 && lowrank <= int64_t(qwen4_hc::kMaxLowrank) &&
                          (lowrank % 16) == 0,
                      "lowrank must be a multiple of 16 in [16, 512]");
    const int64_t hc_dim = hc_count * hidden_size;
    check(weight_up, at::kBFloat16, z.device(), {hc_dim, lowrank});
    check(hyper_input_normed, at::kBFloat16, z.device(), {rows, hc_dim});
    check(out, at::kBFloat16, z.device(), {rows, hidden_size});
    check(workspace, at::kByte, z.device());

    const uint32_t cube_cores = u32(core_count(z.get_device(), true));
    const uint64_t needed_ws =
        uint64_t(cube_cores) * uint64_t(qwen4_hc::hc_mix_up_ws_core_bytes(u32(hidden_size)));
    TORCH_CHECK_VALUE(uint64_t(workspace.numel()) >= needed_ws,
                      "qwen4_hc_mix_up_epilogue workspace too small: need ", needed_ws, " bytes");
    disjoint({out, workspace}, {z, weight_up, hyper_input_normed});
    if (rows == 0)
        return;

    c10_npu::NPUGuard guard(z.device());
    auto stream = c10_npu::getCurrentNPUStream(z.get_device());
    track(z, stream);
    track(weight_up, stream);
    track(hyper_input_normed, stream);
    track(out, stream);
    track(workspace, stream);

    qwen4_hc_mix_up_epilogue_launch(stream.stream(), cube_cores, ptr(z), ptr(weight_up),
                                    ptr(hyper_input_normed), ptr(out), ptr(workspace), rows,
                                    u32(hc_count), u32(hidden_size), u32(lowrank));
}

void qwen4_hc_mix_up_large(const at::Tensor &z, const at::Tensor &weight_up,
                           const at::Tensor &hyper_input_normed, const at::Tensor &out,
                           const at::Tensor &workspace, int64_t hc_count, int64_t hidden_size) {
    check(z, at::kBFloat16, z.device());
    TORCH_CHECK_VALUE(z.dim() == 2, "z must be 2D [M, R]");
    const int64_t rows = z.size(0);
    const int64_t lowrank = z.size(1);
    TORCH_CHECK_VALUE(hc_count >= 1 && hc_count <= int64_t(qwen4_hc::kMaxHc),
                      "hc_count must be in [1, 8]");
    TORCH_CHECK_VALUE(hidden_size >= 256 && hidden_size <= int64_t(qwen4_hc::kMaxHidden) &&
                          (hidden_size % 256) == 0,
                      "hidden_size must be a multiple of 256 in [256, 4096]");
    TORCH_CHECK_VALUE(lowrank >= 16 && lowrank <= int64_t(qwen4_hc::kMaxLowrank) &&
                          (lowrank % 16) == 0,
                      "lowrank must be a multiple of 16 in [16, 512]");
    const int64_t hc_dim = hc_count * hidden_size;
    check(weight_up, at::kBFloat16, z.device(), {hc_dim, lowrank});
    check(hyper_input_normed, at::kBFloat16, z.device(), {rows, hc_dim});
    check(out, at::kBFloat16, z.device(), {rows, hidden_size});
    check(workspace, at::kByte, z.device());

    const int dev_idx = z.get_device();
    const uint32_t cube_cores = u32(core_count(dev_idx, true));
    const uint64_t needed_ws =
        uint64_t(cube_cores) * uint64_t(qwen4_hc::hc_mix_up_large_ws_core_bytes(u32(hc_count)));
    TORCH_CHECK_VALUE(uint64_t(workspace.numel()) >= needed_ws,
                      "qwen4_hc_mix_up_large workspace too small: need ", needed_ws, " bytes");
    disjoint({out, workspace}, {z, weight_up, hyper_input_normed});
    if (rows == 0)
        return;

    c10_npu::NPUGuard guard(z.device());
    auto stream = c10_npu::getCurrentNPUStream(dev_idx);
    track(z, stream);
    track(weight_up, stream);
    track(hyper_input_normed, stream);
    track(out, stream);
    track(workspace, stream);

    const uint64_t stream_bytes = uint64_t(rows) * uint64_t(hc_dim) * 2u;
    const uint64_t alias =
        (stream_bytes >= arch2201::kOutputBypassBytes) ? l2_bypass_alias(dev_idx) : 0u;
    qwen4_hc_mix_up_large_launch(stream.stream(), cube_cores, ptr(z), ptr(weight_up),
                                 with_alias(ptr(hyper_input_normed), alias),
                                 with_alias(ptr(out), alias), ptr(workspace), rows, u32(hc_count),
                                 u32(hidden_size), u32(lowrank));
}

void qwen4_hc_mix_fused(const at::Tensor &hyper_input_normed, const at::Tensor &weight_down,
                        const at::Tensor &weight_up, const at::Tensor &out,
                        const at::Tensor &workspace, int64_t hc_count, int64_t hidden_size) {
    check(hyper_input_normed, at::kBFloat16, hyper_input_normed.device());
    TORCH_CHECK_VALUE(hyper_input_normed.dim() == 2, "hyper_input_normed must be 2D [M, HC*D]");
    const int64_t rows = hyper_input_normed.size(0);
    TORCH_CHECK_VALUE(rows <= int64_t(qwen4_hc::kMixFusedMaxM),
                      "qwen4_hc_mix_fused supports M <= 64");
    TORCH_CHECK_VALUE(hc_count >= 1 && hc_count <= int64_t(qwen4_hc::kMaxHc),
                      "hc_count must be in [1, 8]");
    TORCH_CHECK_VALUE(hidden_size >= 64 && hidden_size <= int64_t(qwen4_hc::kMaxHidden) &&
                          (hidden_size % 64) == 0,
                      "hidden_size must be a multiple of 64 in [64, 4096]");
    const int64_t hc_dim = hc_count * hidden_size;
    TORCH_CHECK_VALUE(hc_dim <= 65535 && hyper_input_normed.size(1) == hc_dim,
                      "hyper_input_normed second dim must match hc_count * hidden <= 65535");
    check(weight_down, at::kBFloat16, hyper_input_normed.device());
    TORCH_CHECK_VALUE(weight_down.dim() == 2 && weight_down.size(1) == hc_dim,
                      "weight_down must be [R, HC*D]");
    const int64_t lowrank = weight_down.size(0);
    TORCH_CHECK_VALUE(lowrank >= 16 && lowrank <= int64_t(qwen4_hc::kMaxLowrank) &&
                          (lowrank % 16) == 0,
                      "lowrank must be a multiple of 16 in [16, 512]");
    check(weight_up, at::kBFloat16, hyper_input_normed.device(), {hc_dim, lowrank});
    check(out, at::kBFloat16, hyper_input_normed.device(), {rows, hidden_size});
    check(workspace, at::kByte, hyper_input_normed.device());

    const int dev_idx = hyper_input_normed.get_device();
    const uint32_t cube_cores = u32(core_count(dev_idx, true));
    const uint64_t needed_ws =
        uint64_t(qwen4_hc::hc_mix_fused_z_bytes()) +
        uint64_t(cube_cores) *
            uint64_t(qwen4_hc::hc_mix_fused_ws_core_bytes(u32(hc_count), u32(hidden_size)));
    TORCH_CHECK_VALUE(uint64_t(workspace.numel()) >= needed_ws,
                      "qwen4_hc_mix_fused workspace too small: need ", needed_ws, " bytes");
    disjoint({out, workspace}, {hyper_input_normed, weight_down, weight_up});
    if (rows == 0)
        return;

    c10_npu::NPUGuard guard(hyper_input_normed.device());
    auto stream = c10_npu::getCurrentNPUStream(dev_idx);
    track(hyper_input_normed, stream);
    track(weight_down, stream);
    track(weight_up, stream);
    track(out, stream);
    track(workspace, stream);

    qwen4_hc_mix_fused_launch(stream.stream(), cube_cores, ptr(hyper_input_normed),
                              ptr(weight_down), ptr(weight_up), ptr(out), ptr(workspace), rows,
                              u32(hc_count), u32(hidden_size), u32(lowrank));
}

} // namespace

TORCH_LIBRARY_FRAGMENT(sglang_ascend, m) {
    m.def("qwen4_hc_combine_norm(Tensor block_output, Tensor hyper_input, "
          "Tensor hyper_input_normed, Tensor inject_weight, Tensor? norm_weight, "
          "Tensor(a!) out_residual, Tensor(b!)? out_normed, int hc_count, "
          "int hidden_size, float eps) -> ()",
          &qwen4_hc_combine_norm);
    m.def("qwen4_hc_combine_norm_1c2v(Tensor block_output, Tensor hyper_input, "
          "Tensor hyper_input_normed, Tensor inject_weight, Tensor? norm_weight, "
          "Tensor(a!) out_residual, Tensor(b!)? out_normed, Tensor(c!) workspace, "
          "int hc_count, int hidden_size, float eps) -> ()",
          &qwen4_hc_combine_norm_1c2v);
    m.def("qwen4_hc_mix_silu_div(Tensor down_out, Tensor(a!) out, int hc_count) -> ()",
          &qwen4_hc_mix_silu_div);
    m.def("qwen4_hc_mix_epilogue(Tensor up_out, Tensor hyper_input_normed, Tensor(a!) out, "
          "int hc_count, int hidden_size) -> ()",
          &qwen4_hc_mix_epilogue);
    m.def("qwen4_hc_mix_down_silu(Tensor hyper_input_normed, Tensor weight_down, Tensor(a!) out, "
          "Tensor(b!) workspace, int hc_count, int hidden_size) -> ()",
          &qwen4_hc_mix_down_silu);
    m.def("qwen4_hc_mix_up_epilogue(Tensor z, Tensor weight_up, Tensor hyper_input_normed, "
          "Tensor(a!) out, Tensor(b!) workspace, int hc_count, int hidden_size) -> ()",
          &qwen4_hc_mix_up_epilogue);
    m.def("qwen4_hc_mix_up_large(Tensor z, Tensor weight_up, Tensor hyper_input_normed, "
          "Tensor(a!) out, Tensor(b!) workspace, int hc_count, int hidden_size) -> ()",
          &qwen4_hc_mix_up_large);
    m.def("qwen4_hc_mix_fused(Tensor hyper_input_normed, Tensor weight_down, Tensor weight_up, "
          "Tensor(a!) out, Tensor(b!) workspace, int hc_count, int hidden_size) -> ()",
          &qwen4_hc_mix_fused);
}
} // namespace native_host
