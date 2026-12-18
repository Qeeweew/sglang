#include "torch.h"
#include "launch.h"
#include "jit.h"
#include "workspace.h"
#include <cmath>
#include <tuple>

namespace native_host {
attention::Config attention_geometry(int64_t tokens, int64_t heads, int64_t batch, int64_t columns,
                                     int64_t compressed_columns, int64_t capacity, int64_t ratio,
                                     int64_t mode, int64_t cores, bool ring, int64_t width,
                                     int64_t page_rows, int64_t window_rows, int64_t selected_rows,
                                     bool apply_q_rope, bool apply_o_rope, double q_norm_eps) {
    TORCH_CHECK_VALUE(
        heads > 0 && heads <= attention::kHeadCapacity &&
            heads % attention::kMatrixFractalRows == 0 && width > 0 &&
            width <= attention::kWidthCapacity && width % attention::kMatrixFractalRows == 0 &&
            tokens >= 0 && tokens <= INT32_MAX && batch > 0 && batch <= INT32_MAX && columns > 0 &&
            columns <= INT32_MAX && compressed_columns >= 0 && compressed_columns <= INT32_MAX &&
            capacity > 0 && capacity <= attention::kSequenceCapacity &&
            capacity % attention::kDotRows == 0 && page_rows >= attention::kMatrixFractalRows &&
            page_rows <= INT32_MAX && page_rows % attention::kMatrixFractalRows == 0 &&
            window_rows > 0 && window_rows <= capacity && (ratio == 1 || ratio == 2) && mode >= 0 &&
            mode <= 2 && cores > 0,
        "attention geometry exceeds aligned allocation capacities");
    TORCH_CHECK_VALUE(
        (mode != 0 || capacity == ((window_rows + attention::kDotRows - 1) / attention::kDotRows) *
                                      attention::kDotRows) &&
            (mode != 1 || (window_rows <= attention::kSparseWindowCapacity && selected_rows > 0 &&
                           selected_rows <= attention::kSelectedCapacity &&
                           selected_rows % attention::kDotRows == 0 &&
                           capacity == attention::kSparseWindowCapacity + selected_rows &&
                           compressed_columns > 0)) &&
            (!ring || (mode == 1 && batch == 1)),
        "invalid attention mode/window/selected capacity");
    TORCH_CHECK_VALUE(!(apply_q_rope || apply_o_rope) ||
                          (width >= attention::kRoPEDim && width % attention::kRoPEDim == 0),
                      "fused attention RoPE requires head width to be a positive multiple of 64");
    TORCH_CHECK_VALUE(std::isfinite(q_norm_eps) && q_norm_eps >= 0.0,
                      "q_norm_eps must be finite and nonnegative");
    int tile_rows = heads;
    if (mode == 0 && tokens <= cores &&
        heads * attention::kDotRows / attention::kMatrixFractalElements <
            arch2201::kUnfencedMmadFractals)
        tile_rows = attention::kSmallQueryTileRows;
    int compressed_page_rows = page_rows / ratio;
    int shift = 0;
    while ((int64_t(1) << shift) < compressed_page_rows)
        ++shift;
    bool power_of_two = (int64_t(1) << shift) == compressed_page_rows;
    attention::Config cfg{int(tokens),
                          int(heads),
                          int(width),
                          int(batch),
                          int(columns),
                          int(compressed_columns),
                          int(page_rows),
                          compressed_page_rows,
                          int(window_rows),
                          int(selected_rows),
                          int(capacity),
                          int(ratio),
                          int(mode),
                          int(cores),
                          tile_rows,
                          power_of_two ? shift : -1,
                          int32_t(power_of_two ? shift + (ratio - 1) : -1),
                          ring,
                          false,
                          false,
                          1.0f / std::sqrt(float(width))};
    cfg.apply_q_rope = apply_q_rope;
    cfg.apply_o_rope = apply_o_rope;
    cfg.q_norm_eps = float(q_norm_eps);
    cfg.split_kv = (mode == int32_t(attention::Mode::Sparse) && tokens > 0 && tokens <= cores / 2 &&
                    selected_rows >= 256 && selected_rows % 256 == 0 && !ring)
                       ? 2
                       : 1;
    return cfg;
}
namespace {
int64_t selected_cores(int64_t device, int64_t requested) {
    const auto available = core_count(device, true);
    TORCH_CHECK_VALUE(requested >= 0 && requested <= available,
                      "launch core count exceeds device capacity");
    return requested ? requested : available;
}
int64_t workspace(int64_t tokens, int64_t heads, int64_t batch, int64_t columns,
                  int64_t compressed_columns, int64_t capacity, int64_t ratio, int64_t mode,
                  int64_t device, bool ring, int64_t width, int64_t page_rows, int64_t window_rows,
                  int64_t selected_rows, int64_t cores, bool apply_q_rope, bool apply_o_rope) {
    c10_npu::NPUGuard guard(at::Device(c10::DeviceType::PrivateUse1, device));
    return attention::workspace_bytes(attention_geometry(
        tokens, heads, batch, columns, compressed_columns, capacity, ratio, mode,
        selected_cores(device, cores), ring, width, page_rows, window_rows, selected_rows,
        apply_q_rope, apply_o_rope));
}
using VerifyRing = std::tuple<at::Tensor, at::Tensor, int64_t>;

template <bool Prepare>
void run(const at::Tensor &q, const at::Tensor &kv, const std::optional<at::Tensor> &compressed,
         const std::optional<at::Tensor> &indices, const at::Tensor &table,
         const std::optional<at::Tensor> &compressed_table, const at::Tensor &cu,
         const at::Tensor &lengths, const std::optional<at::Tensor> &compressed_lengths,
         const std::optional<at::Tensor> &residual, const std::optional<at::Tensor> &window,
         const at::Tensor &sinks, const at::Tensor &out, const std::optional<at::Tensor> &workspace,
         int64_t capacity, int64_t ratio, int64_t mode, bool ring, int64_t window_rows,
         int64_t cores, const std::optional<VerifyRing> &verify_ring,
         const std::optional<at::Tensor> &positions, const std::optional<at::Tensor> &cos,
         const std::optional<at::Tensor> &sin, bool apply_q_rope, bool apply_o_rope,
         double q_norm_eps) {
    const auto device = q.device();
    TORCH_CHECK_VALUE(q.dim() == 3 && table.dim() == 2 && table.size(0) > 0 && table.size(1) > 0 &&
                          kv.dim() == 4 && kv.size(0) > 0 && kv.size(2) == 1,
                      "requires Q[T,H,D], paged KV[P,page_rows,1,D] and positive page tables");
    c10_npu::NPUGuard guard(device);
    const auto selected_rows = mode == 1 && indices && indices->dim() == 3 ? indices->size(2) : 0;
    auto c = attention_geometry(
        q.size(0), q.size(1), table.size(0), table.size(1),
        compressed_table && compressed_table->dim() == 2 ? compressed_table->size(1) : 0, capacity,
        ratio, mode, selected_cores(device.index(), cores), ring && !positions, q.size(2), kv.size(1),
        window_rows, selected_rows, apply_q_rope, apply_o_rope, q_norm_eps);
    check(q, at::kBFloat16, device);
    check(kv, at::kBFloat16, device, {kv.size(0), c.page_rows, 1, c.width});
    check(table, at::kInt, device, {c.batch, c.columns});
    check(cu, at::kInt, device, {int64_t(c.batch) + 1});
    check(lengths, at::kInt, device, {c.batch});
    check(sinks, at::kFloat, device, {c.heads});
    check(out, at::kBFloat16, device, q.sizes());
    TORCH_CHECK_VALUE(mode == 2 || window, "causal attention requires window lengths");
    if (window)
        check(*window, at::kInt, device, {c.tokens, 1});
    if (positions) {
        TORCH_CHECK_VALUE(mode != int32_t(attention::Mode::Draft) && !verify_ring,
                          "explicit positions require causal paged attention");
        check(*positions, at::kInt, device, {c.tokens});
        c.explicit_positions = true;
    }
    if (apply_q_rope || apply_o_rope) {
        TORCH_CHECK_VALUE(cos && sin, "fused attention RoPE requires FP32 cos and sin tables");
        check(*cos, at::kFloat, device, {c.tokens, attention::kRoPEDim / 2});
        check(*sin, at::kFloat, device, {c.tokens, attention::kRoPEDim / 2});
    }
    if (mode == 1) {
        TORCH_CHECK_VALUE(compressed && indices && compressed_table && compressed_lengths &&
                              residual && compressed->dim() == 4 && compressed->size(0) > 0,
                          "missing compressed inputs");
        c.packed_kv = compressed->scalar_type() == at::kByte;
        TORCH_CHECK_VALUE(!c.packed_kv || c.width == 512, "FP4 KV requires width 512");
        check(*compressed, c.packed_kv ? at::kByte : at::kBFloat16, device,
              {compressed->size(0), c.compressed_page_rows, 1, c.packed_kv ? 320 : c.width});
        check(*indices, at::kInt, device, {c.tokens, 1, c.selected_rows});
        check(*compressed_table, at::kInt, device, {c.batch, c.compressed_columns});
        check(*compressed_lengths, at::kInt, device, {c.batch});
        check(*residual, at::kInt, device, {c.batch});
        c.coordinate32 =
            c.coordinate_shift > 0 && compressed->size(0) <= INT32_MAX / c.compressed_page_rows;
        // Packed gathers address rows directly. Never multiply a row ID by 512 in int32.
        c.coordinate_elements32 = !c.packed_kv && compressed->numel() <= INT32_MAX;
    }
    std::optional<at::Tensor> verify_requests, verify_pending;
    if (verify_ring) {
        const auto &[requests, pending, ring_capacity] = *verify_ring;
        TORCH_CHECK_VALUE(mode != int32_t(attention::Mode::Draft) && window_rows <= 128 &&
                              ring_capacity >= window_rows && ring_capacity <= INT32_MAX &&
                              ring_capacity % c.page_rows == 0 &&
                              kv.size(0) >= ring_capacity / c.page_rows,
                          "verify ring requires bounded causal attention and complete ring pages");
        check(requests, at::kLong, device, {c.batch});
        check(pending, at::kBFloat16, device, {c.tokens, c.width});
        verify_requests = requests;
        verify_pending = pending;
        c.verify_ring_capacity = int32_t(ring_capacity);
    }
    const auto bytes = attention::workspace_bytes(c);
    if (workspace) {
        check(*workspace, at::kByte, device);
        TORCH_CHECK_VALUE(workspace->numel() >= bytes, "attention workspace too small");
    }
    disjoint({out, workspace},
             {q, kv, compressed, indices, table, compressed_table, cu, lengths, compressed_lengths,
              residual, window, sinks, verify_requests, verify_pending, positions, cos, sin});
    if (!c.tokens)
        return;
    auto launch = [&] {
        auto stream = c10_npu::getCurrentNPUStream(device.index());
        const auto acl_stream = stream.stream();
        const LaunchWorkspace scratch(workspace, bytes, acl_stream);
        for (const auto &t : {q, kv, table, cu, lengths, sinks, out})
            record(t, stream);
        track(workspace, stream);
        for (const auto &t :
             {compressed, indices, compressed_table, compressed_lengths, residual, window,
              verify_requests, verify_pending, positions, cos, sin})
            track(t, stream);
        attention::Arguments a{{uintptr_t(ptr(q)), uintptr_t(ptr(kv)), uintptr_t(ptr(compressed)),
                                uintptr_t(ptr(indices)), uintptr_t(ptr(table)),
                                uintptr_t(ptr(compressed_table)), uintptr_t(ptr(cu)),
                                uintptr_t(ptr(lengths)), uintptr_t(ptr(compressed_lengths)),
                                uintptr_t(ptr(residual)), uintptr_t(ptr(window)), uintptr_t(ptr(sinks)),
                                uintptr_t(ptr(out)), uintptr_t(scratch.data())},
                               c};
        a.sources.verify_requests = uintptr_t(ptr(verify_requests));
        a.sources.verify_pending = uintptr_t(ptr(verify_pending));
        a.sources.positions = uintptr_t(ptr(positions));
        a.sources.cos = (apply_q_rope || apply_o_rope) ? uintptr_t(ptr(cos)) : 0;
        a.sources.sin = (apply_q_rope || apply_o_rope) ? uintptr_t(ptr(sin)) : 0;
        dsv41_attention_launch(acl_stream, a);
    };
    if constexpr (Prepare) {
        native_jit::PrepareOnlyScope scope;
        launch();
    } else {
        launch();
    }
}

} // namespace
TORCH_LIBRARY_FRAGMENT(sglang_ascend, m) {
    m.def("attention_workspace(int tokens, int heads, int batch, int columns, int "
          "compressed_columns, "
          "int capacity, int ratio, int mode, int device, bool ring, int width=512, int "
          "page_rows=128, "
          "int window_rows=128, int selected_rows=512, int cores=0, bool apply_q_rope=False, "
          "bool apply_o_rope=False) -> int",
          &workspace);
    const std::string schema =
        "(Tensor q, Tensor kv, Tensor? compressed, Tensor? indices, Tensor table, "
        "Tensor? compressed_table, Tensor cu, Tensor lengths, Tensor? compressed_lengths, "
        "Tensor? residual, Tensor? window, Tensor sinks, Tensor(a!) out, Tensor(b!)? workspace, "
        "int capacity, int ratio, int mode, bool ring, int window_rows=128, int cores=0, "
        "(Tensor, Tensor, int)? verify_ring=None, Tensor? positions=None, "
        "Tensor? cos=None, Tensor? sin=None, bool apply_q_rope=False, bool apply_o_rope=False, "
        "float q_norm_eps=0.0) -> ()";
    m.def(("attention" + schema).c_str(), &run<false>);
    m.def(("prepare_attention" + schema).c_str(), &run<true>);
}
} // namespace native_host
