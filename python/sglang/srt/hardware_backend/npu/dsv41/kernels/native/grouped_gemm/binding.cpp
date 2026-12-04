#include "host.h"
#include "launch.h"
#include <common/jit.h>
#include <common/l2_bypass.h>
#include <common/workspace.h>

namespace grouped_gemm {
namespace {
using namespace native_host;

namespace mxfp4 {
using namespace quant_gmm;

Geometry checked_geometry(int64_t k, int64_t n, int64_t bm) {
    TORCH_CHECK_VALUE(k > 0 && k <= UINT16_MAX && n > 0 && n <= INT32_MAX,
                      "positive K <= UINT16_MAX (ND2NZ source stride) and INT32 N required");
    const auto g = geometry(k, n, bm);
    TORCH_CHECK_VALUE(g[K], "K group32 / N block64 geometry and BM 16/128/256 required");
    return g;
}

std::vector<Geometry> geometries(int64_t k, int64_t n, int64_t bm = 0) {
    std::vector<Geometry> result;
    for (int v :
         {Storage::kDecodeTileRows, Storage::kPrefillTileRows, Storage::kWidePrefillTileRows}) {
        if (bm && bm != v)
            continue;
        result.push_back(checked_geometry(k, n, v));
    }
    TORCH_CHECK_VALUE(!result.empty(), "BM must be 0 (automatic), 16, 128 or 256");
    return result;
}

std::vector<int64_t> geometry_config(int64_t k, int64_t n, int64_t bm) {
    const auto g = geometries(k, n, bm)[0];
    return {g.values, g.values + Fields};
}

int64_t select_config(int64_t k, int64_t n, int64_t rows, double mean, int64_t bound,
                      int64_t cores) {
    const auto gs = geometries(k, n);
    TORCH_CHECK_VALUE(std::isfinite(mean) && mean >= 0 && bound >= 0 && bound <= rows && cores > 0,
                      "valid host-known expert row bounds required");
    auto find_bm = [&](int bm) -> const Geometry & {
        for (const auto &g : gs)
            if (g[BM] == bm)
                return g;
        TORCH_CHECK(false, "complete native grouped GEMM tiling required");
    };
    mean = std::min(mean, double(bound));
    const auto &compact = find_bm(Storage::kPrefillTileRows);
    if (mean < Storage::kPrefillTileRows) {
        constexpr int kFullAcc = arch2201::kL0CBytes / sizeof(float);
        if (bound > Storage::kDecodeTileRows &&
            (compact[BM] * compact[BN] == kFullAcc || mean >= 2 * Storage::kFractalRows))
            return Storage::kPrefillTileRows;
        return Storage::kDecodeTileRows;
    }
    const auto &wide = find_bm(Storage::kWidePrefillTileRows);
    // Prefer BM=128 when it already fills the same L0C footprint as BM=256.
    return compact[BM] * compact[BN] >= wide[BM] * wide[BN] ? Storage::kPrefillTileRows
                                                            : Storage::kWidePrefillTileRows;
}

void run(const at::Tensor &x, const at::Tensor &packed, const at::Tensor &scales,
         const at::Tensor &routing, const at::Tensor &out,
         const std::optional<at::Tensor> &workspace, int64_t bm) {
    TORCH_CHECK_VALUE(x.dim() == 2 && out.dim() == 2 && packed.dim() == 2 && packed.size(0) > 0 &&
                          packed.size(0) <= INT32_MAX,
                      "matrix inputs and positive expert count required");
    const auto g = checked_geometry(x.size(1), out.size(1), bm ? bm : Storage::kDecodeTileRows);
    const auto rows = x.size(0), experts = packed.size(0);
    const auto device = x.device();
    check(x, at::kHalf, device, {rows, g[K]});
    check(packed, at::kInt, device, {experts, g[K] * g[N] / Storage::kCodesPerInt32});
    check(scales, at::kByte, device, {experts, g[K] * g[N] / Storage::kScaleGroup});
    check(out, at::kHalf, device, {rows, g[N]});
    check_routing(routing, experts, device);
    c10_npu::NPUGuard guard(device);
    const auto cores = mixed_cores(device.index());
    const int64_t panel_bytes = g[STEP_K] * g[BN] * Storage::kHalfBytes;
    const int64_t count =
        cores * (Storage::workspace_slots(int(g[BM]), int(panel_bytes)) * g[STEP_K] * g[BN] +
                 Storage::kWorkspaceCorePadElements);
    if (workspace) {
        check(*workspace, at::kHalf, device);
        TORCH_CHECK_VALUE(workspace->numel() >= count, "workspace needs ", count, " FP16 elements");
    }
    disjoint({out, workspace}, {x, packed, scales, routing});
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    const auto acl_stream = stream.stream();
    const LaunchWorkspace scratch(workspace, count * sizeof(at::Half), acl_stream);
    for (const auto &t : {x, packed, scales, routing, out})
        record(t, stream);
    track(workspace, stream);
    const auto alias = l2_bypass_alias(device.index());
    const auto output_alias = g[BM] >= Storage::kPrefillTileRows ? alias : 0;
    Arguments args{};
    args.stream = acl_stream;
    args.cores = cores;
    args.experts = experts;
    args.activation = ptr(x);
    args.packed = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(packed.data_ptr()) + alias);
    args.scales = ptr(scales);
    args.routing = ptr(routing);
    args.output =
        reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(out.data_ptr()) + output_alias);
    args.workspace = scratch.data();
    args.config = {int(g[K]), int(g[N])};
    args.tile_rows = int(g[BM]);
    args.tile_columns = int(g[BN]);
    mxfp4_launch(args);
}
} // namespace mxfp4

namespace g32 {
using namespace int4_g32_a8;

void run(const at::Tensor &activation, const at::Tensor &codes, const at::Tensor &factors,
         const at::Tensor &channel, const at::Tensor &token, const at::Tensor &routing,
         const at::Tensor &output, const at::Tensor &scratch, bool prepare) {
    const auto device = activation.device();
    TORCH_CHECK_VALUE(activation.dim() == 2 && channel.dim() == 2, "expected matrices");
    const auto count = activation.size(0), depth = activation.size(1);
    const auto experts = channel.size(0), width = channel.size(1);
    TORCH_CHECK_VALUE(valid_geometry(depth, width) && experts > 0 &&
                          experts <= INT32_MAX / grouped_metadata::kWords - 1 &&
                          count <= INT32_MAX - tile_rows(depth, width),
                      "unsupported decode geometry");
    check(activation, at::kChar, device, {count, depth});
    check(channel, at::kFloat, device);
    check(codes, at::kByte, device, {experts, width * depth / 2});
    check(factors, at::kByte, device, {experts, width * depth / 64});
    check(token, at::kFloat, device, {count});
    const bool bf16 = output.scalar_type() == at::kBFloat16;
    check(output, bf16 ? at::kBFloat16 : at::kHalf, device, {count, width});
    check_routing(routing, experts, device);
    c10_npu::NPUGuard guard(device);
    const int workers = int(mixed_cores(device.index()));
    const int columns = tile_columns(depth, width), panel = panel_depth(depth, columns);
    const int local = columns / 2 * panel, dot = dot_depth(columns);
    const int64_t tasks = count * (width / columns);
    const int64_t serials = ((tasks + workers - 1) / workers) * (depth / panel) *
                            std::max(local / quantum_size(local), (panel + dot - 1) / dot);
    TORCH_CHECK_VALUE(tasks <= INT32_MAX - workers && serials <= INT32_MAX - slots,
                      "decode schedule exceeds INT32 range");
    check(scratch, at::kByte, device);
    TORCH_CHECK_VALUE(scratch.numel() >= scratch_bytes(depth, width, workers),
                      "insufficient panel workspace");
    disjoint({output, scratch}, {activation, codes, factors, channel, token, routing});
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    for (const auto &tensor :
         {activation, codes, factors, channel, token, routing, output, scratch}) {
        TORCH_CHECK_VALUE(tensor.is_same(token) || uintptr_t(ptr(tensor)) % 32 == 0,
                          "unaligned tensor base");
        record(tensor, stream);
    }
    const auto alias = l2_bypass_alias(device.index());
    const Inputs inputs{
        uintptr_t(ptr(activation)), uintptr_t(ptr(codes)),   uintptr_t(ptr(factors)),
        uintptr_t(ptr(channel)),    uintptr_t(ptr(token)),   uintptr_t(ptr(routing)),
        uintptr_t(ptr(output)),     uintptr_t(ptr(scratch)), uintptr_t(alias),
        int(experts)};
    if (prepare) {
        native_jit::PrepareOnlyScope scope;
        int4_g32_launch(stream.stream(), depth, width, workers, inputs, bf16);
    } else {
        int4_g32_launch(stream.stream(), depth, width, workers, inputs, bf16);
    }
}
} // namespace g32
} // namespace

TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("quant_gmm_geometry(int k, int n, int bm) -> int[]", &mxfp4::geometry_config);
    m.def("quant_gmm_select(int k, int n, int rows, float mean, int bound, int cores) -> int",
          &mxfp4::select_config);
    m.def("quant_gmm_cores(int device) -> int", &mixed_cores);
    m.def("prepare_quant_gmm(Tensor x, Tensor packed, Tensor scales, Tensor routing, "
          "Tensor(a!) out, Tensor(b!)? workspace, int bm) -> ()",
          [](const at::Tensor &x, const at::Tensor &packed, const at::Tensor &scales,
             const at::Tensor &routing, const at::Tensor &out,
             const std::optional<at::Tensor> &workspace, int64_t bm) {
              native_jit::PrepareOnlyScope prepare;
              mxfp4::run(x, packed, scales, routing, out, workspace, bm);
          });
    m.def("quant_gmm(Tensor x, Tensor packed, Tensor scales, Tensor routing, "
          "Tensor(a!) out, Tensor(b!)? workspace, int bm) -> ()",
          &mxfp4::run);
    m.def("int4_g32_a8(Tensor activation, Tensor codes, Tensor factors, Tensor channel, Tensor "
          "token, Tensor routing, Tensor(a!) output, Tensor(b!) scratch, bool prepare=False) -> ()",
          &g32::run);
    m.def("int4_g32_a8_scratch(int depth, int width, int device) -> int",
          [](int64_t depth, int64_t width, int64_t device) {
              TORCH_CHECK_VALUE(int4_g32_a8::valid_geometry(depth, width), "unsupported geometry");
              return int4_g32_a8::scratch_bytes(depth, width, int(mixed_cores(device)));
          });
}
} // namespace grouped_gemm
