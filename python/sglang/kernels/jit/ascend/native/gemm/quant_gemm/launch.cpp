#include "launch.h"
#include <array>
#include <common/actual_entry.h>
#include <common/torch.h>
#include <memory>
#include <quant_gemm/common/host.h>
#include <stdexcept>

namespace quant_gemm {
namespace {
native_jit::Kernel &w8a16_dense_entry(const w8a16::Arguments &a) {
    using Entries = native_jit::ActualEntries<9>;
    static thread_local Entries entries;
    const Entries::Key key{uint64_t(a.k), uint64_t(a.n), uint64_t(a.batches), uint64_t(a.bf16),
                           uint64_t(a.bm), uint64_t(a.bn), uint64_t(a.bk), uint64_t(a.workers),
                           uint64_t(a.output_bf16)};
    return entries.get(key, [&] {
        std::string tag = "w8a16";
        for (auto value : key)
            tag += "_" + std::to_string(value);
        std::vector<std::string> flags{"--cce-auto-sync=off"};
        auto field = [&](const char *name, int value) {
            flags.push_back(std::string("-DW8A16_") + name + "=" + std::to_string(value));
        };
        field("K", a.k);
        field("N", a.n);
        field("BATCHES", a.batches);
        field("BF16", a.bf16);
        field("OUTPUT_BF16", a.output_bf16);
        field("BM", a.bm);
        field("BN", a.bn);
        field("BK", a.bk);
        field("WORKERS", a.workers);
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "quant_gemm/w8a16_dense/w8a16.asc",
                                                    std::move(flags), a.workers);
    });
}

native_jit::Kernel &w8a16_grouped_entry(const w8a16_grouped::Arguments &a) {
    using Entries = native_jit::ActualEntries<9>;
    static thread_local Entries entries;
    const Entries::Key key{uint64_t(a.k), uint64_t(a.n), uint64_t(a.experts), uint64_t(a.bm),
                           uint64_t(a.bn), uint64_t(a.bk), uint64_t(a.workers), uint64_t(a.bf16),
                           uint64_t(a.output_bf16)};
    return entries.get(key, [&] {
        std::string tag = "grouped_gemm_w8a16";
        for (auto value : key)
            tag += "_" + std::to_string(value);
        std::vector<std::string> flags{"--cce-auto-sync=off"};
        auto field = [&](const char *name, int value) {
            flags.push_back(std::string("-DW8A16_GMM_") + name + "=" + std::to_string(value));
        };
        field("K", a.k);
        field("N", a.n);
        field("EXPERTS", a.experts);
        field("BM", a.bm);
        field("BN", a.bn);
        field("BK", a.bk);
        field("WORKERS", a.workers);
        field("BF16", a.bf16);
        field("OUTPUT_BF16", a.output_bf16);
        return std::make_unique<native_jit::Kernel>(
            tag.c_str(), "quant_gemm/w8a16_grouped/kernel.asc", std::move(flags), a.workers);
    });
}

native_jit::Kernel &grouped_meta_entry() {
    static thread_local std::unique_ptr<native_jit::Kernel> entry;
    if (!entry) {
        entry = std::make_unique<native_jit::Kernel>(
            "quant_gemm_build_grouped_metadata", "quant_gemm/common/grouped_meta.asc",
            std::vector<std::string>{"--cce-auto-sync=off"}, 1);
    }
    return *entry;
}

using Mxfp4Key = std::array<int, 6>; // BM, BN, K, N, experts, workers

native_jit::Kernel &mxfp4_entry(const quant_gmm::Arguments &args) {
    static thread_local native_jit::KernelCache<Mxfp4Key> entries;
    const auto &shape = args.config;
    const Mxfp4Key key{args.tile_rows, args.tile_columns, shape.k, shape.n,
                       args.experts, args.cores};
    return entries.get(key, [&] {
        const auto tag = "grouped_gemm_mxfp4_m" + std::to_string(args.tile_rows) + "_n" +
                         std::to_string(args.tile_columns) + "_k" + std::to_string(shape.k) +
                         "_columns" + std::to_string(shape.n) + "_experts" +
                         std::to_string(args.experts) + "_w" + std::to_string(args.cores);
        return std::make_unique<native_jit::Kernel>(
            tag.c_str(), "quant_gemm/mxfp4_grouped/kernel.asc",
            std::vector<std::string>{"--cce-auto-sync=off",
                                     "-DQUANT_GMM_BM=" + std::to_string(args.tile_rows),
                                     "-DQUANT_GMM_BN=" + std::to_string(args.tile_columns),
                                     "-DQUANT_GMM_K=" + std::to_string(shape.k),
                                     "-DQUANT_GMM_N=" + std::to_string(shape.n),
                                     "-DQUANT_GMM_EXPERTS=" + std::to_string(args.experts),
                                     "-DQUANT_GMM_WORKERS=" + std::to_string(args.cores)},
            args.cores);
    });
}

native_jit::Kernel &int4_g32_entry(int depth, int width, int workers, bool bf16) {
    static thread_local native_jit::ActualEntries<4> entries;
    return entries.get({uint64_t(depth), uint64_t(width), uint64_t(workers), uint64_t(bf16)}, [&] {
        const auto tag = "grouped_gemm_int4_g32_" + std::to_string(depth) + "_" +
                         std::to_string(width) + "_" + std::to_string(workers);
        return std::make_unique<native_jit::Kernel>(
            tag.c_str(), "quant_gemm/int4_g32_grouped/kernel.asc",
            std::vector<std::string>{"--cce-auto-sync=off", "-DA8_DEPTH=" + std::to_string(depth),
                                     "-DA8_WIDTH=" + std::to_string(width),
                                     "-DA8_BF16=" + std::to_string(bf16),
                                     "-DA8_WORKERS=" + std::to_string(workers)},
            workers);
    });
}
} // namespace

void w8a16_dense_launch(void *stream, const w8a16::Arguments &a) {
    const uint64_t jobs = w8a16::jobs(a.rows, a.n, a.batches, a.bm, a.bn);
    w8a16_dense_entry(a).launch_persistent(stream, jobs, a.input, a.weight, a.scales, a.output,
                                           a.workspace, a.rows, a.workspace_elements);
}

void w8a16_quantize_launch(void *stream, const w8a16::QuantizeSources &sources,
                           int k, int workers, bool fp16) {
    const int tile = sources.rows <= 8 ? 8 : sources.rows <= 16 ? 16 : 32;
    using Entries = native_jit::ActualEntries<4>;
    static thread_local Entries entries;
    const Entries::Key key{uint64_t(k), uint64_t(tile), uint64_t(workers), uint64_t(fp16)};
    auto &kernel = entries.get(key, [&] {
        const auto k_str = std::to_string(k);
        const auto tile_str = std::to_string(tile);
        const auto worker_str = std::to_string(workers);
        const auto fp16_str = std::to_string(int(fp16));
        const auto tag =
            "quantize_g256_" + k_str + "_" + tile_str + "_" + worker_str + "_" + fp16_str;
        return std::make_unique<native_jit::Kernel>(
            tag.c_str(), "quant_gemm/w8a16_dense/quantize.asc",
            std::vector<std::string>{"--cce-auto-sync=off", "-DW8A16_QUANT_K=" + k_str,
                                     "-DW8A16_QUANT_ROWS=" + tile_str,
                                     "-DW8A16_QUANT_WORKERS=" + worker_str,
                                     "-DW8A16_QUANT_FP16=" + fp16_str},
            workers);
    });
    const uint64_t jobs = uint64_t((sources.rows + tile - 1) / tile) * (k / w8a16::kGroup);
    kernel.launch_persistent(stream, jobs, sources);
}

void w8a16_grouped_launch(const w8a16_grouped::Arguments &a) {
    w8a16_grouped_entry(a).launch_persistent(a.stream, a.workers, a.activation, a.weight, a.scales,
                                             a.routing, a.output, a.workspace, a.bypass_alias);
}

void build_grouped_metadata_prepare() {
    grouped_meta_entry().prepare();
}

void build_grouped_metadata_launch(void *stream, uintptr_t expert_tokens, uintptr_t metadata,
                                   int experts, int group_list_type, bool is_int64) {
    grouped_meta_entry().launch_persistent(stream, 1, expert_tokens, metadata, int32_t(experts),
                                           int32_t(group_list_type), int32_t(is_int64));
}

void mxfp4_grouped_launch(const quant_gmm::Arguments &args) {
    const bool supported =
        (args.tile_rows == 16 || args.tile_rows == 128 || args.tile_rows == 256) &&
        args.tile_columns >= 64 && args.tile_columns <= 256 &&
        args.tile_columns % (quant_gmm::kVectorLanesPerCube * quant_gmm::Storage::kC0Elements) ==
            0 &&
        args.tile_rows * args.tile_columns * sizeof(float) <= arch2201::kL0CBytes;
    if (!supported)
        throw std::invalid_argument("unsupported grouped GEMM storage plan");
    mxfp4_entry(args).launch_persistent(args.stream, args.cores, args.activation, args.packed,
                                        args.scales, args.routing, args.output, args.workspace);
}

void int4_g32_grouped_launch(void *stream, int depth, int width, int workers,
                             const int4_g32_a8::Inputs &inputs, bool bf16) {
    int4_g32_entry(depth, width, workers, bf16).launch_persistent(stream, workers, inputs);
}

TORCH_LIBRARY_FRAGMENT(sglang_ascend, m) {
    m.def("precompile_w8a16(int k, int n, int batches, bool bf16, int bm, int bn, int bk, "
          "int workers=0, bool? output_bf16=None) -> ()",
          [](int64_t k, int64_t n, int64_t batches, bool bf16, int64_t bm, int64_t bn,
             int64_t bk, int64_t workers, std::optional<bool> output_bf16) {
              TORCH_CHECK_VALUE(k > 0 && k <= UINT16_MAX && k % w8a16::kGroup == 0 &&
                                    n > 0 && n <= INT32_MAX && n % 128 == 0 && batches > 0 &&
                                    batches * k <= UINT16_MAX && uint64_t(batches) * n <= UINT32_MAX / 2 &&
                                    (bm == 16 || bm == 32 || bm == 64 || bm == 128 || bm == 256) &&
                                    (bn == 64 || bn == 128 || bn == 256) && n % bn == 0 &&
                                    (bk == 128 || bk == 256 || bk == 512) && k % bk == 0 &&
                                    w8a16::Storage(bm, bn, bk, bf16).fits(),
                                "invalid W8A16 stable geometry/resource plan");
              const auto available = native_host::core_count(c10_npu::current_device(), true);
              if (!workers)
                  workers = available;
              TORCH_CHECK_VALUE(workers > 0 && workers <= available, "invalid W8A16 worker budget");
              w8a16::Arguments a{};
              a.k = k;
              a.n = n;
              a.batches = batches;
              a.bf16 = bf16;
              a.output_bf16 = output_bf16.value_or(bf16);
              TORCH_CHECK_VALUE(!bf16 || a.output_bf16, "unsupported BF16 to FP16 W8A16");
              a.bm = bm;
              a.bn = bn;
              a.bk = bk;
              a.workers = workers;
              w8a16_dense_entry(a).prepare();
          });

    m.def("precompile_w8a16_grouped(int k, int n, int experts, bool bf16, int bm, int bn, int bk, "
          "int workers=0, bool? output_bf16=None) -> ()",
          [](int64_t k, int64_t n, int64_t experts, bool bf16, int64_t bm, int64_t bn,
             int64_t bk, int64_t workers, std::optional<bool> output_bf16) {
              TORCH_CHECK_VALUE(experts > 0 && experts <= INT32_MAX &&
                                    w8a16_grouped::valid_tile(k, n, bm, bn, bk, bf16),
                                "invalid W8A16 grouped GEMM geometry/resource plan");
              const auto available = grouped_gemm::mixed_cores(c10_npu::current_device());
              if (!workers)
                  workers = available;
              TORCH_CHECK_VALUE(workers > 0 && workers <= available,
                                "invalid W8A16 grouped worker budget");
              w8a16_grouped::Arguments a{};
              a.k = int(k);
              a.n = int(n);
              a.experts = int(experts);
              a.bm = int(bm);
              a.bn = int(bn);
              a.bk = int(bk);
              a.workers = int(workers);
              a.bf16 = bf16;
              a.output_bf16 = output_bf16.value_or(bf16);
              TORCH_CHECK_VALUE(!bf16 || a.output_bf16, "unsupported BF16 to FP16 W8A16 grouped");
              w8a16_grouped_entry(a).prepare();
          });

    m.def("precompile_grouped_gemm(str variant, int k, int n, int experts=0, int block_m=0, "
          "bool bf16=True, int workers=0) -> ()",
          [](const std::string &variant, int64_t k, int64_t n, int64_t experts, int64_t block_m,
             bool bf16, int64_t workers) {
              const auto capacity = grouped_gemm::mixed_cores(c10_npu::current_device());
              if (!workers)
                  workers = capacity;
              TORCH_CHECK_VALUE(workers > 0 && workers <= capacity,
                                "invalid grouped GEMM worker plan");
              if (variant == "mxfp4") {
                  using namespace quant_gmm;
                  TORCH_CHECK_VALUE(k > 0 && k <= INT32_MAX && n > 0 && n <= INT32_MAX &&
                                        experts > 0 && experts <= INT32_MAX,
                                    "invalid MXFP4 grouped GEMM geometry");
                  const auto plan = geometry(int(k), int(n), int(block_m));
                  TORCH_CHECK_VALUE(plan[K] > 0, "invalid MXFP4 grouped GEMM storage plan");
                  Arguments args{};
                  args.cores = int(workers);
                  args.experts = int(experts);
                  args.tile_rows = int(plan[BM]);
                  args.tile_columns = int(plan[BN]);
                  args.config = {int(k), int(n)};
                  mxfp4_entry(args).prepare();
              } else if (variant == "int4_g32") {
                  TORCH_CHECK_VALUE(int4_g32_a8::valid_geometry(k, n),
                                    "unsupported INT4 G32 grouped GEMM geometry");
                  int4_g32_entry(int(k), int(n), int(workers), bf16).prepare();
              } else {
                  TORCH_CHECK_VALUE(false, "unknown grouped GEMM variant: ", variant);
              }
          });
}
} // namespace quant_gemm
