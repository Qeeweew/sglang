#include "launch.h"
#include "host.h"
#include <array>
#include <common/actual_entry.h>
#include <memory>
#include <stdexcept>

namespace grouped_gemm {
namespace {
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
            tag.c_str(), "grouped_gemm/mxfp4/kernel.asc",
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
    return entries.get({uint64_t(depth), uint64_t(width), uint64_t(workers), bf16}, [&] {
        const auto tag = "grouped_gemm_int4_g32_" + std::to_string(depth) + "_" +
                         std::to_string(width) + "_" + std::to_string(workers);
        return std::make_unique<native_jit::Kernel>(
            tag.c_str(), "grouped_gemm/int4_g32/kernel.asc",
            std::vector<std::string>{"--cce-auto-sync=off", "-DA8_DEPTH=" + std::to_string(depth),
                                     "-DA8_WIDTH=" + std::to_string(width),
                                     "-DA8_BF16=" + std::to_string(bf16),
                                     "-DA8_WORKERS=" + std::to_string(workers)},
            workers);
    });
}
} // namespace

void mxfp4_launch(const quant_gmm::Arguments &args) {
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

void int4_g32_launch(void *stream, int depth, int width, int workers,
                     const int4_g32_a8::Inputs &inputs, bool bf16) {
    int4_g32_entry(depth, width, workers, bf16).launch_persistent(stream, workers, inputs);
}

TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("precompile_grouped_gemm(str variant, int k, int n, int experts=0, int block_m=0, "
          "bool bf16=True, int workers=0) -> ()",
          [](const std::string &variant, int64_t k, int64_t n, int64_t experts, int64_t block_m,
             bool bf16, int64_t workers) {
              const auto capacity = mixed_cores(c10_npu::current_device());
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
} // namespace grouped_gemm
