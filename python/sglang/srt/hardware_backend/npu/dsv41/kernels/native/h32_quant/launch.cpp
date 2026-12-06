#include "launch.h"
#include "actual_entry.h"
#include "torch.h"
#include <cmath>

namespace h32_quant {
namespace {
native_jit::Kernel &entry(uint32_t workers, uint32_t width, bool bf16, bool interleaved) {
    static thread_local native_jit::ActualEntries<4> entries;
    return entries.get(
        {workers, width, uint64_t(bf16), uint64_t(interleaved)},
        [workers, width, bf16, interleaved] {
            std::vector<std::string> flags{
                "--cce-auto-sync=off",
                "-DH32_WIDTH=" + std::to_string(width),
                "-DH32_BF16=" + std::to_string(int(bf16)),
                "-DH32_INTERLEAVED=" + std::to_string(int(interleaved)),
            };
            return std::make_unique<native_jit::Kernel>("h32_quant", "h32_quant/h32.asc", flags,
                                                        workers);
        });
}

native_jit::Kernel &swiglu_entry(uint32_t workers, uint32_t width, bool bf16, bool interleaved,
                                 bool clipped) {
    static thread_local native_jit::ActualEntries<5> entries;
    return entries.get(
        {workers, width, uint64_t(bf16), uint64_t(interleaved), uint64_t(clipped)},
        [workers, width, bf16, interleaved, clipped] {
            std::vector<std::string> flags{
                "--cce-auto-sync=off",
                "-DH32_WIDTH=" + std::to_string(width),
                "-DH32_BF16=" + std::to_string(int(bf16)),
                "-DH32_INTERLEAVED=" + std::to_string(int(interleaved)),
                "-DH32_CLIPPED=" + std::to_string(int(clipped)),
            };
            return std::make_unique<native_jit::Kernel>(
                "swiglu_h32_quant", "h32_quant/swiglu_h32.asc", flags, workers);
        });
}
} // namespace

void launch(void *stream, uint32_t workers, uint32_t width, bool bf16, bool interleaved,
            uint8_t *input, uint8_t *codes, uint8_t *scales, uint8_t *count, int64_t rows) {
    entry(workers, width, bf16, interleaved)
        .launch_persistent(stream, rows, input, codes, scales, count, rows);
}

void launch_swiglu(void *stream, uint32_t workers, uint32_t width, bool bf16, bool interleaved,
                   uint8_t *gate_up, uint8_t *codes, uint8_t *scales, uint8_t *count, float limit,
                   int64_t rows) {
    const bool clipped = std::isfinite(limit) && is_clipped_limit(double(limit));
    swiglu_entry(workers, width, bf16, interleaved, clipped)
        .launch_persistent(stream, rows, gate_up, codes, scales, count, limit, rows);
}

TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("precompile_h32_quant(int width, bool bf16, bool interleaved) -> ()",
          [](int64_t width, bool bf16, bool interleaved) {
              TORCH_CHECK_VALUE(valid_width(width, interleaved), "invalid H32 width");
              const int workers = native_host::core_count(c10_npu::current_device());
              entry(uint32_t(workers), uint32_t(width), bf16, interleaved).prepare();
          });
    m.def("precompile_swiglu_h32_quant(int width, bool bf16, bool interleaved=True, "
          "bool clipped=True) -> ()",
          [](int64_t width, bool bf16, bool interleaved, bool clipped) {
              TORCH_CHECK_VALUE(valid_swiglu_width(width, interleaved),
                                "invalid fused SwiGLU+H32 width");
              const int workers = native_host::core_count(c10_npu::current_device());
              swiglu_entry(uint32_t(workers), uint32_t(width), bf16, interleaved, clipped)
                  .prepare();
          });
}
} // namespace h32_quant
