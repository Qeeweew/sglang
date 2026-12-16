#include "launch.h"
#include "layout.h"
#include "actual_entry.h"
#include "torch.h"
namespace {
enum class Operation : uint64_t { Rms, SwiGlu };
using Entries = native_jit::ActualEntries<8>;
native_jit::Kernel &entry(Operation operation, uint64_t rows, uint32_t width, uint32_t budget,
                          bool packed = false, bool fp16 = false, bool prefix = false) {
    static thread_local Entries entries;
    const uint32_t tile_rows =
        operation == Operation::Rms ? 1 : elementwise::tile_rows(rows, width, budget);
    const uint64_t tiles = (rows + tile_rows - 1) / tile_rows;
    const uint32_t workers = budget;
    const Entries::Key key{
        uint64_t(operation), uint64_t(tiles <= workers), width, tile_rows, packed, fp16, prefix, workers};
    return entries.get(key, [&] {
        std::string tag = operation == Operation::Rms ? "rms_norm" : "swiglu";
        for (auto value : key)
            tag += "_" + std::to_string(value);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DELEMENTWISE_WIDTH=" + std::to_string(width),
                                       "-DELEMENTWISE_TILE_ROWS=" + std::to_string(tile_rows),
                                       "-DELEMENTWISE_WORKERS=" + std::to_string(workers),
                                       "-DELEMENTWISE_PACKED=" + std::to_string(packed),
                                       "-DELEMENTWISE_PREFIX=" + std::to_string(prefix)};
        if (operation == Operation::Rms)
            flags.emplace_back("-DELEMENTWISE_RMS=1");
        if (fp16)
            flags.emplace_back("-DELEMENTWISE_STORAGE_FP16=1");
        if (tiles <= workers)
            flags.emplace_back("-DELEMENTWISE_SINGLE_TILE=1");
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "elementwise/elementwise.asc",
                                                    std::move(flags), workers);
    });
}
native_jit::Kernel &whole_row_entry(uint32_t first_width, uint32_t second_width, uint32_t budget,
                                    bool with_rope) {
    TORCH_CHECK_VALUE(budget >= 1, "whole-row RMSNorm requires at least one vector worker");
    static thread_local native_jit::ActualEntries<4> entries;
    return entries.get({first_width, second_width, budget, uint64_t(with_rope)}, [&] {
        const char *tag = with_rope
                              ? (first_width > 0 ? "split_rms_norm_kv_rope_store"
                                                 : "rms_norm_kv_rope_store")
                              : "split_rms_norm";
        std::vector<std::string> flags{
            "--cce-auto-sync=off",
            "-DELEMENTWISE_WHOLE_ROW=1",
            "-DELEMENTWISE_WIDTH=" + std::to_string(first_width),
            "-DELEMENTWISE_SECOND_WIDTH=" + std::to_string(second_width),
            "-DELEMENTWISE_WITH_ROPE=" + std::to_string(with_rope ? 1 : 0),
            "-DELEMENTWISE_WORKERS=" + std::to_string(budget)};
        return std::make_unique<native_jit::Kernel>(tag, "elementwise/elementwise.asc",
                                                    std::move(flags), budget);
    });
}
native_jit::Kernel &dual_scatter_entry(uint32_t width, uint32_t budget) {
    TORCH_CHECK_VALUE(budget >= 1, "dual_scatter_bf16 requires at least one vector worker");
    static thread_local native_jit::ActualEntries<2> entries;
    return entries.get({width, budget}, [&] {
        std::vector<std::string> flags{
            "--cce-auto-sync=off",
            "-DELEMENTWISE_DUAL_SCATTER=1",
            "-DELEMENTWISE_WIDTH=" + std::to_string(width),
            "-DELEMENTWISE_WORKERS=" + std::to_string(budget)};
        return std::make_unique<native_jit::Kernel>(
            "dual_scatter_bf16", "elementwise/elementwise.asc", std::move(flags), budget);
    });
}
} // namespace

void whole_row_rms_launch(void *stream, uint32_t budget, uint32_t first_width,
                          uint32_t second_width, bool with_rope,
                          const elementwise::WholeRowArgs &args) {
    whole_row_entry(first_width, second_width, budget, with_rope)
        .launch_persistent(stream, uint64_t(args.rows), args);
}
void dual_scatter_bf16_launch(void *stream, uint32_t budget, uint32_t width,
                              const elementwise::DualScatterArgs &args) {
    dual_scatter_entry(width, budget).launch_persistent(stream, uint64_t(args.rows), args);
}
void split_rms_norm_launch(void *stream, uint32_t budget, uint8_t *input, uint8_t *first_weight,
                           uint8_t *second_weight, uint8_t *first_out, uint8_t *second_out,
                           uint32_t first_width, uint32_t second_width, float first_eps,
                           float second_eps, int64_t rows, int64_t stride) {
    elementwise::WholeRowArgs args{};
    args.input = reinterpret_cast<uint64_t>(input);
    args.first_weight = reinterpret_cast<uint64_t>(first_weight);
    args.second_weight = reinterpret_cast<uint64_t>(second_weight);
    args.first_out = reinterpret_cast<uint64_t>(first_out);
    args.second_out = reinterpret_cast<uint64_t>(second_out);
    args.rows = rows;
    args.stride = stride;
    args.first_eps = first_eps;
    args.second_eps = second_eps;
    whole_row_rms_launch(stream, budget, first_width, second_width, false, args);
}
extern "C" void dsv41_rms_norm_launch(void *stream, uint32_t blocks, uint8_t *input,
                                      uint8_t *weight, uint8_t *output, int64_t rows,
                                      uint32_t width, float epsilon) {
    entry(Operation::Rms, rows, width, blocks)
        .launch_persistent(stream, rows, input, weight, output, epsilon, rows);
}
extern "C" void dsv41_swiglu_launch(void *stream, uint32_t blocks, uint8_t *gate, uint8_t *up,
                                    uint8_t *count, uint8_t *output, int64_t capacity,
                                    uint32_t width, float limit, bool packed, bool fp16) {
    const uint32_t tile_rows = elementwise::tile_rows(capacity, width, blocks);
    auto &kernel = entry(Operation::SwiGlu, capacity, width, blocks, packed, fp16, count != nullptr);
    const uint64_t tiles = (capacity + tile_rows - 1) / tile_rows;
    kernel.launch_persistent(stream, tiles, gate, up, count, output, limit, capacity);
}
TORCH_LIBRARY_FRAGMENT(sglang_ascend, m) {
    m.def("precompile_elementwise(str operation, int rows, int width, int workers, bool "
          "packed=False, "
          "bool fp16=False, bool prefix=False, int second_width=0) -> ()",
          [](const std::string &operation, int64_t rows, int64_t width, int64_t workers,
             bool packed, bool fp16, bool prefix, int64_t second_width) {
              using namespace elementwise;
              TORCH_CHECK_VALUE(rows > 0 && width > 0 && width <= UINT32_MAX && workers > 0 &&
                                    workers <= native_host::core_count(c10_npu::current_device()),
                                "actual elementwise geometry/worker budget required");
              if (operation == "split_rms_norm" || operation == "split_rms_norm_kv_rope_store") {
                  const bool with_rope = operation == "split_rms_norm_kv_rope_store";
                  TORCH_CHECK_VALUE(!packed && !fp16 && !prefix && width <= kReductionPanelElements &&
                                        width % kFp32VectorElements == 0 && second_width > 0 &&
                                        second_width <= kReductionPanelElements &&
                                        second_width % kFp32VectorElements == 0 &&
                                        (!with_rope || second_width >= kRotaryDim) &&
                                        split_chunk_rows(uint32_t(width), uint32_t(second_width),
                                                         with_rope) > 0,
                                    "invalid split RMSNorm widths");
                  whole_row_entry(uint32_t(width), uint32_t(second_width), uint32_t(workers),
                                  with_rope)
                      .prepare();
                  return;
              }
              if (operation == "rms_norm_kv_rope_store") {
                  TORCH_CHECK_VALUE(!packed && !fp16 && !prefix && second_width == 0 &&
                                        width >= kRotaryDim && width <= kReductionPanelElements &&
                                        width % kFp32VectorElements == 0 &&
                                        split_chunk_rows(0, uint32_t(width), true) > 0,
                                    "invalid rms_norm_kv_rope_store width");
                  whole_row_entry(0, uint32_t(width), uint32_t(workers), true).prepare();
                  return;
              }
              if (operation == "dual_scatter_bf16") {
                  TORCH_CHECK_VALUE(!packed && !fp16 && !prefix && second_width == 0 &&
                                        width % 16 == 0 &&
                                        dual_scatter_chunk_rows(uint32_t(width)) > 0,
                                    "invalid dual_scatter_bf16 width");
                  dual_scatter_entry(uint32_t(width), uint32_t(workers)).prepare();
                  return;
              }
              TORCH_CHECK_VALUE(second_width == 0, "second_width is only for split RMSNorm");
              if (operation == "rms_norm") {
                  TORCH_CHECK_VALUE(!packed && !fp16 && !prefix &&
                                        width <= 2 * kReductionPanelElements &&
                                        width % kFp32VectorElements == 0 &&
                                        (width <= kReductionPanelElements ||
                                         width % (2 * kFp32VectorElements) == 0),
                                    "invalid RMSNorm geometry/storage");
                  entry(Operation::Rms, rows, uint32_t(width), uint32_t(workers)).prepare();
              } else {
                  TORCH_CHECK_VALUE(operation == "swiglu" && width % 32 == 0 &&
                                        SwiGluLayout(align_elements(uint32_t(width))).bytes <=
                                            arch2201::kUbBytes,
                                    "invalid SwiGLU geometry");
                  entry(Operation::SwiGlu, rows, uint32_t(width), uint32_t(workers), packed, fp16,
                        prefix)
                      .prepare();
              }
          });
}
