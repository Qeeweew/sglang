#include "launch.h"
#include "layout.h"
#include "actual_entry.h"
#include "torch.h"

namespace {
native_jit::Kernel &gather_entry(uint32_t dim, bool id_is_i32, uint32_t workers) {
    static thread_local native_jit::ActualEntries<3> entries;
    const native_jit::ActualEntries<3>::Key key{dim, uint64_t(id_is_i32), workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_ple_gather_" + std::to_string(dim) + "_" +
                          std::to_string(int(id_is_i32)) + "_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_PLE_GATHER=1",
                                       "-DQWEN4_PLE_DIM=" + std::to_string(dim),
                                       "-DQWEN4_PLE_ID_I32=" + std::to_string(id_is_i32 ? 1 : 0),
                                       "-DQWEN4_PLE_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_ple/qwen4_ple.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &norm_entry(uint32_t hidden, uint32_t group_size, uint32_t workers) {
    static thread_local native_jit::ActualEntries<3> entries;
    const native_jit::ActualEntries<3>::Key key{hidden, group_size, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_grouped_norm_" + std::to_string(hidden) + "_" +
                          std::to_string(group_size) + "_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_PLE_GROUPED_NORM=1",
                                       "-DQWEN4_NORM_H=" + std::to_string(hidden),
                                       "-DQWEN4_NORM_GROUP=" + std::to_string(group_size),
                                       "-DQWEN4_NORM_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_ple/qwen4_ple.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &conv_entry(uint32_t channels, uint32_t kernel_size, uint32_t dilation,
                               uint32_t workers) {
    static thread_local native_jit::ActualEntries<4> entries;
    const native_jit::ActualEntries<4>::Key key{channels, kernel_size, dilation, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_short_conv_" + std::to_string(channels) + "_" +
                          std::to_string(kernel_size) + "_" + std::to_string(dilation) + "_" +
                          std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_PLE_SHORT_CONV=1",
                                       "-DQWEN4_CONV_C=" + std::to_string(channels),
                                       "-DQWEN4_CONV_K=" + std::to_string(kernel_size),
                                       "-DQWEN4_CONV_D=" + std::to_string(dilation),
                                       "-DQWEN4_CONV_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_ple/qwen4_ple.asc",
                                                    std::move(flags), workers);
    });
}
} // namespace

extern "C" void qwen4_ple_gather_bf16_launch(void *stream, uint32_t blocks, uint8_t *table,
                                             uint8_t *ids, uint8_t *out, int64_t rows, uint32_t dim,
                                             bool id_is_i32, int64_t vocab_start,
                                             int64_t vocab_end) {
    const uint32_t row_bytes = qwen4_ple::align_up(dim * 2, qwen4_ple::kDmaBlockBytes);
    const uint32_t max_batch = qwen4_ple::kUbBankBytes / row_bytes;
    const uint32_t batch_rows = max_batch >= 32 ? 32 : (max_batch >= 1 ? max_batch : 1);
    const uint64_t chunks = (uint64_t(rows) + batch_rows - 1) / batch_rows;
    gather_entry(dim, id_is_i32, blocks)
        .launch_persistent(stream, chunks, table, ids, out, rows, vocab_start, vocab_end);
}

extern "C" void qwen4_grouped_gemma_rmsnorm_launch(void *stream, uint32_t blocks, uint8_t *x,
                                                   uint8_t *weight, uint8_t *out, int64_t rows,
                                                   uint32_t hidden, uint32_t group_size,
                                                   float eps) {
    const uint64_t jobs = uint64_t(rows) * uint64_t(hidden / group_size);
    norm_entry(hidden, group_size, blocks).launch_persistent(stream, jobs, x, weight, out, rows, eps);
}

extern "C" void qwen4_ple_short_conv_launch(void *stream, uint32_t blocks, uint8_t *x,
                                            uint8_t *weight, uint8_t *out, int64_t batch,
                                            uint32_t channels, int64_t out_width, int64_t in_len,
                                            uint32_t kernel_size, uint32_t dilation) {
    const uint64_t c_tiles = (uint64_t(channels) + 63) / 64;
    const uint64_t w_tiles = (uint64_t(out_width) + 63) / 64;
    const uint64_t jobs = uint64_t(batch) * c_tiles * w_tiles;
    conv_entry(channels, kernel_size, dilation, blocks)
        .launch_persistent(stream, jobs, x, weight, out, batch, out_width, in_len);
}
