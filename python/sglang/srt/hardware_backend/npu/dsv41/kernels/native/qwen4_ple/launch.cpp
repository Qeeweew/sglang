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
                                       "-DQWEN4_PLE_DIM=" + std::to_string(dim),
                                       "-DQWEN4_PLE_ID_I32=" + std::to_string(id_is_i32 ? 1 : 0),
                                       "-DQWEN4_PLE_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_ple/gather.asc",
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
                                       "-DQWEN4_NORM_H=" + std::to_string(hidden),
                                       "-DQWEN4_NORM_GROUP=" + std::to_string(group_size),
                                       "-DQWEN4_NORM_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_ple/grouped_norm.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &conv_entry(uint32_t channels, uint32_t kernel_size, uint32_t dilation,
                               uint32_t conv_mode, uint32_t workers) {
    static thread_local native_jit::ActualEntries<5> entries;
    const native_jit::ActualEntries<5>::Key key{channels, kernel_size, dilation, conv_mode,
                                                workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_short_conv_" + std::to_string(channels) + "_" +
                          std::to_string(kernel_size) + "_" + std::to_string(dilation) + "_m" +
                          std::to_string(conv_mode) + "_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_CONV_C=" + std::to_string(channels),
                                       "-DQWEN4_CONV_K=" + std::to_string(kernel_size),
                                       "-DQWEN4_CONV_D=" + std::to_string(dilation),
                                       "-DQWEN4_CONV_MODE=" + std::to_string(conv_mode),
                                       "-DQWEN4_CONV_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_ple/short_conv.asc",
                                                    std::move(flags), workers);
    });
}
} // namespace

extern "C" void qwen4_ple_gather_bf16_launch(void *stream, uint32_t blocks, uint8_t *table,
                                             uint8_t *ids, uint8_t *out, int64_t rows, uint32_t dim,
                                             bool id_is_i32, int64_t vocab_start,
                                             int64_t vocab_end) {
    const uint32_t row_bytes = qwen4_ple::align_up(dim * 2u, qwen4_ple::kDmaBlockBytes);
    const uint32_t max_batch_ub = qwen4_ple::kUbBankBytes / row_bytes;
    const uint32_t max_batch =
        max_batch_ub >= 32u ? 32u : (max_batch_ub >= 1u ? max_batch_ub : 1u);
    const uint64_t target_chunks = uint64_t(blocks) * 2u;
    const uint64_t raw_batch = (uint64_t(rows) + target_chunks - 1u) / target_chunks;
    const uint32_t batch_rows =
        uint32_t(raw_batch < 1u ? 1u : (raw_batch > max_batch ? max_batch : raw_batch));
    const uint64_t chunks = (uint64_t(rows) + batch_rows - 1u) / batch_rows;
    gather_entry(dim, id_is_i32, blocks)
        .launch_persistent(stream, chunks, table, ids, out, rows, int64_t(batch_rows), vocab_start,
                           vocab_end);
}

extern "C" void qwen4_grouped_gemma_rmsnorm_launch(void *stream, uint32_t blocks, uint8_t *x,
                                                   uint8_t *weight, uint8_t *out, int64_t rows,
                                                   uint32_t hidden, uint32_t group_size,
                                                   float eps) {
    const uint64_t jobs = uint64_t(rows) * uint64_t(hidden / group_size);
    norm_entry(hidden, group_size, blocks)
        .launch_persistent(stream, jobs, x, weight, out, rows, eps);
}

extern "C" void qwen4_ple_short_conv_launch(void *stream, uint32_t blocks, uint8_t *x,
                                            uint8_t *weight, uint8_t *out, int64_t batch,
                                            uint32_t channels, int64_t out_width, int64_t in_len,
                                            uint32_t kernel_size, uint32_t dilation) {
    const uint32_t conv_mode = (out_width > int64_t(qwen4_ple::kShortConvMaxDecodeW)) ? 1u : 0u;
    uint64_t jobs = 0;
    if (conv_mode == 1u) {
        const uint64_t c_tiles =
            (uint64_t(channels) + qwen4_ple::kShortConvPrefillTileC - 1u) /
            qwen4_ple::kShortConvPrefillTileC;
        const uint64_t w_tiles =
            (uint64_t(out_width) + qwen4_ple::kShortConvPrefillTileW - 1u) /
            qwen4_ple::kShortConvPrefillTileW;
        jobs = uint64_t(batch) * c_tiles * w_tiles;
    } else {
        const uint32_t tile_c = qwen4_ple::short_conv_decode_tile_c(kernel_size, dilation);
        const uint64_t c_tiles = (uint64_t(channels) + tile_c - 1u) / tile_c;
        jobs = uint64_t(batch) * c_tiles;
    }
    conv_entry(channels, kernel_size, dilation, conv_mode, blocks)
        .launch_persistent(stream, jobs, x, weight, out, batch, out_width, in_len);
}
