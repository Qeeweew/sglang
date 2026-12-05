#include "launch.h"
#include "layout.h"
#include "actual_entry.h"
#include "torch.h"

namespace {
native_jit::Kernel &combine_norm_entry(uint32_t hc_count, uint32_t hidden_size, uint32_t with_norm,
                                       uint32_t workers) {
    static thread_local native_jit::ActualEntries<4> entries;
    const native_jit::ActualEntries<4>::Key key{hc_count, hidden_size, with_norm, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_hc_combine_norm_hc" + std::to_string(hc_count) + "_d" +
                          std::to_string(hidden_size) + "_n" + std::to_string(with_norm) + "_" +
                          std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_HC_COUNT=" + std::to_string(hc_count),
                                       "-DQWEN4_HC_HIDDEN=" + std::to_string(hidden_size),
                                       "-DQWEN4_HC_WITH_NORM=" + std::to_string(with_norm),
                                       "-DQWEN4_HC_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_hc/hc_combine_norm.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &combine_norm_1c2v_entry(uint32_t hc_count, uint32_t hidden_size,
                                            uint32_t with_norm, uint32_t cube_cores) {
    static thread_local native_jit::ActualEntries<4> entries;
    const native_jit::ActualEntries<4>::Key key{hc_count, hidden_size, with_norm, cube_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_hc_combine_norm_1c2v_hc" + std::to_string(hc_count) + "_d" +
                          std::to_string(hidden_size) + "_n" + std::to_string(with_norm) + "_" +
                          std::to_string(cube_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_HC_COUNT=" + std::to_string(hc_count),
                                       "-DQWEN4_HC_HIDDEN=" + std::to_string(hidden_size),
                                       "-DQWEN4_HC_WITH_NORM=" + std::to_string(with_norm),
                                       "-DQWEN4_HC_WORKERS=" + std::to_string(cube_cores)};
        return std::make_unique<native_jit::Kernel>(
            tag.c_str(), "qwen4_hc/hc_combine_norm_1c2v.asc", std::move(flags), cube_cores);
    });
}

native_jit::Kernel &mix_silu_div_entry(uint32_t hc_count, uint32_t workers) {
    static thread_local native_jit::ActualEntries<2> entries;
    const native_jit::ActualEntries<2>::Key key{hc_count, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_hc_mix_silu_div_hc" + std::to_string(hc_count) + "_" +
                          std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off", "-DQWEN4_HC_MIX_KIND=0",
                                       "-DQWEN4_HC_COUNT=" + std::to_string(hc_count),
                                       "-DQWEN4_HC_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_hc/hc_mix_epilogue.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &mix_epilogue_entry(uint32_t hc_count, uint32_t hidden_size, uint32_t workers) {
    static thread_local native_jit::ActualEntries<3> entries;
    const native_jit::ActualEntries<3>::Key key{hc_count, hidden_size, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_hc_mix_epilogue_hc" + std::to_string(hc_count) + "_d" +
                          std::to_string(hidden_size) + "_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off", "-DQWEN4_HC_MIX_KIND=1",
                                       "-DQWEN4_HC_COUNT=" + std::to_string(hc_count),
                                       "-DQWEN4_HC_HIDDEN=" + std::to_string(hidden_size),
                                       "-DQWEN4_HC_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_hc/hc_mix_epilogue.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &mix_down_silu_entry(uint32_t hc_count, uint32_t hidden_size, uint32_t lowrank,
                                        uint32_t cube_cores) {
    static thread_local native_jit::ActualEntries<4> entries;
    const native_jit::ActualEntries<4>::Key key{hc_count, hidden_size, lowrank, cube_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_hc_mix_down_silu_hc" + std::to_string(hc_count) + "_d" +
                          std::to_string(hidden_size) + "_r" + std::to_string(lowrank) + "_" +
                          std::to_string(cube_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off", "-DQWEN4_HC_MIX_KIND=2",
                                       "-DQWEN4_HC_COUNT=" + std::to_string(hc_count),
                                       "-DQWEN4_HC_HIDDEN=" + std::to_string(hidden_size),
                                       "-DQWEN4_HC_LOWRANK=" + std::to_string(lowrank),
                                       "-DQWEN4_HC_WORKERS=" + std::to_string(cube_cores)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_hc/hc_mix.asc",
                                                    std::move(flags), cube_cores);
    });
}

native_jit::Kernel &mix_up_epilogue_entry(uint32_t hc_count, uint32_t hidden_size, uint32_t lowrank,
                                          uint32_t cube_cores) {
    static thread_local native_jit::ActualEntries<4> entries;
    const native_jit::ActualEntries<4>::Key key{hc_count, hidden_size, lowrank, cube_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_hc_mix_up_epilogue_hc" + std::to_string(hc_count) + "_d" +
                          std::to_string(hidden_size) + "_r" + std::to_string(lowrank) + "_" +
                          std::to_string(cube_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off", "-DQWEN4_HC_MIX_KIND=3",
                                       "-DQWEN4_HC_COUNT=" + std::to_string(hc_count),
                                       "-DQWEN4_HC_HIDDEN=" + std::to_string(hidden_size),
                                       "-DQWEN4_HC_LOWRANK=" + std::to_string(lowrank),
                                       "-DQWEN4_HC_WORKERS=" + std::to_string(cube_cores)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_hc/hc_mix.asc",
                                                    std::move(flags), cube_cores);
    });
}

native_jit::Kernel &mix_up_large_entry(uint32_t hc_count, uint32_t hidden_size, uint32_t lowrank,
                                       uint32_t cube_cores) {
    static thread_local native_jit::ActualEntries<4> entries;
    const native_jit::ActualEntries<4>::Key key{hc_count, hidden_size, lowrank, cube_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_hc_mix_up_large_hc" + std::to_string(hc_count) + "_d" +
                          std::to_string(hidden_size) + "_r" + std::to_string(lowrank) + "_" +
                          std::to_string(cube_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_HC_COUNT=" + std::to_string(hc_count),
                                       "-DQWEN4_HC_HIDDEN=" + std::to_string(hidden_size),
                                       "-DQWEN4_HC_LOWRANK=" + std::to_string(lowrank),
                                       "-DQWEN4_HC_WORKERS=" + std::to_string(cube_cores)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_hc/hc_mix_up_large.asc",
                                                    std::move(flags), cube_cores);
    });
}

native_jit::Kernel &mix_fused_entry(uint32_t hc_count, uint32_t hidden_size, uint32_t lowrank,
                                    uint32_t cube_cores) {
    static thread_local native_jit::ActualEntries<4> entries;
    const native_jit::ActualEntries<4>::Key key{hc_count, hidden_size, lowrank, cube_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_hc_mix_fused_hc" + std::to_string(hc_count) + "_d" +
                          std::to_string(hidden_size) + "_r" + std::to_string(lowrank) + "_" +
                          std::to_string(cube_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_HC_COUNT=" + std::to_string(hc_count),
                                       "-DQWEN4_HC_HIDDEN=" + std::to_string(hidden_size),
                                       "-DQWEN4_HC_LOWRANK=" + std::to_string(lowrank),
                                       "-DQWEN4_HC_WORKERS=" + std::to_string(cube_cores)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_hc/hc_mix_fused.asc",
                                                    std::move(flags), cube_cores);
    });
}
} // namespace

extern "C" void qwen4_hc_combine_norm_launch(void *stream, uint32_t vector_cores,
                                             uint8_t *block_output, uint8_t *hyper_input,
                                             uint8_t *hyper_input_normed, uint8_t *inject_weight,
                                             uint8_t *norm_weight, uint8_t *out_residual,
                                             uint8_t *out_normed, int64_t rows, uint32_t hc_count,
                                             uint32_t hidden_size, uint32_t with_norm, float eps) {
    const uint64_t jobs = uint64_t(rows) * uint64_t(hc_count);
    combine_norm_entry(hc_count, hidden_size, with_norm, vector_cores)
        .launch_persistent(stream, jobs, block_output, hyper_input, hyper_input_normed,
                           inject_weight, norm_weight, out_residual, out_normed, rows, eps);
}

extern "C" void qwen4_hc_combine_norm_1c2v_launch(void *stream, uint32_t cube_cores,
                                                  uint8_t *block_output, uint8_t *hyper_input,
                                                  uint8_t *hyper_input_normed,
                                                  uint8_t *inject_weight, uint8_t *norm_weight,
                                                  uint8_t *out_residual, uint8_t *out_normed,
                                                  uint8_t *workspace, int64_t rows,
                                                  uint32_t hc_count, uint32_t hidden_size,
                                                  uint32_t with_norm, float eps) {
    combine_norm_1c2v_entry(hc_count, hidden_size, with_norm, cube_cores)
        .launch_persistent(stream, uint64_t(rows), block_output, hyper_input, hyper_input_normed,
                           inject_weight, norm_weight, out_residual, out_normed, workspace, rows,
                           eps);
}

extern "C" void qwen4_hc_mix_silu_div_launch(void *stream, uint32_t vector_cores, uint8_t *down_out,
                                             uint8_t *out, int64_t total_elems, uint32_t hc_count) {
    const uint64_t tiles =
        (uint64_t(total_elems) + uint64_t(qwen4_hc::kMixSiluTileElems) - 1u) /
        uint64_t(qwen4_hc::kMixSiluTileElems);
    mix_silu_div_entry(hc_count, vector_cores)
        .launch_persistent(stream, tiles, down_out, out, total_elems);
}

extern "C" void qwen4_hc_mix_epilogue_launch(void *stream, uint32_t vector_cores, uint8_t *up_out,
                                             uint8_t *hyper_input_normed, uint8_t *out,
                                             int64_t rows, uint32_t hc_count,
                                             uint32_t hidden_size) {
    const uint32_t dtile = (hidden_size <= 2560u) ? hidden_size : 2048u;
    const uint64_t d_tiles = (uint64_t(hidden_size) + uint64_t(dtile) - 1u) / uint64_t(dtile);
    const uint64_t tasks = uint64_t(rows) * d_tiles;
    mix_epilogue_entry(hc_count, hidden_size, vector_cores)
        .launch_persistent(stream, tasks, up_out, hyper_input_normed, out, rows);
}

extern "C" void qwen4_hc_mix_down_silu_launch(void *stream, uint32_t cube_cores,
                                              uint8_t *hyper_input_normed, uint8_t *weight_down,
                                              uint8_t *out, uint8_t *workspace, int64_t rows,
                                              uint32_t hc_count, uint32_t hidden_size,
                                              uint32_t lowrank) {
    const uint64_t n_tiles = uint64_t(lowrank / 16u);
    mix_down_silu_entry(hc_count, hidden_size, lowrank, cube_cores)
        .launch_persistent(stream, n_tiles, hyper_input_normed, weight_down, out, workspace, rows);
}

extern "C" void qwen4_hc_mix_up_epilogue_launch(void *stream, uint32_t cube_cores, uint8_t *z,
                                                uint8_t *weight_up, uint8_t *hyper_input_normed,
                                                uint8_t *out, uint8_t *workspace, int64_t rows,
                                                uint32_t hc_count, uint32_t hidden_size,
                                                uint32_t lowrank) {
    const uint32_t dtile = qwen4_hc::hc_mix_up_dtile(hidden_size);
    const uint64_t d_tiles = uint64_t(hidden_size / dtile);
    mix_up_epilogue_entry(hc_count, hidden_size, lowrank, cube_cores)
        .launch_persistent(stream, d_tiles, z, weight_up, hyper_input_normed, out, workspace, rows);
}

extern "C" void qwen4_hc_mix_up_large_launch(void *stream, uint32_t cube_cores, uint8_t *z,
                                             uint8_t *weight_up, uint8_t *hyper_input_normed,
                                             uint8_t *out, uint8_t *workspace, int64_t rows,
                                             uint32_t hc_count, uint32_t hidden_size,
                                             uint32_t lowrank) {
    const int64_t tile_m = (rows <= 256) ? 32 : 64;
    const uint64_t num_m_tiles = uint64_t((rows + tile_m - 1) / tile_m);
    const uint64_t d_tiles = uint64_t(hidden_size / 256u);
    mix_up_large_entry(hc_count, hidden_size, lowrank, cube_cores)
        .launch_persistent(stream, d_tiles * num_m_tiles, z, weight_up, hyper_input_normed, out,
                           workspace, rows);
}

extern "C" void qwen4_hc_mix_fused_launch(void *stream, uint32_t cube_cores,
                                          uint8_t *hyper_input_normed, uint8_t *weight_down,
                                          uint8_t *weight_up, uint8_t *out, uint8_t *workspace,
                                          int64_t rows, uint32_t hc_count, uint32_t hidden_size,
                                          uint32_t lowrank) {
    const uint64_t n_tiles = uint64_t(lowrank / 16u);
    const uint32_t dtile = qwen4_hc::hc_mix_up_dtile(hidden_size);
    const uint64_t d_tiles = uint64_t(hidden_size / dtile);
    const uint64_t blocks = (n_tiles > d_tiles) ? n_tiles : d_tiles;
    mix_fused_entry(hc_count, hidden_size, lowrank, cube_cores)
        .launch_persistent(stream, blocks, hyper_input_normed, weight_down, weight_up, out,
                           workspace, rows);
}
