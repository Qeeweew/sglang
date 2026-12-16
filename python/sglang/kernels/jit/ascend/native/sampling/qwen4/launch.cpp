#include "launch.h"
#include "actual_entry.h"
#include "torch.h"

namespace {
native_jit::Kernel &top_p_renorm_entry(uint32_t vector_cores) {
    static thread_local native_jit::ActualEntries<1> entries;
    const native_jit::ActualEntries<1>::Key key{vector_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_top_p_renorm_probs_" + std::to_string(vector_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_SAMPLING_WORKERS=" + std::to_string(vector_cores)};
        return std::make_unique<native_jit::Kernel>(
            tag.c_str(), "qwen4_sampling/top_p_renorm.asc", std::move(flags), vector_cores);
    });
}

native_jit::Kernel &sample_from_probs_entry(uint32_t vector_cores) {
    static thread_local native_jit::ActualEntries<1> entries;
    const native_jit::ActualEntries<1>::Key key{vector_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_sample_from_probs_" + std::to_string(vector_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_SAMPLING_WORKERS=" + std::to_string(vector_cores)};
        return std::make_unique<native_jit::Kernel>(
            tag.c_str(), "qwen4_sampling/sample_from_probs.asc", std::move(flags), vector_cores);
    });
}
} // namespace

extern "C" void qwen4_top_p_renorm_probs_launch(void *stream, uint32_t vector_cores,
                                                uint8_t *probs, uint8_t *top_p, uint8_t *out,
                                                int64_t M, int64_t V) {
    if (M <= 0 || V <= 0)
        return;
    top_p_renorm_entry(vector_cores)
        .launch_persistent(stream, uint64_t(M), probs, top_p, out, M, V);
}

extern "C" void qwen4_sample_from_probs_launch(void *stream, uint32_t vector_cores,
                                               uint8_t *probs, uint8_t *uniform, uint8_t *out_tok,
                                               int64_t bs, int64_t V) {
    if (bs <= 0 || V <= 0)
        return;
    sample_from_probs_entry(vector_cores)
        .launch_persistent(stream, uint64_t(bs), probs, uniform, out_tok, bs, V);
}

extern "C" void qwen4_renorm_topk_launch(void *stream, uint32_t workers, uint8_t *weights,
                                         uint8_t *out, int64_t rows) {
    constexpr int tile_rows = 256;
    static thread_local native_jit::ActualEntries<1> entries;
    auto &kernel = entries.get({workers}, [&] {
        return std::make_unique<native_jit::Kernel>(
            "qwen4_renorm_topk", "qwen4_sampling/renorm_topk.asc",
            std::vector<std::string>{"--cce-auto-sync=off",
                                     "-DQWEN4_RENORM_ROWS=" + std::to_string(tile_rows)},
            workers);
    });
    kernel.launch_persistent(stream, (rows + tile_rows - 1) / tile_rows, weights, out, rows);
}
