#include "launch.h"
#include "actual_entry.h"
#include <compressor/params.h>
#include <array>
#include <algorithm>
#include <memory>
#include <torch/library.h>
namespace {
// mode (0=prepare, 1=commit, 2=BF16 scatter, 3=FP4 scatter), ratio, width, slots (0 for fused), rotary_dim, workers.
using CompressorKey = std::array<int64_t, 6>;
native_jit::Kernel &entry(const CompressorKey &key) {
    static thread_local native_jit::KernelCache<CompressorKey> entries;
    return entries.get(key, [&] {
        const int64_t mode = key[0];
        const char *name = mode == 1   ? "compressor_commit"
                           : mode >= 2 ? "compressor_prepare_rope_scatter"
                                       : "compressor_prepare";
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DCOMPRESSOR_RATIO=" + std::to_string(key[1]),
                                       "-DCOMPRESSOR_WIDTH=" + std::to_string(key[2]),
                                       "-DCOMPRESSOR_SLOTS=" + std::to_string(key[3]),
                                       "-DCOMPRESSOR_ROTARY_DIM=" + std::to_string(key[4]),
                                       "-DCOMPRESSOR_WORKERS=" + std::to_string(key[5])};
        if (mode == 1)
            flags.emplace_back("-DCOMPRESSOR_COMMIT=1");
        else if (mode >= 2)
            flags.emplace_back("-DCOMPRESSOR_ROPE_SCATTER=1");
        if (mode == 3)
            flags.emplace_back("-DCOMPRESSOR_PACKED_KV=1");
        return std::make_unique<native_jit::Kernel>(name, "compressor/compressor.asc", flags,
                                                    uint32_t(key[5]));
    });
}
} // namespace
extern "C" void dsv41_compressor_prepare_launch(void *stream, uint32_t blocks, uint8_t *kv,
                                                uint8_t *scores, uint8_t *gamma, uint8_t *cu,
                                                uint8_t *requests, uint8_t *pending,
                                                uint8_t *lengths, uint8_t *pooled, uint8_t *latent,
                                                uint8_t *positions, uint8_t *rope_positions,
                                                uint8_t *starts, int64_t tokens, int64_t batches,
                                                int64_t slots, int64_t ratio, int64_t width) {
    entry({0, ratio, width, slots, 0, blocks})
        .launch_persistent(stream, std::max(tokens, batches), kv, scores, gamma, cu, requests,
                           pending, lengths, pooled, latent, positions, rope_positions, starts,
                           tokens, batches);
}
extern "C" void dsv41_compressor_prepare_rope_scatter_launch(
    void *stream, uint32_t blocks, uint8_t *kv, uint8_t *scores, uint8_t *gamma, uint8_t *cu,
    uint8_t *requests, uint8_t *pending, uint8_t *lengths, uint8_t *full_slots, uint8_t *cos_pad,
    uint8_t *sin_pad, uint8_t *rope_tables, uint8_t *kv_cache, uint8_t *pooled, uint8_t *latent,
    uint8_t *positions, uint8_t *rope_positions, uint8_t *starts, uint8_t *out_slots,
    int64_t tokens, int64_t batches, int64_t slots, int64_t cache_capacity, int64_t rope_limit,
    int64_t ratio, int64_t width, int64_t rotary_dim, bool packed_kv) {
    entry({packed_kv ? 3 : 2, ratio, width, 0, rotary_dim, blocks})
        .launch_persistent(stream, std::max(tokens, batches), kv, scores, gamma, cu, requests,
                           pending, lengths, full_slots, cos_pad, sin_pad, rope_tables, kv_cache,
                           pooled, latent, positions, rope_positions, starts, out_slots, tokens,
                           batches, slots, cache_capacity, rope_limit);
}
extern "C" void dsv41_compressor_commit_launch(void *stream, uint32_t blocks, uint8_t *kv,
                                               uint8_t *scores, uint8_t *cu, uint8_t *requests,
                                               uint8_t *starts, uint8_t *accepted, uint8_t *pending,
                                               uint8_t *lengths, uint8_t *positions,
                                               uint8_t *rope_positions, uint8_t *status,
                                               int64_t batches, int64_t slots, int64_t ratio,
                                               int64_t width) {
    entry({1, ratio, width, slots, 0, blocks})
        .launch_persistent(stream, batches, kv, scores, cu, requests, starts, accepted, pending,
                           lengths, positions, rope_positions, status, batches);
}
TORCH_LIBRARY_FRAGMENT(sglang_ascend, m) {
    m.def("precompile_compressor(int ratio, int width, int slots, int workers, int batches, int "
          "tokens=0, bool commit=False) -> ()",
          [](int64_t ratio, int64_t width, int64_t slots, int64_t workers, int64_t batches,
             int64_t tokens, bool commit) {
              TORCH_CHECK((ratio == 1 || ratio == 2) && width > 0 &&
                              width <= compressor::kWidthCapacityElements &&
                              width % compressor::kWidthAlignmentElements == 0 && slots > 0 &&
                              batches >= 0 && tokens >= 0 && workers > 0 && workers <= UINT32_MAX,
                          "actual aligned compressor geometry and worker plan required");
              entry({commit ? 1 : 0, ratio, width, slots, 0, workers}).prepare();
          });
    m.def("precompile_compressor_rope_scatter(int ratio, int width, int rotary_dim, int workers, bool packed_kv=False) "
          "-> ()",
          [](int64_t ratio, int64_t width, int64_t rotary_dim, int64_t workers, bool packed_kv) {
              TORCH_CHECK((ratio == 1 || ratio == 2) && width > 0 &&
                              width <= compressor::kWidthCapacityElements &&
                              width % compressor::kWidthAlignmentElements == 0 && rotary_dim > 0 &&
                              rotary_dim <= 64 && rotary_dim % 16 == 0 && width >= rotary_dim &&
                              workers > 0 && workers <= UINT32_MAX,
                          "actual aligned fused compressor geometry and worker plan required");
              TORCH_CHECK(!packed_kv || width == 512, "FP4 KV requires width 512");
              entry({packed_kv ? 3 : 2, ratio, width, 0, rotary_dim, workers}).prepare();
          });
}
