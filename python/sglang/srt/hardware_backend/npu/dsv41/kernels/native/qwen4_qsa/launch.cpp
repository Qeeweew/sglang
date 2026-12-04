#include "launch.h"
#include "layout.h"
#include "actual_entry.h"
#include "torch.h"

namespace {
native_jit::Kernel &expand_entry(uint32_t ratio, uint32_t token_topk, uint32_t block_topk,
                                 uint32_t workers) {
    static thread_local native_jit::ActualEntries<4> entries;
    const native_jit::ActualEntries<4>::Key key{ratio, token_topk, block_topk, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_qsa_expand_" + std::to_string(ratio) + "_" +
                          std::to_string(token_topk) + "_" + std::to_string(block_topk) + "_" +
                          std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_QSA_EXPAND=1",
                                       "-DQWEN4_QSA_RATIO=" + std::to_string(ratio),
                                       "-DQWEN4_QSA_TOKEN_TOPK=" + std::to_string(token_topk),
                                       "-DQWEN4_QSA_BLOCK_TOPK=" + std::to_string(block_topk),
                                       "-DQWEN4_QSA_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_qsa/qwen4_qsa.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &mqa_packed_entry(uint32_t Hq, uint32_t D, uint32_t cube_cores) {
    static thread_local native_jit::ActualEntries<3> entries;
    const native_jit::ActualEntries<3>::Key key{Hq, D, cube_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_qsa_mqa_packed_" + std::to_string(Hq) + "_" + std::to_string(D) +
                          "_" + std::to_string(cube_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_QSA_MQA_PACKED=1",
                                       "-DQWEN4_QSA_HQ=" + std::to_string(Hq),
                                       "-DQWEN4_QSA_D=" + std::to_string(D),
                                       "-DQWEN4_QSA_WORKERS=" + std::to_string(cube_cores)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_qsa/qwen4_qsa.asc",
                                                    std::move(flags), cube_cores);
    });
}

native_jit::Kernel &mqa_paged_entry(uint32_t Hq, uint32_t D, uint32_t page_size,
                                    uint32_t cube_cores) {
    static thread_local native_jit::ActualEntries<4> entries;
    const native_jit::ActualEntries<4>::Key key{Hq, D, page_size, cube_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_qsa_mqa_paged_" + std::to_string(Hq) + "_" + std::to_string(D) +
                          "_" + std::to_string(page_size) + "_" + std::to_string(cube_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_QSA_MQA_PAGED=1",
                                       "-DQWEN4_QSA_HQ=" + std::to_string(Hq),
                                       "-DQWEN4_QSA_D=" + std::to_string(D),
                                       "-DQWEN4_QSA_PAGE_SIZE=" + std::to_string(page_size),
                                       "-DQWEN4_QSA_WORKERS=" + std::to_string(cube_cores)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_qsa/qwen4_qsa.asc",
                                                    std::move(flags), cube_cores);
    });
}

native_jit::Kernel &sparse_attn_entry(uint32_t G, uint32_t D, uint32_t cube_cores) {
    static thread_local native_jit::ActualEntries<3> entries;
    const native_jit::ActualEntries<3>::Key key{G, D, cube_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_qsa_sparse_attn_" + std::to_string(G) + "_" + std::to_string(D) +
                          "_" + std::to_string(cube_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_QSA_SPARSE_ATTN=1",
                                       "-DQWEN4_QSA_G=" + std::to_string(G),
                                       "-DQWEN4_QSA_D=" + std::to_string(D),
                                       "-DQWEN4_QSA_WORKERS=" + std::to_string(cube_cores)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_qsa/qwen4_qsa.asc",
                                                    std::move(flags), cube_cores);
    });
}
} // namespace

extern "C" void qwen4_qsa_expand_blocks_launch(void *stream, uint32_t blocks, uint8_t *blk,
                                               uint8_t *qpos, uint8_t *seqlens, uint8_t *out,
                                               int64_t rows, uint32_t ratio, uint32_t token_topk,
                                               uint32_t block_topk) {
    expand_entry(ratio, token_topk, block_topk, blocks)
        .launch_persistent(stream, uint64_t(rows), blk, qpos, seqlens, out, rows);
}

extern "C" void qwen4_qsa_mqa_packed_launch(void *stream, uint32_t cube_cores, uint8_t *q,
                                            uint8_t *k, uint8_t *row_starts, uint8_t *row_ends,
                                            uint8_t *out, uint8_t *ws, int64_t M, int64_t N,
                                            uint32_t Hq, uint32_t D, float inv_sqrt_d) {
    const uint32_t q_tile = (Hq <= 4) ? 4 : (Hq <= 8 ? 2 : 1);
    const uint64_t q_tiles = (uint64_t(M) + q_tile - 1) / q_tile;
    const uint64_t k_tiles = (uint64_t(N) + 127) / 128;
    mqa_packed_entry(Hq, D, cube_cores)
        .launch_persistent(stream, q_tiles * k_tiles, q, k, row_starts, row_ends, out, ws, M, N,
                           inv_sqrt_d);
}

extern "C" void qwen4_qsa_mqa_paged_launch(void *stream, uint32_t cube_cores, uint8_t *q,
                                           uint8_t *k_cache, uint8_t *page_table,
                                           uint8_t *context_lens, uint8_t *out, uint8_t *ws,
                                           int64_t M, int64_t max_pages, int64_t max_model_len,
                                           int64_t total_slots, uint32_t Hq, uint32_t D,
                                           uint32_t page_size, float inv_sqrt_d) {
    const uint64_t k_tiles = (uint64_t(max_model_len) + 127) / 128;
    mqa_paged_entry(Hq, D, page_size, cube_cores)
        .launch_persistent(stream, uint64_t(M) * k_tiles, q, k_cache, page_table, context_lens, out,
                           ws, M, max_pages, max_model_len, total_slots, inv_sqrt_d);
}

extern "C" void qwen4_qsa_sparse_attn_launch(void *stream, uint32_t cube_cores, uint8_t *q,
                                             uint8_t *k_cache, uint8_t *v_cache,
                                             uint8_t *token_slots, uint8_t *out, uint8_t *ws,
                                             int64_t M, int64_t H_kv, int64_t S, uint32_t G,
                                             uint32_t D, float softmax_scale) {
    sparse_attn_entry(G, D, cube_cores)
        .launch_persistent(stream, uint64_t(M) * uint64_t(H_kv), q, k_cache, v_cache, token_slots,
                           out, ws, M, H_kv, S, softmax_scale);
}
