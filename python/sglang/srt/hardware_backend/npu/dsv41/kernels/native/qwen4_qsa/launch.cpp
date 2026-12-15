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
                                       "-DQWEN4_QSA_RATIO=" + std::to_string(ratio),
                                       "-DQWEN4_QSA_TOKEN_TOPK=" + std::to_string(token_topk),
                                       "-DQWEN4_QSA_BLOCK_TOPK=" + std::to_string(block_topk),
                                       "-DQWEN4_QSA_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_qsa/expand_blocks.asc",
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
                                       "-DQWEN4_QSA_HQ=" + std::to_string(Hq),
                                       "-DQWEN4_QSA_D=" + std::to_string(D),
                                       "-DQWEN4_QSA_WORKERS=" + std::to_string(cube_cores)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_qsa/mqa_packed.asc",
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
                                       "-DQWEN4_QSA_HQ=" + std::to_string(Hq),
                                       "-DQWEN4_QSA_D=" + std::to_string(D),
                                       "-DQWEN4_QSA_PAGE_SIZE=" + std::to_string(page_size),
                                       "-DQWEN4_QSA_WORKERS=" + std::to_string(cube_cores)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_qsa/mqa_paged.asc",
                                                    std::move(flags), cube_cores);
    });
}

// Packed and paged share the 1C2V pipeline. Specialize the address mapping
// separately, including its thread-local kernel cache, before graph capture.
template <bool Packed, bool Physical = false>
native_jit::Kernel &mqa_topk_entry(uint32_t Hq, uint32_t D, uint32_t page_size, uint32_t topk,
                                         uint32_t cube_cores) {
    static thread_local native_jit::ActualEntries<5> entries;
    const native_jit::ActualEntries<5>::Key key{Hq, D, page_size, topk, cube_cores};
    return entries.get(key, [&] {
        const char *prefix = Packed ? "qwen4_qsa_mqa_packed_topk_" : "qwen4_qsa_mqa_paged_topk_";
        if constexpr (Physical)
            prefix = "qwen4_qsa_mqa_packed_topk_physical_blocks_";
        std::string tag = prefix + std::to_string(Hq) + "_" +
                          std::to_string(D) + "_" + std::to_string(page_size) + "_" +
                          std::to_string(topk) + "_" + std::to_string(cube_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_QSA_HQ=" + std::to_string(Hq),
                                       "-DQWEN4_QSA_D=" + std::to_string(D),
                                       "-DQWEN4_QSA_PAGE_SIZE=" + std::to_string(page_size),
                                       "-DQWEN4_QSA_TOPK=" + std::to_string(topk),
                                       "-DQWEN4_QSA_WORKERS=" + std::to_string(cube_cores)};
        if constexpr (Packed)
            flags.emplace_back("-DQWEN4_QSA_PACKED_TOPK=1");
        if constexpr (Physical)
            flags.emplace_back("-DQWEN4_QSA_PHYSICAL_TOPK=1");
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_qsa/mqa_paged_topk.asc",
                                                    std::move(flags), cube_cores);
    });
}

native_jit::Kernel &mqa_paged_topk_merge_entry(uint32_t Hq, uint32_t D, uint32_t page_size,
                                               uint32_t topk, uint32_t cube_cores,
                                               uint32_t vector_cores) {
    static thread_local native_jit::ActualEntries<6> entries;
    const native_jit::ActualEntries<6>::Key key{Hq, D, page_size, topk, cube_cores, vector_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_qsa_mqa_paged_topk_merge_" + std::to_string(Hq) + "_" +
                          std::to_string(D) + "_" + std::to_string(page_size) + "_" +
                          std::to_string(topk) + "_" + std::to_string(cube_cores) + "_" +
                          std::to_string(vector_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_QSA_HQ=" + std::to_string(Hq),
                                       "-DQWEN4_QSA_D=" + std::to_string(D),
                                       "-DQWEN4_QSA_PAGE_SIZE=" + std::to_string(page_size),
                                       "-DQWEN4_QSA_TOPK=" + std::to_string(topk),
                                       "-DQWEN4_QSA_CUBE_CORES=" + std::to_string(cube_cores)};
        return std::make_unique<native_jit::Kernel>(
            tag.c_str(), "qwen4_qsa/mqa_paged_topk_merge.asc", std::move(flags), vector_cores);
    });
}

native_jit::Kernel &sparse_attn_entry(uint32_t G, uint32_t D, uint32_t cube_cores, bool block_rows, bool fp4_kv) {
    static thread_local native_jit::ActualEntries<5> entries;
    const native_jit::ActualEntries<5>::Key key{G, D, cube_cores, uint32_t(block_rows), fp4_kv};
    return entries.get(key, [&] {
        std::string tag = "qwen4_qsa_sparse_attn_" + std::to_string(G) + "_" + std::to_string(D) +
                          "_" + std::to_string(cube_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_QSA_G=" + std::to_string(G),
                                       "-DQWEN4_QSA_D=" + std::to_string(D),
                                       "-DQWEN4_QSA_WORKERS=" + std::to_string(cube_cores)};
        if (fp4_kv) {
            tag += "_fp4_f16";
            flags.emplace_back("-DQWEN4_QSA_FP4_KV=1");
        }
        if (block_rows) {
            tag += "_blocks";
            flags.emplace_back("-DQWEN4_QSA_PHYSICAL_BLOCKS=1");
        }
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_qsa/sparse_attn.asc",
                                                    std::move(flags), cube_cores);
    });
}

native_jit::Kernel &sparse_attn_merge_entry(uint32_t G, uint32_t D, uint32_t vector_cores) {
    static thread_local native_jit::ActualEntries<3> entries;
    const native_jit::ActualEntries<3>::Key key{G, D, vector_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_qsa_sparse_attn_merge_" + std::to_string(G) + "_" +
                          std::to_string(D) + "_" + std::to_string(vector_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_QSA_G=" + std::to_string(G),
                                       "-DQWEN4_QSA_D=" + std::to_string(D),
                                       "-DQWEN4_QSA_WORKERS=" + std::to_string(vector_cores)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_qsa/sparse_attn_merge.asc",
                                                    std::move(flags), vector_cores);
    });
}

native_jit::Kernel &fp4_store_entry(uint32_t vector_cores) {
    static thread_local native_jit::ActualEntries<1> entries;
    const native_jit::ActualEntries<1>::Key key{vector_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_qsa_fp4_store_" + std::to_string(vector_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off"};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_qsa/fp4_store.asc",
                                                    std::move(flags), vector_cores);
    });
}

native_jit::Kernel &fp4_fake_quant_entry(uint32_t vector_cores) {
    static thread_local native_jit::ActualEntries<1> entries;
    const native_jit::ActualEntries<1>::Key key{vector_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_qsa_fp4_fake_quant_" + std::to_string(vector_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off"};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_qsa/fp4_fake_quant.asc",
                                                    std::move(flags), vector_cores);
    });
}

native_jit::Kernel &logical_to_physical_entry(uint32_t vector_cores) {
    static thread_local native_jit::ActualEntries<1> entries;
    const native_jit::ActualEntries<1>::Key key{vector_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_qsa_logical_to_physical_" + std::to_string(vector_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off"};
        return std::make_unique<native_jit::Kernel>(
            tag.c_str(), "qwen4_qsa/logical_to_physical.asc", std::move(flags), vector_cores);
    });
}

native_jit::Kernel &expand_to_physical_entry(uint32_t ratio, uint32_t token_topk,
                                             uint32_t block_topk, uint32_t workers) {
    static thread_local native_jit::ActualEntries<4> entries;
    const native_jit::ActualEntries<4>::Key key{ratio, token_topk, block_topk, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_qsa_expand_to_phys_" + std::to_string(ratio) + "_" +
                          std::to_string(token_topk) + "_" + std::to_string(block_topk) + "_" +
                          std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_QSA_RATIO=" + std::to_string(ratio),
                                       "-DQWEN4_QSA_TOKEN_TOPK=" + std::to_string(token_topk),
                                       "-DQWEN4_QSA_BLOCK_TOPK=" + std::to_string(block_topk),
                                       "-DQWEN4_QSA_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(
            tag.c_str(), "qwen4_qsa/expand_blocks_to_physical.asc", std::move(flags), workers);
    });
}

native_jit::Kernel &graph_metadata_entry(uint32_t vector_cores) {
    static thread_local native_jit::ActualEntries<1> entries;
    const native_jit::ActualEntries<1>::Key key{vector_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_qsa_graph_metadata_" + std::to_string(vector_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off"};
        return std::make_unique<native_jit::Kernel>(
            tag.c_str(), "qwen4_qsa/graph_metadata.asc", std::move(flags), vector_cores);
    });
}

native_jit::Kernel &gather_compressed_keys_entry(uint32_t vector_cores) {
    static thread_local native_jit::ActualEntries<1> entries;
    const native_jit::ActualEntries<1>::Key key{vector_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_qsa_gather_comp_keys_" + std::to_string(vector_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off"};
        return std::make_unique<native_jit::Kernel>(
            tag.c_str(), "qwen4_qsa/gather_compressed_keys.asc", std::move(flags), vector_cores);
    });
}

native_jit::Kernel &indexer_prep_entry(uint32_t mode, uint32_t D, uint32_t is_neox,
                                       uint32_t vector_cores) {
    static thread_local native_jit::ActualEntries<4> entries;
    const native_jit::ActualEntries<4>::Key key{mode, D, is_neox, vector_cores};
    return entries.get(key, [&] {
        std::string tag = "qwen4_qsa_indexer_prep_m" + std::to_string(mode) + "_d" +
                          std::to_string(D) + "_n" + std::to_string(is_neox) + "_" +
                          std::to_string(vector_cores);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_QSA_INDEXER_MODE=" + std::to_string(mode),
                                       "-DQWEN4_QSA_D=" + std::to_string(D),
                                       "-DQWEN4_QSA_IS_NEOX=" + std::to_string(is_neox)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_qsa/indexer_prep.asc",
                                                    std::move(flags), vector_cores);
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
                                            uint32_t Hq, uint32_t D) {
    const uint32_t q_tile = qwen4_qsa::mqa_packed_q_tile(Hq);
    const int64_t q_tiles = (M + int64_t(q_tile) - 1) / int64_t(q_tile);
    const int64_t eff_strips = qwen4_qsa::mqa_packed_eff_strips(M, N, q_tile, cube_cores);
    mqa_packed_entry(Hq, D, cube_cores)
        .launch_persistent(stream, uint64_t(q_tiles * eff_strips), q, k, row_starts, row_ends, out,
                           ws, M, N);
}

extern "C" void qwen4_qsa_mqa_paged_launch(void *stream, uint32_t cube_cores, uint8_t *q,
                                           uint8_t *k_cache, uint8_t *page_table,
                                           uint8_t *context_lens, uint8_t *out, uint8_t *ws,
                                           int64_t M, int64_t max_pages, int64_t max_model_len,
                                           int64_t total_slots, int64_t rows_per_request,
                                           uint32_t Hq, uint32_t D, uint32_t page_size) {
    // Launch all cube_cores so small-group partitioning covers every core lane.
    const uint64_t task_blocks = std::max<uint64_t>(uint64_t(M), uint64_t(cube_cores));
    mqa_paged_entry(Hq, D, page_size, cube_cores)
        .launch_persistent(stream, task_blocks, q, k_cache, page_table, context_lens, out, ws, M,
                           max_pages, max_model_len, total_slots, rows_per_request);
}

extern "C" void qwen4_qsa_mqa_packed_topk_launch(
    void *stream, uint32_t cube_cores, uint8_t *q, uint8_t *k, uint8_t *row_starts,
    uint8_t *row_ends, uint8_t *out, uint8_t *ws, int64_t M, int64_t N) {
    // The packed layout reuses the two metadata pointers for absolute
    // [start, end) ranges. A row has one owner and needs no split reduction.
    constexpr uint32_t hq = 4, depth = 128, page_size = 4, topk = 512;
    const uint64_t tasks = std::max<uint64_t>(uint64_t(M), cube_cores);
    mqa_topk_entry<true>(hq, depth, page_size, topk, cube_cores)
        .launch_persistent(stream, tasks, q, k, row_starts, row_ends, out, ws, M, N, N, N, M,
                           int64_t(1));
}

extern "C" void qwen4_qsa_mqa_packed_topk_physical_blocks_launch(
    void *stream, uint32_t cube_cores, uint8_t *q, uint8_t *k, uint8_t *row_starts,
    uint8_t *row_ends, uint8_t *out, uint8_t *ws, uint8_t *qpos, uint8_t *sids, uint8_t *slens,
    uint8_t *row_map, uint8_t *table, int64_t M, int64_t N, int64_t B, int64_t R, int64_t W,
    int64_t page_size) {
    const uint64_t tasks = std::max<uint64_t>(uint64_t(M), cube_cores);
    mqa_topk_entry<true, true>(4, 128, 4, 512, cube_cores)
        .launch_persistent(stream, tasks, q, k, row_starts, row_ends, out, ws, qpos, sids, slens,
                           row_map, table, B, R, W, page_size, M, N, N, N, M, int64_t(1));
}

extern "C" void qwen4_qsa_mqa_paged_topk_launch(void *stream, uint32_t cube_cores,
                                                uint32_t vector_cores, uint8_t *q, uint8_t *k_cache,
                                                uint8_t *page_table, uint8_t *context_lens,
                                                uint8_t *out, uint8_t *ws, int64_t M,
                                                int64_t max_pages, int64_t max_model_len,
                                                int64_t total_slots, int64_t rows_per_request,
                                                uint32_t Hq, uint32_t D, uint32_t page_size,
                                                uint32_t topk) {
    const int64_t max_splits =
        qwen4_qsa::mqa_paged_topk_max_splits(M, rows_per_request, Hq, cube_cores);
    const uint64_t task_blocks = std::max<uint64_t>(uint64_t(M), uint64_t(cube_cores));
    mqa_topk_entry<false>(Hq, D, page_size, topk, cube_cores)
        .launch_persistent(stream, task_blocks, q, k_cache, page_table, context_lens, out, ws, M,
                           max_pages, max_model_len, total_slots, rows_per_request, max_splits);
    if (max_splits > 1) {
        const uint64_t rank_off =
            qwen4_qsa::mqa_paged_topk_rank_offset(cube_cores, Hq, D, page_size);
        mqa_paged_topk_merge_entry(Hq, D, page_size, topk, cube_cores, vector_cores)
            .launch_persistent(stream, uint64_t(M), context_lens, ws + rank_off, out, M, max_pages,
                               max_model_len, rows_per_request, max_splits);
    }
}

extern "C" void qwen4_qsa_sparse_attn_launch(void *stream, uint32_t cube_cores,
                                             uint32_t vector_cores, uint8_t *q, uint8_t *k_cache,
                                             uint8_t *v_cache, uint8_t *token_slots, uint8_t *gate,
                                             uint8_t *out, uint8_t *ws, int64_t M, int64_t H_kv,
                                             int64_t S, uint32_t G, uint32_t D, float softmax_scale,
                                             int64_t gate_stride_row, int64_t gate_stride_head, bool block_rows, int64_t num_slots, bool fp4_kv) {
    const uint32_t tile_s = qwen4_qsa::sparse_tile_s(D);
    const uint32_t num_splits = qwen4_qsa::choose_sparse_splits(M, H_kv, S, cube_cores, tile_s);
    const uint64_t total_tasks = uint64_t(M) * uint64_t(H_kv) * uint64_t(num_splits);
    sparse_attn_entry(G, D, cube_cores, block_rows, fp4_kv)
        .launch_persistent(stream, total_tasks, q, k_cache, v_cache, token_slots, gate, out, ws, M,
                           H_kv, S, int64_t(num_splits), softmax_scale, gate_stride_row,
                           gate_stride_head, num_slots);
    if (num_splits > 1u) {
        const uint64_t o_off = qwen4_qsa::sparse_split_o_offset(cube_cores, G, D);
        const uint64_t ml_off = qwen4_qsa::sparse_split_ml_offset(cube_cores, G, D, total_tasks);
        sparse_attn_merge_entry(G, D, vector_cores)
            .launch_persistent(stream, uint64_t(M) * uint64_t(H_kv) * uint64_t(G), ws + o_off,
                               ws + ml_off, gate, out, M, H_kv, int64_t(num_splits),
                               gate_stride_row, gate_stride_head);
    }
}

extern "C" void qwen4_qsa_fp4_store_launch(void *stream, uint32_t workers, uint8_t *k, uint8_t *v,
                                           uint8_t *loc, uint8_t *kc, uint8_t *vc, uint8_t *offsets,
                                           int64_t rows, int64_t capacity) {
    // Split small NEXTN batches across workers, coalesce longer prefill runs.
    const int64_t tile = std::min<int64_t>(qwen4_qsa::Fp4KV::kStoreRows,
                                           (4 * rows + workers - 1) / workers);
    fp4_store_entry(workers).launch_persistent(stream, 4 * ((rows + tile - 1) / tile),
                                               k, v, loc, kc, vc, offsets, rows, capacity, tile);
}

extern "C" void qwen4_qsa_fp4_fake_quant_kv_launch(void *stream, uint32_t vector_cores, uint8_t *x,
                                                   uint8_t *out, int64_t total_blocks) {
    fp4_fake_quant_entry(vector_cores)
        .launch_persistent(stream, uint64_t(total_blocks), x, out, total_blocks);
}

extern "C" void qwen4_qsa_logical_to_physical_launch(void *stream, uint32_t vector_cores,
                                                     uint8_t *logical_indices,
                                                     uint8_t *sequence_ids,
                                                     uint8_t *sequence_lengths, uint8_t *row_map,
                                                     uint8_t *table, uint8_t *out, int64_t M,
                                                     int64_t S, int64_t B, int64_t R, int64_t W,
                                                     int64_t page_size) {
    const uint64_t tiles_per_row =
        (uint64_t(S) + uint64_t(qwen4_qsa::LogicalToPhysicalPlan::kTileS) - 1u) /
        uint64_t(qwen4_qsa::LogicalToPhysicalPlan::kTileS);
    const uint64_t total_tiles = uint64_t(M) * tiles_per_row;
    logical_to_physical_entry(vector_cores)
        .launch_persistent(stream, total_tiles, logical_indices, sequence_ids, sequence_lengths,
                           row_map, table, out, M, S, B, R, W, page_size);
}

extern "C" void qwen4_qsa_expand_blocks_to_physical_launch(void *stream, uint32_t vector_cores,
                                                           uint8_t *blk, uint8_t *qpos,
                                                           uint8_t *sids, uint8_t *seqlens,
                                                           uint8_t *rmap, uint8_t *table,
                                                           uint8_t *out, int64_t M, int64_t B,
                                                           int64_t R, int64_t W, int64_t page_size,
                                                           uint32_t ratio, uint32_t token_topk,
                                                           uint32_t block_topk) {
    expand_to_physical_entry(ratio, token_topk, block_topk, vector_cores)
        .launch_persistent(stream, uint64_t(M), blk, qpos, sids, seqlens, rmap, table, out, M, B, R,
                           W, page_size);
}

extern "C" void qwen4_qsa_graph_metadata_launch(
    void *stream, uint32_t vector_cores, uint8_t *seq_lens, uint8_t *req_pool,
    uint8_t *extend_lens, uint8_t *req_to_token, uint8_t *row_seq_lens, uint8_t *row_req_pool,
    uint8_t *row_prefix_lens, uint8_t *compressed_lens, uint8_t *write_locs, uint8_t *page_table,
    uint8_t *logical_positions, uint8_t *state_slots, uint8_t *ring_locs, int64_t bs,
    int64_t num_rows, int64_t num_padding, int64_t extend_len, int64_t seq_offset, int64_t mode,
    int64_t num_req_slots, int64_t row_stride, int64_t max_pages, int64_t ratio, int64_t ring,
    int64_t full_page, uint32_t flags) {
    const uint64_t total_elems = uint64_t(num_rows) * uint64_t(max_pages > 0 ? max_pages : 1);
    const uint64_t page_tiles =
        (total_elems + uint64_t(qwen4_qsa::GraphMetadataPlan::kPageTile) - 1u) /
        uint64_t(qwen4_qsa::GraphMetadataPlan::kPageTile);
    const uint64_t tasks = std::max<uint64_t>(page_tiles, uint64_t(vector_cores));
    graph_metadata_entry(vector_cores)
        .launch_persistent(stream, tasks, seq_lens, req_pool, extend_lens, req_to_token,
                           row_seq_lens, row_req_pool, row_prefix_lens, compressed_lens, write_locs,
                           page_table, logical_positions, state_slots, ring_locs, bs, num_rows,
                           num_padding, extend_len, seq_offset, mode, num_req_slots, row_stride,
                           max_pages, ratio, ring, full_page, flags);
}

extern "C" void qwen4_qsa_gather_compressed_keys_launch(void *stream, uint32_t vector_cores,
                                                        uint8_t *compressed,
                                                        uint8_t *token_slot_table,
                                                        uint8_t *cu_blocks, uint8_t *out,
                                                        int64_t total_blocks, int64_t bs,
                                                        int64_t table_stride, int64_t cap,
                                                        int64_t compress_ratio, int64_t row_bytes) {
    int64_t tile_b = int64_t(qwen4_qsa::GatherCompressedKeysPlan::kMaxBufBytes) /
                     (row_bytes > 0 ? row_bytes : 1);
    if (tile_b > int64_t(qwen4_qsa::GatherCompressedKeysPlan::kMaxTileB))
        tile_b = int64_t(qwen4_qsa::GatherCompressedKeysPlan::kMaxTileB);
    if (tile_b < 1)
        tile_b = 1;
    const uint64_t tiles = (uint64_t(total_blocks) + uint64_t(tile_b) - 1u) / uint64_t(tile_b);
    gather_compressed_keys_entry(vector_cores)
        .launch_persistent(stream, tiles, compressed, token_slot_table, cu_blocks, out,
                           total_blocks, bs, table_stride, cap, compress_ratio, row_bytes);
}

extern "C" void qwen4_qsa_index_q_norm_rope_store_launch(
    void *stream, uint32_t vector_cores, uint8_t *qk, uint8_t *positions, uint8_t *cos_sin_cache,
    uint8_t *axis_map, uint8_t *weight, uint8_t *cache_loc, uint8_t *q_out,
    uint8_t *key_state_buffer, uint8_t *rope_position_buffer, int64_t num_tokens,
    int64_t num_q_heads, int64_t q_heads_padded, int64_t rotary_dim, int64_t num_axes,
    int64_t pos_stride, int64_t cap_pos, int64_t num_slots, uint32_t D, uint32_t is_neox,
    uint32_t cs_is_bf16, float eps) {
    indexer_prep_entry(0u, D, is_neox, vector_cores)
        .launch_persistent(stream, uint64_t(num_tokens), qk, positions, cos_sin_cache, axis_map,
                           weight, cache_loc, q_out, key_state_buffer, rope_position_buffer,
                           num_tokens, num_q_heads, q_heads_padded, rotary_dim, num_axes,
                           pos_stride, cap_pos, num_slots, cs_is_bf16, eps);
}

extern "C" void qwen4_qsa_index_k_compress_store_launch(
    void *stream, uint32_t vector_cores, uint8_t *key_state_buffer, uint8_t *group_locs,
    uint8_t *rope_position_buffer, uint8_t *cos_sin_cache, uint8_t *axis_map, uint8_t *weight,
    uint8_t *write_locs, uint8_t *compressed_k_buffer, int64_t num_groups, int64_t compress_ratio,
    int64_t rotary_dim, int64_t cap_pos, int64_t num_src_slots, int64_t num_dst_slots, uint32_t D,
    uint32_t is_neox, uint32_t cs_is_bf16, float eps) {
    indexer_prep_entry(1u, D, is_neox, vector_cores)
        .launch_persistent(stream, uint64_t(num_groups), key_state_buffer, group_locs,
                           rope_position_buffer, cos_sin_cache, axis_map, weight, write_locs,
                           compressed_k_buffer, num_groups, compress_ratio, rotary_dim, cap_pos,
                           num_src_slots, num_dst_slots, cs_is_bf16, eps);
}

extern "C" void qwen4_qsa_relative_indices_launch(void *stream, uint32_t workers, uint8_t *values,
                                                  uint8_t *indices, uint8_t *lengths,
                                                  uint8_t *starts, uint8_t *out, int64_t rows,
                                                  uint32_t k) {
    static thread_local native_jit::ActualEntries<1> entries;
    const native_jit::ActualEntries<1>::Key key{workers};
    auto &op = entries.get(key, [&] {
        std::string tag = "qwen4_qsa_relative_indices_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_QSA_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(
            tag.c_str(), "qwen4_qsa/relative_indices.asc", std::move(flags), workers);
    });
    op.launch_persistent(stream, rows, values, indices, lengths, starts, out, rows, k);
}
