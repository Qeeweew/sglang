#include "torch.h"
#include "launch.h"
#include "layout.h"

namespace native_host {
namespace {

void qwen4_qsa_expand_blocks(const at::Tensor &block_indices, const at::Tensor &query_positions,
                             const at::Tensor &sequence_lengths, const at::Tensor &out,
                             int64_t compress_ratio, int64_t token_topk) {
    check(block_indices, at::kInt, block_indices.device());
    TORCH_CHECK_VALUE(block_indices.dim() == 2, "block_indices must be [M, block_topk]");
    const int64_t rows = block_indices.size(0);
    const int64_t block_topk = block_indices.size(1);
    TORCH_CHECK_VALUE(compress_ratio >= 1 && token_topk >= 1 && block_topk >= 1,
                      "invalid ratio/token_topk/block_topk");
    const int64_t final_topk = token_topk + compress_ratio - 1;
    check(query_positions, at::kInt, block_indices.device(), {rows});
    check(sequence_lengths, at::kInt, block_indices.device(), {rows});
    check(out, at::kInt, block_indices.device(), {rows, final_topk});
    disjoint({out}, {block_indices, query_positions, sequence_lengths});
    if (rows == 0)
        return;

    const uint32_t blocks = u32(core_count(block_indices.get_device()));
    c10_npu::NPUGuard guard(block_indices.device());
    auto stream = c10_npu::getCurrentNPUStream(block_indices.get_device());
    track(block_indices, stream);
    track(query_positions, stream);
    track(sequence_lengths, stream);
    track(out, stream);

    qwen4_qsa_expand_blocks_launch(stream.stream(), blocks, ptr(block_indices),
                                   ptr(query_positions), ptr(sequence_lengths), ptr(out), rows,
                                   u32(compress_ratio), u32(token_topk), u32(block_topk));
}

void qwen4_qsa_mqa_packed(const at::Tensor &q, const at::Tensor &k, const at::Tensor &row_starts,
                          const at::Tensor &row_ends, const at::Tensor &out,
                          const at::Tensor &workspace) {
    check(q, at::kBFloat16, q.device());
    TORCH_CHECK_VALUE(q.dim() == 3, "q must be [M, Hq, D]");
    const int64_t M = q.size(0);
    const int64_t Hq = q.size(1);
    const int64_t D = q.size(2);
    TORCH_CHECK_VALUE(Hq >= 1 && Hq <= 16 && D >= 64 && (D % 64) == 0,
                      "qwen4_qsa_mqa_packed requires 1<=Hq<=16 and D multiple of 64");
    at::Tensor k2d = k.dim() == 3 ? k.reshape({k.size(0), D}) : k;
    check(k2d, at::kBFloat16, q.device());
    TORCH_CHECK_VALUE(k2d.dim() == 2 && k2d.size(1) == D, "k must be [N, D] or [N, 1, D]");
    const int64_t N = k2d.size(0);
    check(row_starts, at::kInt, q.device(), {M});
    check(row_ends, at::kInt, q.device(), {M});
    check(out, at::kFloat, q.device(), {M, N});
    check(workspace, at::kByte, q.device());

    const uint32_t cube_cores = u32(core_count(q.get_device(), true));
    const uint64_t needed_ws =
        uint64_t(cube_cores) * uint64_t(qwen4_qsa::mqa_packed_ws_core_bytes(u32(Hq)));
    TORCH_CHECK_VALUE(uint64_t(workspace.numel()) >= needed_ws,
                      "qsa_mqa_packed workspace too small: need ", needed_ws, " bytes");
    disjoint({out, workspace}, {q, k2d, row_starts, row_ends});
    if (M == 0 || N == 0)
        return;

    c10_npu::NPUGuard guard(q.device());
    auto stream = c10_npu::getCurrentNPUStream(q.get_device());
    track(q, stream);
    track(k2d, stream);
    track(row_starts, stream);
    track(row_ends, stream);
    track(out, stream);
    track(workspace, stream);

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
    qwen4_qsa_mqa_packed_launch(stream.stream(), cube_cores, ptr(q), ptr(k2d), ptr(row_starts),
                                ptr(row_ends), ptr(out), ptr(workspace), M, N, u32(Hq), u32(D),
                                inv_sqrt_d);
}

void qwen4_qsa_mqa_paged(const at::Tensor &q, const at::Tensor &k_cache,
                         const at::Tensor &page_table, const at::Tensor &context_lens,
                         const at::Tensor &out, const at::Tensor &workspace, int64_t page_size) {
    check(q, at::kBFloat16, q.device());
    TORCH_CHECK_VALUE(q.dim() == 3, "q must be [M, Hq, D]");
    const int64_t M = q.size(0);
    const int64_t Hq = q.size(1);
    const int64_t D = q.size(2);
    TORCH_CHECK_VALUE(Hq >= 1 && Hq <= 16 && D >= 64 && (D % 64) == 0 && page_size >= 1,
                      "invalid qsa_mqa_paged geometry");
    at::Tensor k_flat = k_cache.reshape({-1, D});
    check(k_flat, at::kBFloat16, q.device());
    const int64_t total_slots = k_flat.size(0);
    check(page_table, at::kInt, q.device());
    TORCH_CHECK_VALUE(page_table.dim() == 2 && page_table.size(0) == M,
                      "page_table must be [M, max_pages]");
    const int64_t max_pages = page_table.size(1);
    check(context_lens, at::kInt, q.device(), {M});
    check(out, at::kFloat, q.device());
    TORCH_CHECK_VALUE(out.dim() == 2 && out.size(0) == M, "out must be [M, max_model_len]");
    const int64_t max_model_len = out.size(1);
    check(workspace, at::kByte, q.device());

    const uint32_t cube_cores = u32(core_count(q.get_device(), true));
    const uint64_t needed_ws =
        uint64_t(cube_cores) * uint64_t(qwen4_qsa::mqa_paged_ws_core_bytes(u32(Hq)));
    TORCH_CHECK_VALUE(uint64_t(workspace.numel()) >= needed_ws,
                      "qsa_mqa_paged workspace too small: need ", needed_ws, " bytes");
    disjoint({out, workspace}, {q, k_flat, page_table, context_lens});
    if (M == 0 || max_model_len == 0)
        return;

    c10_npu::NPUGuard guard(q.device());
    auto stream = c10_npu::getCurrentNPUStream(q.get_device());
    track(q, stream);
    track(k_flat, stream);
    track(page_table, stream);
    track(context_lens, stream);
    track(out, stream);
    track(workspace, stream);

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
    qwen4_qsa_mqa_paged_launch(stream.stream(), cube_cores, ptr(q), ptr(k_flat), ptr(page_table),
                               ptr(context_lens), ptr(out), ptr(workspace), M, max_pages,
                               max_model_len, total_slots, u32(Hq), u32(D), u32(page_size),
                               inv_sqrt_d);
}

void qwen4_qsa_sparse_attn(const at::Tensor &q, const at::Tensor &k_cache,
                           const at::Tensor &v_cache, const at::Tensor &token_slots,
                           const at::Tensor &out, const at::Tensor &workspace,
                           double softmax_scale) {
    check(q, at::kBFloat16, q.device());
    TORCH_CHECK_VALUE(q.dim() == 3, "q must be [M, Hq, D]");
    const int64_t M = q.size(0);
    const int64_t Hq = q.size(1);
    const int64_t D = q.size(2);
    check(k_cache, at::kBFloat16, q.device());
    check(v_cache, at::kBFloat16, q.device());
    TORCH_CHECK_VALUE(k_cache.dim() == 3 && v_cache.sizes() == k_cache.sizes() &&
                          k_cache.size(2) == D,
                      "k_cache/v_cache must be [num_slots, H_kv, D]");
    const int64_t H_kv = k_cache.size(1);
    TORCH_CHECK_VALUE(H_kv >= 1 && (Hq % H_kv) == 0, "Hq must be divisible by H_kv");
    const int64_t G = Hq / H_kv;
    TORCH_CHECK_VALUE(G >= 1 && G <= 16 && D >= 64 && (D % 64) == 0,
                      "qwen4_qsa_sparse_attn requires 1<=G<=16 and D multiple of 64");
    check(token_slots, at::kInt, q.device());
    TORCH_CHECK_VALUE(token_slots.dim() == 2 && token_slots.size(0) == M,
                      "token_slots must be [M, S]");
    const int64_t S = token_slots.size(1);
    check(out, at::kBFloat16, q.device(), {M, Hq, D});
    check(workspace, at::kByte, q.device());

    const uint32_t cube_cores = u32(core_count(q.get_device(), true));
    const uint32_t vector_cores = u32(core_count(q.get_device(), false));
    const uint64_t needed_ws =
        qwen4_qsa::sparse_needed_ws_bytes(cube_cores, M, H_kv, S, u32(G), u32(D));
    TORCH_CHECK_VALUE(uint64_t(workspace.numel()) >= needed_ws,
                      "qsa_sparse_attn workspace too small: need ", needed_ws, " bytes");
    disjoint({out, workspace}, {q, k_cache, v_cache, token_slots});
    if (M == 0)
        return;

    c10_npu::NPUGuard guard(q.device());
    auto stream = c10_npu::getCurrentNPUStream(q.get_device());
    track(q, stream);
    track(k_cache, stream);
    track(v_cache, stream);
    track(token_slots, stream);
    track(out, stream);
    track(workspace, stream);

    qwen4_qsa_sparse_attn_launch(stream.stream(), cube_cores, vector_cores, ptr(q), ptr(k_cache),
                                 ptr(v_cache), ptr(token_slots), ptr(out), ptr(workspace), M, H_kv,
                                 S, u32(G), u32(D), f32(softmax_scale));
}

void qwen4_qsa_fp4_fake_quant_kv(const at::Tensor &x, const at::Tensor &out) {
    check(x, at::kBFloat16, x.device());
    TORCH_CHECK_VALUE(x.dim() == 2, "x must be [rows, D]");
    const int64_t rows = x.size(0);
    const int64_t D = x.size(1);
    TORCH_CHECK_VALUE(D >= 16 && (D % 16) == 0,
                      "qwen4_qsa_fp4_fake_quant_kv requires D >= 16 and divisible by 16");
    check(out, at::kBFloat16, x.device(), {rows, D});
    disjoint({out}, {x});
    if (rows == 0)
        return;

    const uint32_t vector_cores = u32(core_count(x.get_device(), false));
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(out, stream);

    const int64_t total_blocks = rows * (D / 16);
    qwen4_qsa_fp4_fake_quant_kv_launch(stream.stream(), vector_cores, ptr(x), ptr(out),
                                       total_blocks);
}

void qwen4_qsa_logical_to_physical(const at::Tensor &logical_indices,
                                   const at::Tensor &sequence_ids,
                                   const at::Tensor &sequence_lengths,
                                   const std::optional<at::Tensor> &row_map,
                                   const at::Tensor &table, const at::Tensor &out) {
    check(logical_indices, at::kInt, logical_indices.device());
    TORCH_CHECK_VALUE(logical_indices.dim() == 2, "logical_indices must be [M, S]");
    const int64_t M = logical_indices.size(0);
    const int64_t S = logical_indices.size(1);
    check(sequence_ids, at::kInt, logical_indices.device(), {M});
    check(sequence_lengths, at::kInt, logical_indices.device());
    TORCH_CHECK_VALUE(sequence_lengths.dim() == 1, "sequence_lengths must be [B]");
    const int64_t B = sequence_lengths.size(0);
    if (row_map) {
        check(*row_map, at::kInt, logical_indices.device(), {B});
    }
    check(table, at::kInt, logical_indices.device());
    TORCH_CHECK_VALUE(table.dim() == 2, "table must be [R, W]");
    const int64_t R = table.size(0);
    const int64_t W = table.size(1);
    check(out, at::kInt, logical_indices.device(), {M, S});
    disjoint({out}, {logical_indices, sequence_ids, sequence_lengths, row_map, table});
    if (M == 0 || S == 0)
        return;

    const uint32_t vector_cores = u32(core_count(logical_indices.get_device(), false));
    c10_npu::NPUGuard guard(logical_indices.device());
    auto stream = c10_npu::getCurrentNPUStream(logical_indices.get_device());
    track(logical_indices, stream);
    track(sequence_ids, stream);
    track(sequence_lengths, stream);
    track(row_map, stream);
    track(table, stream);
    track(out, stream);

    qwen4_qsa_logical_to_physical_launch(stream.stream(), vector_cores, ptr(logical_indices),
                                         ptr(sequence_ids), ptr(sequence_lengths), ptr(row_map),
                                         ptr(table), ptr(out), M, S, B, R, W);
}

void qwen4_qsa_graph_metadata(
    const at::Tensor &seq_lens, const at::Tensor &req_pool_indices,
    const std::optional<at::Tensor> &extend_lens, const at::Tensor &req_to_token,
    const at::Tensor &row_seq_lens, const at::Tensor &row_req_pool,
    const at::Tensor &row_prefix_lens, const at::Tensor &compressed_lens,
    const at::Tensor &write_locs, const at::Tensor &page_table, const at::Tensor &logical_positions,
    const at::Tensor &state_slots, const at::Tensor &ring_locs, int64_t bs, int64_t num_rows,
    int64_t num_padding, int64_t extend_len, int64_t seq_offset, int64_t mode, int64_t ratio,
    int64_t ring, int64_t full_page) {
    const auto dev = seq_lens.device();
    TORCH_CHECK_VALUE(seq_lens.device().is_privateuseone() && seq_lens.is_contiguous() &&
                          seq_lens.dim() == 1 && seq_lens.size(0) >= bs &&
                          (seq_lens.scalar_type() == at::kInt ||
                           seq_lens.scalar_type() == at::kLong),
                      "seq_lens must be contiguous 1D int32/int64 NPU tensor with size >= bs");
    TORCH_CHECK_VALUE(req_pool_indices.device() == dev && req_pool_indices.is_contiguous() &&
                          req_pool_indices.dim() == 1 && req_pool_indices.size(0) >= bs &&
                          (req_pool_indices.scalar_type() == at::kInt ||
                           req_pool_indices.scalar_type() == at::kLong),
                      "req_pool_indices must be contiguous 1D int32/int64 NPU tensor with size >= bs");
    uint32_t flags = 0u;
    if (seq_lens.scalar_type() == at::kLong)
        flags |= 1u;
    if (req_pool_indices.scalar_type() == at::kLong)
        flags |= 2u;
    if (extend_lens.has_value()) {
        TORCH_CHECK_VALUE(extend_lens->device() == dev && extend_lens->is_contiguous() &&
                              extend_lens->dim() == 1 && extend_lens->size(0) >= bs &&
                              (extend_lens->scalar_type() == at::kInt ||
                               extend_lens->scalar_type() == at::kLong),
                          "extend_lens must be contiguous 1D int32/int64 NPU tensor");
        if (extend_lens->scalar_type() == at::kLong)
            flags |= 4u;
    }
    check(req_to_token, at::kInt, dev);
    TORCH_CHECK_VALUE(req_to_token.dim() == 2, "req_to_token must be 2D [num_slots, row_stride]");
    const int64_t num_req_slots = req_to_token.size(0);
    const int64_t row_stride = req_to_token.size(1);

    check(row_seq_lens, at::kInt, dev, {num_rows});
    check(row_req_pool, at::kInt, dev, {num_rows});
    check(row_prefix_lens, at::kInt, dev, {num_rows});
    check(compressed_lens, at::kInt, dev, {num_rows});
    check(write_locs, at::kInt, dev, {num_rows});
    check(page_table, at::kInt, dev);
    TORCH_CHECK_VALUE(page_table.dim() == 2 && page_table.size(0) == num_rows,
                      "page_table must be [num_rows, max_pages]");
    const int64_t max_pages = page_table.size(1);
    check(logical_positions, at::kInt, dev, {num_rows});
    check(state_slots, at::kLong, dev, {num_rows});
    check(ring_locs, at::kInt, dev, {num_rows, ratio});
    TORCH_CHECK_VALUE(mode >= 0 && mode <= 2 && ratio >= 1 && ring >= 1 && full_page >= 1,
                      "invalid QSA graph metadata parameters");
    if (bs <= 0 || num_rows <= 0)
        return;

    const uint32_t vector_cores = u32(core_count(seq_lens.get_device(), false));
    c10_npu::NPUGuard guard(dev);
    auto stream = c10_npu::getCurrentNPUStream(seq_lens.get_device());
    track(seq_lens, stream);
    track(req_pool_indices, stream);
    track(extend_lens, stream);
    track(req_to_token, stream);
    track(row_seq_lens, stream);
    track(row_req_pool, stream);
    track(row_prefix_lens, stream);
    track(compressed_lens, stream);
    track(write_locs, stream);
    track(page_table, stream);
    track(logical_positions, stream);
    track(state_slots, stream);
    track(ring_locs, stream);

    qwen4_qsa_graph_metadata_launch(
        stream.stream(), vector_cores, ptr(seq_lens), ptr(req_pool_indices), ptr(extend_lens),
        ptr(req_to_token), ptr(row_seq_lens), ptr(row_req_pool), ptr(row_prefix_lens),
        ptr(compressed_lens), ptr(write_locs), ptr(page_table), ptr(logical_positions),
        ptr(state_slots), ptr(ring_locs), bs, num_rows, num_padding, extend_len, seq_offset, mode,
        num_req_slots, row_stride, max_pages, ratio, ring, full_page, flags);
}

} // namespace

TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("qwen4_qsa_expand_blocks(Tensor block_indices, Tensor query_positions, Tensor "
          "sequence_lengths, Tensor(a!) out, int compress_ratio, int token_topk) -> ()",
          &qwen4_qsa_expand_blocks);
    m.def("qwen4_qsa_mqa_packed(Tensor q, Tensor k, Tensor row_starts, Tensor row_ends, "
          "Tensor(a!) out, Tensor(b!) workspace) -> ()",
          &qwen4_qsa_mqa_packed);
    m.def("qwen4_qsa_mqa_paged(Tensor q, Tensor k_cache, Tensor page_table, Tensor context_lens, "
          "Tensor(a!) out, Tensor(b!) workspace, int page_size) -> ()",
          &qwen4_qsa_mqa_paged);
    m.def("qwen4_qsa_sparse_attn(Tensor q, Tensor k_cache, Tensor v_cache, Tensor token_slots, "
          "Tensor(a!) out, Tensor(b!) workspace, float softmax_scale) -> ()",
          &qwen4_qsa_sparse_attn);
    m.def("qwen4_qsa_fp4_fake_quant_kv(Tensor x, Tensor(a!) out) -> ()",
          &qwen4_qsa_fp4_fake_quant_kv);
    m.def("qwen4_qsa_logical_to_physical(Tensor logical_indices, Tensor sequence_ids, Tensor "
          "sequence_lengths, Tensor? row_map, Tensor table, Tensor(a!) out) -> ()",
          &qwen4_qsa_logical_to_physical);
    m.def("qwen4_qsa_graph_metadata(Tensor seq_lens, Tensor req_pool_indices, "
          "Tensor? extend_lens, Tensor req_to_token, Tensor(a!) row_seq_lens, "
          "Tensor(b!) row_req_pool, Tensor(c!) row_prefix_lens, Tensor(d!) compressed_lens, "
          "Tensor(e!) write_locs, Tensor(f!) page_table, Tensor(g!) logical_positions, "
          "Tensor(h!) state_slots, Tensor(i!) ring_locs, int bs, int num_rows, "
          "int num_padding, int extend_len, int seq_offset, int mode, int ratio, "
          "int ring, int full_page) -> ()",
          &qwen4_qsa_graph_metadata);
}
} // namespace native_host
