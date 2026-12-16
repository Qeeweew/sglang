#include "torch.h"
#include "launch.h"
#include "layout.h"

namespace native_host {
namespace {

void qwen4_qsa_relative_indices(const at::Tensor &values, const at::Tensor &indices,
                                const at::Tensor &lengths, const at::Tensor &starts,
                                const at::Tensor &out) {
    const auto dev = values.device();
    check(values, at::kFloat, dev);
    TORCH_CHECK_VALUE(values.dim() == 2, "topk values must be a matrix");
    const auto m = values.size(0), k = values.size(1);
    TORCH_CHECK_VALUE(k >= 64 && k <= 4096 && k % 64 == 0, "unsupported selected width");
    check(indices, at::kLong, dev, {m, k});
    check(lengths, at::kInt, dev, {m});
    check(starts, at::kInt, dev, {m});
    check(out, at::kInt, dev, {m, k});
    disjoint({out}, {values, indices, lengths, starts});
    if (!m)
        return;
    c10_npu::NPUGuard guard(dev);
    auto stream = c10_npu::getCurrentNPUStream(values.get_device());
    for (const auto &t : {values, indices, lengths, starts, out})
        track(t, stream);
    qwen4_qsa_relative_indices_launch(stream.stream(), u32(core_count(values.get_device())),
                                      ptr(values), ptr(indices), ptr(lengths), ptr(starts),
                                      ptr(out), m, u32(k));
}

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

    qwen4_qsa_mqa_packed_launch(stream.stream(), cube_cores, ptr(q), ptr(k2d), ptr(row_starts),
                                ptr(row_ends), ptr(out), ptr(workspace), M, N, u32(Hq), u32(D));
}

void qwen4_qsa_mqa_paged(const at::Tensor &q, const at::Tensor &k_cache,
                         const at::Tensor &page_table, const at::Tensor &context_lens,
                         const at::Tensor &out, const at::Tensor &workspace, int64_t page_size,
                         int64_t rows_per_request) {
    check(q, at::kBFloat16, q.device());
    TORCH_CHECK_VALUE(q.dim() == 3, "q must be [M, Hq, D]");
    const int64_t M = q.size(0);
    const int64_t Hq = q.size(1);
    const int64_t D = q.size(2);
    TORCH_CHECK_VALUE(Hq >= 1 && Hq <= 16 && D >= 64 && (D % 64) == 0 && page_size >= 1 &&
                          rows_per_request >= 1,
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
        uint64_t(cube_cores) *
        uint64_t(qwen4_qsa::mqa_paged_ws_core_bytes(u32(Hq), u32(D), u32(page_size)));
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

    qwen4_qsa_mqa_paged_launch(stream.stream(), cube_cores, ptr(q), ptr(k_flat), ptr(page_table),
                               ptr(context_lens), ptr(out), ptr(workspace), M, max_pages,
                               max_model_len, total_slots, rows_per_request, u32(Hq), u32(D),
                               u32(page_size));
}

void check_packed_topk(const at::Tensor &q, const at::Tensor &k, const at::Tensor &row_starts,
                       const at::Tensor &row_ends, const at::Tensor &out,
                       const at::Tensor &workspace, int64_t width) {
    const auto dev = q.device();
    check(q, at::kBFloat16, dev);
    check(k, at::kBFloat16, dev);
    TORCH_CHECK_VALUE(q.dim() == 3 && q.size(1) == 4 && q.size(2) == 128,
                      "packed QSA TopK requires q [M, 4, 128]");
    TORCH_CHECK_VALUE(k.dim() == 2 && k.size(1) == q.size(2) && k.size(0) <= INT32_MAX,
                      "packed QSA TopK requires k [N, 128] with int32 row indices");
    const auto M = q.size(0);
    check(row_starts, at::kInt, dev, {M});
    check(row_ends, at::kInt, dev, {M});
    check(out, at::kInt, dev, {M, width});
    check(workspace, at::kByte, dev);
}

void qwen4_qsa_mqa_packed_topk(const at::Tensor &q, const at::Tensor &k,
                               const at::Tensor &row_starts, const at::Tensor &row_ends,
                               const at::Tensor &out, const at::Tensor &workspace) {
    check_packed_topk(q, k, row_starts, row_ends, out, workspace, 512);
    const auto dev = q.device();
    const auto M = q.size(0), N = k.size(0);
    disjoint({out, workspace}, {q, k, row_starts, row_ends});
    if (M == 0)
        return;
    c10_npu::NPUGuard guard(dev);
    if (N == 0) {
        out.fill_(-1);
        return;
    }
    const uint32_t cube_cores = u32(core_count(q.get_device(), true));
    const uint64_t needed_ws = qwen4_qsa::mqa_packed_topk_ws_bytes(cube_cores);
    TORCH_CHECK_VALUE(uint64_t(workspace.numel()) >= needed_ws,
                      "qsa_mqa_packed_topk workspace too small: need ", needed_ws, " bytes");
    auto stream = c10_npu::getCurrentNPUStream(q.get_device());
    for (const auto &t : {q, k, row_starts, row_ends, out, workspace})
        track(t, stream);
    qwen4_qsa_mqa_packed_topk_launch(stream.stream(), cube_cores, ptr(q), ptr(k), ptr(row_starts),
                                     ptr(row_ends), ptr(out), ptr(workspace), M, N);
}

void qwen4_qsa_mqa_packed_topk_physical_blocks(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &row_starts,
    const at::Tensor &row_ends, const at::Tensor &out, const at::Tensor &workspace,
    const at::Tensor &query_positions, const at::Tensor &sequence_ids,
    const at::Tensor &sequence_lengths, const std::optional<at::Tensor> &row_map,
    const at::Tensor &table, int64_t page_size) {
    check_packed_topk(q, k, row_starts, row_ends, out, workspace, qwen4_qsa::PhysicalBlocks::kStride);
    const auto dev = q.device();
    const auto M = q.size(0), N = k.size(0);
    check(query_positions, at::kInt, dev, {M});
    check(sequence_ids, at::kInt, dev, {M});
    check(sequence_lengths, at::kInt, dev);
    TORCH_CHECK_VALUE(sequence_lengths.dim() == 1, "sequence_lengths must be [B]");
    const auto B = sequence_lengths.size(0);
    if (row_map)
        check(*row_map, at::kInt, dev, {B});
    check(table, at::kInt, dev);
    TORCH_CHECK_VALUE(table.dim() == 2 && page_size >= 4 && page_size <= 4096 &&
                          (page_size & (page_size - 1)) == 0 && table.size(1) > 0 &&
                          table.size(1) <= page_size * 4096,
                      "packed physical QSA requires at most 4096 power-of-two pages");
    // All token positions compared by the AIV must be exact in FP32.
    TORCH_CHECK_VALUE(N > 0 && N <= 4000000, "invalid packed physical key count");
    disjoint({out, workspace}, {q, k, row_starts, row_ends, query_positions, sequence_ids,
                                sequence_lengths, row_map, table});
    if (M == 0)
        return;
    c10_npu::NPUGuard guard(dev);
    const uint32_t cores = u32(core_count(q.get_device(), true));
    TORCH_CHECK_VALUE(uint64_t(workspace.numel()) >= qwen4_qsa::mqa_packed_topk_ws_bytes(cores),
                      "packed physical QSA workspace too small");
    auto stream = c10_npu::getCurrentNPUStream(q.get_device());
    for (const auto &t : {q, k, row_starts, row_ends, out, workspace, query_positions,
                          sequence_ids, sequence_lengths, table})
        track(t, stream);
    track(row_map, stream);
    qwen4_qsa_mqa_packed_topk_physical_blocks_launch(
        stream.stream(), cores, ptr(q), ptr(k), ptr(row_starts), ptr(row_ends), ptr(out),
        ptr(workspace), ptr(query_positions), ptr(sequence_ids), ptr(sequence_lengths), ptr(row_map),
        ptr(table), M, N, B, table.size(0), table.size(1), page_size);
}

void qwen4_qsa_mqa_paged_topk(const at::Tensor &q, const at::Tensor &k_cache,
                              const at::Tensor &page_table, const at::Tensor &context_lens,
                              const at::Tensor &out, const at::Tensor &workspace,
                              int64_t max_model_len, int64_t page_size, int64_t rows_per_request) {
    check(q, at::kBFloat16, q.device());
    TORCH_CHECK_VALUE(q.dim() == 3, "q must be [M, Hq, D]");
    const int64_t M = q.size(0);
    const int64_t Hq = q.size(1);
    const int64_t D = q.size(2);
    TORCH_CHECK_VALUE(Hq >= 1 && Hq <= 16 && D >= 64 && (D % 64) == 0 && page_size >= 1 &&
                          rows_per_request >= 1 && max_model_len >= 0,
                      "invalid qsa_mqa_paged_topk geometry");
    at::Tensor k_flat = k_cache.reshape({-1, D});
    check(k_flat, at::kBFloat16, q.device());
    const int64_t total_slots = k_flat.size(0);
    check(page_table, at::kInt, q.device());
    TORCH_CHECK_VALUE(page_table.dim() == 2 && page_table.size(0) == M,
                      "page_table must be [M, max_pages]");
    const int64_t max_pages = page_table.size(1);
    check(context_lens, at::kInt, q.device(), {M});
    check(out, at::kInt, q.device());
    TORCH_CHECK_VALUE(out.dim() == 2 && out.size(0) == M, "out must be [M, topk]");
    const int64_t topk = out.size(1);
    TORCH_CHECK_VALUE(topk >= 64 && topk <= 2048 && (topk % 64) == 0,
                      "qsa_mqa_paged_topk requires topk in [64, 2048] multiple of 64");
    check(workspace, at::kByte, q.device());

    const uint32_t cube_cores = u32(core_count(q.get_device(), true));
    const uint32_t vector_cores = u32(core_count(q.get_device(), false));
    const uint64_t needed_ws = qwen4_qsa::mqa_paged_topk_ws_bytes(
        cube_cores, M, rows_per_request, u32(Hq), u32(D), u32(page_size), u32(topk));
    TORCH_CHECK_VALUE(uint64_t(workspace.numel()) >= needed_ws,
                      "qsa_mqa_paged_topk workspace too small: need ", needed_ws, " bytes");
    disjoint({out, workspace}, {q, k_flat, page_table, context_lens});
    if (M == 0)
        return;

    c10_npu::NPUGuard guard(q.device());
    auto stream = c10_npu::getCurrentNPUStream(q.get_device());
    track(q, stream);
    track(k_flat, stream);
    track(page_table, stream);
    track(context_lens, stream);
    track(out, stream);
    track(workspace, stream);

    qwen4_qsa_mqa_paged_topk_launch(stream.stream(), cube_cores, vector_cores, ptr(q), ptr(k_flat),
                                    ptr(page_table), ptr(context_lens), ptr(out), ptr(workspace), M,
                                    max_pages, max_model_len, total_slots, rows_per_request,
                                    u32(Hq), u32(D), u32(page_size), u32(topk));
}

// The packed cache is one byte tensor per K/V. Both planes of a given
// head share one contiguous region, including a full padding page.
int64_t fp4_capacity(const at::Tensor &k, const at::Tensor &v, const c10::Device &dev) {
    check(k, at::kByte, dev);
    check(v, at::kByte, dev);
    constexpr auto stride = qwen4_qsa::Fp4KV::kBytes;
    TORCH_CHECK_VALUE(k.dim() == 2 && k.size(0) == 2 && k.size(1) > 0 &&
                          k.size(1) % stride == 0 && k.sizes() == v.sizes() &&
                          k.size(1) / stride <= INT32_MAX,
                      "QSA FP4 storage requires two [2, capacity * 160] byte buffers");
    return k.size(1) / stride;
}

void qwen4_qsa_fp4_store(const at::Tensor &k, const at::Tensor &v, const at::Tensor &loc,
                         const at::Tensor &kc, const at::Tensor &vc, const at::Tensor &offsets) {
    using Layout = qwen4_qsa::Fp4KV;
    const auto dev = k.device();
    const auto capacity = fp4_capacity(kc, vc, dev);
    const int64_t rows = loc.numel();
    TORCH_CHECK_VALUE(rows <= INT32_MAX, "too many QSA KV rows");
    check(k, at::kBFloat16, dev, {rows, 2, Layout::kDim});
    check(v, at::kBFloat16, dev, {rows, 2, Layout::kDim});
    check(loc, at::kInt, dev, {rows});
    check(offsets, at::kInt, dev, {2 * Layout::kGatherOffsets});
    disjoint({kc, vc}, {k, v, loc, offsets});
    if (!rows)
        return;
    c10_npu::NPUGuard guard(dev);
    auto stream = c10_npu::getCurrentNPUStream(k.get_device());
    for (const auto &t : {k, v, loc, kc, vc, offsets})
        track(t, stream);
    qwen4_qsa_fp4_store_launch(stream.stream(), u32(core_count(k.get_device())), ptr(k), ptr(v),
                                ptr(loc), ptr(kc), ptr(vc), ptr(offsets), rows, capacity);
}

template <bool BlockRows>
void qwen4_qsa_sparse_attn(const at::Tensor &q, const at::Tensor &k_cache,
                           const at::Tensor &v_cache, const at::Tensor &token_slots,
                           const at::Tensor &out, const at::Tensor &workspace,
                           double softmax_scale, const std::optional<at::Tensor> &gate) {
    const bool fp4 = k_cache.scalar_type() == at::kByte;
    check(q, fp4 ? at::kHalf : at::kBFloat16, q.device());
    TORCH_CHECK_VALUE(q.dim() == 3, "q must be [M, Hq, D]");
    const int64_t M = q.size(0);
    const int64_t Hq = q.size(1);
    const int64_t D = q.size(2);
    int64_t H_kv, capacity;
    if (fp4) {
        capacity = fp4_capacity(k_cache, v_cache, q.device());
        H_kv = 2;
        TORCH_CHECK_VALUE(D == qwen4_qsa::Fp4KV::kDim && Hq == 16,
                          "FP4 QSA requires 16 query heads of dimension 256");
    } else {
        check(k_cache, at::kBFloat16, q.device());
        check(v_cache, at::kBFloat16, q.device());
        TORCH_CHECK_VALUE(k_cache.dim() == 3 && v_cache.sizes() == k_cache.sizes() &&
                              k_cache.size(2) == D,
                          "k_cache/v_cache must be [num_slots, H_kv, D]");
        H_kv = k_cache.size(1);
        capacity = k_cache.size(0);
    }
    TORCH_CHECK_VALUE(H_kv >= 1 && (Hq % H_kv) == 0, "Hq must be divisible by H_kv");
    const int64_t G = Hq / H_kv;
    TORCH_CHECK_VALUE(G >= 1 && G <= 16 && D >= 64 && (D % 64) == 0,
                      "qwen4_qsa_sparse_attn requires 1<=G<=16 and D multiple of 64");
    check(token_slots, at::kInt, q.device());
    TORCH_CHECK_VALUE(token_slots.dim() == 2 && token_slots.size(0) == M,
                      "token_slots must be [M, S]");
    if constexpr (BlockRows) {
        TORCH_CHECK_VALUE(token_slots.size(1) == qwen4_qsa::PhysicalBlocks::kStride &&
                              H_kv * D <= 65535 && k_cache.size(0) <= INT32_MAX,
                          "expected packed physical block rows and uint16 KV pitch");
    }
    const int64_t S = BlockRows ? qwen4_qsa::PhysicalBlocks::kTokens : token_slots.size(1);
    check(out, at::kBFloat16, q.device(), {M, Hq, D});
    check(workspace, at::kByte, q.device());

    uint8_t *gate_ptr = nullptr;
    int64_t gate_stride_row = 0;
    int64_t gate_stride_head = 0;
    if (gate.has_value()) {
        const at::Tensor &g = *gate;
        TORCH_CHECK_VALUE(g.device() == q.device() && g.scalar_type() == at::kBFloat16 &&
                              g.stride(-1) == 1,
                          "gate must be BF16 on same NPU device with inner stride 1");
        if (g.dim() == 3) {
            TORCH_CHECK_VALUE(g.size(0) == M && g.size(1) == Hq && g.size(2) == D,
                              "3D gate must be [M, Hq, D]");
            gate_stride_row = g.stride(0);
            gate_stride_head = g.stride(1);
        } else if (g.dim() == 2) {
            TORCH_CHECK_VALUE(g.size(0) == M && g.size(1) == Hq * D,
                              "2D gate must be [M, Hq*D]");
            gate_stride_row = g.stride(0);
            gate_stride_head = D;
        } else {
            TORCH_CHECK_VALUE(false, "gate must be 2D [M, Hq*D] or 3D [M, Hq, D]");
        }
        gate_ptr = ptr(g);
    }

    const uint32_t cube_cores = u32(core_count(q.get_device(), true));
    const uint32_t vector_cores = u32(core_count(q.get_device(), false));
    const uint64_t needed_ws =
        qwen4_qsa::sparse_needed_ws_bytes(cube_cores, M, H_kv, S, u32(G), u32(D));
    TORCH_CHECK_VALUE(uint64_t(workspace.numel()) >= needed_ws,
                      "qsa_sparse_attn workspace too small: need ", needed_ws, " bytes");
    disjoint({out, workspace}, {q, k_cache, v_cache, token_slots, gate});
    if (M == 0)
        return;

    c10_npu::NPUGuard guard(q.device());
    auto stream = c10_npu::getCurrentNPUStream(q.get_device());
    track(q, stream);
    track(k_cache, stream);
    track(v_cache, stream);
    track(token_slots, stream);
    track(gate, stream);
    track(out, stream);
    track(workspace, stream);

    qwen4_qsa_sparse_attn_launch(stream.stream(), cube_cores, vector_cores, ptr(q), ptr(k_cache),
                                 ptr(v_cache), ptr(token_slots), gate_ptr, ptr(out), ptr(workspace),
                                 M, H_kv, S, u32(G), u32(D), f32(softmax_scale), gate_stride_row,
                                 gate_stride_head, BlockRows, capacity, fp4);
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
                                   const at::Tensor &table, const at::Tensor &out,
                                   int64_t page_size) {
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
    TORCH_CHECK_VALUE(page_size >= 1, "page_size must be >= 1");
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
                                         ptr(table), ptr(out), M, S, B, R, W, page_size);
}

void qwen4_qsa_expand_blocks_to_physical(const at::Tensor &block_indices,
                                         const at::Tensor &query_positions,
                                         const std::optional<at::Tensor> &sequence_ids,
                                         const at::Tensor &sequence_lengths,
                                         const std::optional<at::Tensor> &row_map,
                                         const at::Tensor &table, const at::Tensor &out,
                                         int64_t compress_ratio, int64_t token_topk,
                                         int64_t page_size) {
    const auto dev = block_indices.device();
    check(block_indices, at::kInt, dev);
    TORCH_CHECK_VALUE(block_indices.dim() == 2, "block_indices must be [M, block_topk]");
    const int64_t M = block_indices.size(0);
    const int64_t block_topk = block_indices.size(1);
    TORCH_CHECK_VALUE(compress_ratio >= 1 && token_topk >= 1 && block_topk >= 1 && page_size >= 1,
                      "invalid ratio/token_topk/block_topk/page_size");
    const int64_t final_topk = token_topk + compress_ratio - 1;
    check(query_positions, at::kInt, dev, {M});
    if (sequence_ids) {
        check(*sequence_ids, at::kInt, dev, {M});
    }
    check(sequence_lengths, at::kInt, dev);
    TORCH_CHECK_VALUE(sequence_lengths.dim() == 1, "sequence_lengths must be [B]");
    const int64_t B = sequence_lengths.size(0);
    if (row_map) {
        check(*row_map, at::kInt, dev, {B});
    }
    check(table, at::kInt, dev);
    TORCH_CHECK_VALUE(table.dim() == 2, "table must be [R, W]");
    const int64_t R = table.size(0);
    const int64_t W = table.size(1);
    check(out, at::kInt, dev, {M, final_topk});
    disjoint({out},
             {block_indices, query_positions, sequence_ids, sequence_lengths, row_map, table});
    if (M == 0)
        return;

    const uint32_t vector_cores = u32(core_count(block_indices.get_device(), false));
    c10_npu::NPUGuard guard(dev);
    auto stream = c10_npu::getCurrentNPUStream(block_indices.get_device());
    track(block_indices, stream);
    track(query_positions, stream);
    track(sequence_ids, stream);
    track(sequence_lengths, stream);
    track(row_map, stream);
    track(table, stream);
    track(out, stream);

    qwen4_qsa_expand_blocks_to_physical_launch(
        stream.stream(), vector_cores, ptr(block_indices), ptr(query_positions), ptr(sequence_ids),
        ptr(sequence_lengths), ptr(row_map), ptr(table), ptr(out), M, B, R, W, page_size,
        u32(compress_ratio), u32(token_topk), u32(block_topk));
}

void qwen4_qsa_graph_metadata(
    const at::Tensor &seq_lens, const at::Tensor &req_pool_indices,
    const std::optional<at::Tensor> &extend_lens, const at::Tensor &req_to_token,
    const at::Tensor &row_seq_lens, const at::Tensor &row_req_pool,
    const at::Tensor &row_prefix_lens, const at::Tensor &compressed_lens,
    const at::Tensor &write_locs, const at::Tensor &page_table, const at::Tensor &logical_positions,
    const at::Tensor &state_slots, const at::Tensor &ring_locs, int64_t bs, int64_t num_rows,
    int64_t num_padding, int64_t extend_len, int64_t seq_offset, int64_t mode, int64_t ratio,
    int64_t ring, int64_t full_page, bool active_pages_only, bool skip_page_table) {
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
    if (active_pages_only)
        flags |= 8u;
    if (skip_page_table)
        flags |= 16u;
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

void qwen4_qsa_gather_compressed_keys(const at::Tensor &compressed,
                                      const at::Tensor &token_slot_table,
                                      const at::Tensor &cu_blocks, const at::Tensor &out,
                                      int64_t compress_ratio) {
    const auto dev = compressed.device();
    TORCH_CHECK_VALUE(compressed.is_contiguous() && out.is_contiguous() &&
                          compressed.device() == out.device() &&
                          compressed.scalar_type() == out.scalar_type(),
                      "compressed and out must be contiguous on the same device with matching dtype");
    TORCH_CHECK_VALUE(compressed.dim() >= 2 && out.dim() == compressed.dim(),
                      "compressed and out must have matching rank >= 2");
    const int64_t cap = compressed.size(0);
    const int64_t total_blocks = out.size(0);
    int64_t row_elems = 1;
    for (int64_t d = 1; d < compressed.dim(); ++d) {
        TORCH_CHECK_VALUE(compressed.size(d) == out.size(d),
                          "compressed and out trailing shapes must match");
        row_elems *= compressed.size(d);
    }
    const int64_t row_bytes = row_elems * compressed.element_size();
    TORCH_CHECK_VALUE(row_bytes > 0 &&
                          row_bytes <= int64_t(qwen4_qsa::GatherCompressedKeysPlan::kMaxBufBytes),
                      "row_bytes exceeds GatherCompressedKeysPlan UB buffer");
    check(token_slot_table, at::kInt, dev);
    TORCH_CHECK_VALUE(token_slot_table.dim() == 2, "token_slot_table must be [bs, table_stride]");
    const int64_t bs = token_slot_table.size(0);
    const int64_t table_stride = token_slot_table.size(1);
    check(cu_blocks, at::kInt, dev, {bs + 1});
    TORCH_CHECK_VALUE(compress_ratio >= 1, "compress_ratio must be >= 1");
    disjoint({out}, {compressed, token_slot_table, cu_blocks});
    if (total_blocks == 0 || bs == 0)
        return;

    const uint32_t vector_cores = u32(core_count(compressed.get_device(), false));
    c10_npu::NPUGuard guard(dev);
    auto stream = c10_npu::getCurrentNPUStream(compressed.get_device());
    track(compressed, stream);
    track(token_slot_table, stream);
    track(cu_blocks, stream);
    track(out, stream);

    qwen4_qsa_gather_compressed_keys_launch(stream.stream(), vector_cores, ptr(compressed),
                                            ptr(token_slot_table), ptr(cu_blocks), ptr(out),
                                            total_blocks, bs, table_stride, cap, compress_ratio,
                                            row_bytes);
}

void qwen4_qsa_index_q_norm_rope_store(const at::Tensor &qk, const at::Tensor &positions,
                                       const at::Tensor &cos_sin_cache, const at::Tensor &axis_map,
                                       const at::Tensor &weight, const at::Tensor &cache_loc,
                                       const at::Tensor &q_out, const at::Tensor &key_state_buffer,
                                       const at::Tensor &rope_position_buffer, int64_t num_q_heads,
                                       int64_t rotary_dim, double eps, bool is_neox_style) {
    const auto dev = qk.device();
    check(qk, at::kBFloat16, dev);
    TORCH_CHECK_VALUE(qk.dim() == 2, "qk must be [num_tokens, (num_q_heads + 1) * D]");
    const int64_t num_tokens = qk.size(0);
    check(weight, at::kBFloat16, dev);
    TORCH_CHECK_VALUE(weight.dim() == 1, "weight must be [D]");
    const int64_t D = weight.size(0);
    TORCH_CHECK_VALUE(D == 64 || D == 128 || D == 256, "index head_dim must be 64, 128, or 256");
    TORCH_CHECK_VALUE(num_q_heads >= 1 && num_q_heads <= 16 &&
                          qk.size(1) == (num_q_heads + 1) * D,
                      "invalid qk shape");
    check(q_out, at::kBFloat16, dev);
    TORCH_CHECK_VALUE(q_out.dim() == 3 && q_out.size(0) == num_tokens && q_out.size(2) == D,
                      "q_out must be [num_tokens, q_heads_padded, D]");
    const int64_t q_heads_padded = q_out.size(1);
    TORCH_CHECK_VALUE(q_heads_padded >= num_q_heads && q_heads_padded <= 16,
                      "q_heads_padded must be in [num_q_heads, 16]");
    TORCH_CHECK_VALUE(positions.device() == dev && positions.scalar_type() == at::kLong &&
                          positions.dim() == 2 && positions.size(1) == num_tokens &&
                          positions.stride(1) == 1 &&
                          (positions.size(0) == 1 || positions.size(0) == 3),
                      "positions must be int64 [1|3, num_tokens] with inner stride 1");
    const int64_t num_axes = positions.size(0);
    const int64_t pos_stride = positions.stride(0);
    const auto cs_dtype = cos_sin_cache.scalar_type();
    TORCH_CHECK_VALUE(cs_dtype == at::kFloat || cs_dtype == at::kBFloat16,
                      "cos_sin_cache must be float32 or bfloat16");
    check(cos_sin_cache, cs_dtype, dev);
    const uint32_t cs_is_bf16 = (cs_dtype == at::kBFloat16) ? 1u : 0u;
    TORCH_CHECK_VALUE(cos_sin_cache.dim() == 2 && rotary_dim >= 0 && (rotary_dim % 2) == 0 &&
                          rotary_dim <= D && cos_sin_cache.size(1) == rotary_dim,
                      "invalid cos_sin_cache / rotary_dim");
    const int64_t cap_pos = cos_sin_cache.size(0);
    check(axis_map, at::kInt, dev, {rotary_dim / 2});
    check(cache_loc, at::kLong, dev, {num_tokens});
    check(key_state_buffer, at::kBFloat16, dev);
    TORCH_CHECK_VALUE(key_state_buffer.dim() == 2 && key_state_buffer.size(1) == D,
                      "key_state_buffer must be [slots, D]");
    const int64_t num_slots = key_state_buffer.size(0);
    check(rope_position_buffer, at::kLong, dev, {num_slots, 3});
    disjoint({q_out, key_state_buffer, rope_position_buffer},
             {qk, positions, cos_sin_cache, axis_map, weight, cache_loc});
    if (num_tokens == 0)
        return;

    const uint32_t vector_cores = u32(core_count(qk.get_device(), false));
    c10_npu::NPUGuard guard(dev);
    auto stream = c10_npu::getCurrentNPUStream(qk.get_device());
    track(qk, stream);
    track(positions, stream);
    track(cos_sin_cache, stream);
    track(axis_map, stream);
    track(weight, stream);
    track(cache_loc, stream);
    track(q_out, stream);
    track(key_state_buffer, stream);
    track(rope_position_buffer, stream);

    qwen4_qsa_index_q_norm_rope_store_launch(
        stream.stream(), vector_cores, ptr(qk), ptr(positions), ptr(cos_sin_cache), ptr(axis_map),
        ptr(weight), ptr(cache_loc), ptr(q_out), ptr(key_state_buffer), ptr(rope_position_buffer),
        num_tokens, num_q_heads, q_heads_padded, rotary_dim, num_axes, pos_stride, cap_pos,
        num_slots, u32(D), is_neox_style ? 1u : 0u, cs_is_bf16, f32(eps));
}

void qwen4_qsa_index_k_compress_store(const at::Tensor &key_state_buffer,
                                      const at::Tensor &group_locs,
                                      const at::Tensor &rope_position_buffer,
                                      const at::Tensor &cos_sin_cache, const at::Tensor &axis_map,
                                      const at::Tensor &weight, const at::Tensor &write_locs,
                                      const at::Tensor &compressed_k_buffer, int64_t compress_ratio,
                                      int64_t rotary_dim, double eps, bool is_neox_style) {
    const auto dev = key_state_buffer.device();
    check(key_state_buffer, at::kBFloat16, dev);
    TORCH_CHECK_VALUE(key_state_buffer.dim() == 2, "key_state_buffer must be [slots, D]");
    const int64_t num_src_slots = key_state_buffer.size(0);
    const int64_t D = key_state_buffer.size(1);
    TORCH_CHECK_VALUE(D == 64 || D == 128 || D == 256, "index head_dim must be 64, 128, or 256");
    check(group_locs, at::kInt, dev);
    TORCH_CHECK_VALUE(group_locs.dim() == 2 && compress_ratio >= 1 && compress_ratio <= 16 &&
                          group_locs.size(1) == compress_ratio,
                      "group_locs must be [num_groups, compress_ratio]");
    const int64_t num_groups = group_locs.size(0);
    check(rope_position_buffer, at::kLong, dev, {num_src_slots, 3});
    const auto cs_dtype = cos_sin_cache.scalar_type();
    TORCH_CHECK_VALUE(cs_dtype == at::kFloat || cs_dtype == at::kBFloat16,
                      "cos_sin_cache must be float32 or bfloat16");
    check(cos_sin_cache, cs_dtype, dev);
    const uint32_t cs_is_bf16 = (cs_dtype == at::kBFloat16) ? 1u : 0u;
    TORCH_CHECK_VALUE(cos_sin_cache.dim() == 2 && rotary_dim >= 0 && (rotary_dim % 2) == 0 &&
                          rotary_dim <= D && cos_sin_cache.size(1) == rotary_dim,
                      "invalid cos_sin_cache / rotary_dim");
    const int64_t cap_pos = cos_sin_cache.size(0);
    check(axis_map, at::kInt, dev, {rotary_dim / 2});
    check(weight, at::kBFloat16, dev, {D});
    check(write_locs, at::kInt, dev, {num_groups});
    check(compressed_k_buffer, at::kBFloat16, dev);
    TORCH_CHECK_VALUE(compressed_k_buffer.dim() == 2 && compressed_k_buffer.size(1) == D,
                      "compressed_k_buffer must be [dst_slots, D]");
    const int64_t num_dst_slots = compressed_k_buffer.size(0);
    disjoint({compressed_k_buffer}, {key_state_buffer, group_locs, rope_position_buffer,
                                     cos_sin_cache, axis_map, weight, write_locs});
    if (num_groups == 0 || num_src_slots == 0 || num_dst_slots == 0)
        return;

    const uint32_t vector_cores = u32(core_count(key_state_buffer.get_device(), false));
    c10_npu::NPUGuard guard(dev);
    auto stream = c10_npu::getCurrentNPUStream(key_state_buffer.get_device());
    track(key_state_buffer, stream);
    track(group_locs, stream);
    track(rope_position_buffer, stream);
    track(cos_sin_cache, stream);
    track(axis_map, stream);
    track(weight, stream);
    track(write_locs, stream);
    track(compressed_k_buffer, stream);

    qwen4_qsa_index_k_compress_store_launch(
        stream.stream(), vector_cores, ptr(key_state_buffer), ptr(group_locs),
        ptr(rope_position_buffer), ptr(cos_sin_cache), ptr(axis_map), ptr(weight), ptr(write_locs),
        ptr(compressed_k_buffer), num_groups, compress_ratio, rotary_dim, cap_pos, num_src_slots,
        num_dst_slots, u32(D), is_neox_style ? 1u : 0u, cs_is_bf16, f32(eps));
}

} // namespace

TORCH_LIBRARY_FRAGMENT(sglang_ascend, m) {
    m.def("qwen4_qsa_relative_indices(Tensor values, Tensor indices, Tensor lengths, Tensor starts, "
          "Tensor(a!) out) -> ()", &qwen4_qsa_relative_indices);
    m.def("qwen4_qsa_expand_blocks(Tensor block_indices, Tensor query_positions, Tensor "
          "sequence_lengths, Tensor(a!) out, int compress_ratio, int token_topk) -> ()",
          &qwen4_qsa_expand_blocks);
    m.def("qwen4_qsa_mqa_packed(Tensor q, Tensor k, Tensor row_starts, Tensor row_ends, "
          "Tensor(a!) out, Tensor(b!) workspace) -> ()",
          &qwen4_qsa_mqa_packed);
    m.def("qwen4_qsa_mqa_paged(Tensor q, Tensor k_cache, Tensor page_table, Tensor context_lens, "
          "Tensor(a!) out, Tensor(b!) workspace, int page_size, int rows_per_request=1) -> ()",
          &qwen4_qsa_mqa_paged);
    m.def("qwen4_qsa_mqa_packed_topk(Tensor q, Tensor k, Tensor row_starts, Tensor row_ends, "
          "Tensor(a!) out, Tensor(b!) workspace) -> ()",
          &qwen4_qsa_mqa_packed_topk);
    m.def("qwen4_qsa_mqa_packed_topk_physical_blocks(Tensor q, Tensor k, Tensor row_starts, "
          "Tensor row_ends, Tensor(a!) out, Tensor(b!) workspace, Tensor query_positions, "
          "Tensor sequence_ids, Tensor sequence_lengths, Tensor? row_map, Tensor table, "
          "int page_size) -> ()",
          &qwen4_qsa_mqa_packed_topk_physical_blocks);
    m.def("qwen4_qsa_mqa_paged_topk(Tensor q, Tensor k_cache, Tensor page_table, "
          "Tensor context_lens, Tensor(a!) out, Tensor(b!) workspace, int max_model_len, "
          "int page_size, int rows_per_request=1) -> ()",
          &qwen4_qsa_mqa_paged_topk);
    m.def("qwen4_qsa_sparse_attn(Tensor q, Tensor k_cache, Tensor v_cache, Tensor token_slots, "
          "Tensor(a!) out, Tensor(b!) workspace, float softmax_scale, Tensor? gate=None) -> ()",
          &qwen4_qsa_sparse_attn<false>);
    m.def("qwen4_qsa_sparse_attn_blocks(Tensor q, Tensor k_cache, Tensor v_cache, Tensor blocks, "
          "Tensor(a!) out, Tensor(b!) workspace, float softmax_scale, Tensor? gate=None) -> ()",
          &qwen4_qsa_sparse_attn<true>);
    m.def("qwen4_qsa_fp4_store(Tensor k, Tensor v, Tensor loc, Tensor(a!) kc, Tensor(b!) vc, "
          "Tensor offsets) -> ()", &qwen4_qsa_fp4_store);
    m.def("qwen4_qsa_fp4_fake_quant_kv(Tensor x, Tensor(a!) out) -> ()",
          &qwen4_qsa_fp4_fake_quant_kv);
    m.def("qwen4_qsa_logical_to_physical(Tensor logical_indices, Tensor sequence_ids, Tensor "
          "sequence_lengths, Tensor? row_map, Tensor table, Tensor(a!) out, int page_size=1) -> ()",
          &qwen4_qsa_logical_to_physical);
    m.def("qwen4_qsa_expand_blocks_to_physical(Tensor block_indices, Tensor query_positions, "
          "Tensor? sequence_ids, Tensor sequence_lengths, Tensor? row_map, Tensor table, "
          "Tensor(a!) out, int compress_ratio, int token_topk, int page_size=1) -> ()",
          &qwen4_qsa_expand_blocks_to_physical);
    m.def("qwen4_qsa_graph_metadata(Tensor seq_lens, Tensor req_pool_indices, "
          "Tensor? extend_lens, Tensor req_to_token, Tensor(a!) row_seq_lens, "
          "Tensor(b!) row_req_pool, Tensor(c!) row_prefix_lens, Tensor(d!) compressed_lens, "
          "Tensor(e!) write_locs, Tensor(f!) page_table, Tensor(g!) logical_positions, "
          "Tensor(h!) state_slots, Tensor(i!) ring_locs, int bs, int num_rows, "
          "int num_padding, int extend_len, int seq_offset, int mode, int ratio, "
          "int ring, int full_page, bool active_pages_only=False, "
          "bool skip_page_table=False) -> ()",
          &qwen4_qsa_graph_metadata);
    m.def("qwen4_qsa_gather_compressed_keys(Tensor compressed, Tensor token_slot_table, "
          "Tensor cu_blocks, Tensor(a!) out, int compress_ratio) -> ()",
          &qwen4_qsa_gather_compressed_keys);
    m.def("qwen4_qsa_index_q_norm_rope_store(Tensor qk, Tensor positions, Tensor cos_sin_cache, "
          "Tensor axis_map, Tensor weight, Tensor cache_loc, Tensor(a!) q_out, "
          "Tensor(b!) key_state_buffer, Tensor(c!) rope_position_buffer, int num_q_heads, "
          "int rotary_dim, float eps, bool is_neox_style) -> ()",
          &qwen4_qsa_index_q_norm_rope_store);
    m.def("qwen4_qsa_index_k_compress_store(Tensor key_state_buffer, Tensor group_locs, "
          "Tensor rope_position_buffer, Tensor cos_sin_cache, Tensor axis_map, Tensor weight, "
          "Tensor write_locs, Tensor(a!) compressed_k_buffer, int compress_ratio, int rotary_dim, "
          "float eps, bool is_neox_style) -> ()",
          &qwen4_qsa_index_k_compress_store);
}
} // namespace native_host
