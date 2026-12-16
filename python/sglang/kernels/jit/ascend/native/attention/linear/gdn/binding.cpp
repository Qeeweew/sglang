#include "torch.h"
#include "launch.h"
#include "layout.h"
#include <common/l2_bypass.h>

namespace native_host {
namespace {

uint64_t align_up_u64(uint64_t n, uint64_t a) { return ((n + a - 1u) / a) * a; }

bool entry_is_contiguous(const at::Tensor &t, int64_t start_dim) {
    int64_t expected = 1;
    for (int64_t d = t.dim() - 1; d >= start_dim; --d) {
        if (t.size(d) != 1 && t.stride(d) != expected) {
            return false;
        }
        expected *= t.size(d);
    }
    return true;
}

int32_t check_idx_1d(const at::Tensor &t, c10::Device dev, int64_t min_len, const char *name) {
    TORCH_CHECK_VALUE(t.device() == dev && t.is_contiguous() && t.dim() == 1 &&
                          t.size(0) >= min_len &&
                          (t.scalar_type() == at::kInt || t.scalar_type() == at::kLong),
                      name, " must be contiguous 1D int32/int64 tensor on NPU with len >= ",
                      min_len);
    return (t.scalar_type() == at::kLong) ? 1 : 0;
}

void qwen4_gdn_gated_rmsnorm(const at::Tensor &x, const at::Tensor &weight,
                             const c10::optional<at::Tensor> &z, const at::Tensor &out,
                             int64_t group_size, int64_t act_mode, bool norm_before_gate,
                             double eps) {
    check(x, at::kBFloat16, x.device());
    TORCH_CHECK_VALUE(x.dim() == 2, "x must be 2D [M, H]");
    const int64_t rows = x.size(0);
    const int64_t H = x.size(1);
    TORCH_CHECK_VALUE(H > 0 && group_size > 0 && (H % group_size) == 0 &&
                          (group_size % 64) == 0 && group_size <= 512,
                      "group_size must be a multiple of 64 (<=512) dividing H");
    check(weight, at::kBFloat16, x.device());
    TORCH_CHECK_VALUE(weight.dim() == 1 && (weight.size(0) == H || weight.size(0) == group_size),
                      "weight must be [H] or [group_size]");
    const uint32_t w_shared = (weight.size(0) == group_size && H != group_size) ? 1u : 0u;
    int64_t z_row_stride = H;
    if (z.has_value()) {
        TORCH_CHECK_VALUE(z->device() == x.device() && z->scalar_type() == at::kBFloat16 &&
                              z->dim() == 2 && z->size(0) == rows && z->size(1) == H &&
                              z->stride(1) == 1 && z->stride(0) >= H,
                          "z must be 2D row-major BF16 [M, H] (contiguous or strided)");
        z_row_stride = z->stride(0);
    }
    check(out, at::kBFloat16, x.device(), {rows, H});
    disjoint({out}, {x, weight});
    if (rows == 0)
        return;

    const uint32_t blocks = u32(core_count(x.get_device()));
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(weight, stream);
    if (z.has_value())
        track(*z, stream);
    track(out, stream);

    qwen4_gdn_gated_rmsnorm_launch(
        stream.stream(), blocks, ptr(x), ptr(weight), z.has_value() ? ptr(*z) : nullptr, ptr(out),
        rows, z_row_stride, u32(H), u32(group_size), w_shared, z.has_value() ? u32(act_mode) : 0u,
        norm_before_gate ? 1u : 0u, f32(eps));
}

void qwen4_gdn_causal_conv1d(const at::Tensor &x, const at::Tensor &weight_t,
                             const c10::optional<at::Tensor> &bias, const at::Tensor &conv_states,
                             const c10::optional<at::Tensor> &query_start_loc,
                             const at::Tensor &cache_indices,
                             const c10::optional<at::Tensor> &has_initial_state,
                             const at::Tensor &out, int64_t activation_mode, int64_t pad_slot_id,
                             int64_t run_mode) {
    // Allow zero-copy strided x[:, :C] (row-major with stride(1) == 1 and stride(0) >= C)!
    TORCH_CHECK_VALUE(x.device().is_privateuseone() && x.scalar_type() == at::kBFloat16 &&
                          x.dim() == 2 && x.stride(1) == 1 && x.stride(0) >= x.size(1),
                      "x must be 2D row-major BF16 NPU tensor [T, C] (contiguous or strided)");
    const int64_t total_tokens = x.size(0);
    const int64_t C = x.size(1);
    const int64_t x_row_stride = x.stride(0);
    check(weight_t, at::kBFloat16, x.device());
    TORCH_CHECK_VALUE(weight_t.dim() == 2 && weight_t.size(1) == C && weight_t.size(0) >= 1 &&
                          weight_t.size(0) <= 8,
                      "weight_t must be [K, C] with 1 <= K <= 8");
    const int64_t K = weight_t.size(0);
    if (bias.has_value())
        check(*bias, at::kBFloat16, x.device(), {C});
    check(conv_states, at::kBFloat16, x.device());
    TORCH_CHECK_VALUE(conv_states.dim() == 3 && conv_states.size(2) == C,
                      "conv_states must be [pool, state_w, C]");
    const int64_t state_w = conv_states.size(1);
    check(cache_indices, at::kInt, x.device());
    TORCH_CHECK_VALUE(cache_indices.dim() == 1, "cache_indices must be [B]");
    const int64_t bs = cache_indices.size(0);
    check(out, at::kBFloat16, x.device(), {total_tokens, C});
    disjoint({out, conv_states}, {weight_t, cache_indices});
    if (bs == 0 || total_tokens == 0)
        return;

    int64_t tokens_per_seq = 1;
    if (run_mode == 0) {
        TORCH_CHECK_VALUE(query_start_loc.has_value(),
                          "query_start_loc required for prefill conv1d");
        check(*query_start_loc, at::kInt, x.device(), {bs + 1});
        // Split L across 40 AIVs only when has_initial_state is absent (100% race-free on state).
        const int64_t c_tiles = (C + 127) / 128;
        if (!has_initial_state.has_value() && total_tokens >= 256 && bs * c_tiles < 40) {
            tokens_per_seq = std::min<int64_t>(8, std::max<int64_t>(1, total_tokens / 256));
        }
    } else {
        TORCH_CHECK_VALUE((total_tokens % bs) == 0,
                          "decode/verify total_tokens must be a multiple of B");
        tokens_per_seq = total_tokens / bs;
    }
    int32_t has_init_flag = 0;
    if (has_initial_state.has_value()) {
        check(*has_initial_state, at::kBool, x.device(), {bs});
        has_init_flag = 1;
    }

    const uint32_t blocks = u32(core_count(x.get_device()));
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(weight_t, stream);
    if (bias.has_value())
        track(*bias, stream);
    track(conv_states, stream);
    if (query_start_loc.has_value())
        track(*query_start_loc, stream);
    track(cache_indices, stream);
    if (has_initial_state.has_value())
        track(*has_initial_state, stream);
    track(out, stream);

    qwen4_gdn_causal_conv1d_launch(
        stream.stream(), blocks, ptr(x), ptr(weight_t), bias.has_value() ? ptr(*bias) : nullptr,
        ptr(conv_states), query_start_loc.has_value() ? ptr(*query_start_loc) : nullptr,
        ptr(cache_indices), has_initial_state.has_value() ? ptr(*has_initial_state) : nullptr,
        ptr(out), bs, tokens_per_seq, x_row_stride, state_w, static_cast<int32_t>(pad_slot_id),
        has_init_flag, u32(C), u32(K), u32(activation_mode), bias.has_value() ? 1u : 0u,
        u32(run_mode));
}

void qwen4_gdn_recurrent(const at::Tensor &q_or_mix, const c10::optional<at::Tensor> &k,
                         const c10::optional<at::Tensor> &v, const at::Tensor &a,
                         const at::Tensor &b, const at::Tensor &a_log, const at::Tensor &dt_bias,
                         const at::Tensor &ssm_states, const at::Tensor &cache_indices,
                         const c10::optional<at::Tensor> &intermediate_state,
                         const c10::optional<at::Tensor> &inter_indices, const at::Tensor &out,
                         int64_t hk, int64_t hv, int64_t dk, int64_t dv, double scale,
                         bool use_qk_l2norm) {
    const uint32_t packed_qkv = (!k.has_value() && !v.has_value()) ? 1u : 0u;
    const int64_t bs = cache_indices.size(0);
    TORCH_CHECK_VALUE(bs >= 0 && hv > 0 && hk > 0 && (hv % hk) == 0 && dk == 128 && (dv % 32) == 0,
                      "invalid recurrent head geometry");
    check(cache_indices, at::kInt, q_or_mix.device(), {bs});
    if (bs == 0)
        return;

    int64_t total_tokens = 0;
    int64_t q_row_stride = 0;
    if (packed_qkv) {
        const int64_t mix_w = 2 * hk * dk + hv * dv;
        TORCH_CHECK_VALUE(q_or_mix.device().is_privateuseone() &&
                              q_or_mix.scalar_type() == at::kBFloat16 && q_or_mix.dim() == 2 &&
                              q_or_mix.size(1) == mix_w && q_or_mix.stride(1) == 1 &&
                              q_or_mix.stride(0) >= mix_w,
                          "packed mixed_qkv must be 2D row-major BF16 [B*W, 2*hk*dk + hv*dv]");
        total_tokens = q_or_mix.size(0);
        q_row_stride = q_or_mix.stride(0);
    } else {
        check(q_or_mix, at::kBFloat16, q_or_mix.device());
        TORCH_CHECK_VALUE(k.has_value() && v.has_value(), "both k and v required when unpacked");
        TORCH_CHECK_VALUE(q_or_mix.dim() == 3 && q_or_mix.size(1) == hk && q_or_mix.size(2) == dk,
                          "q must be [B*W, hk, dk]");
        total_tokens = q_or_mix.size(0);
        q_row_stride = hk * dk;
        check(*k, at::kBFloat16, q_or_mix.device(), {total_tokens, hk, dk});
        check(*v, at::kBFloat16, q_or_mix.device(), {total_tokens, hv, dv});
    }
    TORCH_CHECK_VALUE((total_tokens % bs) == 0, "total_tokens must be divisible by B");
    const int64_t seq_w = total_tokens / bs;

    const uint32_t ab_bf16 = a.scalar_type() == at::kBFloat16 ? 1u : 0u;
    const auto ab_dtype = ab_bf16 ? at::kBFloat16 : at::kFloat;
    TORCH_CHECK_VALUE(a.device() == q_or_mix.device() && a.scalar_type() == ab_dtype &&
                          a.dim() == 2 && a.size(0) == total_tokens && a.size(1) == hv &&
                          a.stride(1) == 1 && a.stride(0) >= hv,
                      "a must be 2D row-major [B*W, hv] (contiguous or strided)");
    TORCH_CHECK_VALUE(b.device() == q_or_mix.device() && b.scalar_type() == ab_dtype &&
                          b.dim() == 2 && b.size(0) == total_tokens && b.size(1) == hv &&
                          b.stride(1) == 1 && b.stride(0) >= hv,
                      "b must be 2D row-major [B*W, hv] (contiguous or strided)");
    const int64_t a_row_stride = a.stride(0);
    const int64_t b_row_stride = b.stride(0);
    check(a_log, at::kFloat, q_or_mix.device(), {hv});
    const uint32_t dt_bf16 = dt_bias.scalar_type() == at::kBFloat16 ? 1u : 0u;
    check(dt_bias, dt_bf16 ? at::kBFloat16 : at::kFloat, q_or_mix.device(), {hv});

    TORCH_CHECK_VALUE(ssm_states.device() == q_or_mix.device() && ssm_states.dim() == 4 &&
                          ssm_states.size(1) == hv && ssm_states.size(2) == dv &&
                          ssm_states.size(3) == dk && ssm_states[0].is_contiguous(),
                      "ssm_states must be [pool, hv, dv, dk] with contiguous slot");
    const uint32_t state_bf16 = ssm_states.scalar_type() == at::kBFloat16 ? 1u : 0u;
    TORCH_CHECK_VALUE(state_bf16 || ssm_states.scalar_type() == at::kFloat,
                      "ssm_states must be float32 or bfloat16");
    const int64_t slot_stride_elems = ssm_states.stride(0);

    uint8_t *inter_ptr = nullptr;
    uint8_t *inter_idx_ptr = nullptr;
    uint32_t write_inter = 0u;
    if (intermediate_state.has_value()) {
        TORCH_CHECK_VALUE(intermediate_state->device() == q_or_mix.device() &&
                              intermediate_state->is_contiguous() &&
                              intermediate_state->scalar_type() == ssm_states.scalar_type(),
                          "intermediate_state must be contiguous on NPU with same dtype as state");
        inter_ptr = ptr(*intermediate_state);
        // Bypass L2 write-allocate for large streaming inter_state writes (>= 32 MiB)
        // so write-only intermediate snapshots do not thrash L2 or double HBM write traffic.
        const uint64_t inter_write_bytes = uint64_t(bs) * uint64_t(seq_w) * uint64_t(hv) *
                                           uint64_t(dv) * uint64_t(dk) *
                                           uint64_t(ssm_states.element_size());
        if (inter_write_bytes >= (32ull << 20)) {
            inter_ptr = reinterpret_cast<uint8_t *>(
                reinterpret_cast<uintptr_t>(inter_ptr) + l2_bypass_alias(q_or_mix.get_device()));
        }
        write_inter = 1u;
        if (inter_indices.has_value()) {
            check(*inter_indices, at::kInt, q_or_mix.device(), {bs});
            inter_idx_ptr = ptr(*inter_indices);
        }
    }
    check(out, at::kBFloat16, q_or_mix.device(), {total_tokens, hv, dv});

    const uint32_t blocks = u32(core_count(q_or_mix.get_device()));
    c10_npu::NPUGuard guard(q_or_mix.device());
    auto stream = c10_npu::getCurrentNPUStream(q_or_mix.get_device());
    track(q_or_mix, stream);
    if (k.has_value())
        track(*k, stream);
    if (v.has_value())
        track(*v, stream);
    track(a, stream);
    track(b, stream);
    track(a_log, stream);
    track(dt_bias, stream);
    track(ssm_states, stream);
    track(cache_indices, stream);
    if (intermediate_state.has_value())
        track(*intermediate_state, stream);
    if (inter_indices.has_value())
        track(*inter_indices, stream);
    track(out, stream);

    qwen4_gdn_recurrent_launch(
        stream.stream(), blocks, ptr(q_or_mix), k.has_value() ? ptr(*k) : nullptr,
        v.has_value() ? ptr(*v) : nullptr, ptr(a), ptr(b), ptr(a_log), ptr(dt_bias),
        ptr(ssm_states), ptr(cache_indices), inter_ptr, inter_idx_ptr, ptr(out), bs, seq_w,
        slot_stride_elems, q_row_stride, a_row_stride, b_row_stride, f32(scale), u32(hk), u32(hv),
        u32(dk), u32(dv), state_bf16, write_inter, use_qk_l2norm ? 1u : 0u, dt_bf16, ab_bf16,
        packed_qkv);
}

void qwen4_gdn_chunk_prefill(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &g_or_a,
    const at::Tensor &beta_or_b, const c10::optional<at::Tensor> &a_log,
    const c10::optional<at::Tensor> &dt_bias, const c10::optional<at::Tensor> &initial_state,
    const at::Tensor &final_state, const c10::optional<at::Tensor> &state_indices,
    const c10::optional<at::Tensor> &chunk_state, const at::Tensor &cu_seqlens,
    const at::Tensor &chunk_indices, const at::Tensor &chunk_offsets, const at::Tensor &out,
    const at::Tensor &workspace, double scale, bool do_qk_l2norm) {
    // The Q/K/V slices of a packed convolution have contiguous heads but a
    // larger token pitch. GM-to-UB encodes the source gap in 32-byte blocks.
    auto check_heads = [&](const at::Tensor &x) {
        TORCH_CHECK_VALUE(x.device().is_privateuseone() && x.device() == q.device() &&
                              x.scalar_type() == at::kBFloat16 && x.dim() == 3 &&
                              x.size(0) == q.size(0) && x.size(1) > 0 && x.size(2) == 128 &&
                              entry_is_contiguous(x, 1) && x.stride(0) >= x.size(1) * 128 &&
                              x.stride(0) % 16 == 0 && x.stride(0) / 16 - 8 <= 65535,
                          "expected BF16 [T, heads, 128] with a DMA-compatible row stride");
    };
    check_heads(q);
    check_heads(k);
    check_heads(v);
    const int64_t T = q.size(0), hk = q.size(1), hv = v.size(1);
    TORCH_CHECK_VALUE(k.size(1) == hk && hv % hk == 0, "expected matching Q/K heads dividing hv");

    const uint32_t fused_gate = a_log.has_value() ? 1u : 0u;
    uint32_t dt_bf16 = 0u;
    uint32_t ab_bf16 = 0u;
    at::ScalarType ab_dt = at::kFloat;
    if (fused_gate) {
        TORCH_CHECK_VALUE(dt_bias.has_value(), "dt_bias required with a_log");
        check(*a_log, at::kFloat, q.device(), {hv});
        dt_bf16 = dt_bias->scalar_type() == at::kBFloat16 ? 1u : 0u;
        check(*dt_bias, dt_bf16 ? at::kBFloat16 : at::kFloat, q.device(), {hv});
        ab_bf16 = g_or_a.scalar_type() == at::kBFloat16 ? 1u : 0u;
        ab_dt = ab_bf16 ? at::kBFloat16 : at::kFloat;
    }
    TORCH_CHECK_VALUE(g_or_a.device() == q.device() && g_or_a.scalar_type() == ab_dt &&
                          g_or_a.dim() == 2 && g_or_a.size(0) == T && g_or_a.size(1) == hv &&
                          g_or_a.stride(1) == 1 && g_or_a.stride(0) >= hv,
                      "g_or_a must be 2D row-major [T, hv] (contiguous or strided)");
    TORCH_CHECK_VALUE(beta_or_b.device() == q.device() && beta_or_b.scalar_type() == ab_dt &&
                          beta_or_b.dim() == 2 && beta_or_b.size(0) == T &&
                          beta_or_b.size(1) == hv && beta_or_b.stride(1) == 1 &&
                          beta_or_b.stride(0) >= hv,
                      "beta_or_b must be 2D row-major [T, hv] (contiguous or strided)");
    const int64_t a_row_stride = g_or_a.stride(0);
    const int64_t b_row_stride = beta_or_b.stride(0);

    check(cu_seqlens, at::kInt, q.device());
    TORCH_CHECK_VALUE(cu_seqlens.dim() == 1 && cu_seqlens.size(0) >= 2, "cu_seqlens must be [B+1]");
    const int64_t bs = cu_seqlens.size(0) - 1;
    check(chunk_indices, at::kInt, q.device());
    TORCH_CHECK_VALUE(chunk_indices.dim() == 2 && chunk_indices.size(1) == 2,
                      "chunk_indices must be [NT, 2]");
    const int64_t total_chunks = chunk_indices.size(0);
    check(chunk_offsets, at::kInt, q.device(), {bs + 1});
    check(out, at::kBFloat16, q.device(), {T, hv, 128});

    TORCH_CHECK_VALUE(final_state.device() == q.device() && final_state.dim() == 4 &&
                          final_state.size(1) == hv && final_state.size(2) == 128 &&
                          final_state.size(3) == 128 && final_state[0].is_contiguous(),
                      "final_state must be [N/pool, hv, 128, 128] with contiguous slot");
    const uint32_t state_bf16 = final_state.scalar_type() == at::kBFloat16 ? 1u : 0u;
    TORCH_CHECK_VALUE(state_bf16 || final_state.scalar_type() == at::kFloat,
                      "state must be float32 or bfloat16");
    const int64_t slot_stride_elems = final_state.stride(0);

    uint8_t *init_ptr = nullptr;
    uint32_t has_init = 0u;
    if (initial_state.has_value()) {
        TORCH_CHECK_VALUE(initial_state->device() == q.device() &&
                              initial_state->scalar_type() == final_state.scalar_type() &&
                              initial_state->stride(0) == slot_stride_elems,
                          "initial_state must match final_state dtype & slot stride");
        init_ptr = ptr(*initial_state);
        has_init = 1u;
    }
    uint8_t *sidx_ptr = nullptr;
    uint32_t use_state_idx = 0u;
    if (state_indices.has_value()) {
        check(*state_indices, at::kInt, q.device(), {bs});
        sidx_ptr = ptr(*state_indices);
        use_state_idx = 1u;
    }

    if (T == 0 || bs == 0 || total_chunks == 0)
        return;

    const uint32_t cube_cores = u32(core_count(q.get_device(), true));
    const uint64_t nt_hv = uint64_t(total_chunks) * uint64_t(hv);
    const uint64_t sz_mat = nt_hv * 64u * 128u * 2u;
    const uint64_t off_w = uint64_t(cube_cores) * qwen4_gdn::kChunkWsCoreBytes;
    const uint64_t off_u = off_w + sz_mat;
    const uint64_t off_ke = off_u + sz_mat;
    const uint64_t off_qd = off_ke + sz_mat;
    const uint64_t off_p = off_qd + sz_mat;
    const uint64_t off_decay = off_p + nt_hv * qwen4_gdn::ScanOutPlan::kScoreBytes;
    const uint64_t needed_ws = off_decay + align_up_u64(nt_hv * 8u * 4u, 512u);

    check(workspace, at::kByte, q.device());
    TORCH_CHECK_VALUE(uint64_t(workspace.numel()) >= needed_ws,
                      "qwen4_gdn_chunk_prefill workspace too small: need ", needed_ws, " bytes");

    uint8_t *ws_base = ptr(workspace);
    uint8_t *h_ptr = nullptr;
    if (chunk_state.has_value()) {
        check(*chunk_state, at::kBFloat16, q.device(), {total_chunks, hv, 128, 128});
        h_ptr = ptr(*chunk_state);
    }

    c10_npu::NPUGuard guard(q.device());
    auto stream = c10_npu::getCurrentNPUStream(q.get_device());
    track(q, stream);
    track(k, stream);
    track(v, stream);
    track(g_or_a, stream);
    track(beta_or_b, stream);
    if (a_log.has_value())
        track(*a_log, stream);
    if (dt_bias.has_value())
        track(*dt_bias, stream);
    if (initial_state.has_value())
        track(*initial_state, stream);
    track(final_state, stream);
    if (state_indices.has_value())
        track(*state_indices, stream);
    if (chunk_state.has_value())
        track(*chunk_state, stream);
    track(cu_seqlens, stream);
    track(chunk_indices, stream);
    track(chunk_offsets, stream);
    track(out, stream);
    track(workspace, stream);

    qwen4_gdn_chunk_prefill_launch(
        stream.stream(), cube_cores, ptr(q), ptr(k), ptr(v), ptr(g_or_a), ptr(beta_or_b),
        a_log.has_value() ? ptr(*a_log) : nullptr, dt_bias.has_value() ? ptr(*dt_bias) : nullptr,
        init_ptr, ptr(final_state), sidx_ptr, h_ptr, ptr(cu_seqlens), ptr(chunk_indices), ptr(out),
        ws_base + off_w, ws_base + off_u, ws_base + off_ke, ws_base + off_qd, ws_base + off_p,
        ws_base + off_decay, ws_base, bs, total_chunks, slot_stride_elems, q.stride(0), k.stride(0),
        v.stride(0), a_row_stride, b_row_stride, f32(scale), u32(hk), u32(hv), fused_gate, dt_bf16,
        ab_bf16, state_bf16, has_init, use_state_idx, do_qk_l2norm ? 1u : 0u);
}

void qwen4_gdn_move_intermediate_cache(const at::Tensor &ssm_states,
                                       const at::Tensor &intermediate_state_cache,
                                       const at::Tensor &dst_indices,
                                       const c10::optional<at::Tensor> &src_indices,
                                       const at::Tensor &step_indices) {
    TORCH_CHECK_VALUE(ssm_states.dim() >= 3 && intermediate_state_cache.dim() == ssm_states.dim() + 1,
                      "ssm_states [L,pool,...], intermediate [L,N_inter,W,...]");
    TORCH_CHECK_VALUE(ssm_states.device().is_privateuseone() &&
                          entry_is_contiguous(ssm_states, 2) &&
                          intermediate_state_cache.device() == ssm_states.device() &&
                          entry_is_contiguous(intermediate_state_cache, 3) &&
                          ssm_states.scalar_type() == intermediate_state_cache.scalar_type() &&
                          ssm_states.size(0) == intermediate_state_cache.size(0),
                      "ssm_states and intermediate_state_cache must be entry-contiguous NPU tensors");
    int64_t elem_per_entry = 1;
    for (int64_t d = 2; d < ssm_states.dim(); ++d) {
        TORCH_CHECK_VALUE(ssm_states.size(d) == intermediate_state_cache.size(d + 1),
                          "trailing state dimensions must match between dst and intermediate src");
        elem_per_entry *= ssm_states.size(d);
    }
    const int64_t elem_bytes = ssm_states.element_size();
    const int64_t num_layers = ssm_states.size(0);
    const int64_t pool_size = ssm_states.size(1);
    const int64_t inter_reqs = intermediate_state_cache.size(1);
    const int64_t draft_steps = intermediate_state_cache.size(2);
    const int64_t state_bytes = elem_per_entry * elem_bytes;
    const int64_t num_reqs = dst_indices.size(0);
    const int32_t dst_is_i64 = check_idx_1d(dst_indices, ssm_states.device(), num_reqs, "dst_indices");
    const int32_t step_is_i64 =
        check_idx_1d(step_indices, ssm_states.device(), num_reqs, "step_indices");
    TORCH_CHECK_VALUE(step_indices.size(0) == num_reqs, "step_indices length mismatch");
    int32_t src_is_i64 = 0;
    int32_t has_src_idx = 0;
    if (src_indices.has_value()) {
        TORCH_CHECK_VALUE(src_indices->size(0) == num_reqs, "src_indices length mismatch");
        src_is_i64 = check_idx_1d(*src_indices, ssm_states.device(), num_reqs, "src_indices");
        has_src_idx = 1;
    }
    if (num_layers == 0 || num_reqs == 0 || state_bytes == 0)
        return;

    const uint32_t blocks = u32(core_count(ssm_states.get_device()));
    c10_npu::NPUGuard guard(ssm_states.device());
    auto stream = c10_npu::getCurrentNPUStream(ssm_states.get_device());
    track(ssm_states, stream);
    track(intermediate_state_cache, stream);
    track(dst_indices, stream);
    if (src_indices.has_value())
        track(*src_indices, stream);
    track(step_indices, stream);

    qwen4_gdn_move_inter_launch(
        stream.stream(), blocks, ptr(ssm_states), ptr(intermediate_state_cache), ptr(dst_indices),
        src_indices.has_value() ? ptr(*src_indices) : nullptr, ptr(step_indices), num_layers,
        num_reqs, pool_size, inter_reqs, draft_steps, state_bytes,
        ssm_states.stride(0) * elem_bytes, ssm_states.stride(1) * elem_bytes,
        intermediate_state_cache.stride(0) * elem_bytes,
        intermediate_state_cache.stride(1) * elem_bytes,
        intermediate_state_cache.stride(2) * elem_bytes, dst_is_i64, src_is_i64, step_is_i64,
        has_src_idx);
}

void qwen4_gdn_copy_slots(const at::Tensor &state, const at::Tensor &dst_indices,
                          const at::Tensor &src_indices, const at::Tensor &step_indices) {
    TORCH_CHECK_VALUE(state.dim() >= 3 && state.device().is_privateuseone() &&
                          entry_is_contiguous(state, 2),
                      "state must be entry-contiguous [L, pool, ...] on NPU");
    const int64_t elem_bytes = state.element_size();
    const int64_t num_layers = state.size(0);
    const int64_t pool_size = state.size(1);
    int64_t elem_per_entry = 1;
    for (int64_t d = 2; d < state.dim(); ++d) {
        elem_per_entry *= state.size(d);
    }
    const int64_t state_bytes = elem_per_entry * elem_bytes;
    const int64_t num_reqs = dst_indices.size(0);
    const int32_t dst_is_i64 = check_idx_1d(dst_indices, state.device(), num_reqs, "dst_indices");
    const int32_t src_is_i64 = check_idx_1d(src_indices, state.device(), num_reqs, "src_indices");
    const int32_t step_is_i64 = check_idx_1d(step_indices, state.device(), num_reqs, "step_indices");
    TORCH_CHECK_VALUE(src_indices.size(0) == num_reqs && step_indices.size(0) == num_reqs,
                      "index lengths must match");
    if (num_layers == 0 || num_reqs == 0 || state_bytes == 0)
        return;

    const uint32_t blocks = u32(core_count(state.get_device()));
    c10_npu::NPUGuard guard(state.device());
    auto stream = c10_npu::getCurrentNPUStream(state.get_device());
    track(state, stream);
    track(dst_indices, stream);
    track(src_indices, stream);
    track(step_indices, stream);

    qwen4_gdn_copy_slots_launch(stream.stream(), blocks, ptr(state), ptr(dst_indices),
                                ptr(src_indices), ptr(step_indices), num_layers, num_reqs,
                                pool_size, state_bytes, state.stride(0) * elem_bytes,
                                state.stride(1) * elem_bytes, dst_is_i64, src_is_i64, step_is_i64);
}

void qwen4_gdn_conv_state_rollback(const at::Tensor &conv_states, const at::Tensor &slot_indices,
                                   const at::Tensor &last_steps, int64_t draft_token_num) {
    TORCH_CHECK_VALUE(conv_states.dim() == 4 && conv_states.device().is_privateuseone() &&
                          conv_states.is_contiguous(),
                      "conv_states must be contiguous [L, pool, W_ext, C] on NPU");
    const int64_t num_layers = conv_states.size(0);
    const int64_t pool_size = conv_states.size(1);
    const int64_t w_ext = conv_states.size(2);
    const int64_t w_state = w_ext - (draft_token_num - 1);
    const int64_t row_bytes = conv_states.size(3) * conv_states.element_size();
    const int64_t num_reqs = slot_indices.size(0);
    const int32_t slot_is_i64 =
        check_idx_1d(slot_indices, conv_states.device(), num_reqs, "slot_indices");
    const int32_t step_is_i64 =
        check_idx_1d(last_steps, conv_states.device(), num_reqs, "last_steps");
    TORCH_CHECK_VALUE(last_steps.size(0) == num_reqs, "last_steps length mismatch");
    if (num_layers == 0 || num_reqs == 0 || w_state <= 0)
        return;

    const uint32_t blocks = u32(core_count(conv_states.get_device()));
    c10_npu::NPUGuard guard(conv_states.device());
    auto stream = c10_npu::getCurrentNPUStream(conv_states.get_device());
    track(conv_states, stream);
    track(slot_indices, stream);
    track(last_steps, stream);

    qwen4_gdn_conv_rollback_launch(stream.stream(), blocks, ptr(conv_states), ptr(slot_indices),
                                   ptr(last_steps), num_layers, num_reqs, pool_size, w_ext, w_state,
                                   draft_token_num, row_bytes, slot_is_i64, step_is_i64);
}

void qwen4_gdn_track_mamba_state(const at::Tensor &conv_states, const at::Tensor &ssm_states,
                                 const at::Tensor &src_indices, const at::Tensor &track_mask,
                                 const at::Tensor &dst_indices, int64_t batch_size,
                                 bool all_layers, bool check_bounds) {
    if (batch_size <= 0)
        return;
    const auto dev = src_indices.device();
    TORCH_CHECK_VALUE(dev.is_privateuseone(), "qwen4_gdn_track_mamba_state requires NPU tensors");
    const int32_t src_is_i64 = check_idx_1d(src_indices, dev, batch_size, "src_indices");
    const int32_t dst_is_i64 = check_idx_1d(dst_indices, dev, batch_size, "dst_indices");
    TORCH_CHECK_VALUE(track_mask.device() == dev && track_mask.is_contiguous() &&
                          track_mask.dim() == 1 && track_mask.size(0) >= batch_size &&
                          (track_mask.scalar_type() == at::kBool ||
                           track_mask.scalar_type() == at::kByte ||
                           track_mask.scalar_type() == at::kInt ||
                           track_mask.scalar_type() == at::kLong),
                      "track_mask must be contiguous 1D bool/uint8/int32/int64 tensor on NPU");
    const int32_t mask_elem_bytes = static_cast<int32_t>(track_mask.element_size());

    const int64_t entry_dim = all_layers ? 2 : 1;
    TORCH_CHECK_VALUE(conv_states.device() == dev && ssm_states.device() == dev,
                      "conv_states and ssm_states must be on same NPU device");
    TORCH_CHECK_VALUE(conv_states.dim() >= entry_dim + 1 && ssm_states.dim() >= entry_dim + 1,
                      "state tensor rank too small for all_layers=", all_layers);
    TORCH_CHECK_VALUE(entry_is_contiguous(conv_states, entry_dim) &&
                          entry_is_contiguous(ssm_states, entry_dim),
                      "trailing entry dimensions of conv_states/ssm_states must be contiguous");

    int64_t num_layers = 1;
    int64_t conv_pool_size = conv_states.size(0);
    int64_t ssm_pool_size = ssm_states.size(0);
    int64_t conv_layer_stride_bytes = 0;
    int64_t conv_row_stride_bytes = conv_states.stride(0) * conv_states.element_size();
    int64_t ssm_layer_stride_bytes = 0;
    int64_t ssm_row_stride_bytes = ssm_states.stride(0) * ssm_states.element_size();
    if (all_layers) {
        TORCH_CHECK_VALUE(conv_states.size(0) == ssm_states.size(0),
                          "conv_states and ssm_states num_layers must match");
        num_layers = conv_states.size(0);
        conv_pool_size = conv_states.size(1);
        ssm_pool_size = ssm_states.size(1);
        conv_layer_stride_bytes = conv_states.stride(0) * conv_states.element_size();
        conv_row_stride_bytes = conv_states.stride(1) * conv_states.element_size();
        ssm_layer_stride_bytes = ssm_states.stride(0) * ssm_states.element_size();
        ssm_row_stride_bytes = ssm_states.stride(1) * ssm_states.element_size();
    }

    int64_t conv_entry_elems = 1;
    for (int64_t d = entry_dim; d < conv_states.dim(); ++d)
        conv_entry_elems *= conv_states.size(d);
    int64_t ssm_entry_elems = 1;
    for (int64_t d = entry_dim; d < ssm_states.dim(); ++d)
        ssm_entry_elems *= ssm_states.size(d);
    const int64_t conv_bytes =
        (conv_pool_size > 0) ? (conv_entry_elems * conv_states.element_size()) : 0;
    const int64_t ssm_bytes =
        (ssm_pool_size > 0) ? (ssm_entry_elems * ssm_states.element_size()) : 0;
    if (num_layers == 0 || (conv_bytes == 0 && ssm_bytes == 0))
        return;

    const uint32_t blocks = u32(core_count(dev.index()));
    c10_npu::NPUGuard guard(dev);
    auto stream = c10_npu::getCurrentNPUStream(dev.index());
    track(conv_states, stream);
    track(ssm_states, stream);
    track(src_indices, stream);
    track(track_mask, stream);
    track(dst_indices, stream);

    qwen4_gdn_track_mamba_state_launch(
        stream.stream(), blocks, conv_bytes > 0 ? ptr(conv_states) : nullptr,
        ssm_bytes > 0 ? ptr(ssm_states) : nullptr, ptr(src_indices), ptr(track_mask),
        ptr(dst_indices), num_layers, batch_size, conv_pool_size, ssm_pool_size,
        conv_layer_stride_bytes, conv_row_stride_bytes, conv_bytes, ssm_layer_stride_bytes,
        ssm_row_stride_bytes, ssm_bytes, src_is_i64, dst_is_i64, mask_elem_bytes,
        check_bounds ? 1 : 0);
}

void qwen4_gdn_commit_track_indices(const c10::optional<at::Tensor> &accept_index,
                                    const at::Tensor &accept_lens,
                                    const c10::optional<at::Tensor> &seq_lens,
                                    const at::Tensor &last_correct_out,
                                    const c10::optional<at::Tensor> &track_steps_out,
                                    int64_t draft_token_num, int64_t mamba_track_interval) {
    const auto dev = accept_lens.device();
    TORCH_CHECK_VALUE(dev.is_privateuseone(), "qwen4_gdn_commit_track_indices requires NPU");
    const int64_t bs = accept_lens.size(0);
    const int32_t al_is_i64 = check_idx_1d(accept_lens, dev, bs, "accept_lens");
    check(last_correct_out, at::kLong, dev, {bs});

    int32_t has_accept_index = 0;
    int32_t ai_is_i64 = 0;
    int64_t accept_stride = 0;
    uint8_t *ai_ptr = nullptr;
    if (accept_index.has_value()) {
        TORCH_CHECK_VALUE(accept_index->device() == dev && accept_index->is_contiguous() &&
                              accept_index->dim() == 2 && accept_index->size(0) == bs &&
                              (accept_index->scalar_type() == at::kInt ||
                               accept_index->scalar_type() == at::kLong),
                          "accept_index must be contiguous 2D int32/int64 [bs, tree_depth]");
        has_accept_index = 1;
        ai_is_i64 = (accept_index->scalar_type() == at::kLong) ? 1 : 0;
        accept_stride = accept_index->size(1);
        ai_ptr = ptr(*accept_index);
    }

    int32_t has_track = 0;
    int32_t seq_is_i64 = 0;
    uint8_t *seq_ptr = nullptr;
    uint8_t *track_out_ptr = nullptr;
    if (seq_lens.has_value()) {
        TORCH_CHECK_VALUE(track_steps_out.has_value(), "track_steps_out required with seq_lens");
        seq_is_i64 = check_idx_1d(*seq_lens, dev, bs, "seq_lens");
        check(*track_steps_out, at::kLong, dev, {bs});
        has_track = 1;
        seq_ptr = ptr(*seq_lens);
        track_out_ptr = ptr(*track_steps_out);
    }

    if (bs == 0)
        return;

    c10_npu::NPUGuard guard(dev);
    auto stream = c10_npu::getCurrentNPUStream(dev.index());
    if (accept_index.has_value())
        track(*accept_index, stream);
    track(accept_lens, stream);
    if (seq_lens.has_value())
        track(*seq_lens, stream);
    track(last_correct_out, stream);
    if (track_steps_out.has_value())
        track(*track_steps_out, stream);

    qwen4_gdn_commit_track_indices_launch(
        stream.stream(), ai_ptr, ptr(accept_lens), seq_ptr, ptr(last_correct_out), track_out_ptr,
        bs, draft_token_num, accept_stride, mamba_track_interval, has_accept_index, has_track,
        ai_is_i64, al_is_i64, seq_is_i64);
}

} // namespace

TORCH_LIBRARY_FRAGMENT(sglang_ascend, m) {
    m.def("qwen4_gdn_gated_rmsnorm(Tensor x, Tensor weight, Tensor? z, Tensor(a!) out, "
          "int group_size, int act_mode, bool norm_before_gate, float eps) -> ()",
          &qwen4_gdn_gated_rmsnorm);
    m.def("qwen4_gdn_causal_conv1d(Tensor x, Tensor weight_t, Tensor? bias, "
          "Tensor(a!) conv_states, Tensor? query_start_loc, Tensor cache_indices, "
          "Tensor? has_initial_state, Tensor(b!) out, int activation_mode, int pad_slot_id, "
          "int run_mode) -> ()",
          &qwen4_gdn_causal_conv1d);
    m.def("qwen4_gdn_recurrent(Tensor q_or_mix, Tensor? k, Tensor? v, Tensor a, Tensor b, "
          "Tensor A_log, Tensor dt_bias, Tensor(a!) ssm_states, Tensor cache_indices, "
          "Tensor(b!)? intermediate_state, Tensor? inter_indices, Tensor(c!) out, "
          "int hk, int hv, int dk, int dv, float scale, bool use_qk_l2norm) -> ()",
          &qwen4_gdn_recurrent);
    m.def("qwen4_gdn_chunk_prefill(Tensor q, Tensor k, Tensor v, Tensor g_or_a, Tensor beta_or_b, "
          "Tensor? A_log, Tensor? dt_bias, Tensor? initial_state, Tensor(a!) final_state, "
          "Tensor? state_indices, Tensor(b!)? chunk_state, Tensor cu_seqlens, "
          "Tensor chunk_indices, Tensor chunk_offsets, Tensor(c!) out, Tensor(d!) workspace, "
          "float scale, bool do_qk_l2norm) -> ()",
          &qwen4_gdn_chunk_prefill);
    m.def("qwen4_gdn_move_intermediate_cache(Tensor(a!) ssm_states, "
          "Tensor intermediate_state_cache, Tensor dst_indices, Tensor? src_indices, "
          "Tensor step_indices) -> ()",
          &qwen4_gdn_move_intermediate_cache);
    m.def("qwen4_gdn_copy_slots(Tensor(a!) state, Tensor dst_indices, "
          "Tensor src_indices, Tensor step_indices) -> ()",
          &qwen4_gdn_copy_slots);
    m.def("qwen4_gdn_conv_state_rollback(Tensor(a!) conv_states, Tensor slot_indices, "
          "Tensor last_steps, int draft_token_num) -> ()",
          &qwen4_gdn_conv_state_rollback);
    m.def("qwen4_gdn_track_mamba_state(Tensor(a!) conv_states, Tensor(b!) ssm_states, "
          "Tensor src_indices, Tensor track_mask, Tensor dst_indices, int batch_size, "
          "bool all_layers, bool check_bounds) -> ()",
          &qwen4_gdn_track_mamba_state);
    m.def("qwen4_gdn_commit_track_indices(Tensor? accept_index, Tensor accept_lens, "
          "Tensor? seq_lens, Tensor(a!) last_correct_out, Tensor(b!)? track_steps_out, "
          "int draft_token_num, int mamba_track_interval) -> ()",
          &qwen4_gdn_commit_track_indices);
}

} // namespace native_host
