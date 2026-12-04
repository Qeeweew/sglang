#include "torch.h"
#include "launch.h"
#include "layout.h"

namespace native_host {
namespace {

void qwen4_gdn_split_qkvzba(const at::Tensor &mixed_qkvz, const at::Tensor &mixed_ba,
                            const at::Tensor &mixed_qkv, const at::Tensor &z, const at::Tensor &b,
                            const at::Tensor &a) {
    check(mixed_qkvz, at::kBFloat16, mixed_qkvz.device());
    check(mixed_ba, at::kBFloat16, mixed_qkvz.device());
    TORCH_CHECK_VALUE(mixed_qkvz.dim() == 2 && mixed_ba.dim() == 2,
                      "mixed_qkvz and mixed_ba must be 2D");
    const int64_t rows = mixed_qkvz.size(0);
    TORCH_CHECK_VALUE(mixed_ba.size(0) == rows && (mixed_ba.size(1) % 2) == 0,
                      "mixed_ba must be [T, 2*HV]");
    const int64_t hv = mixed_ba.size(1) / 2;
    const int64_t qkv_dim = mixed_qkv.size(1);
    const int64_t z_dim = mixed_qkvz.size(1) - qkv_dim;
    TORCH_CHECK_VALUE(z_dim > 0 && z.numel() == rows * z_dim, "invalid qkv/z dimensions");
    check(mixed_qkv, at::kBFloat16, mixed_qkvz.device(), {rows, qkv_dim});
    check(z, at::kBFloat16, mixed_qkvz.device());
    check(b, at::kBFloat16, mixed_qkvz.device(), {rows, hv});
    check(a, at::kBFloat16, mixed_qkvz.device(), {rows, hv});
    disjoint({mixed_qkv, z, b, a}, {mixed_qkvz, mixed_ba});
    if (rows == 0)
        return;

    const uint32_t blocks = u32(core_count(mixed_qkvz.get_device()));
    c10_npu::NPUGuard guard(mixed_qkvz.device());
    auto stream = c10_npu::getCurrentNPUStream(mixed_qkvz.get_device());
    track(mixed_qkvz, stream);
    track(mixed_ba, stream);
    track(mixed_qkv, stream);
    track(z, stream);
    track(b, stream);
    track(a, stream);

    qwen4_gdn_split_qkvzba_launch(stream.stream(), blocks, ptr(mixed_qkvz), ptr(mixed_ba),
                                  ptr(mixed_qkv), ptr(z), ptr(b), ptr(a), rows, u32(qkv_dim),
                                  u32(z_dim), u32(hv));
}

void qwen4_gdn_gated_rmsnorm(const at::Tensor &x, const at::Tensor &weight,
                             const c10::optional<at::Tensor> &z_opt, const at::Tensor &out,
                             int64_t group_size, int64_t act_mode, bool norm_before_gate,
                             double eps) {
    check(x, at::kBFloat16, x.device());
    TORCH_CHECK_VALUE(x.dim() == 2, "x must be [M, H]");
    const int64_t rows = x.size(0);
    const int64_t H = x.size(1);
    const int64_t G = (group_size > 0) ? group_size : H;
    TORCH_CHECK_VALUE((H % G) == 0 && (G % 64) == 0 && G <= 256,
                      "qwen4_gdn_gated_rmsnorm requires G in {64,128,192,256} dividing H");
    check(weight, at::kBFloat16, x.device());
    TORCH_CHECK_VALUE(weight.dim() == 1 && (weight.size(0) == G || weight.size(0) == H),
                      "weight must be [G] or [H]");
    const uint32_t w_shared = (weight.size(0) == G) ? 1u : 0u;
    check(out, at::kBFloat16, x.device(), {rows, H});

    uint8_t *z_ptr = ptr(x);
    if (act_mode > 0) {
        TORCH_CHECK_VALUE(z_opt.has_value(), "z required when act_mode > 0");
        check(*z_opt, at::kBFloat16, x.device(), {rows, H});
        z_ptr = ptr(*z_opt);
        disjoint({out}, {x, weight, *z_opt});
    } else {
        disjoint({out}, {x, weight});
    }
    if (rows == 0)
        return;

    const uint32_t blocks = u32(core_count(x.get_device()));
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(weight, stream);
    if (z_opt.has_value())
        track(*z_opt, stream);
    track(out, stream);

    qwen4_gdn_gated_rmsnorm_launch(stream.stream(), blocks, ptr(x), ptr(weight), z_ptr, ptr(out),
                                   rows, u32(H), u32(G), w_shared, u32(act_mode),
                                   norm_before_gate ? 1u : 0u, f32(eps));
}

void qwen4_gdn_fused_gating(const at::Tensor &A_log, const at::Tensor &a, const at::Tensor &b,
                            const at::Tensor &dt_bias, const at::Tensor &g_out,
                            const at::Tensor &beta_out, bool apply_sigmoid) {
    check(A_log, at::kFloat, A_log.device());
    TORCH_CHECK_VALUE(A_log.dim() == 1, "A_log must be [HV]");
    const int64_t hv = A_log.size(0);
    TORCH_CHECK_VALUE(a.dim() == 2 && b.dim() == 2 && a.sizes() == b.sizes() && a.size(1) == hv,
                      "a and b must be [T, HV]");
    TORCH_CHECK_VALUE(a.scalar_type() == b.scalar_type() &&
                          (a.scalar_type() == at::kBFloat16 || a.scalar_type() == at::kFloat),
                      "a and b must be BF16 or FP32");
    check(a, a.scalar_type(), A_log.device());
    check(b, b.scalar_type(), A_log.device());
    TORCH_CHECK_VALUE(dt_bias.dim() == 1 && dt_bias.size(0) == hv &&
                          (dt_bias.scalar_type() == at::kBFloat16 ||
                           dt_bias.scalar_type() == at::kFloat),
                      "dt_bias must be [HV] BF16 or FP32");
    check(dt_bias, dt_bias.scalar_type(), A_log.device());
    const int64_t rows = a.size(0);
    check(g_out, at::kFloat, A_log.device(), {rows, hv});
    check(beta_out, at::kFloat, A_log.device(), {rows, hv});
    disjoint({g_out, beta_out}, {A_log, a, b, dt_bias});
    if (rows == 0)
        return;

    const uint32_t blocks = u32(core_count(A_log.get_device()));
    c10_npu::NPUGuard guard(A_log.device());
    auto stream = c10_npu::getCurrentNPUStream(A_log.get_device());
    track(A_log, stream);
    track(a, stream);
    track(b, stream);
    track(dt_bias, stream);
    track(g_out, stream);
    track(beta_out, stream);

    qwen4_gdn_fused_gating_launch(
        stream.stream(), blocks, ptr(A_log), ptr(a), ptr(b), ptr(dt_bias), ptr(g_out),
        ptr(beta_out), rows, u32(hv), apply_sigmoid ? 1u : 0u,
        dt_bias.scalar_type() == at::kBFloat16 ? 1u : 0u,
        a.scalar_type() == at::kBFloat16 ? 1u : 0u);
}

void qwen4_gdn_causal_conv1d(const at::Tensor &x, const at::Tensor &weight_t,
                             const c10::optional<at::Tensor> &bias_opt,
                             const at::Tensor &conv_states,
                             const c10::optional<at::Tensor> &query_start_loc_opt,
                             const at::Tensor &cache_indices,
                             const c10::optional<at::Tensor> &has_initial_state_opt,
                             const at::Tensor &out, int64_t activation_mode, int64_t pad_slot_id,
                             int64_t run_mode) {
    check(x, at::kBFloat16, x.device());
    TORCH_CHECK_VALUE(x.dim() == 2, "x must be [T, C]");
    const int64_t t_total = x.size(0);
    const int64_t C = x.size(1);
    check(weight_t, at::kBFloat16, x.device());
    TORCH_CHECK_VALUE(weight_t.dim() == 2 && weight_t.size(1) == C, "weight_t must be [K, C]");
    const int64_t K = weight_t.size(0);
    TORCH_CHECK_VALUE(K >= 1 && K <= 8, "causal_conv1d supports 1 <= K <= 8");
    check(conv_states, at::kBFloat16, x.device());
    TORCH_CHECK_VALUE(conv_states.dim() == 3 && conv_states.size(2) == C,
                      "conv_states must be [pool, state_w, C]");
    const int64_t state_w = conv_states.size(1);
    TORCH_CHECK_VALUE(state_w >= K - 1 && state_w <= 16, "invalid conv_states width");
    check(cache_indices, at::kInt, x.device());
    TORCH_CHECK_VALUE(cache_indices.dim() == 1, "cache_indices must be [B]");
    const int64_t bs = cache_indices.size(0);
    check(out, at::kBFloat16, x.device(), {t_total, C});
    disjoint({out}, {x, weight_t, conv_states, cache_indices});

    uint8_t *bias_ptr = ptr(weight_t);
    uint32_t has_bias = 0u;
    if (bias_opt.has_value()) {
        check(*bias_opt, at::kBFloat16, x.device(), {C});
        bias_ptr = ptr(*bias_opt);
        has_bias = 1u;
    }

    int64_t tokens_per_seq = 1;
    uint8_t *qsl_ptr = ptr(cache_indices);
    if (run_mode == 1) {
        TORCH_CHECK_VALUE(bs == 0 || (t_total % bs) == 0,
                          "run_mode=1 requires T divisible by B");
        tokens_per_seq = (bs > 0) ? (t_total / bs) : 0;
        TORCH_CHECK_VALUE(tokens_per_seq <= 16, "run_mode=1 supports tokens_per_seq <= 16");
    } else {
        TORCH_CHECK_VALUE(query_start_loc_opt.has_value(),
                          "run_mode=0 requires query_start_loc");
        check(*query_start_loc_opt, at::kInt, x.device(), {bs + 1});
        qsl_ptr = ptr(*query_start_loc_opt);
    }

    uint8_t *init_ptr = ptr(cache_indices);
    int32_t has_init_flag = 0;
    at::Tensor init_u8;
    if (has_initial_state_opt.has_value()) {
        init_u8 = has_initial_state_opt->to(at::kByte).contiguous();
        check(init_u8, at::kByte, x.device(), {bs});
        init_ptr = ptr(init_u8);
        has_init_flag = 1;
    }

    if (bs == 0 || t_total == 0)
        return;

    const uint32_t blocks = u32(core_count(x.get_device()));
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(weight_t, stream);
    if (bias_opt.has_value())
        track(*bias_opt, stream);
    track(conv_states, stream);
    if (query_start_loc_opt.has_value())
        track(*query_start_loc_opt, stream);
    track(cache_indices, stream);
    if (has_init_flag)
        track(init_u8, stream);
    track(out, stream);

    qwen4_gdn_causal_conv1d_launch(
        stream.stream(), blocks, ptr(x), ptr(weight_t), bias_ptr, ptr(conv_states), qsl_ptr,
        ptr(cache_indices), init_ptr, ptr(out), bs, tokens_per_seq, state_w, int32_t(pad_slot_id),
        has_init_flag, u32(C), u32(K), u32(activation_mode == 1 ? 1 : 0), has_bias,
        u32(run_mode == 1 ? 1 : 0));
}

void qwen4_gdn_l2norm(const at::Tensor &x, const at::Tensor &out, double eps) {
    check(x, at::kBFloat16, x.device());
    TORCH_CHECK_VALUE(x.dim() >= 2, "x must have at least 2 dims");
    const int64_t D = x.size(-1);
    const int64_t rows = x.numel() / D;
    TORCH_CHECK_VALUE((D % 64) == 0 && D <= 256, "l2norm requires D in {64,128,192,256}");
    check(out, at::kBFloat16, x.device());
    TORCH_CHECK_VALUE(out.sizes() == x.sizes(), "out shape must match x");
    disjoint({out}, {x});
    if (rows == 0)
        return;

    const uint32_t blocks = u32(core_count(x.get_device()));
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(out, stream);
    qwen4_gdn_l2norm_launch(stream.stream(), blocks, ptr(x), ptr(out), rows, u32(D), f32(eps));
}

void qwen4_gdn_recurrent_verify(const at::Tensor &mix_qkv, const at::Tensor &g,
                                const at::Tensor &beta_raw, const at::Tensor &ssm_states,
                                const at::Tensor &cache_indices,
                                const c10::optional<at::Tensor> &intermediate_state_opt,
                                const at::Tensor &ssm_state_indices, const at::Tensor &out,
                                int64_t nk, int64_t nv, double scale) {
    check(mix_qkv, at::kBFloat16, mix_qkv.device());
    TORCH_CHECK_VALUE(mix_qkv.dim() == 3, "mix_qkv must be [B, W, total_dim]");
    const int64_t bs = mix_qkv.size(0);
    const int64_t seq_w = mix_qkv.size(1);
    TORCH_CHECK_VALUE(ssm_states.dim() == 4, "ssm_states must be [pool, nv, dv, dk]");
    const int64_t dv = ssm_states.size(2);
    const int64_t dk = ssm_states.size(3);
    TORCH_CHECK_VALUE(dk == 128 && dv == 128 && (nv % nk) == 0,
                      "qwen4_gdn_recurrent requires dk=dv=128 and nv divisible by nk");
    TORCH_CHECK_VALUE(ssm_states.scalar_type() == at::kFloat ||
                          ssm_states.scalar_type() == at::kBFloat16,
                      "ssm_states must be FP32 or BF16");
    TORCH_CHECK_VALUE(ssm_states.is_contiguous() || ssm_states.stride(1) == dv * dk,
                      "ssm_states inner dims must be contiguous");
    check(g, at::kFloat, mix_qkv.device(), {bs, seq_w, nv});
    check(beta_raw, at::kBFloat16, mix_qkv.device(), {bs, seq_w, nv});
    check(cache_indices, at::kInt, mix_qkv.device(), {bs});
    check(ssm_state_indices, at::kInt, mix_qkv.device(), {bs, seq_w});
    check(out, at::kBFloat16, mix_qkv.device(), {bs, seq_w, nv, dv});

    const uint32_t state_bf16 = (ssm_states.scalar_type() == at::kBFloat16) ? 1u : 0u;
    uint32_t write_inter = 0u;
    uint8_t *inter_ptr = ptr(ssm_states);
    if (intermediate_state_opt.has_value()) {
        check(*intermediate_state_opt, ssm_states.scalar_type(), mix_qkv.device());
        inter_ptr = ptr(*intermediate_state_opt);
        write_inter = 1u;
    }
    if (bs == 0 || seq_w == 0)
        return;

    const uint32_t blocks = u32(core_count(mix_qkv.get_device()));
    c10_npu::NPUGuard guard(mix_qkv.device());
    auto stream = c10_npu::getCurrentNPUStream(mix_qkv.get_device());
    track(mix_qkv, stream);
    track(g, stream);
    track(beta_raw, stream);
    track(ssm_states, stream);
    track(cache_indices, stream);
    if (intermediate_state_opt.has_value())
        track(*intermediate_state_opt, stream);
    track(ssm_state_indices, stream);
    track(out, stream);

    qwen4_gdn_recurrent_launch(stream.stream(), blocks, ptr(mix_qkv), ptr(mix_qkv), ptr(mix_qkv),
                               ptr(g), ptr(beta_raw), ptr(g), ptr(g), ptr(ssm_states),
                               ptr(cache_indices), inter_ptr, ptr(ssm_state_indices), ptr(out), bs,
                               seq_w, ssm_states.stride(0), f32(scale), u32(nk), u32(nv), u32(dk),
                               u32(dv), state_bf16, 0u, write_inter, 1u, 0u);
}

void qwen4_gdn_recurrent_decode(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                                const at::Tensor &a, const at::Tensor &b, const at::Tensor &A_log,
                                const at::Tensor &dt_bias, const at::Tensor &ssm_states,
                                const at::Tensor &cache_indices, const at::Tensor &out,
                                double scale, bool use_qk_l2norm) {
    check(q, at::kBFloat16, q.device());
    check(k, at::kBFloat16, q.device());
    check(v, at::kBFloat16, q.device());
    TORCH_CHECK_VALUE(q.dim() == 3 && k.sizes() == q.sizes() && v.dim() == 3,
                      "q, k must be [B, HK, DK] and v [B, HV, DV]");
    const int64_t bs = q.size(0);
    const int64_t hk = q.size(1);
    const int64_t dk = q.size(2);
    const int64_t hv = v.size(1);
    const int64_t dv = v.size(2);
    TORCH_CHECK_VALUE(dk == 128 && dv == 128 && (hv % hk) == 0,
                      "qwen4_gdn_recurrent_decode requires dk=dv=128 and hv divisible by hk");
    check(a, at::kBFloat16, q.device(), {bs, hv});
    check(b, at::kBFloat16, q.device(), {bs, hv});
    check(A_log, at::kFloat, q.device(), {hv});
    TORCH_CHECK_VALUE(dt_bias.dim() == 1 && dt_bias.size(0) == hv &&
                          (dt_bias.scalar_type() == at::kBFloat16 ||
                           dt_bias.scalar_type() == at::kFloat),
                      "dt_bias must be [HV] BF16 or FP32");
    check(dt_bias, dt_bias.scalar_type(), q.device());
    TORCH_CHECK_VALUE(ssm_states.dim() == 4 && ssm_states.size(1) == hv &&
                          ssm_states.size(2) == dv && ssm_states.size(3) == dk,
                      "ssm_states must be [pool, HV, DV, DK]");
    TORCH_CHECK_VALUE(ssm_states.scalar_type() == at::kFloat ||
                          ssm_states.scalar_type() == at::kBFloat16,
                      "ssm_states must be FP32 or BF16");
    check(cache_indices, at::kInt, q.device(), {bs});
    check(out, at::kBFloat16, q.device(), {bs, hv, dv});
    if (bs == 0)
        return;

    const uint32_t state_bf16 = (ssm_states.scalar_type() == at::kBFloat16) ? 1u : 0u;
    const uint32_t dt_bf16 = (dt_bias.scalar_type() == at::kBFloat16) ? 1u : 0u;
    const uint32_t blocks = u32(core_count(q.get_device()));
    c10_npu::NPUGuard guard(q.device());
    auto stream = c10_npu::getCurrentNPUStream(q.get_device());
    track(q, stream);
    track(k, stream);
    track(v, stream);
    track(a, stream);
    track(b, stream);
    track(A_log, stream);
    track(dt_bias, stream);
    track(ssm_states, stream);
    track(cache_indices, stream);
    track(out, stream);

    qwen4_gdn_recurrent_launch(stream.stream(), blocks, ptr(q), ptr(k), ptr(v), ptr(a), ptr(b),
                               ptr(A_log), ptr(dt_bias), ptr(ssm_states), ptr(cache_indices),
                               ptr(ssm_states), ptr(cache_indices), ptr(out), bs, 1,
                               ssm_states.stride(0), f32(scale), u32(hk), u32(hv), u32(dk), u32(dv),
                               state_bf16, 1u, 0u, use_qk_l2norm ? 1u : 0u, dt_bf16);
}

void qwen4_gdn_chunk_prefill(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                             const at::Tensor &g, const at::Tensor &beta,
                             const c10::optional<at::Tensor> &initial_state_opt,
                             const at::Tensor &final_state,
                             const c10::optional<at::Tensor> &chunk_state_opt,
                             const at::Tensor &cu_seqlens,
                             const c10::optional<at::Tensor> &chunk_offsets_opt,
                             const at::Tensor &out, const at::Tensor &workspace, double scale,
                             bool do_qk_l2norm) {
    check(q, at::kBFloat16, q.device());
    check(k, at::kBFloat16, q.device());
    check(v, at::kBFloat16, q.device());
    TORCH_CHECK_VALUE(q.dim() == 3 && k.sizes() == q.sizes() && v.dim() == 3,
                      "q, k must be [T, HK, 128] and v [T, HV, 128]");
    const int64_t T = q.size(0);
    const int64_t hk = q.size(1);
    const int64_t dk = q.size(2);
    const int64_t hv = v.size(1);
    const int64_t dv = v.size(2);
    TORCH_CHECK_VALUE(dk == 128 && dv == 128 && (hv % hk) == 0,
                      "qwen4_gdn_chunk_prefill requires dk=dv=128 and hv divisible by hk");
    check(g, at::kFloat, q.device(), {T, hv});
    check(beta, at::kFloat, q.device(), {T, hv});
    check(cu_seqlens, at::kInt, q.device());
    TORCH_CHECK_VALUE(cu_seqlens.dim() == 1 && cu_seqlens.size(0) >= 1,
                      "cu_seqlens must be [B+1]");
    const int64_t bs = cu_seqlens.size(0) - 1;
    check(final_state, final_state.scalar_type(), q.device(), {bs, hv, 128, 128});
    TORCH_CHECK_VALUE(final_state.scalar_type() == at::kFloat ||
                          final_state.scalar_type() == at::kBFloat16,
                      "final_state must be FP32 or BF16");
    check(out, at::kBFloat16, q.device(), {T, hv, 128});
    check(workspace, at::kByte, q.device());

    const uint32_t cube_cores = u32(core_count(q.get_device(), true));
    const uint64_t needed_ws = uint64_t(cube_cores) * uint64_t(qwen4_gdn::ChunkPrefillPlan::kWsCoreBytes);
    TORCH_CHECK_VALUE(uint64_t(workspace.numel()) >= needed_ws,
                      "chunk_prefill workspace too small: need ", needed_ws, " bytes");

    const uint32_t state_bf16 = (final_state.scalar_type() == at::kBFloat16) ? 1u : 0u;
    uint32_t has_init = 0u;
    uint8_t *init_ptr = ptr(final_state);
    if (initial_state_opt.has_value()) {
        check(*initial_state_opt, final_state.scalar_type(), q.device(), {bs, hv, 128, 128});
        init_ptr = ptr(*initial_state_opt);
        has_init = 1u;
    }

    uint32_t has_cstate = 0u;
    uint32_t cstate_bf16 = 0u;
    int64_t max_nt = 0;
    uint8_t *cstate_ptr = ptr(final_state);
    uint8_t *coff_ptr = ptr(cu_seqlens);
    if (chunk_state_opt.has_value()) {
        TORCH_CHECK_VALUE(chunk_offsets_opt.has_value(),
                          "chunk_offsets required when chunk_state is provided");
        TORCH_CHECK_VALUE(chunk_state_opt->dim() == 4 && chunk_state_opt->size(1) == hv &&
                              chunk_state_opt->size(2) == 128 && chunk_state_opt->size(3) == 128,
                          "chunk_state must be [NT, HV, 128, 128]");
        TORCH_CHECK_VALUE(chunk_state_opt->scalar_type() == at::kFloat ||
                              chunk_state_opt->scalar_type() == at::kBFloat16,
                          "chunk_state must be FP32 or BF16");
        check(*chunk_state_opt, chunk_state_opt->scalar_type(), q.device());
        check(*chunk_offsets_opt, at::kInt, q.device(), {bs});
        has_cstate = 1u;
        cstate_bf16 = (chunk_state_opt->scalar_type() == at::kBFloat16) ? 1u : 0u;
        max_nt = chunk_state_opt->size(0);
        cstate_ptr = ptr(*chunk_state_opt);
        coff_ptr = ptr(*chunk_offsets_opt);
    }

    if (bs == 0)
        return;

    c10_npu::NPUGuard guard(q.device());
    auto stream = c10_npu::getCurrentNPUStream(q.get_device());
    track(q, stream);
    track(k, stream);
    track(v, stream);
    track(g, stream);
    track(beta, stream);
    if (initial_state_opt.has_value())
        track(*initial_state_opt, stream);
    track(final_state, stream);
    if (chunk_state_opt.has_value()) {
        track(*chunk_state_opt, stream);
        track(*chunk_offsets_opt, stream);
    }
    track(cu_seqlens, stream);
    track(out, stream);
    track(workspace, stream);

    qwen4_gdn_chunk_prefill_launch(stream.stream(), cube_cores, ptr(q), ptr(k), ptr(v), ptr(g),
                                   ptr(beta), init_ptr, ptr(final_state), cstate_ptr,
                                   ptr(cu_seqlens), coff_ptr, ptr(out), ptr(workspace), bs, max_nt,
                                   f32(scale), u32(hk), u32(hv), state_bf16, cstate_bf16, has_init,
                                   has_cstate, do_qk_l2norm ? 1u : 0u);
}

void qwen4_gdn_move_intermediate_cache(const at::Tensor &ssm_states,
                                       const at::Tensor &intermediate_state_cache,
                                       const at::Tensor &dst_indices, const at::Tensor &src_indices,
                                       const at::Tensor &step_indices) {
    TORCH_CHECK_VALUE(ssm_states.dim() == 5 && intermediate_state_cache.dim() == 6,
                      "ssm_states [L, pool, H, Dv, Dk] and inter [L, N, W, H, Dv, Dk] required");
    TORCH_CHECK_VALUE(ssm_states.scalar_type() == intermediate_state_cache.scalar_type(),
                      "ssm_states and intermediate_state_cache dtypes must match");
    TORCH_CHECK_VALUE(ssm_states.device().is_privateuseone() && ssm_states.is_contiguous() &&
                          intermediate_state_cache.device() == ssm_states.device() &&
                          intermediate_state_cache.is_contiguous(),
                      "ssm_states and intermediate_state_cache must be contiguous on same NPU");
    const int64_t num_layers = ssm_states.size(0);
    const int64_t pool_size = ssm_states.size(1);
    const int64_t inter_reqs = intermediate_state_cache.size(1);
    const int64_t draft_steps = intermediate_state_cache.size(2);
    const int64_t state_bytes =
        ssm_states.size(2) * ssm_states.size(3) * ssm_states.size(4) * ssm_states.element_size();
    check(dst_indices, at::kLong, ssm_states.device());
    const int64_t num_reqs = dst_indices.size(0);
    check(src_indices, at::kLong, ssm_states.device(), {num_reqs});
    check(step_indices, at::kLong, ssm_states.device(), {num_reqs});
    if (num_layers == 0 || num_reqs == 0)
        return;

    const uint32_t blocks = u32(core_count(ssm_states.get_device()));
    c10_npu::NPUGuard guard(ssm_states.device());
    auto stream = c10_npu::getCurrentNPUStream(ssm_states.get_device());
    track(ssm_states, stream);
    track(intermediate_state_cache, stream);
    track(dst_indices, stream);
    track(src_indices, stream);
    track(step_indices, stream);

    qwen4_gdn_move_inter_launch(stream.stream(), blocks, ptr(ssm_states),
                                ptr(intermediate_state_cache), ptr(dst_indices), ptr(src_indices),
                                ptr(step_indices), num_layers, num_reqs, pool_size, inter_reqs,
                                draft_steps, state_bytes);
}

void qwen4_gdn_conv_state_rollback(const at::Tensor &conv_states, const at::Tensor &slot_indices,
                                   const at::Tensor &last_steps, int64_t draft_token_num) {
    TORCH_CHECK_VALUE(conv_states.dim() == 4, "conv_states must be [L, pool, W_ext, C]");
    TORCH_CHECK_VALUE(conv_states.device().is_privateuseone() && conv_states.is_contiguous(),
                      "conv_states must be contiguous on NPU");
    const int64_t num_layers = conv_states.size(0);
    const int64_t pool_size = conv_states.size(1);
    const int64_t w_ext = conv_states.size(2);
    const int64_t w_state = w_ext - (draft_token_num - 1);
    const int64_t row_bytes = conv_states.size(3) * conv_states.element_size();
    check(slot_indices, at::kLong, conv_states.device());
    const int64_t num_reqs = slot_indices.size(0);
    check(last_steps, at::kLong, conv_states.device(), {num_reqs});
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
                                   draft_token_num, row_bytes);
}

} // namespace

TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("qwen4_gdn_split_qkvzba(Tensor mixed_qkvz, Tensor mixed_ba, Tensor(a!) mixed_qkv, "
          "Tensor(b!) z, Tensor(c!) b, Tensor(d!) a) -> ()",
          &qwen4_gdn_split_qkvzba);
    m.def("qwen4_gdn_gated_rmsnorm(Tensor x, Tensor weight, Tensor? z, Tensor(a!) out, "
          "int group_size, int act_mode, bool norm_before_gate, float eps) -> ()",
          &qwen4_gdn_gated_rmsnorm);
    m.def("qwen4_gdn_fused_gating(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, "
          "Tensor(a!) g_out, Tensor(b!) beta_out, bool apply_sigmoid) -> ()",
          &qwen4_gdn_fused_gating);
    m.def("qwen4_gdn_causal_conv1d(Tensor x, Tensor weight_t, Tensor? bias, "
          "Tensor(a!) conv_states, Tensor? query_start_loc, Tensor cache_indices, "
          "Tensor? has_initial_state, Tensor(b!) out, int activation_mode, int pad_slot_id, "
          "int run_mode) -> ()",
          &qwen4_gdn_causal_conv1d);
    m.def("qwen4_gdn_l2norm(Tensor x, Tensor(a!) out, float eps) -> ()", &qwen4_gdn_l2norm);
    m.def("qwen4_gdn_recurrent_verify(Tensor mix_qkv, Tensor g, Tensor beta_raw, "
          "Tensor(a!) ssm_states, Tensor cache_indices, Tensor(b!)? intermediate_state, "
          "Tensor ssm_state_indices, Tensor(c!) out, int nk, int nv, float scale) -> ()",
          &qwen4_gdn_recurrent_verify);
    m.def("qwen4_gdn_recurrent_decode(Tensor q, Tensor k, Tensor v, Tensor a, Tensor b, "
          "Tensor A_log, Tensor dt_bias, Tensor(a!) ssm_states, Tensor cache_indices, "
          "Tensor(b!) out, float scale, bool use_qk_l2norm) -> ()",
          &qwen4_gdn_recurrent_decode);
    m.def("qwen4_gdn_chunk_prefill(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
          "Tensor? initial_state, Tensor(a!) final_state, Tensor(b!)? chunk_state, "
          "Tensor cu_seqlens, Tensor? chunk_offsets, Tensor(c!) out, Tensor(d!) workspace, "
          "float scale, bool do_qk_l2norm) -> ()",
          &qwen4_gdn_chunk_prefill);
    m.def("qwen4_gdn_move_intermediate_cache(Tensor(a!) ssm_states, "
          "Tensor intermediate_state_cache, Tensor dst_indices, Tensor src_indices, "
          "Tensor step_indices) -> ()",
          &qwen4_gdn_move_intermediate_cache);
    m.def("qwen4_gdn_conv_state_rollback(Tensor(a!) conv_states, Tensor slot_indices, "
          "Tensor last_steps, int draft_token_num) -> ()",
          &qwen4_gdn_conv_state_rollback);
}
} // namespace native_host
