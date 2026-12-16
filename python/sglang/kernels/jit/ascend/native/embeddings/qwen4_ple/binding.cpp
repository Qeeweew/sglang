#include "torch.h"
#include "launch.h"
#include "jit.h"

namespace native_host {
namespace {

void check_nd_device(const at::Tensor &t, const at::Device &device) {
    TORCH_CHECK_VALUE(t.device() == device && device.type() == c10::DeviceType::PrivateUse1,
                      "expected NPU tensor on ", device);
    const auto format = at_npu::native::get_npu_format(t);
    TORCH_CHECK_VALUE(format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW ||
                          format == ACL_FORMAT_NCDHW,
                      "expected ND storage (format 0, 2, or 30; got ", format, ")");
}

void check_index_1d(const at::Tensor &t, const at::Device &device, int64_t len) {
    TORCH_CHECK_VALUE(t.device() == device && t.is_contiguous() && t.dim() == 1 &&
                          t.size(0) == len &&
                          (t.scalar_type() == at::kLong || t.scalar_type() == at::kInt),
                      "expected contiguous 1D int64/int32 index tensor of len ", len);
}

void qwen4_ple_gather_bf16(const at::Tensor &table, const at::Tensor &ids, const at::Tensor &out,
                           int64_t vocab_start, int64_t vocab_end) {
    TORCH_CHECK_VALUE(ids.device().type() == c10::DeviceType::PrivateUse1 && ids.is_contiguous() &&
                          (ids.scalar_type() == at::kLong || ids.scalar_type() == at::kInt),
                      "ids must be contiguous int64 or int32 NPU tensor");
    TORCH_CHECK_VALUE(table.dim() == 2 && table.size(0) > 0 && table.size(1) > 0 &&
                          table.scalar_type() == at::kBFloat16 && table.is_contiguous(),
                      "table must be contiguous bfloat16 [vocab, dim]");
    TORCH_CHECK_VALUE(table.device().is_cpu() || table.device() == ids.device(),
                      "PLE table belongs to another NPU");
    TORCH_CHECK_VALUE(vocab_end >= vocab_start && (vocab_end - vocab_start) <= table.size(0),
                      "invalid vocab_start/vocab_end range for PLE table");

    auto shape = ids.sizes().vec();
    shape.push_back(table.size(1));
    check(out, at::kBFloat16, ids.device(), shape);
    disjoint({out}, {ids, table});
    if (!ids.numel())
        return;

    const int64_t rows = ids.numel();
    const uint32_t dim = u32(table.size(1));
    const bool id_is_i32 = ids.scalar_type() == at::kInt;
    const uint32_t blocks = u32(core_count(ids.get_device()));

    c10_npu::NPUGuard guard(ids.device());
    auto stream = c10_npu::getCurrentNPUStream(ids.get_device());
    track(ids, stream);
    track(out, stream);
    if (!table.device().is_cpu())
        track(table, stream);

    qwen4_ple_gather_bf16_launch(stream.stream(), blocks, mapped(table), ptr(ids), ptr(out), rows,
                                 dim, id_is_i32, vocab_start, vocab_end);
}

void qwen4_grouped_gemma_rmsnorm(const at::Tensor &x, const at::Tensor &weight,
                                 const at::Tensor &out, int64_t group_size, double eps) {
    check(x, at::kBFloat16, x.device());
    TORCH_CHECK_VALUE(x.dim() == 2, "x must be 2D [M, H]");
    const int64_t rows = x.size(0);
    const int64_t hidden = x.size(1);
    TORCH_CHECK_VALUE(hidden > 0 && group_size > 0 && (hidden % group_size) == 0,
                      "hidden must be a positive multiple of group_size");
    check(weight, at::kBFloat16, x.device(), {hidden});
    check(out, at::kBFloat16, x.device(), {rows, hidden});
    disjoint({out}, {x, weight});
    if (rows == 0)
        return;

    const uint32_t blocks = u32(core_count(x.get_device()));
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(weight, stream);
    track(out, stream);

    qwen4_grouped_gemma_rmsnorm_launch(stream.stream(), blocks, ptr(x), ptr(weight), ptr(out), rows,
                                       u32(hidden), u32(group_size), f32(eps));
}

void qwen4_ple_short_conv(const at::Tensor &conv_input, const at::Tensor &weight,
                          const at::Tensor &out, int64_t dilation) {
    check(conv_input, at::kBFloat16, conv_input.device());
    TORCH_CHECK_VALUE(conv_input.dim() == 3, "conv_input must be 3D [B, C, L_in]");
    const int64_t B = conv_input.size(0);
    const int64_t C = conv_input.size(1);
    const int64_t L_in = conv_input.size(2);
    TORCH_CHECK_VALUE(weight.dim() == 2 || weight.dim() == 3, "weight must be [C, 1, K] or [C, K]");
    const int64_t K = weight.size(weight.dim() - 1);
    TORCH_CHECK_VALUE(weight.size(0) == C && K >= 1 && K <= 8 && dilation >= 1 && dilation <= 8,
                      "invalid short_conv weight/dilation");
    at::Tensor w_flat = weight.dim() == 3 ? weight.reshape({C, K}) : weight;
    check(w_flat, at::kBFloat16, conv_input.device(), {C, K});
    const int64_t state_len = (K - 1) * dilation;
    const int64_t W = L_in - state_len;
    TORCH_CHECK_VALUE(W >= 0, "conv_input too short for kernel_size and dilation");
    if (out.dim() == 2) {
        TORCH_CHECK_VALUE(W == 1, "2D output requires W == 1");
        check(out, at::kBFloat16, conv_input.device(), {B, C});
    } else {
        check(out, at::kBFloat16, conv_input.device(), {B, W, C});
    }
    disjoint({out}, {conv_input, w_flat});
    if (B == 0 || W == 0 || C == 0)
        return;

    const uint32_t blocks = u32(core_count(conv_input.get_device()));
    c10_npu::NPUGuard guard(conv_input.device());
    auto stream = c10_npu::getCurrentNPUStream(conv_input.get_device());
    track(conv_input, stream);
    track(w_flat, stream);
    track(out, stream);

    qwen4_ple_short_conv_launch(stream.stream(), blocks, ptr(conv_input), ptr(w_flat), ptr(out), B,
                                u32(C), W, L_in, u32(K), u32(dilation));
}

void qwen4_ple_short_conv_decode_fused(const at::Tensor &x, const std::optional<at::Tensor> &res,
                                       const at::Tensor &weight, const at::Tensor &conv_state,
                                       const at::Tensor &state_indices,
                                       const std::optional<at::Tensor> &track_indices,
                                       const at::Tensor &out, int64_t dilation, bool apply_silu) {
    check(x, at::kBFloat16, x.device());
    TORCH_CHECK_VALUE(x.dim() == 2, "x must be 2D [B, C]");
    const int64_t B = x.size(0);
    const int64_t C = x.size(1);
    TORCH_CHECK_VALUE(weight.dim() == 2 || weight.dim() == 3, "weight must be [C, 1, K] or [C, K]");
    const int64_t K = weight.size(weight.dim() - 1);
    const int64_t L = (K - 1) * dilation;
    TORCH_CHECK_VALUE(C > 0 && weight.size(0) == C && K >= 1 && K <= 8 && dilation >= 1 &&
                          dilation <= 8 && L >= 0 && L <= 16,
                      "invalid decode_fused short_conv config");
    at::Tensor w_flat = weight.dim() == 3 ? weight.reshape({C, K}) : weight;
    check(w_flat, at::kBFloat16, x.device(), {C, K});
    TORCH_CHECK_VALUE(conv_state.dim() == 3 && conv_state.size(1) == C && conv_state.size(2) == L &&
                          conv_state.is_contiguous() &&
                          (conv_state.scalar_type() == at::kBFloat16 ||
                           conv_state.scalar_type() == at::kFloat),
                      "conv_state must be contiguous BF16/FP32 [Pool, C, L]");
    check_nd_device(conv_state, x.device());
    check_index_1d(state_indices, x.device(), B);
    check(out, at::kBFloat16, x.device(), {B, C});
    if (res)
        check(*res, at::kBFloat16, x.device(), {B, C});
    if (track_indices)
        check_index_1d(*track_indices, x.device(), B);
    disjoint({out}, {x, res, w_flat, conv_state, state_indices, track_indices});
    if (B == 0)
        return;

    const bool state_is_f32 = conv_state.scalar_type() == at::kFloat;
    int64_t flags = 0;
    if (res)
        flags |= 1LL;
    if (track_indices)
        flags |= 2LL;
    if (state_indices.scalar_type() == at::kInt)
        flags |= 4LL;
    if (track_indices && track_indices->scalar_type() == at::kInt)
        flags |= 8LL;

    const uint32_t blocks = u32(core_count(x.get_device()));
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(res, stream);
    track(w_flat, stream);
    track(conv_state, stream);
    track(state_indices, stream);
    track(track_indices, stream);
    track(out, stream);

    qwen4_ple_short_conv_decode_fused_launch(
        stream.stream(), blocks, ptr(x), res ? ptr(*res) : ptr(x), ptr(w_flat), ptr(conv_state),
        ptr(state_indices), track_indices ? ptr(*track_indices) : ptr(state_indices), ptr(out), B,
        u32(C), u32(K), u32(dilation), state_is_f32, apply_silu, flags);
}

void qwen4_ple_short_conv_verify_fused(
    const at::Tensor &x, const at::Tensor &res, const at::Tensor &weight,
    const at::Tensor &conv_state, const at::Tensor &state_indices, const at::Tensor &valid_tokens,
    const std::optional<at::Tensor> &intermediate_cache,
    const std::optional<at::Tensor> &intermediate_state_indices, const at::Tensor &out,
    int64_t width, int64_t dilation) {
    check(x, at::kBFloat16, x.device());
    TORCH_CHECK_VALUE(x.dim() == 2, "x must be 2D [B*W, C]");
    const int64_t total_tokens = x.size(0);
    const int64_t C = x.size(1);
    TORCH_CHECK_VALUE(width >= 1 && width <= 32 && total_tokens == state_indices.numel() * width,
                      "invalid verify width/batch");
    const int64_t B = state_indices.numel();
    check(res, at::kBFloat16, x.device(), {total_tokens, C});
    check(out, at::kBFloat16, x.device(), {total_tokens, C});
    check(valid_tokens, at::kBool, x.device(), {total_tokens});
    check_index_1d(state_indices, x.device(), B);

    TORCH_CHECK_VALUE(weight.dim() == 2 || weight.dim() == 3, "weight must be [C, 1, K] or [C, K]");
    const int64_t K = weight.size(weight.dim() - 1);
    const int64_t L = (K - 1) * dilation;
    TORCH_CHECK_VALUE(C > 0 && weight.size(0) == C && K >= 1 && K <= 8 && dilation >= 1 &&
                          dilation <= 8 && L >= 0 && L <= 16,
                      "invalid verify_fused short_conv config");
    at::Tensor w_flat = weight.dim() == 3 ? weight.reshape({C, K}) : weight;
    check(w_flat, at::kBFloat16, x.device(), {C, K});

    check_nd_device(conv_state, x.device());
    TORCH_CHECK_VALUE(conv_state.dim() == 3 && conv_state.size(1) == C && conv_state.size(2) == L &&
                          (conv_state.scalar_type() == at::kBFloat16 ||
                           conv_state.scalar_type() == at::kFloat) &&
                          (L == 0 || (conv_state.stride(2) == 1 && conv_state.stride(1) == L)),
                      "conv_state must have contiguous [C, L] inner layout and BF16/FP32 dtype");
    const int64_t state_stride0 = conv_state.stride(0);

    bool inter_is_f32 = false;
    int64_t cache_stride0 = 0;
    int64_t cache_stride1 = 0;
    if (intermediate_cache) {
        check_nd_device(*intermediate_cache, x.device());
        TORCH_CHECK_VALUE(
            intermediate_cache->dim() == 4 && intermediate_cache->size(0) >= B &&
                intermediate_cache->size(1) >= width && intermediate_cache->size(2) == C &&
                intermediate_cache->size(3) == L &&
                (intermediate_cache->scalar_type() == at::kBFloat16 ||
                 intermediate_cache->scalar_type() == at::kFloat) &&
                (L == 0 ||
                 (intermediate_cache->stride(3) == 1 && intermediate_cache->stride(2) == L)),
            "intermediate_cache must have contiguous [C, L] inner layout and BF16/FP32 dtype");
        inter_is_f32 = intermediate_cache->scalar_type() == at::kFloat;
        cache_stride0 = intermediate_cache->stride(0);
        cache_stride1 = intermediate_cache->stride(1);
    }
    if (intermediate_state_indices) {
        check_index_1d(*intermediate_state_indices, x.device(), B);
    }
    disjoint({out, intermediate_cache}, {x, res, w_flat, conv_state, state_indices, valid_tokens,
                                         intermediate_state_indices});
    if (B == 0)
        return;

    const bool state_is_f32 = conv_state.scalar_type() == at::kFloat;
    int64_t flags = 0;
    if (intermediate_cache)
        flags |= 1LL;
    if (intermediate_state_indices)
        flags |= 2LL;
    if (state_indices.scalar_type() == at::kInt)
        flags |= 4LL;
    if (intermediate_state_indices && intermediate_state_indices->scalar_type() == at::kInt)
        flags |= 8LL;

    const uint32_t blocks = u32(core_count(x.get_device()));
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(res, stream);
    track(w_flat, stream);
    track(conv_state, stream);
    track(state_indices, stream);
    track(valid_tokens, stream);
    track(intermediate_cache, stream);
    track(intermediate_state_indices, stream);
    track(out, stream);

    qwen4_ple_short_conv_verify_fused_launch(
        stream.stream(), blocks, ptr(x), ptr(res), ptr(w_flat), ptr(conv_state), ptr(state_indices),
        ptr(valid_tokens), intermediate_cache ? ptr(*intermediate_cache) : ptr(x),
        intermediate_state_indices ? ptr(*intermediate_state_indices) : ptr(state_indices),
        ptr(out), B, width, u32(C), u32(K), u32(dilation), state_is_f32, inter_is_f32,
        state_stride0, cache_stride0, cache_stride1, flags);
}

void qwen4_ple_short_conv_state(const at::Tensor &state, const at::Tensor &state_indices,
                                const at::Tensor &x, const at::Tensor &conv_input) {
    TORCH_CHECK_VALUE(state.dim() == 3 && state.is_contiguous() &&
                          (state.scalar_type() == at::kBFloat16 ||
                           state.scalar_type() == at::kHalf),
                      "state must be contiguous BF16/FP16 [Pool, C, L]");
    check_nd_device(state, state.device());
    const int64_t C = state.size(1);
    const int64_t L = state.size(2);
    TORCH_CHECK_VALUE(C > 0 && L >= 1 && L <= 16, "invalid short_conv_state shape");
    check(x, state.scalar_type(), state.device());
    TORCH_CHECK_VALUE(x.dim() == 2 && x.size(1) == C, "x must be [B, C]");
    const int64_t B = x.size(0);
    check(state_indices, at::kLong, state.device(), {B});
    check(conv_input, state.scalar_type(), state.device(), {B, C, L + 1});
    disjoint({conv_input}, {state, state_indices, x});
    if (B == 0)
        return;

    const uint32_t blocks = u32(core_count(state.get_device()));
    c10_npu::NPUGuard guard(state.device());
    auto stream = c10_npu::getCurrentNPUStream(state.get_device());
    track(state, stream);
    track(state_indices, stream);
    track(x, stream);
    track(conv_input, stream);

    qwen4_ple_short_conv_state_launch(stream.stream(), blocks, ptr(state), ptr(state_indices),
                                      ptr(x), ptr(conv_input), B, u32(C), u32(L));
}

void qwen4_ple_short_conv_varlen_fused(
    const at::Tensor &x, const std::optional<at::Tensor> &res, const at::Tensor &weight,
    const at::Tensor &conv_state, const at::Tensor &state_indices,
    const at::Tensor &query_start_loc, const std::optional<at::Tensor> &valid_tokens,
    const std::optional<at::Tensor> &track_indices, const std::optional<at::Tensor> &track_offsets,
    const at::Tensor &out, int64_t dilation, bool apply_silu) {
    check(x, at::kBFloat16, x.device());
    TORCH_CHECK_VALUE(x.dim() == 2, "x must be 2D [M, C]");
    const int64_t M = x.size(0);
    const int64_t C = x.size(1);
    const int64_t R = state_indices.size(0);
    check_index_1d(state_indices, x.device(), R);
    check_index_1d(query_start_loc, x.device(), R + 1);
    TORCH_CHECK_VALUE(weight.dim() == 2 || weight.dim() == 3, "weight must be [C, 1, K] or [C, K]");
    const int64_t K = weight.size(weight.dim() - 1);
    const int64_t L = (K - 1) * dilation;
    TORCH_CHECK_VALUE(C > 0 && weight.size(0) == C && K >= 1 && K <= 8 && dilation >= 1 &&
                          dilation <= 8 && L >= 0 && L <= 16,
                      "invalid varlen short_conv config");
    at::Tensor w_flat = weight.dim() == 3 ? weight.reshape({C, K}) : weight;
    check(w_flat, at::kBFloat16, x.device(), {C, K});
    TORCH_CHECK_VALUE(conv_state.dim() == 3 && conv_state.size(1) == C && conv_state.size(2) == L &&
                          conv_state.is_contiguous() &&
                          (conv_state.scalar_type() == at::kBFloat16 ||
                           conv_state.scalar_type() == at::kFloat),
                      "conv_state must be contiguous BF16/FP32 [Pool, C, L]");
    check_nd_device(conv_state, x.device());
    check(out, at::kBFloat16, x.device(), {M, C});
    if (res)
        check(*res, at::kBFloat16, x.device(), {M, C});
    if (valid_tokens)
        check(*valid_tokens, at::kBool, x.device(), {M});
    TORCH_CHECK_VALUE(bool(track_indices) == bool(track_offsets),
                      "track_indices and track_offsets must both be provided or omitted");
    if (track_indices) {
        check_index_1d(*track_indices, x.device(), R);
        check_index_1d(*track_offsets, x.device(), R);
    }
    disjoint({out}, {x, res, w_flat, conv_state, state_indices, query_start_loc, valid_tokens,
                     track_indices, track_offsets});
    if (M == 0 || R == 0)
        return;

    const bool state_is_f32 = conv_state.scalar_type() == at::kFloat;
    int64_t flags = 0;
    if (res)
        flags |= 1LL;
    if (valid_tokens)
        flags |= 2LL;
    if (track_indices)
        flags |= 4LL;
    if (state_indices.scalar_type() == at::kInt)
        flags |= 8LL;
    if (query_start_loc.scalar_type() == at::kInt)
        flags |= 16LL;
    if (track_indices && track_indices->scalar_type() == at::kInt)
        flags |= 32LL;
    if (track_offsets && track_offsets->scalar_type() == at::kInt)
        flags |= 64LL;

    const uint32_t blocks = u32(core_count(x.get_device()));
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(res, stream);
    track(w_flat, stream);
    track(conv_state, stream);
    track(state_indices, stream);
    track(query_start_loc, stream);
    track(valid_tokens, stream);
    track(track_indices, stream);
    track(track_offsets, stream);
    track(out, stream);

    qwen4_ple_short_conv_varlen_fused_launch(
        stream.stream(), blocks, ptr(x), res ? ptr(*res) : ptr(x), ptr(w_flat), ptr(conv_state),
        ptr(state_indices), ptr(query_start_loc), valid_tokens ? ptr(*valid_tokens) : ptr(x),
        track_indices ? ptr(*track_indices) : ptr(state_indices),
        track_offsets ? ptr(*track_offsets) : ptr(state_indices), ptr(out), R, u32(C), u32(K),
        u32(dilation), state_is_f32, apply_silu, flags);
}

void qwen4_ple_gate_reduce(const at::Tensor &key, const at::Tensor &query, const at::Tensor &value,
                           const at::Tensor &out) {
    check(key, at::kBFloat16, key.device());
    TORCH_CHECK_VALUE(key.dim() == 3 && key.size(1) > 0 && key.size(2) > 0,
                      "key must be 3D [M, HC, D]");
    const int64_t M = key.size(0);
    const int64_t HC = key.size(1);
    const int64_t D = key.size(2);
    check(query, at::kBFloat16, key.device(), {M, HC, D});
    check(value, at::kBFloat16, key.device(), {M, D});
    check(out, at::kBFloat16, key.device(), {M, HC, D});
    disjoint({out}, {key, query, value});
    if (M == 0)
        return;

    const float inv_sqrt_d = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
    const uint32_t blocks = u32(core_count(key.get_device()));
    c10_npu::NPUGuard guard(key.device());
    auto stream = c10_npu::getCurrentNPUStream(key.get_device());
    track(key, stream);
    track(query, stream);
    track(value, stream);
    track(out, stream);

    qwen4_ple_gate_reduce_launch(stream.stream(), blocks, ptr(key), ptr(query), ptr(value),
                                 ptr(out), M, HC, u32(D), inv_sqrt_d);
}

void qwen4_ple_gate_value(const at::Tensor &gate, const at::Tensor &value, const at::Tensor &out) {
    check(gate, at::kBFloat16, gate.device());
    TORCH_CHECK_VALUE(gate.dim() == 3 && gate.size(1) > 0 && gate.size(2) == 1,
                      "gate must be 3D [M, HC, 1]");
    const int64_t M = gate.size(0);
    const int64_t HC = gate.size(1);
    check(value, at::kBFloat16, gate.device());
    TORCH_CHECK_VALUE(value.dim() == 2 && value.size(0) == M && value.size(1) > 0,
                      "value must be 2D [M, D]");
    const int64_t D = value.size(1);
    check(out, at::kBFloat16, gate.device(), {M, HC, D});
    disjoint({out}, {gate, value});
    if (M == 0)
        return;

    const uint32_t blocks = u32(core_count(gate.get_device()));
    c10_npu::NPUGuard guard(gate.device());
    auto stream = c10_npu::getCurrentNPUStream(gate.get_device());
    track(gate, stream);
    track(value, stream);
    track(out, stream);

    qwen4_ple_gate_value_launch(stream.stream(), blocks, ptr(gate), ptr(value), ptr(out), M, HC,
                                u32(D));
}

void qwen4_sigmoid_mul(const at::Tensor &attn_output, const at::Tensor &gate, const at::Tensor &out,
                       int64_t num_tokens, int64_t num_heads, int64_t head_dim,
                       int64_t gate_stride_row, int64_t gate_stride_head, bool round_sigmoid) {
    TORCH_CHECK_VALUE(attn_output.scalar_type() == at::kBFloat16 ||
                          attn_output.scalar_type() == at::kHalf,
                      "qwen4_sigmoid_mul supports BF16 and FP16");
    check(attn_output, attn_output.scalar_type(), attn_output.device());
    check(out, attn_output.scalar_type(), attn_output.device(), attn_output.sizes());
    check_nd_device(gate, attn_output.device());
    TORCH_CHECK_VALUE(gate.scalar_type() == attn_output.scalar_type(),
                      "gate dtype must match attn_output");
    TORCH_CHECK_VALUE(num_tokens >= 0 && num_heads >= 1 && head_dim >= 1 &&
                          attn_output.numel() == num_tokens * num_heads * head_dim,
                      "invalid sigmoid_mul dimensions");
    if (out.data_ptr() != attn_output.data_ptr()) {
        disjoint({out}, {attn_output, gate});
    }
    if (num_tokens == 0)
        return;

    const int64_t hidden = num_heads * head_dim;
    uint32_t layout_mode = 0u;
    if (gate_stride_head == head_dim && gate_stride_row == hidden) {
        layout_mode = 0u;
    } else if (gate_stride_head == head_dim) {
        layout_mode = 1u;
    } else {
        layout_mode = 2u;
    }

    const bool is_fp16 = attn_output.scalar_type() == at::kHalf;
    const uint32_t blocks = u32(core_count(attn_output.get_device()));
    c10_npu::NPUGuard guard(attn_output.device());
    auto stream = c10_npu::getCurrentNPUStream(attn_output.get_device());
    track(attn_output, stream);
    track(gate, stream);
    track(out, stream);

    qwen4_sigmoid_mul_launch(stream.stream(), blocks, ptr(attn_output), ptr(gate), ptr(out),
                             num_tokens, num_heads, head_dim, gate_stride_row, gate_stride_head,
                             is_fp16, round_sigmoid, layout_mode);
}

at::Tensor qwen4_shared_gate_linear(const at::Tensor &input, const at::Tensor &weight) {
    TORCH_CHECK_VALUE(input.dim() == 2, "shared gate activation must be a matrix");
    const auto rows = input.size(0), k = input.size(1);
    TORCH_CHECK_VALUE(rows <= 16 && k > 0 && k <= 2048 && k % 16 == 0,
                      "unsupported shared gate projection geometry");
    check(input, at::kBFloat16, input.device());
    check(weight, at::kBFloat16, input.device(), {1, k});
    c10_npu::NPUGuard guard(input.device());
    auto out = at::empty({rows, 1}, input.options());
    if (rows == 0)
        return out;
    auto stream = c10_npu::getCurrentNPUStream(input.get_device());
    track(input, stream);
    track(weight, stream);
    qwen4_shared_gate_linear_launch(stream.stream(), ptr(input), ptr(weight), ptr(out), u32(rows),
                                    u32(k));
    return out;
}

at::Tensor qwen4_shared_expert_gate(const at::Tensor &x, const at::Tensor &gate) {
    TORCH_CHECK_VALUE(x.dim() == 2, "shared expert output must be [rows, hidden]");
    check(x, at::kBFloat16, x.device());
    check(gate, at::kBFloat16, x.device(), {x.size(0), 1});
    c10_npu::NPUGuard guard(x.device());
    auto out = at::empty(x.sizes(), x.options());
    if (!x.numel()) return out;

    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(gate, stream);
    qwen4_shared_expert_gate_launch(stream.stream(), u32(core_count(x.get_device())),
                                    ptr(x), ptr(gate), ptr(out), x.size(0), x.size(1));
    return out;
}

void qwen4_sigmoid_gate_mul_broadcast(const at::Tensor &x, const at::Tensor &gate,
                                      const at::Tensor &out) {
    TORCH_CHECK_VALUE(x.dim() == 2 && (x.scalar_type() == at::kBFloat16 ||
                                       x.scalar_type() == at::kHalf),
                      "x must be 2D BF16/FP16 [N, D]");
    check(x, x.scalar_type(), x.device());
    const int64_t N = x.size(0);
    const int64_t D = x.size(1);
    check(out, x.scalar_type(), x.device(), {N, D});
    check_nd_device(gate, x.device());
    TORCH_CHECK_VALUE(gate.is_contiguous() && gate.numel() == N &&
                          (gate.scalar_type() == at::kBFloat16 ||
                           gate.scalar_type() == at::kHalf || gate.scalar_type() == at::kFloat),
                      "gate must be contiguous BF16/FP16/FP32 with N elements");
    disjoint({out}, {x, gate});
    if (N == 0 || D == 0)
        return;

    const bool is_fp16 = x.scalar_type() == at::kHalf;
    uint32_t gate_dtype = 0u;
    if (gate.scalar_type() == at::kHalf)
        gate_dtype = 1u;
    else if (gate.scalar_type() == at::kFloat)
        gate_dtype = 2u;

    const uint32_t blocks = u32(core_count(x.get_device()));
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(gate, stream);
    track(out, stream);

    qwen4_sigmoid_gate_mul_broadcast_launch(stream.stream(), blocks, ptr(x), ptr(gate), ptr(out), N,
                                            D, is_fp16, gate_dtype);
}

} // namespace

TORCH_LIBRARY_FRAGMENT(sglang_ascend, m) {
    m.def("qwen4_ple_gather_bf16(Tensor table, Tensor ids, Tensor(a!) out, int vocab_start, int "
          "vocab_end) -> ()",
          &qwen4_ple_gather_bf16);
    m.def("prepare_qwen4_ple_gather_bf16(Tensor table, Tensor ids, Tensor out, int vocab_start, "
          "int vocab_end) -> ()",
          [](const at::Tensor &table, const at::Tensor &ids, const at::Tensor &out,
             int64_t vocab_start, int64_t vocab_end) {
              native_jit::PrepareOnlyScope prepare;
              qwen4_ple_gather_bf16(table, ids, out, vocab_start, vocab_end);
          });
    m.def("qwen4_grouped_gemma_rmsnorm(Tensor x, Tensor weight, Tensor(a!) out, int group_size, "
          "float eps) -> ()",
          &qwen4_grouped_gemma_rmsnorm);
    m.def("qwen4_ple_short_conv(Tensor conv_input, Tensor weight, Tensor(a!) out, int dilation) -> "
          "()",
          &qwen4_ple_short_conv);
    m.def("qwen4_ple_short_conv_decode_fused(Tensor x, Tensor? res, Tensor weight, Tensor(b!) "
          "conv_state, Tensor state_indices, Tensor? track_indices, Tensor(a!) out, int dilation, "
          "bool apply_silu) -> ()",
          &qwen4_ple_short_conv_decode_fused);
    m.def("qwen4_ple_short_conv_verify_fused(Tensor x, Tensor res, Tensor weight, Tensor "
          "conv_state, Tensor state_indices, Tensor valid_tokens, Tensor(b!)? intermediate_cache, "
          "Tensor? intermediate_state_indices, Tensor(a!) out, int width, int dilation) -> ()",
          &qwen4_ple_short_conv_verify_fused);
    m.def("qwen4_ple_short_conv_state(Tensor(b!) state, Tensor state_indices, Tensor x, "
          "Tensor(a!) conv_input) -> ()",
          &qwen4_ple_short_conv_state);
    m.def("qwen4_ple_short_conv_varlen_fused(Tensor x, Tensor? res, Tensor weight, Tensor(b!) "
          "conv_state, Tensor state_indices, Tensor query_start_loc, Tensor? valid_tokens, "
          "Tensor? track_indices, Tensor? track_offsets, Tensor(a!) out, int dilation, "
          "bool apply_silu) -> ()",
          &qwen4_ple_short_conv_varlen_fused);
    m.def("qwen4_ple_gate_reduce(Tensor key, Tensor query, Tensor value, Tensor(a!) out) -> ()",
          &qwen4_ple_gate_reduce);
    m.def("qwen4_ple_gate_value(Tensor gate, Tensor value, Tensor(a!) out) -> ()",
          &qwen4_ple_gate_value);
    m.def("qwen4_sigmoid_mul(Tensor attn_output, Tensor gate, Tensor(a!) out, int num_tokens, "
          "int num_heads, int head_dim, int gate_stride_row, int gate_stride_head, "
          "bool round_sigmoid) -> ()",
          &qwen4_sigmoid_mul);
    m.def("qwen4_shared_gate_linear(Tensor input, Tensor weight) -> Tensor",
          &qwen4_shared_gate_linear);
    m.def("qwen4_shared_expert_gate(Tensor x, Tensor gate) -> Tensor",
          &qwen4_shared_expert_gate);
    m.def("qwen4_sigmoid_gate_mul_broadcast(Tensor x, Tensor gate, Tensor(a!) out) -> ()",
          &qwen4_sigmoid_gate_mul_broadcast);
}
} // namespace native_host
