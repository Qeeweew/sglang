#include "launch.h"
#include "fused_layout.h"
#include "actual_entry.h"
#include "torch.h"

namespace {
native_jit::Kernel &gather_entry(uint32_t dim, bool id_is_i32, uint32_t workers) {
    static thread_local native_jit::ActualEntries<3> entries;
    const native_jit::ActualEntries<3>::Key key{dim, uint64_t(id_is_i32), workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_ple_gather_" + std::to_string(dim) + "_" +
                          std::to_string(int(id_is_i32)) + "_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_PLE_DIM=" + std::to_string(dim),
                                       "-DQWEN4_PLE_ID_I32=" + std::to_string(id_is_i32 ? 1 : 0),
                                       "-DQWEN4_PLE_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_ple/gather.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &norm_entry(uint32_t hidden, uint32_t group_size, uint32_t workers) {
    static thread_local native_jit::ActualEntries<3> entries;
    const native_jit::ActualEntries<3>::Key key{hidden, group_size, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_grouped_norm_" + std::to_string(hidden) + "_" +
                          std::to_string(group_size) + "_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_NORM_H=" + std::to_string(hidden),
                                       "-DQWEN4_NORM_GROUP=" + std::to_string(group_size),
                                       "-DQWEN4_NORM_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_ple/grouped_norm.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &conv_entry(uint32_t channels, uint32_t kernel_size, uint32_t dilation,
                               uint32_t conv_mode, uint32_t workers) {
    static thread_local native_jit::ActualEntries<5> entries;
    const native_jit::ActualEntries<5>::Key key{channels, kernel_size, dilation, conv_mode,
                                                workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_short_conv_" + std::to_string(channels) + "_" +
                          std::to_string(kernel_size) + "_" + std::to_string(dilation) + "_m" +
                          std::to_string(conv_mode) + "_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_CONV_C=" + std::to_string(channels),
                                       "-DQWEN4_CONV_K=" + std::to_string(kernel_size),
                                       "-DQWEN4_CONV_D=" + std::to_string(dilation),
                                       "-DQWEN4_CONV_MODE=" + std::to_string(conv_mode),
                                       "-DQWEN4_CONV_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_ple/short_conv.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &conv_decode_fused_entry(uint32_t channels, uint32_t kernel_size,
                                            uint32_t dilation, bool state_is_f32, bool apply_silu,
                                            uint32_t workers) {
    static thread_local native_jit::ActualEntries<6> entries;
    const native_jit::ActualEntries<6>::Key key{channels, kernel_size, dilation,
                                                uint64_t(state_is_f32), uint64_t(apply_silu),
                                                workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_sc_dec_" + std::to_string(channels) + "_k" +
                          std::to_string(kernel_size) + "_d" + std::to_string(dilation) + "_sf" +
                          std::to_string(int(state_is_f32)) + "_si" +
                          std::to_string(int(apply_silu)) + "_" + std::to_string(workers);
        std::vector<std::string> flags{
            "--cce-auto-sync=off",
            "-DQWEN4_SCF_MODE=0",
            "-DQWEN4_SCF_C=" + std::to_string(channels),
            "-DQWEN4_SCF_K=" + std::to_string(kernel_size),
            "-DQWEN4_SCF_D=" + std::to_string(dilation),
            "-DQWEN4_SCF_STATE_F32=" + std::to_string(state_is_f32 ? 1 : 0),
            "-DQWEN4_SCF_SILU=" + std::to_string(apply_silu ? 1 : 0),
            "-DQWEN4_SCF_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_ple/short_conv_fused.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &conv_verify_fused_entry(uint32_t channels, uint32_t kernel_size,
                                            uint32_t dilation, uint32_t slot_w, bool state_is_f32,
                                            bool inter_is_f32, uint32_t workers) {
    static thread_local native_jit::ActualEntries<7> entries;
    const native_jit::ActualEntries<7>::Key key{channels,
                                                kernel_size,
                                                dilation,
                                                slot_w,
                                                uint64_t(state_is_f32),
                                                uint64_t(inter_is_f32),
                                                workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_sc_ver_" + std::to_string(channels) + "_k" +
                          std::to_string(kernel_size) + "_d" + std::to_string(dilation) + "_w" +
                          std::to_string(slot_w) + "_sf" + std::to_string(int(state_is_f32)) +
                          "_if" + std::to_string(int(inter_is_f32)) + "_" +
                          std::to_string(workers);
        std::vector<std::string> flags{
            "--cce-auto-sync=off",
            "-DQWEN4_SCF_MODE=1",
            "-DQWEN4_SCF_C=" + std::to_string(channels),
            "-DQWEN4_SCF_K=" + std::to_string(kernel_size),
            "-DQWEN4_SCF_D=" + std::to_string(dilation),
            "-DQWEN4_SCF_SLOT_W=" + std::to_string(slot_w),
            "-DQWEN4_SCF_STATE_F32=" + std::to_string(state_is_f32 ? 1 : 0),
            "-DQWEN4_SCF_INTER_F32=" + std::to_string(inter_is_f32 ? 1 : 0),
            "-DQWEN4_SCF_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_ple/short_conv_verify.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &conv_state_entry(uint32_t channels, uint32_t state_len, uint32_t workers) {
    static thread_local native_jit::ActualEntries<3> entries;
    const native_jit::ActualEntries<3>::Key key{channels, state_len, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_sc_state_" + std::to_string(channels) + "_l" +
                          std::to_string(state_len) + "_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_SCF_MODE=2",
                                       "-DQWEN4_SCF_C=" + std::to_string(channels),
                                       "-DQWEN4_SCF_L=" + std::to_string(state_len),
                                       "-DQWEN4_SCF_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_ple/short_conv_fused.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &conv_varlen_fused_entry(uint32_t channels, uint32_t kernel_size,
                                            uint32_t dilation, bool state_is_f32, bool apply_silu,
                                            uint32_t workers) {
    static thread_local native_jit::ActualEntries<6> entries;
    const native_jit::ActualEntries<6>::Key key{channels, kernel_size, dilation,
                                                uint64_t(state_is_f32), uint64_t(apply_silu),
                                                workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_sc_var_" + std::to_string(channels) + "_k" +
                          std::to_string(kernel_size) + "_d" + std::to_string(dilation) + "_sf" +
                          std::to_string(int(state_is_f32)) + "_si" +
                          std::to_string(int(apply_silu)) + "_" + std::to_string(workers);
        std::vector<std::string> flags{
            "--cce-auto-sync=off",
            "-DQWEN4_SCV_C=" + std::to_string(channels),
            "-DQWEN4_SCV_K=" + std::to_string(kernel_size),
            "-DQWEN4_SCV_D=" + std::to_string(dilation),
            "-DQWEN4_SCV_STATE_F32=" + std::to_string(state_is_f32 ? 1 : 0),
            "-DQWEN4_SCV_SILU=" + std::to_string(apply_silu ? 1 : 0),
            "-DQWEN4_SCV_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_ple/short_conv_varlen.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &ple_gate_entry(uint32_t mode, uint32_t hidden_size, uint32_t workers) {
    static thread_local native_jit::ActualEntries<3> entries;
    const native_jit::ActualEntries<3>::Key key{mode, hidden_size, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_ple_gate_m" + std::to_string(mode) + "_d" +
                          std::to_string(hidden_size) + "_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_GATE_MODE=" + std::to_string(mode),
                                       "-DQWEN4_GATE_D=" + std::to_string(hidden_size),
                                       "-DQWEN4_GATE_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_ple/gate_ops.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &sigmoid_mul_entry(bool is_fp16, bool round_sigmoid, uint32_t layout_mode,
                                      uint32_t workers) {
    static thread_local native_jit::ActualEntries<4> entries;
    const native_jit::ActualEntries<4>::Key key{uint64_t(is_fp16), uint64_t(round_sigmoid),
                                                layout_mode, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_sigmul_f" + std::to_string(int(is_fp16)) + "_r" +
                          std::to_string(int(round_sigmoid)) + "_l" + std::to_string(layout_mode) +
                          "_" + std::to_string(workers);
        std::vector<std::string> flags{
            "--cce-auto-sync=off",
            "-DQWEN4_GATE_MODE=2",
            "-DQWEN4_SM_FP16=" + std::to_string(is_fp16 ? 1 : 0),
            "-DQWEN4_SM_ROUND=" + std::to_string(round_sigmoid ? 1 : 0),
            "-DQWEN4_SM_LAYOUT=" + std::to_string(layout_mode),
            "-DQWEN4_GATE_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_ple/sigmoid_mul.asc",
                                                    std::move(flags), workers);
    });
}

native_jit::Kernel &sigmoid_bcast_entry(bool is_fp16, uint32_t gate_dtype, uint32_t workers) {
    static thread_local native_jit::ActualEntries<3> entries;
    const native_jit::ActualEntries<3>::Key key{uint64_t(is_fp16), gate_dtype, workers};
    return entries.get(key, [&] {
        std::string tag = "qwen4_sigbcast_f" + std::to_string(int(is_fp16)) + "_g" +
                          std::to_string(gate_dtype) + "_" + std::to_string(workers);
        std::vector<std::string> flags{"--cce-auto-sync=off",
                                       "-DQWEN4_GATE_MODE=3",
                                       "-DQWEN4_SM_FP16=" + std::to_string(is_fp16 ? 1 : 0),
                                       "-DQWEN4_SM_GATE_DTYPE=" + std::to_string(gate_dtype),
                                       "-DQWEN4_GATE_WORKERS=" + std::to_string(workers)};
        return std::make_unique<native_jit::Kernel>(tag.c_str(), "qwen4_ple/sigmoid_mul.asc",
                                                    std::move(flags), workers);
    });
}
} // namespace

extern "C" void qwen4_ple_gather_bf16_launch(void *stream, uint32_t blocks, uint8_t *table,
                                             uint8_t *ids, uint8_t *out, int64_t rows, uint32_t dim,
                                             bool id_is_i32, int64_t vocab_start,
                                             int64_t vocab_end) {
    const uint32_t row_bytes = qwen4_ple::align_up(dim * 2u, qwen4_ple::kDmaBlockBytes);
    const uint32_t max_batch_ub = qwen4_ple::kUbBankBytes / row_bytes;
    const uint32_t max_batch =
        max_batch_ub >= 32u ? 32u : (max_batch_ub >= 1u ? max_batch_ub : 1u);
    const uint64_t target_chunks = uint64_t(blocks) * 2u;
    const uint64_t raw_batch = (uint64_t(rows) + target_chunks - 1u) / target_chunks;
    const uint32_t batch_rows =
        uint32_t(raw_batch < 1u ? 1u : (raw_batch > max_batch ? max_batch : raw_batch));
    const uint64_t chunks = (uint64_t(rows) + batch_rows - 1u) / batch_rows;
    gather_entry(dim, id_is_i32, blocks)
        .launch_persistent(stream, chunks, table, ids, out, rows, int64_t(batch_rows), vocab_start,
                           vocab_end);
}

extern "C" void qwen4_grouped_gemma_rmsnorm_launch(void *stream, uint32_t blocks, uint8_t *x,
                                                   uint8_t *weight, uint8_t *out, int64_t rows,
                                                   uint32_t hidden, uint32_t group_size,
                                                   float eps) {
    const uint64_t jobs = uint64_t(rows) * uint64_t(hidden / group_size);
    norm_entry(hidden, group_size, blocks)
        .launch_persistent(stream, jobs, x, weight, out, rows, eps);
}

extern "C" void qwen4_ple_short_conv_launch(void *stream, uint32_t blocks, uint8_t *x,
                                            uint8_t *weight, uint8_t *out, int64_t batch,
                                            uint32_t channels, int64_t out_width, int64_t in_len,
                                            uint32_t kernel_size, uint32_t dilation) {
    const uint32_t conv_mode = (out_width > int64_t(qwen4_ple::kShortConvMaxDecodeW)) ? 1u : 0u;
    uint64_t jobs = 0;
    if (conv_mode == 1u) {
        const uint64_t c_tiles =
            (uint64_t(channels) + qwen4_ple::kShortConvPrefillTileC - 1u) /
            qwen4_ple::kShortConvPrefillTileC;
        const uint64_t w_tiles =
            (uint64_t(out_width) + qwen4_ple::kShortConvPrefillTileW - 1u) /
            qwen4_ple::kShortConvPrefillTileW;
        jobs = uint64_t(batch) * c_tiles * w_tiles;
    } else {
        const uint32_t tile_c = qwen4_ple::short_conv_decode_tile_c(kernel_size, dilation);
        const uint64_t c_tiles = (uint64_t(channels) + tile_c - 1u) / tile_c;
        jobs = uint64_t(batch) * c_tiles;
    }
    conv_entry(channels, kernel_size, dilation, conv_mode, blocks)
        .launch_persistent(stream, jobs, x, weight, out, batch, out_width, in_len);
}

extern "C" void qwen4_ple_short_conv_decode_fused_launch(
    void *stream, uint32_t blocks, uint8_t *x, uint8_t *res, uint8_t *weight, uint8_t *state,
    uint8_t *state_idx, uint8_t *track_idx, uint8_t *out, int64_t batch, uint32_t channels,
    uint32_t kernel_size, uint32_t dilation, bool state_is_f32, bool apply_silu, int64_t flags) {
    const uint32_t state_len = (kernel_size - 1u) * dilation;
    const uint32_t tile_c = (state_is_f32 && state_len > 8u) ? 128u : 256u;
    const uint64_t c_tiles = (uint64_t(channels) + tile_c - 1u) / tile_c;
    const uint64_t jobs = uint64_t(batch) * c_tiles;
    conv_decode_fused_entry(channels, kernel_size, dilation, state_is_f32, apply_silu, blocks)
        .launch_persistent(stream, jobs, x, res, weight, state, state_idx, track_idx, out, batch,
                           flags);
}

extern "C" void qwen4_ple_short_conv_verify_fused_launch(
    void *stream, uint32_t blocks, uint8_t *x, uint8_t *res, uint8_t *weight, uint8_t *state,
    uint8_t *state_idx, uint8_t *valid, uint8_t *inter, uint8_t *inter_idx, uint8_t *out,
    int64_t batch, int64_t width, uint32_t channels, uint32_t kernel_size, uint32_t dilation,
    bool state_is_f32, bool inter_is_f32, int64_t state_stride0, int64_t cache_stride0,
    int64_t cache_stride1, int64_t flags) {
    const uint32_t state_len = (kernel_size - 1u) * dilation;
    const uint32_t slot_w = (width <= 4) ? 4u : 8u;
    const bool win_is_f32 = state_is_f32 || inter_is_f32;
    const uint32_t tile_c = (win_is_f32 || state_len > 12u || slot_w > 4u) ? 128u : 256u;
    const uint64_t c_tiles = (uint64_t(channels) + tile_c - 1u) / tile_c;
    const uint64_t jobs = uint64_t(batch) * c_tiles;
    conv_verify_fused_entry(channels, kernel_size, dilation, slot_w, state_is_f32, inter_is_f32,
                            blocks)
        .launch_persistent(stream, jobs, x, res, weight, state, state_idx, valid, inter, inter_idx,
                           out, batch, width, state_stride0, cache_stride0, cache_stride1, flags);
}

extern "C" void qwen4_ple_short_conv_state_launch(void *stream, uint32_t blocks, uint8_t *state,
                                                  uint8_t *state_idx, uint8_t *x, uint8_t *conv_in,
                                                  int64_t batch, uint32_t channels,
                                                  uint32_t state_len) {
    const uint64_t c_tiles = (uint64_t(channels) + 255u) / 256u;
    const uint64_t jobs = uint64_t(batch) * c_tiles;
    conv_state_entry(channels, state_len, blocks)
        .launch_persistent(stream, jobs, state, state_idx, x, conv_in, batch);
}

extern "C" void qwen4_ple_short_conv_varlen_fused_launch(
    void *stream, uint32_t blocks, uint8_t *x, uint8_t *res, uint8_t *weight, uint8_t *state,
    uint8_t *state_idx, uint8_t *qsl, uint8_t *valid, uint8_t *track_idx, uint8_t *track_off,
    uint8_t *out, int64_t num_reqs, uint32_t channels, uint32_t kernel_size, uint32_t dilation,
    bool state_is_f32, bool apply_silu, int64_t flags) {
    const uint32_t state_len = (kernel_size - 1u) * dilation;
    const uint32_t tile_c = (state_is_f32 && state_len > 8u) ? 128u : 256u;
    const uint64_t c_tiles = (uint64_t(channels) + tile_c - 1u) / tile_c;
    const uint64_t jobs = uint64_t(num_reqs) * c_tiles;
    conv_varlen_fused_entry(channels, kernel_size, dilation, state_is_f32, apply_silu, blocks)
        .launch_persistent(stream, jobs, x, res, weight, state, state_idx, qsl, valid, track_idx,
                           track_off, out, num_reqs, flags);
}

extern "C" void qwen4_ple_gate_reduce_launch(void *stream, uint32_t blocks, uint8_t *key,
                                             uint8_t *query, uint8_t *value, uint8_t *out,
                                             int64_t num_tokens, int64_t hc_count,
                                             uint32_t hidden_size, float inv_sqrt_d) {
    const uint64_t jobs = uint64_t(num_tokens) * uint64_t(hc_count);
    ple_gate_entry(0u, hidden_size, blocks)
        .launch_persistent(stream, jobs, key, query, value, out, num_tokens, hc_count, inv_sqrt_d);
}

extern "C" void qwen4_ple_gate_value_launch(void *stream, uint32_t blocks, uint8_t *gate,
                                            uint8_t *value, uint8_t *out, int64_t num_tokens,
                                            int64_t hc_count, uint32_t hidden_size) {
    const uint64_t jobs = uint64_t(num_tokens) * uint64_t(hc_count);
    ple_gate_entry(1u, hidden_size, blocks)
        .launch_persistent(stream, jobs, gate, value, out, num_tokens, hc_count);
}

extern "C" void qwen4_sigmoid_mul_launch(void *stream, uint32_t blocks, uint8_t *attn,
                                         uint8_t *gate, uint8_t *out, int64_t num_tokens,
                                         int64_t num_heads, int64_t head_dim,
                                         int64_t gate_stride_row, int64_t gate_stride_head,
                                         bool is_fp16, bool round_sigmoid, uint32_t layout_mode) {
    constexpr int64_t kTile = int64_t(qwen4_ple::SigmoidMulPlan::kTileElems);
    const int64_t hidden = num_heads * head_dim;
    const bool head_aligned = ((uint64_t(head_dim) * 2ULL) % qwen4_ple::kDmaBlockBytes) == 0ULL;
    const bool hidden_aligned = ((uint64_t(hidden) * 2ULL) % qwen4_ple::kDmaBlockBytes) == 0ULL;
    uint64_t tiles = 0;
    if (layout_mode == 0u) {
        tiles = uint64_t((num_tokens * hidden + kTile - 1) / kTile);
    } else if (layout_mode == 1u) {
        if (hidden <= kTile) {
            const int64_t rpt = hidden_aligned ? (kTile / hidden) : 1;
            tiles = uint64_t((num_tokens + rpt - 1) / rpt);
        } else {
            tiles = uint64_t(num_tokens) * uint64_t((hidden + kTile - 1) / kTile);
        }
    } else {
        if (gate_stride_row == num_heads * gate_stride_head && head_dim <= kTile && head_aligned) {
            const int64_t hpt = kTile / head_dim;
            tiles = uint64_t((num_tokens * num_heads + hpt - 1) / hpt);
        } else if (head_dim <= kTile) {
            int64_t hpt = head_aligned ? (kTile / head_dim) : 1;
            if (hpt > num_heads)
                hpt = num_heads;
            tiles = uint64_t(num_tokens) * uint64_t((num_heads + hpt - 1) / hpt);
        } else {
            tiles = uint64_t(num_tokens) * uint64_t(num_heads) *
                    uint64_t((head_dim + kTile - 1) / kTile);
        }
    }
    sigmoid_mul_entry(is_fp16, round_sigmoid, layout_mode, blocks)
        .launch_persistent(stream, tiles, attn, gate, out, num_tokens, num_heads, head_dim,
                           gate_stride_row, gate_stride_head);
}

extern "C" void qwen4_shared_gate_linear_launch(void *stream, uint8_t *input, uint8_t *weight,
                                                uint8_t *out, uint32_t rows, uint32_t k) {
    static thread_local native_jit::Kernel kernel(
        "qwen4_shared_gate_linear", "qwen4_ple/shared_gate_linear.asc",
        std::vector<std::string>{"--cce-auto-sync=off"}, 1);
    kernel.launch_persistent(stream, 1, input, weight, out, rows, k);
}

extern "C" void qwen4_shared_expert_gate_launch(void *stream, uint32_t workers, uint8_t *x,
                                                 uint8_t *gate, uint8_t *out, int64_t rows,
                                                 int64_t width) {
    static thread_local native_jit::ActualEntries<1> entries;
    auto &kernel = entries.get({workers}, [&] {
        return std::make_unique<native_jit::Kernel>(
            "qwen4_shared_expert_gate", "qwen4_ple/shared_expert_gate.asc",
            std::vector<std::string>{"--cce-auto-sync=off"}, workers);
    });
    kernel.launch_persistent(stream, rows, x, gate, out, rows, width);
}

extern "C" void qwen4_sigmoid_gate_mul_broadcast_launch(void *stream, uint32_t blocks, uint8_t *x,
                                                        uint8_t *gate, uint8_t *out,
                                                        int64_t num_rows, int64_t hidden_dim,
                                                        bool is_fp16, uint32_t gate_dtype) {
    constexpr int64_t kTile = int64_t(qwen4_ple::SigmoidMulPlan::kTileElems);
    const uint64_t col_tiles = uint64_t((hidden_dim + kTile - 1) / kTile);
    const uint64_t jobs = uint64_t(num_rows) * col_tiles;
    sigmoid_bcast_entry(is_fp16, gate_dtype, blocks)
        .launch_persistent(stream, jobs, x, gate, out, num_rows, hidden_dim);
}
