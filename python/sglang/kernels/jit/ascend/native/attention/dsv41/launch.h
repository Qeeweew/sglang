#pragma once
#include <cstdint>
#include <common/arch2201.h>

#if defined(__NPU_ARCH__)
#define DSV41_ATTN_HD __aicore__
#else
#define DSV41_ATTN_HD
#endif

namespace attention {
enum class Mode : int32_t { Window = 0, Sparse = 1, Draft = 2 };
// Allocation capacities are independent of all actual copy/MMAD extents.
inline constexpr int32_t kHeadCapacity = 64;
inline constexpr int32_t kWidthCapacity = 512;
inline constexpr int32_t kSelectedCapacity = 512;
inline constexpr int32_t kRoPEDim = 64;
inline constexpr int32_t kDotRows = 128;
inline constexpr int32_t kFeaturePanelColumns = 256;
inline constexpr int32_t kMatrixFractalRows = arch2201::kMmadFractal;
inline constexpr int32_t kMatrixFractalElements = kMatrixFractalRows * kMatrixFractalRows;
inline constexpr int32_t kSmallQueryTileRows = 2 * kMatrixFractalRows;
inline constexpr int32_t kSparseWindowCapacity = kDotRows;
inline constexpr int32_t kSparseRowCapacity = kSparseWindowCapacity + kSelectedCapacity;
inline constexpr int32_t kSequenceCapacity = 4096;

struct Config {
    int32_t tokens, heads, width, batch, columns, compressed_columns;
    int32_t page_rows, compressed_page_rows, window_rows, selected_rows;
    int32_t capacity, ratio, mode, cores, tile_rows, coordinate_shift, page_shift;
    bool window_ring, coordinate32, coordinate_elements32;
    float scale;
    int32_t verify_ring_capacity = 0;
    bool explicit_positions = false;
    bool apply_q_rope = false;
    bool apply_o_rope = false;
    float q_norm_eps = 0.0f;
    int32_t split_kv = 1;
    bool packed_kv = false;
};

struct Sources {
    uintptr_t q, kv, compressed, indices, table, compressed_table;
    uintptr_t cu, lengths, compressed_lengths, residual, window, sinks, out, workspace;
    int32_t tokens = 0, batch = 0;
    uintptr_t verify_requests = 0, verify_pending = 0;
    uintptr_t positions = 0;
    uintptr_t cos = 0, sin = 0;
};

struct Arguments {
    Sources sources;
    Config config;
};

struct DirectSources {
    uintptr_t q, kv, table, cu, lengths, window, sinks, out, workspace;
    int32_t tokens, batch;
    uintptr_t positions = 0;
    uintptr_t cos = 0, sin = 0;
};

struct WorkspaceOffsets {
    int64_t scores;
    int64_t probabilities;
    int64_t q_rope;
    int64_t o_rope;
    int64_t gathered;
    int64_t bias;
    int64_t split_out;
    int64_t split_max;
    int64_t split_sum;
    int64_t actor_stride;
};

DSV41_ATTN_HD constexpr int64_t align_up_bytes(int64_t bytes, int64_t align) {
    return (bytes + align - 1) / align * align;
}

DSV41_ATTN_HD constexpr WorkspaceOffsets compute_workspace_offsets(int32_t heads, int32_t width,
                                                                   int32_t capacity,
                                                                   int32_t selected_rows,
                                                                   bool sparse, bool apply_q_rope,
                                                                   bool apply_o_rope,
                                                                   int32_t split_kv = 1) {
    constexpr int64_t kAlign = 256;
    const bool split2 = sparse && split_kv == 2;
    const int64_t active_cap = split2 ? (kSparseWindowCapacity + selected_rows / 2) : capacity;
    const int64_t ring_depth = split2 ? 1 : 2;
    const int64_t gather_depth = split2 ? 1 : 3;
    const int64_t active_selected = split2 ? (selected_rows / 2) : selected_rows;

    const int64_t score_bytes = ring_depth * heads * active_cap * sizeof(float);
    const int64_t prob_bytes = ring_depth * heads * active_cap * sizeof(uint16_t);
    const int64_t q_rope_bytes =
        apply_q_rope ? ring_depth * heads * kRoPEDim * sizeof(uint16_t) : 0;
    const int64_t o_rope_bytes =
        (!split2 && apply_o_rope) ? ring_depth * heads * kRoPEDim * sizeof(float) : 0;
    const int64_t gather_bytes =
        sparse ? gather_depth * active_selected * width * sizeof(uint16_t) : 0;
    const int64_t bias_bytes = sparse ? gather_depth * active_selected * sizeof(float) : 0;
    const int64_t split_out_bytes = split2 ? int64_t(heads) * width * sizeof(float) : 0;
    const int64_t split_stat_bytes = split2 ? int64_t(heads) * sizeof(float) : 0;

    int64_t cursor = 0;
    const int64_t scores = cursor;
    cursor = align_up_bytes(cursor + score_bytes, kAlign);
    const int64_t probabilities = cursor;
    cursor = align_up_bytes(cursor + prob_bytes, kAlign);
    const int64_t q_rope = cursor;
    cursor = align_up_bytes(cursor + q_rope_bytes, kAlign);
    const int64_t o_rope = cursor;
    cursor = align_up_bytes(cursor + o_rope_bytes, kAlign);
    const int64_t gathered = cursor;
    cursor = align_up_bytes(cursor + gather_bytes, kAlign);
    const int64_t bias = cursor;
    cursor = align_up_bytes(cursor + bias_bytes, kAlign);
    const int64_t split_out = cursor;
    cursor = align_up_bytes(cursor + split_out_bytes, kAlign);
    const int64_t split_max = cursor;
    cursor = align_up_bytes(cursor + split_stat_bytes, kAlign);
    const int64_t split_sum = cursor;
    cursor = align_up_bytes(cursor + split_stat_bytes, kAlign);

    // Odd multiple of 4 KiB breaks power-of-2 L2 slice/set aliasing across 20 actors.
    int64_t stride = align_up_bytes(cursor, 4096);
    if ((stride & 4096) == 0)
        stride += 4096;
    return {scores, probabilities, q_rope, o_rope, gathered, bias, split_out, split_max, split_sum,
            stride};
}

DSV41_ATTN_HD inline int64_t workspace_bytes(const Config &c) {
    const auto layout = compute_workspace_offsets(c.heads, c.width, c.capacity, c.selected_rows,
                                                  c.mode == int32_t(Mode::Sparse), c.apply_q_rope,
                                                  c.apply_o_rope, c.split_kv);
    return int64_t(c.cores) * layout.actor_stride;
}
} // namespace attention

namespace native_host {
attention::Config attention_geometry(int64_t tokens, int64_t heads, int64_t batch, int64_t columns,
                                     int64_t compressed_columns, int64_t capacity, int64_t ratio,
                                     int64_t mode, int64_t cores, bool ring, int64_t width,
                                     int64_t page_rows, int64_t window_rows, int64_t selected_rows,
                                     bool apply_q_rope = false, bool apply_o_rope = false,
                                     double q_norm_eps = 0.0);
}
extern "C" void dsv41_attention_launch(void *stream, const attention::Arguments &args);
