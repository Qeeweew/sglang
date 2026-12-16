#pragma once
#include <c_api/asc_simd.h>
#include <quant_gemm/common/schedule.h>
#include <quant_gemm/int4_g32_grouped/plan.h>

namespace int4_g32_a8 {
using namespace AscendC;
using grouped_gemm::Tile;
constexpr int depth = A8_DEPTH, width = A8_WIDTH, workers = A8_WORKERS;
constexpr int rows = tile_rows(depth, width);
constexpr int packed = packed_columns(depth, width);
constexpr int columns = tile_columns(depth, width), half_n = columns / 2;
constexpr bool merged_stripes = columns == 2 * packed;
constexpr int panel = panel_depth(depth, columns), panels = depth / panel;
constexpr int local = half_n * panel, weight_bytes = columns * panel;
constexpr bool keep_activation =
    panels >= slots && rows * depth + slots * weight_bytes <= arch2201::kL1Bytes;
constexpr int activation_slots = keep_activation ? panels : slots;
constexpr int elements = quantum_size(local), blocks = local / elements;
constexpr int weight_steps = panels * blocks;
constexpr bool carry_weights = weight_steps >= slots;
constexpr int lookahead = blocks + 1 < weight_steps ? blocks + 1 : weight_steps - 1;
constexpr int dot_k = dot_depth(columns), chunks = (panel + dot_k - 1) / dot_k;
constexpr int scale_bytes = elements / 32, scale_slot = (scale_bytes + 31) / 32 * 32;
constexpr int sync_batch_cap = max_sync_batch(depth, width);
constexpr int prefill_sync_batch = panels % 2 == 0 && sync_batch_cap >= 2 ? 2 : 1;
constexpr int result_offset = slots * sync_batch_cap * weight_bytes, result_bytes = rows * columns * 4;
// A one-panel projection spends much of its time waiting for the previous
// FIX. For short results partition each ping-pong GM result slot in two,
// so a second panel can be consumed before the first result is needed.
constexpr bool defer_short_results = panels == 1 && rows >= 2 * fractal_rows && carry_weights;
constexpr int fix_flag_mask = defer_short_results ? 3 : 1;
__aicore__ inline int result_position(int valid, int job) {
    int offset = result_offset + (job & 1) * result_bytes;
    if constexpr (defer_short_results) {
        if (valid <= fractal_rows && (job & 2))
            offset += result_bytes / 2;
    }
    return offset;
}
constexpr int worker_bytes = result_offset + slots * result_bytes + grouped_gemm::kBridgeCorePadBytes;
constexpr int final_elements = rows * half_n;
constexpr int kUbBank = arch2201::kUbBankBytes;
constexpr int kBg = arch2201::kUbBankGroupBytes;
constexpr int align_bg0(int x) { return (x + 2 * kBg - 1) & ~(2 * kBg - 1); }
// Strict 3-Bank & Dual-Phase BG zero-conflict UB partition:
// - Bank 0 (MTE3): output + final_out
// - Bank 1: rank (during decode) / final_dot (during finish_tile, temporally disjoint via EVENT_ID7)
// - Bank 2 (MTE2/V): raw, expanded (dual-phase 512B/atom: BG0 copy at +0, BG1 copy at +256B),
//   factors (BG1), epilogue channel/token/broadcast
// asc_mul_cast_half2int8 hits 3 distinct physical banks AND opposite BG0 x BG1 on 100% of repeats!
constexpr int output_base = 0;
constexpr int final_out_base = align_bg0(output_base + slots * elements);
constexpr int final_dot_base = kUbBank;
constexpr int rank_base = kUbBank;
// A single fractal needs only a fraction of the dot buffer. Keep these
// short results disjoint from the decoder to overlap V and MTE2.
constexpr int short_dot_base = rank_base + elements * 2;
static_assert(short_dot_base + fractal_rows * half_n * 4 <= 2 * kUbBank);
constexpr int raw_base = 2 * kUbBank;
constexpr int expanded_base = align_bg0(raw_base + elements);
constexpr int factor_base = align_bg0(expanded_base + elements / 2) + kBg;
constexpr int final_channel_base = align_bg0(factor_base + slots * scale_slot) + kBg;
constexpr int final_token_base = align_bg0(final_channel_base + columns * 4);
constexpr int final_broadcast_base = align_bg0(final_token_base + rows * 4) + kBg;
static_assert(final_out_base + final_elements * 2 <= kUbBank &&
              final_dot_base + final_elements * 4 <= 2 * kUbBank &&
              rank_base + elements * 2 <= 2 * kUbBank &&
              final_broadcast_base + rows * 8 * 4 <= arch2201::kUbBytes);
static_assert((rank_base & 511) == 0 && (raw_base & 511) == 0 && (expanded_base & 511) == 0 &&
              (factor_base & 511) == 256 && (final_channel_base & 511) == 256 &&
              (final_broadcast_base & 511) == 256);
static_assert(elements % 1024 == 0 && scale_bytes % 32 == 0);
static_assert(columns == packed || (merged_stripes && half_n == packed && elements % (packed * group) == 0));
static_assert(slots * columns * dot_k <= arch2201::kL0BBytes &&
              slots * rows * dot_k <= arch2201::kL0ABytes);
static_assert(slots * weight_bytes + activation_slots * rows * panel <= arch2201::kL1Bytes);
} // namespace int4_g32_a8
