#pragma once
#include <common/device.h>
#include <quant_gemm/int4_g32_grouped/layout.h>

namespace int4_g32_a8 {
using native_device::ub_ptr;
__aicore__ inline int valid_elements(int step) {
    if constexpr (local % elements == 0)
        return elements;
    return step % blocks == blocks - 1 ? local - (blocks - 1) * elements : elements;
}
__aicore__ inline void load(const Inputs &args, const Tile &tile, int step, int serial, int lane) {
    const int slot = serial & 1, count = valid_elements(step);
    const int64_t column =
        int64_t(tile.expert) * width + tile.col + (merged_stripes ? lane * packed : 0);
    const int64_t start = merged_stripes
                              ? column * depth + int64_t(step) * elements
                              : column * depth + int64_t(step / blocks) * weight_bytes +
                                    lane * local + (step % blocks) * elements;
    auto raw = ub_ptr<uint8_t>(raw_base + slot * elements / 2);
    auto factors = ub_ptr<uint8_t>(factor_base + slot * scale_slot);
    if (serial >= slots)
        wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
    asc_copy_gm2ub(raw, reinterpret_cast<__gm__ uint8_t *>(args.codes) + start / 2,
                   uint32_t(count / 2));
    auto source = reinterpret_cast<__gm__ uint8_t *>(args.factors) + start / 32;
    asc_copy_gm2ub(factors, source, uint32_t(count / 32));
    set_flag(PIPE_MTE2, PIPE_V, ::event_t(slot));
}
// Keep one copy of the unrolled atom loop across the steady state and
// the pipeline drains. Gate/up and down alternate on the same vector cores.
__aicore__ __attribute__((noinline)) void decode(int step, int serial, int known) {
    const int slot = serial & 1, count = valid_elements(step);
    auto raw = ub_ptr<uint8_t>(raw_base + slot * elements / 2);
    auto factors = ub_ptr<uint8_t>(factor_base + slot * scale_slot);
    wait_flag(PIPE_MTE2, PIPE_V, ::event_t(slot));
    auto rank = ub_ptr<half>(rank_base);
    auto expanded = ub_ptr<half>(expanded_base);
    auto decoded = ub_ptr<int8_t>(output_base + slot * elements);
    const uint8_t repeats = count / 128;
    // Full-chunk repeats >= kVectorPipeLatency self-space expanded/rank/mul_cast without barriers:
    // Dual-phase asc_int82half populates BG0 (+0) & BG1 (+128) copies per atom (B2),
    // asc_int42half writes rank (B1, 64..128 cyc >= 32), then asc_mul_cast_half2int8 pairs
    // even rank(B1, BG0) x expanded+128(B2, BG1) and odd rank+128(B1, BG1) x expanded(B2, BG0)
    // -> decoded(B0) for 0% Bank and 0% BG conflict on 100% of repeats!
    constexpr bool kBarrierFree =
        local % elements == 0 && elements / 128 >= arch2201::kVectorPipeLatency;
    if constexpr (!kBarrierFree)
        pipe_barrier(PIPE_V);
    asc_set_vector_mask(UINT64_MAX, UINT64_MAX);
    asc_int82half(expanded, reinterpret_cast<__ubuf__ int8_t *>(factors), uint8_t(count / 1024), 1,
                  0, 16, 1);
    asc_int82half(expanded + 128, reinterpret_cast<__ubuf__ int8_t *>(factors),
                  uint8_t(count / 1024), 1, 0, 16, 1);
    asc_int42half(rank, reinterpret_cast<__ubuf__ int4b_t *>(raw), repeats, 1, 1, 8, 2);
    if (known < 0 || serial + slots < known * blocks)
        set_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
    if constexpr (!kBarrierFree)
        pipe_barrier(PIPE_V);
    if (serial >= slots)
        wait_flag(PIPE_MTE3, PIPE_V, ::event_t(slot));
#pragma unroll
    for (int atom = 0; atom < elements / 1024; ++atom) {
        if (atom * 1024 < count) {
            asc_mul_cast_half2int8(decoded + atom * 1024, rank + atom * 1024,
                                   expanded + atom * 256 + 128, uint8_t(4), 1, 1, 1, 8, 16, 0);
            asc_mul_cast_half2int8(decoded + atom * 1024 + 128, rank + atom * 1024 + 128,
                                   expanded + atom * 256, uint8_t(4), 1, 1, 1, 8, 16, 0);
        }
    }
    set_flag(PIPE_V, PIPE_MTE3, ::event_t(slot));
}
__aicore__ inline void publish(int &batch, int &in_batch, int &inner, int serial, int lane,
                               __gm__ int8_t *bridge, int known, int sync_b) {
    const int slot = serial & 1, batch_slot = batch & 1, ws_slot = batch_slot * sync_b + in_batch;
    if (!inner && !in_batch && batch >= slots)
        grouped_gemm::bridge_wait_free<PIPE_MTE3>(batch_slot);
    wait_flag(PIPE_V, PIPE_MTE3, ::event_t(slot));
    asc_copy_ub2gm(bridge + ws_slot * weight_bytes + lane * local + inner * elements,
                   ub_ptr<int8_t>(output_base + slot * elements),
                   uint32_t(valid_elements(inner)));
    if (inner == blocks - 1 && in_batch == sync_b - 1)
        grouped_gemm::bridge_set_ready<PIPE_MTE3>(batch_slot);
    if (known < 0 || serial + slots < known * blocks)
        set_flag(PIPE_MTE3, PIPE_V, ::event_t(slot));
    if (++inner == blocks) {
        inner = 0;
        if (++in_batch == sync_b) {
            in_batch = 0;
            ++batch;
        }
    }
}

// Both FIX schedules use the same epilogue. Only the generation of the
// optional lookahead load depends on whether this result was deferred.
template <bool row_split>
__aicore__ __attribute__((noinline)) void finish_tile(const Inputs &args, const Tile &tile, int job,
                                                      int lane, __gm__ int8_t *bridge,
                                                      const Tile *ahead, bool deferred) {
    constexpr int channels = row_split ? columns : half_n;
    const int split = (tile.valid + 1) / 2;
    const int offset = row_split ? lane * split : 0;
    const int valid = row_split ? (lane ? tile.valid - split : split) : tile.valid;
    const int first_col = row_split ? 0 : lane * half_n;
    const bool short_result = !row_split || (defer_short_results && tile.valid <= fractal_rows);
    auto dot = ub_ptr<int32_t>(short_result ? short_dot_base : final_dot_base);
    auto value = reinterpret_cast<__ubuf__ float *>(dot);
#if A8_BF16
    using Output = bfloat16_t;
#else
    using Output = half;
#endif
    auto out = ub_ptr<Output>(final_out_base);
    auto channel = ub_ptr<float>(final_channel_base);
    auto token = ub_ptr<float>(final_token_base);
    auto broadcast = ub_ptr<float>(final_broadcast_base);
    auto source =
        reinterpret_cast<__gm__ int32_t *>(bridge + result_position(tile.valid, job));
    auto dst = reinterpret_cast<__gm__ Output *>(args.output) + int64_t(tile.row + offset) * width +
               tile.col + first_col;
    if (job)
        wait_flag(PIPE_V, PIPE_MTE2, ::event_t(6));
    asc_copy_gm2ub(channel,
                   reinterpret_cast<__gm__ float *>(args.channel) + int64_t(tile.expert) * width +
                       tile.col + first_col,
                   uint32_t(channels * 4));
    asc_copy_gm2ub_align(token, reinterpret_cast<__gm__ float *>(args.token) + tile.row + offset, 1,
                         valid * 4, 0, 0, 0, 0);
    CrossCoreWaitFlag<2, PIPE_MTE2>(4 + (job & fix_flag_mask));
    // Only full epilogues reuse the decoder's rank buffer.
    if (!short_result)
        native_device::pipe_fence<PIPE_V, PIPE_MTE2, EVENT_ID7>();
    if constexpr (row_split)
        asc_copy_gm2ub(dot, source + offset * columns, uint32_t(valid * columns * 4));
    else
        asc_copy_gm2ub(dot, source + first_col, uint16_t(valid), channels / 8, channels / 8, 0);
    set_flag(PIPE_MTE2, PIPE_V, ::event_t(6));
    if constexpr (carry_weights) {
        if (ahead)
            load(args, *ahead, lookahead,
                 (job + slots + int(deferred)) * weight_steps + lookahead, lane);
    }
    wait_flag(PIPE_MTE2, PIPE_V, ::event_t(6));
    asc_set_vector_mask(UINT64_MAX, UINT64_MAX);
    asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(broadcast),
             reinterpret_cast<__ubuf__ uint32_t *>(token), 1, 8, uint8_t((valid + 7) / 8));
    if constexpr (channels % 64 == 0) {
        asc_set_vector_mask(0, UINT64_MAX);
        for (int off = 0, rem = valid * (channels / 64); rem > 0;) {
            const int r = rem > 255 ? 128 : rem;
            asc_int322float_rn(value + off, dot + off, uint8_t(r), 1, 1, 8, 8);
            off += r * 64;
            rem -= r;
        }
    } else {
        asc_int322float_rn(value, dot, uint32_t(valid * channels));
    }
    pipe_barrier(PIPE_V);
    for (int col = 0; col < channels; col += 64) {
        asc_set_vector_mask(0, channels - col >= 64 ? UINT64_MAX : UINT32_MAX);
        asc_mul(value + col, value + col, channel + col, uint8_t(valid), 1, 1, 1, channels / 8,
                channels / 8, 0);
    }
    // Disjoint 64-col passes take `valid` cycles each; >= kVectorPipeLatency retires PIPE_V.
    if ((channels / 64 - 1) * valid < arch2201::kVectorPipeLatency)
        pipe_barrier(PIPE_V);
    for (int col = 0; col < channels; col += 64) {
        asc_set_vector_mask(0, channels - col >= 64 ? UINT64_MAX : UINT32_MAX);
        asc_mul(value + col, value + col, broadcast, uint8_t(valid), 1, 1, 0, channels / 8,
                channels / 8, 1);
    }
    pipe_barrier(PIPE_V);
    if (job)
        wait_flag(PIPE_MTE3, PIPE_V, ::event_t(6));
    if constexpr (channels % 64 == 0) {
        asc_set_vector_mask(0, UINT64_MAX);
        for (int off = 0, rem = valid * (channels / 64); rem > 0;) {
            const int r = rem > 255 ? 128 : rem;
#if A8_BF16
            asc_float2bfloat16_rn(out + off, value + off, uint8_t(r), 1, 1, 4, 8);
#else
            asc_float2half_rn(out + off, value + off, uint8_t(r), 1, 1, 4, 8);
#endif
            off += r * 64;
            rem -= r;
        }
    } else {
        asc_set_vector_mask(UINT64_MAX, UINT64_MAX);
#if A8_BF16
        asc_float2bfloat16_rn(out, value, uint32_t(valid * channels));
#else
        asc_float2half_rn(out, value, uint32_t(valid * channels));
#endif
    }
    // These events also retire the conversion before UB reuse and DMA.
    set_flag(PIPE_V, PIPE_MTE2, ::event_t(6));
    native_device::pipe_fence<PIPE_V, PIPE_MTE3>(6);
    asc_copy_ub2gm(dst, out, uint16_t(valid), channels / 16, 0, uint16_t((width - channels) / 16));
    set_flag(PIPE_MTE3, PIPE_V, ::event_t(6));
}
template <bool deferred = false>
__aicore__ inline void finish(const Inputs &args, const Tile &tile, int job, int lane,
                              __gm__ int8_t *bridge, const Tile *ahead = nullptr) {
    if constexpr (rows > fractal_rows) {
        if (tile.valid > (defer_short_results ? 1 : fractal_rows)) {
            finish_tile<true>(args, tile, job, lane, bridge, ahead, deferred);
            return;
        }
    }
    finish_tile<false>(args, tile, job, lane, bridge, ahead, deferred);
}
} // namespace int4_g32_a8
