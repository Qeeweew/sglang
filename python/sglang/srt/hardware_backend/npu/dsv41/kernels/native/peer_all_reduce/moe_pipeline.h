#pragma once
#include <common/device.h>
#include <peer_all_reduce/protocol.h>

namespace peer_moe {
namespace p = peer_all_reduce;
namespace s = peer_protocol;
#ifndef PEER_MOE_WORKERS
#define PEER_MOE_WORKERS peer_all_reduce::kMoeReturnWorkers
#endif
constexpr uint32_t H = 5120, T = p::kMoeTile, DP = 8, W = PEER_MOE_WORKERS;
struct View {
    GM_ADDR local;
    GM_ADDR table;
    uint32_t rank, rows;
    uint64_t epoch;
    __aicore__ View(GM_ADDR l, GM_ADDR peers, uint32_t r, uint32_t n)
        : local(l), table(peers), rank(r), rows(n),
          epoch(s::begin(l, peers, 8, nullptr, W)) {}
    __aicore__ uint32_t first_row(uint32_t r) const {
        return r * rows;
    }
    __aicore__ GM_ADDR region(uint32_t r) const {
        return reinterpret_cast<GM_ADDR>(reinterpret_cast<__gm__ uint64_t *>(table)[r]);
    }
    __aicore__ __gm__ bfloat16_t *payload(uint32_t r) const {
        return reinterpret_cast<__gm__ bfloat16_t *>(region(r) + p::kControlBytes);
    }
    __aicore__ void ready_with_mask(uint32_t kind, uint64_t mask) const {
        native_device::pipe_fence<PIPE_MTE2, PIPE_S, EVENT_ID0>();
        s::publish_with_mask(s::signal(local, kind, AscendC::GetBlockIdx()), epoch, mask);
    }
    __aicore__ void finish() const {
        s::finish(local, epoch, W);
    }
};

struct MetaPrefetch {
    bool enabled;
    uint32_t count;
    uint32_t ub_stride;
    __ubuf__ int32_t *ub_ids;
    __ubuf__ int32_t *ub_inv;
    __ubuf__ float *ub_wts;
};

__aicore__ inline MetaPrefetch start_meta_prefetch(GM_ADDR inverse, GM_ADDR ids, GM_ADDR weights,
                                                   uint32_t rows, uint32_t topk) {
    const uint32_t worker = AscendC::GetBlockIdx();
    const uint32_t total_rows = DP * rows;
    const uint32_t count = total_rows > worker ? (total_rows - worker + W - 1) / W : 0;
    const uint32_t ub_stride = ((topk + 7u) / 8u) * 8u;
    auto ub_ids = reinterpret_cast<__ubuf__ int32_t *>(uint64_t(16 * T));
    auto ub_inv = reinterpret_cast<__ubuf__ int32_t *>(uint64_t(16 * T) + 32768);
    auto ub_wts = reinterpret_cast<__ubuf__ float *>(uint64_t(16 * T) + 65536);
    const bool enabled = (count > 0) && (uint64_t(count) * ub_stride * 4 <= 32768);
    if (enabled) {
        auto g_ids = reinterpret_cast<__gm__ int32_t *>(ids);
        auto g_inv = reinterpret_cast<__gm__ int32_t *>(inverse);
        auto g_wts = reinterpret_cast<__gm__ float *>(weights);
        if ((topk % 8u) == 0 && (W - 1) * topk * 4 < 65536) {
            const uint32_t len_bytes = topk * 4;
            const uint32_t src_gap = (W - 1) * len_bytes;
            const uint64_t base_off = uint64_t(worker) * topk;
            asc_copy_gm2ub_align(ub_ids, g_ids + base_off, uint16_t(count), len_bytes, 0, 0, src_gap, 0);
            asc_copy_gm2ub_align(ub_inv, g_inv + base_off, uint16_t(count), len_bytes, 0, 0, src_gap, 0);
            asc_copy_gm2ub_align(ub_wts, g_wts + base_off, uint16_t(count), len_bytes, 0, 0, src_gap, 0);
        } else {
            const uint32_t len_bytes = topk * 4;
            for (uint32_t j = 0; j < count; ++j) {
                const uint64_t src_off = uint64_t(worker + j * W) * topk;
                const uint64_t dst_off = uint64_t(j) * ub_stride;
                asc_copy_gm2ub_align(ub_ids + dst_off, g_ids + src_off, 1, len_bytes, 0, 0, 0, 0);
                asc_copy_gm2ub_align(ub_inv + dst_off, g_inv + src_off, 1, len_bytes, 0, 0, 0, 0);
                asc_copy_gm2ub_align(ub_wts + dst_off, g_wts + src_off, 1, len_bytes, 0, 0, 0, 0);
            }
        }
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
    }
    return MetaPrefetch{enabled, count, ub_stride, ub_ids, ub_inv, ub_wts};
}

struct ActiveItem {
    uint64_t row_offset;
    int32_t slot;
    float weight;
    bool is_first;
    bool is_last;
    bool valid;
};

struct ActiveCursor {
    __gm__ int32_t *g_inverse;
    __gm__ int32_t *g_ids;
    __gm__ float *g_weights;
    __ubuf__ int32_t *u_inverse;
    __ubuf__ int32_t *u_ids;
    __ubuf__ float *u_weights;
    bool use_ub;
    uint32_t total_rows, topk, ub_stride, row, k, j;
    bool first_in_row;
    uint64_t active_mask;

    __aicore__ ActiveCursor(GM_ADDR inv, GM_ADDR id_ptr, GM_ADDR wt_ptr, uint32_t total,
                            uint32_t tk, uint32_t start_row, const MetaPrefetch &meta)
        : g_inverse(reinterpret_cast<__gm__ int32_t *>(inv)),
          g_ids(reinterpret_cast<__gm__ int32_t *>(id_ptr)),
          g_weights(reinterpret_cast<__gm__ float *>(wt_ptr)),
          u_inverse(meta.ub_inv), u_ids(meta.ub_ids), u_weights(meta.ub_wts),
          use_ub(meta.enabled), total_rows(total), topk(tk), ub_stride(meta.ub_stride),
          row(start_row), k(0), j(0), first_in_row(true), active_mask(0) {
        if (use_ub)
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
    }

    __aicore__ ActiveItem next() {
        while (row < total_rows) {
            if (use_ub) {
                const uint32_t base = j * ub_stride;
                for (; k < topk; ++k) {
                    const uint32_t idx = base + k;
                    if (u_ids[idx] < 0)
                        continue;
                    uint32_t k_next = k + 1;
                    while (k_next < topk && u_ids[base + k_next] < 0)
                        ++k_next;
                    ActiveItem item{uint64_t(row) * H, u_inverse[idx], u_weights[idx],
                                    first_in_row, k_next >= topk, true};
                    if (first_in_row) {
                        active_mask |= (uint64_t(1) << j);
                        first_in_row = false;
                    }
                    if (k_next >= topk) {
                        row += W;
                        ++j;
                        k = 0;
                        first_in_row = true;
                    } else {
                        k = k_next;
                    }
                    return item;
                }
            } else {
                const uint32_t base = row * topk;
                for (; k < topk; ++k) {
                    const uint32_t route = base + k;
                    if (g_ids[route] < 0)
                        continue;
                    uint32_t k_next = k + 1;
                    while (k_next < topk && g_ids[base + k_next] < 0)
                        ++k_next;
                    ActiveItem item{uint64_t(row) * H, g_inverse[route], g_weights[route],
                                    first_in_row, k_next >= topk, true};
                    if (first_in_row) {
                        active_mask |= (uint64_t(1) << j);
                        first_in_row = false;
                    }
                    if (k_next >= topk) {
                        row += W;
                        ++j;
                        k = 0;
                        first_in_row = true;
                    } else {
                        k = k_next;
                    }
                    return item;
                }
            }
            row += W;
            ++j;
            k = 0;
            first_in_row = true;
        }
        return ActiveItem{0, 0, 0.0f, false, false, false};
    }
};

template <bool Finalize>
__aicore__ inline void publish_partial_impl(const View &v, GM_ADDR input, GM_ADDR inverse, GM_ADDR ids,
                                            GM_ADDR weights, uint32_t topk, const MetaPrefetch &meta) {
    const uint32_t worker = AscendC::GetBlockIdx();
    const uint32_t total_rows = DP * v.rows;
    if constexpr (Finalize) {
        auto raw0 = reinterpret_cast<__ubuf__ half *>(uint64_t(0));
        auto raw1 = reinterpret_cast<__ubuf__ half *>(uint64_t(2 * T));
        auto packed0 = reinterpret_cast<__ubuf__ bfloat16_t *>(uint64_t(4 * T));
        auto packed1 = reinterpret_cast<__ubuf__ bfloat16_t *>(uint64_t(6 * T));
        auto fp = reinterpret_cast<__ubuf__ float *>(uint64_t(8 * T));
        auto sum = reinterpret_cast<__ubuf__ float *>(uint64_t(12 * T));
        __ubuf__ half *raw[2] = {raw0, raw1};
        __ubuf__ bfloat16_t *packed[2] = {packed0, packed1};

        ActiveCursor cursor(inverse, ids, weights, total_rows, topk, worker, meta);
        ActiveItem cur = cursor.next();
        ActiveItem nxt = cur.valid ? cursor.next() : ActiveItem{0, 0, 0.0f, false, false, false};
        if (cur.valid) {
            asc_copy_gm2ub(raw[0], reinterpret_cast<__gm__ half *>(input) + uint64_t(cur.slot) * H,
                           T * 2);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        bool raw_tok_set[2] = {false, false};
        bool p_inflight[2] = {false, false};
        uint32_t out_row = 0, step = 0;
        while (cur.valid) {
            const uint32_t rslot = step & 1, nrslot = rslot ^ 1;
            wait_flag(PIPE_MTE2, PIPE_V, ::event_t(rslot));
            if (nxt.valid) {
                if (raw_tok_set[nrslot]) {
                    wait_flag(PIPE_V, PIPE_MTE2, ::event_t(nrslot + 4));
                    raw_tok_set[nrslot] = false;
                }
                asc_copy_gm2ub(raw[nrslot],
                               reinterpret_cast<__gm__ half *>(input) + uint64_t(nxt.slot) * H,
                               T * 2);
                set_flag(PIPE_MTE2, PIPE_V, ::event_t(nrslot));
            }
#if PEER_ROUTED_BF16
            asc_bfloat162float(fp, reinterpret_cast<__ubuf__ bfloat16_t *>(raw[rslot]), T);
#else
            asc_half2float(fp, raw[rslot], T);
#endif
            if (nxt.valid) {
                set_flag(PIPE_V, PIPE_MTE2, ::event_t(rslot + 4));
                raw_tok_set[rslot] = true;
            }
            pipe_barrier(PIPE_V);
            if (cur.is_first && cur.is_last) {
                asc_mul_scalar(fp, fp, cur.weight, T);
                pipe_barrier(PIPE_V);
            } else if (cur.is_first) {
                asc_mul_scalar(sum, fp, cur.weight, T);
                pipe_barrier(PIPE_V);
            } else {
                asc_mul_scalar(fp, fp, cur.weight, T);
                pipe_barrier(PIPE_V);
                asc_add(sum, sum, fp, T);
                pipe_barrier(PIPE_V);
            }
            if (cur.is_last) {
                const uint32_t pslot = out_row & 1;
                if (p_inflight[pslot]) {
                    wait_flag(PIPE_MTE3, PIPE_V, ::event_t(pslot + 2));
                    p_inflight[pslot] = false;
                }
                asc_float2bfloat16_rn(packed[pslot], cur.is_first ? fp : sum, T);
                pipe_barrier(PIPE_V);
                native_device::pipe_fence<PIPE_V, PIPE_MTE3, EVENT_ID0>();
                asc_copy_ub2gm(v.payload(v.rank) + cur.row_offset, packed[pslot], T * 2);
                set_flag(PIPE_MTE3, PIPE_V, ::event_t(pslot + 2));
                p_inflight[pslot] = true;
                ++out_row;
            }
            cur = nxt;
            if (nxt.valid)
                nxt = cursor.next();
            ++step;
        }
        for (int s_id = 0; s_id < 2; ++s_id) {
            if (raw_tok_set[s_id])
                wait_flag(PIPE_V, PIPE_MTE2, ::event_t(s_id + 4));
            if (p_inflight[s_id])
                wait_flag(PIPE_MTE3, PIPE_V, ::event_t(s_id + 2));
        }
        native_device::pipe_fence<PIPE_MTE3, PIPE_S, EVENT_ID0>();
        native_device::pipe_fence<PIPE_V, PIPE_S, EVENT_ID0>();
        v.ready_with_mask(1, cursor.active_mask);
    } else {
        auto packed0 = reinterpret_cast<__ubuf__ bfloat16_t *>(uint64_t(0));
        auto packed1 = reinterpret_cast<__ubuf__ bfloat16_t *>(uint64_t(2 * T));
        __ubuf__ bfloat16_t *packed[2] = {packed0, packed1};
        const uint32_t count = total_rows > worker ? (total_rows - worker + W - 1) / W : 0;
        if (count) {
            asc_copy_gm2ub(packed[0],
                           reinterpret_cast<__gm__ bfloat16_t *>(input) + uint64_t(worker) * H,
                           T * 2);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        }
        bool store_free[2] = {false, false};
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t slot = i & 1, nslot = slot ^ 1;
            const uint64_t offset = uint64_t(worker + i * W) * H;
            wait_flag(PIPE_MTE2, PIPE_MTE3, ::event_t(slot));
            asc_copy_ub2gm(v.payload(v.rank) + offset, packed[slot], T * 2);
            if (i + 1 < count) {
                set_flag(PIPE_MTE3, PIPE_MTE2, ::event_t(slot + 2));
                store_free[slot] = true;
                if (store_free[nslot]) {
                    wait_flag(PIPE_MTE3, PIPE_MTE2, ::event_t(nslot + 2));
                    store_free[nslot] = false;
                }
                const uint64_t noffset = uint64_t(worker + (i + 1) * W) * H;
                asc_copy_gm2ub(packed[nslot],
                               reinterpret_cast<__gm__ bfloat16_t *>(input) + noffset, T * 2);
                set_flag(PIPE_MTE2, PIPE_MTE3, ::event_t(nslot));
            }
        }
        for (int s_id = 0; s_id < 2; ++s_id) {
            if (store_free[s_id])
                wait_flag(PIPE_MTE3, PIPE_MTE2, ::event_t(s_id + 2));
        }
        native_device::pipe_fence<PIPE_MTE3, PIPE_S, EVENT_ID0>();
        v.ready_with_mask(1, ~uint64_t(0));
    }
}

template <bool Finalize>
__aicore__ inline void publish_partial(const View &v, GM_ADDR input, GM_ADDR inverse, GM_ADDR ids,
                                       GM_ADDR weights, uint32_t topk) {
    MetaPrefetch meta{false, 0, 0, nullptr, nullptr, nullptr};
    if constexpr (Finalize) {
        meta = start_meta_prefetch(inverse, ids, weights, v.rows, topk);
    }
    publish_partial_impl<Finalize>(v, input, inverse, ids, weights, topk, meta);
}

__aicore__ inline uint32_t issue_reduce_row_load(
    const View &v, GM_ADDR shared, uint32_t channel, uint64_t first,
    uint32_t t_idx, uint32_t ev_slot, __ubuf__ bfloat16_t *raw, __ubuf__ bfloat16_t *sh_slot,
    const uint64_t (&masks)[8]) {
    const uint32_t row = channel + t_idx * W;
    const uint32_t bit = (v.first_row(v.rank) + row) / W;
    uint32_t active_bits = 0;
    for (uint32_t step = 0; step < 8; ++step) {
        const uint32_t source = (v.rank + step) % 8;
        if ((masks[source] >> bit) & uint64_t(1)) {
            active_bits |= (1u << source);
            asc_copy_gm2ub(raw + source * T,
                           v.payload(source) + first + uint64_t(row) * H, T * 2);
        }
    }
    if (shared) {
        asc_copy_gm2ub(sh_slot,
                       reinterpret_cast<__gm__ bfloat16_t *>(shared) + uint64_t(row) * H,
                       T * 2);
    }
    set_flag(PIPE_MTE2, PIPE_V, ::event_t(ev_slot));
    return active_bits;
}

__aicore__ inline void reduce_owned(const View &v, GM_ADDR shared, GM_ADDR output) {
    // Whole-row (T=5120) 8-peer rotated DMA + double-buffered shared/output (160 KiB <= 192 KiB).
    auto raw = reinterpret_cast<__ubuf__ bfloat16_t *>(uint64_t(0));
    auto sh0 = reinterpret_cast<__ubuf__ bfloat16_t *>(uint64_t(16 * T));
    auto sh1 = reinterpret_cast<__ubuf__ bfloat16_t *>(uint64_t(18 * T));
    auto out0 = reinterpret_cast<__ubuf__ bfloat16_t *>(uint64_t(20 * T));
    auto out1 = reinterpret_cast<__ubuf__ bfloat16_t *>(uint64_t(22 * T));
    auto fp = reinterpret_cast<__ubuf__ float *>(uint64_t(24 * T));
    auto sum = reinterpret_cast<__ubuf__ float *>(uint64_t(28 * T));
    __ubuf__ bfloat16_t *sh[2] = {sh0, sh1};
    __ubuf__ bfloat16_t *out[2] = {out0, out1};
    auto out_gm = reinterpret_cast<__gm__ bfloat16_t *>(output);

    const uint32_t channel = AscendC::GetBlockIdx();
    const uint32_t first_row_idx = v.first_row(v.rank);
    const uint64_t first = uint64_t(first_row_idx) * H;
    const uint32_t tasks = v.rows > channel ? (v.rows - channel + W - 1) / W : 0;

    uint64_t masks[8];
    if (tasks) {
        const uint32_t src_ch = (first_row_idx + channel) % W;
        for (uint32_t step = 0; step < 8; ++step) {
            const uint32_t r = (v.rank + step) % 8;
            masks[r] = s::await_mask(s::signal(v.region(r), 1, src_ch), v.epoch);
        }
        native_device::pipe_fence<PIPE_S, PIPE_MTE2, EVENT_ID0>();
    }

    uint32_t cur_abits = 0;
    if (tasks)
        cur_abits = issue_reduce_row_load(v, shared, channel, first, 0, 0, raw, sh[0], masks);
    bool sh_free[2] = {false, false};
    bool out_inflight[2] = {false, false};
    for (uint32_t t_idx = 0; t_idx < tasks; ++t_idx) {
        const uint32_t slot = t_idx & 1, nslot = slot ^ 1;
        const uint32_t row = channel + t_idx * W;
        wait_flag(PIPE_MTE2, PIPE_V, ::event_t(slot));
        const uint32_t abits = cur_abits;
        if (!abits) {
            asc_duplicate(sum, 0.f, T);
            pipe_barrier(PIPE_V);
        } else {
            bool first_added = false;
            for (uint32_t r = 0; r < 8; ++r) {
                if (!((abits >> r) & 1u))
                    continue;
                if (!first_added) {
                    asc_bfloat162float(sum, raw + r * T, T);
                    pipe_barrier(PIPE_V);
                    first_added = true;
                } else {
                    asc_bfloat162float(fp, raw + r * T, T);
                    pipe_barrier(PIPE_V);
                    asc_add(sum, sum, fp, T);
                    pipe_barrier(PIPE_V);
                }
            }
        }
        if (t_idx + 1 < tasks) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
            if (sh_free[nslot]) {
                wait_flag(PIPE_V, PIPE_MTE2, ::event_t(2 + nslot));
                sh_free[nslot] = false;
            }
            cur_abits = issue_reduce_row_load(v, shared, channel, first, t_idx + 1, nslot, raw, sh[nslot], masks);
        }
        if (out_inflight[slot]) {
            wait_flag(PIPE_MTE3, PIPE_V, ::event_t(5 + slot));
            out_inflight[slot] = false;
        }
        // Preserve the BF16 expert-sum boundary before adding shared once.
        asc_float2bfloat16_rn(out[slot], sum, T);
        pipe_barrier(PIPE_V);
        if (shared) {
            asc_bfloat162float(sum, out[slot], T);
            asc_bfloat162float(fp, sh[slot], T);
            pipe_barrier(PIPE_V);
            asc_add(sum, sum, fp, T);
            pipe_barrier(PIPE_V);
            asc_float2bfloat16_rn(out[slot], sum, T);
            pipe_barrier(PIPE_V);
        }
        if (t_idx + 2 < tasks) {
            set_flag(PIPE_V, PIPE_MTE2, ::event_t(2 + slot));
            sh_free[slot] = true;
        }
        native_device::pipe_fence<PIPE_V, PIPE_MTE3, EVENT_ID0>();
        asc_copy_ub2gm(out_gm + uint64_t(row) * H, out[slot], T * 2);
        set_flag(PIPE_MTE3, PIPE_V, ::event_t(5 + slot));
        out_inflight[slot] = true;
    }
    for (int s_id = 0; s_id < 2; ++s_id) {
        if (out_inflight[s_id])
            wait_flag(PIPE_MTE3, PIPE_V, ::event_t(5 + s_id));
    }
    native_device::pipe_fence<PIPE_MTE3, PIPE_S, EVENT_ID0>();
    native_device::pipe_fence<PIPE_V, PIPE_S, EVENT_ID0>();
}
} // namespace peer_moe
