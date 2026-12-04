#pragma once
#include <cstdint>
#include <common/arch2201.h>
#include <router/bucket_layout.h>
#include <router/layout.h>

namespace mega_gate {

inline constexpr uint32_t kSlots = 2;
inline constexpr uint32_t kDecodeFreeSlots = 3; // num_waves <= 3 uses dedicated slots (0 SlotFree syncs)
inline constexpr uint32_t kBridgePadBytes = 16 * 1024;
inline constexpr uint32_t kMaxAicWorkers = 20;

struct Sources {
    uint8_t *x;
    uint8_t *weight;
    uint8_t *bias;
    uint8_t *local_ids;
    uint8_t *weights;
    uint8_t *counts;
    uint8_t *offsets;
    uint8_t *order;
    uint8_t *metadata;
    uint8_t *live;
    uint8_t *alternate;
    uint8_t *images;
    uint8_t *dp_counts;
    uint8_t *workspace;
};

struct Plan {
    int64_t rows;
    int64_t dp_stride;
    int32_t first_expert;
    uint32_t hidden;
    uint32_t experts;
    uint32_t topk;
    uint32_t local_experts;
    uint32_t tile_m;
    uint32_t tile_n;
    uint32_t pm;
    uint32_t pn;
    uint32_t k_split;
    uint32_t panel_k;
    uint32_t dot_k;
    uint32_t aic_workers;
    uint32_t aiv_workers;
    bool pin_weight_l1;
    bool has_dp;
    bool dp_int64;
};

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline constexpr uint32_t align_up(uint32_t value, uint32_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline constexpr uint64_t align_up_u64(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline constexpr uint32_t max_slice_k(uint32_t hidden, uint32_t k_split) {
    return ((hidden / 16u + k_split - 1u) / k_split) * 16u;
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline constexpr uint32_t bridge_slot_count(int64_t rows, uint32_t wave_m) {
    const uint64_t num_waves =
        rows > 0 ? uint64_t((rows + int64_t(wave_m) - 1) / int64_t(wave_m)) : 1ULL;
    return num_waves <= kDecodeFreeSlots ? uint32_t(num_waves) : kSlots;
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline constexpr uint64_t bridge_slot_stride_bytes(uint32_t k_split, uint32_t wave_m,
                                                   uint32_t experts) {
    const uint64_t raw = uint64_t(k_split) * uint64_t(wave_m) * uint64_t(experts) * sizeof(float);
    uint64_t aligned = align_up_u64(raw, kBridgePadBytes);
    // Odd multiple of 16 KiB spreads multi-slot traffic across L2 slices/sets.
    if (((aligned / kBridgePadBytes) & 1ULL) == 0ULL)
        aligned += kBridgePadBytes;
    return aligned;
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline constexpr uint64_t bridge_slot_stride_floats(uint32_t k_split, uint32_t wave_m,
                                                    uint32_t experts) {
    return bridge_slot_stride_bytes(k_split, wave_m, experts) / sizeof(float);
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline constexpr uint64_t histogram_offset_bytes(uint32_t k_split, uint32_t wave_m,
                                                 uint32_t experts, uint32_t slots) {
    return uint64_t(slots) * bridge_slot_stride_bytes(k_split, wave_m, experts);
}

#if !defined(__CCE_AICORE__)
inline uint64_t workspace_bytes(const Plan &p) {
    const uint32_t wave_m = p.pm * p.tile_m;
    const uint32_t slots = bridge_slot_count(p.rows, wave_m);
    const uint64_t hist_off = histogram_offset_bytes(p.k_split, wave_m, p.experts, slots);
    const uint64_t hist_bytes =
        uint64_t(p.aiv_workers) * router_bucket::histogram_stride(p.local_experts) * sizeof(int32_t);
    return hist_off + align_up_u64(hist_bytes, 64);
}
#endif

// Phase 1 AIV UB layout (persistent local_hist + prebuilt indices + router scratch).
struct Phase1UbLayout {
    uint32_t bytes = 0;
    uint32_t x = 0;
    uint32_t partial0 = 0;
    uint32_t partial1 = 0;
    uint32_t score = 0;
    uint32_t bias = 0;
    uint32_t alternate = 0;
    uint32_t exponential = 0;
    uint32_t one_plus_exp = 0;
    uint32_t logarithm = 0;
    uint32_t denominator = 0;
    uint32_t ranking = 0;
    uint32_t indices = 0;
    uint32_t mask = 0;
    uint32_t selected = 0;
    uint32_t selected_ids = 0;
    uint32_t score_offsets = 0;
    uint32_t sums = 0;
    uint32_t pair_offsets = 0;
    uint32_t packing = 0;
    uint32_t out_ids = 0;
    uint32_t out_weights = 0;
    uint32_t local_hist = 0;
    uint32_t select_addr = 0;
    uint32_t output_stride = 0;

#if defined(__CCE_AICORE__)
    __aicore__
#endif
    constexpr uint32_t take(uint32_t size) {
        const uint32_t at = bytes;
        bytes += align_up(size, 32);
        return at;
    }

#if defined(__CCE_AICORE__)
    __aicore__
#endif
    constexpr Phase1UbLayout(uint32_t rows, uint32_t experts, uint32_t topk,
                             uint32_t local_experts, uint32_t k_split) {
        const uint32_t tensor = rows * experts * sizeof(float);
        x = take(tensor);
        if (k_split > 1) {
            partial0 = take(tensor);
            partial1 = take(tensor);
        }
        score = take(tensor);
        bias = take(tensor);
        alternate = take(tensor);
        exponential = take(tensor);
        one_plus_exp = take(tensor);
        logarithm = take(tensor);
        denominator = take(tensor);
        ranking = take(tensor);
        indices = take(tensor);
        mask = take((rows * experts + 7) / 8);
        selected = take(rows * router_layout::kMaxTopK * sizeof(float));
        selected_ids = take(rows * router_layout::kMaxTopK * sizeof(int32_t));
        score_offsets = take(rows * router_layout::kMaxTopK * sizeof(uint32_t));
        sums = take(32);
        pair_offsets = take(router_layout::kMaxTopK * sizeof(uint32_t));
        packing = take(rows * topk * sizeof(uint32_t));
        output_stride = align_up(rows * topk, 8);
        out_ids = take(output_stride * sizeof(int32_t));
        out_weights = take(output_stride * sizeof(float));
        const uint32_t p_local = align_up(local_experts, 64);
        const uint32_t h_local = router_bucket::histogram_stride(local_experts);
        const uint32_t hist_elems = p_local > h_local ? p_local : h_local;
        local_hist = take(align_up(hist_elems * sizeof(int32_t), 64));
        select_addr = take(32);
    }
};

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline constexpr uint32_t phase1_tile_rows(uint32_t experts, uint32_t topk,
                                           uint32_t local_experts, uint32_t k_split) {
    uint32_t rows = router_layout::kMaxTileRows;
    while (rows > 1 &&
           (rows * uint64_t(experts) > router_layout::kPreferredTileElements ||
            Phase1UbLayout(rows, experts, topk, local_experts, k_split).bytes > arch2201::kUbBytes))
        rows /= 2;
    return rows;
}

// Phase 2 & Phase 3 AIV UB layout (reuses entire UB after kHistReady barrier).
struct Phase2UbLayout {
    static constexpr uint32_t kChunk = router_bucket::kChunk; // 8192
    uint32_t p_local = 0;
    uint32_t b_local = 0;
    uint32_t h_local = 0;

    uint32_t counts = 0;
    uint32_t starts = 0;
    uint32_t scan_a = 0;
    uint32_t scan_b = 0;
    uint32_t indices = 0;
    uint32_t bytes_idx = 0;
    uint32_t addresses = 0;
    uint32_t offsets = 0;
    uint32_t metadata = 0;
    uint32_t hist_buf = 0;
    uint32_t hist_batch_rows = 0;

    uint32_t p3_ids = 0;
    uint32_t p3_indices = 0;
    uint32_t p3_selected = 0;
    uint32_t p3_output = 0;
    uint32_t p3_mask = 0;
    uint32_t p3_gather_addr = 0;
    bool p3_has_separate_gather_addr = false;

    uint32_t owned = 0;
    uint32_t total_bytes = 0;

#if defined(__CCE_AICORE__)
    __aicore__
#endif
    constexpr Phase2UbLayout(uint32_t local_experts, uint32_t aiv_workers) {
        p_local = align_up(local_experts, 64);
        b_local = p_local * sizeof(int32_t);
        h_local = router_bucket::histogram_stride(local_experts);

        counts = 0;
        starts = counts + b_local;
        scan_a = starts + b_local;
        scan_b = scan_a + 2 * b_local;
        indices = scan_b + 2 * b_local;
        bytes_idx = indices + b_local;
        addresses = bytes_idx + b_local;
        offsets = addresses + b_local;
        metadata = offsets + align_up((local_experts + 1) * sizeof(int32_t), 32);
        const uint32_t tables_end =
            align_up(metadata + (local_experts + 1) * 4 * sizeof(int32_t), 64);

        p3_ids = 0;
        p3_indices = 4 * kChunk;
        p3_selected = 8 * kChunk;
        p3_output = 12 * kChunk;
        p3_mask = 16 * kChunk;
        const uint32_t p3_base_end = align_up(p3_mask + kChunk / 8, 64);

        const uint32_t owned_bytes = align_up(local_experts * sizeof(int32_t), 64);
        const uint32_t p3_with_addr_end = p3_base_end + 4 * kChunk;
        if (p3_with_addr_end + owned_bytes <= arch2201::kUbBytes &&
            tables_end + h_local * sizeof(int32_t) + owned_bytes <= arch2201::kUbBytes) {
            p3_gather_addr = p3_base_end;
            p3_has_separate_gather_addr = true;
            const uint32_t min_owned =
                tables_end > p3_with_addr_end ? tables_end : p3_with_addr_end;
            owned = min_owned;
            if (owned + owned_bytes > arch2201::kUbBytes)
                owned = uint32_t(arch2201::kUbBytes) - owned_bytes;
        } else {
            p3_gather_addr = p3_ids;
            p3_has_separate_gather_addr = false;
            const uint32_t min_owned = tables_end > p3_base_end ? tables_end : p3_base_end;
            owned = min_owned;
        }
        const uint32_t top_owned =
            (uint32_t(arch2201::kUbBytes) >= owned_bytes)
                ? (uint32_t(arch2201::kUbBytes) - owned_bytes) / 64 * 64
                : owned;
        if (top_owned > owned)
            owned = top_owned;
        hist_buf = tables_end;
        const uint32_t row_bytes = h_local * sizeof(int32_t);
        const uint32_t avail = owned > hist_buf ? (owned - hist_buf) : 0;
        const uint32_t max_rows = row_bytes ? (avail / row_bytes) : 0;
        hist_batch_rows = max_rows > aiv_workers ? aiv_workers : max_rows;
        total_bytes = owned + owned_bytes;
    }
};

#if !defined(__CCE_AICORE__)
inline Plan choose_plan(int64_t rows, uint32_t hidden, uint32_t experts, uint32_t topk,
                        int32_t first_expert, uint32_t local_experts, uint32_t aic_cores,
                        int64_t dp_stride, bool has_dp, bool dp_int64) {
    Plan p{};
    p.rows = rows;
    p.dp_stride = dp_stride;
    p.first_expert = first_expert;
    p.hidden = hidden;
    p.experts = experts;
    p.topk = topk;
    p.local_experts = local_experts;
    p.has_dp = has_dp;
    p.dp_int64 = dp_int64;

    const uint32_t max_aic = aic_cores > kMaxAicWorkers ? kMaxAicWorkers : aic_cores;
    const uint32_t k_blocks_16 = hidden / 16u;

    auto pick_ksplit = [&](uint32_t budget) -> uint32_t {
        uint32_t cap = budget;
        if (cap > k_blocks_16)
            cap = k_blocks_16;
        if (cap == 0)
            cap = 1;
        // Prefer exact divisors of hidden/256 so every K-split has identical 256-aligned panels.
        const uint32_t total_256 = hidden / 256u;
        if (total_256 >= 1 && hidden % 256u == 0) {
            for (uint32_t ks = cap; ks >= 1; --ks) {
                if (total_256 % ks == 0)
                    return ks;
            }
        }
        return cap;
    };

    uint32_t tm = 64, tn = 64, pm = 1, pn = 1, k_split = 1;
    bool prefer_pin = false;

    if (rows <= 64) {
        // Regime S (B=1..8 Decode): 1 wave, keep K_split <= 5 for low FIX/AIV-reduce overhead.
        // Empirically tuned on 910B3:
        //   E=384: TM=64, TN=128, pm=1, pn=3, K_split=4 (12 AIC, 1.71x)
        //   E=128: TM=64, TN=128, pm=1, pn=1, K_split=5 (5 AIC, contiguous FIX, 1.70x)
        tm = 64;
        pm = 1;
        tn = (experts % 128 == 0) ? 128u : 64u;
        pn = experts / tn;
        const uint32_t ks_cap = (experts == 384) ? 4u : 5u;
        const uint32_t budget = max_aic / pn;
        k_split = pick_ksplit(budget < ks_cap ? budget : ks_cap);
        prefer_pin = (pn == 1);
    } else if (rows <= 1536) {
        // Regime M (B=16..128 Decode): 1C2V 3-slot wave-pipelined, L1-pinned W_gate across waves.
        // Empirically tuned on 910B3:
        //   E=384: TM=128, TN=192, pm=2, pn=2, K_split=5 (20 AIC, W=384KiB pinned, 1.36x)
        //   E=128: TM=128, TN=128, pm=2, pn=1, K_split=5 (10 AIC, W=256KiB pinned, 1.40x)
        if (experts == 384) {
            tn = 192;
        } else if (experts % 128 == 0) {
            tn = 128;
        } else if (experts % 192 == 0) {
            tn = 192;
        } else {
            tn = 64;
        }
        pn = experts / tn;
        tm = (128ULL * tn * sizeof(float) <= arch2201::kL0CBytes) ? 128u : 64u;
        pm = (max_aic >= 2u * pn) ? 2u : 1u;
        const uint32_t budget = max_aic / (pm * pn);
        k_split = pick_ksplit(budget < 5u ? budget : 5u);
        prefer_pin = true;
    } else {
        // Regime L (Prefill, M > 1536): 20-AIC wave-pipelined with K_split=2 (W_M=640, 3.75MiB bridge).
        // Empirically tuned on 910B3:
        //   E=384: TM=128, TN=192, pm=5, pn=2, K_split=2 (20 AIC, panel_k=256, 1.51x)
        //   E=128: TM=128, TN=128, pm=2, pn=1, K_split=5 (10 AIC, W=256KiB pinned)
        if (experts == 128) {
            tn = 128;
            pn = 1;
            tm = 128;
            pm = (max_aic >= 2u) ? 2u : 1u;
            const uint32_t budget = max_aic / pm;
            k_split = pick_ksplit(budget < 5u ? budget : 5u);
            prefer_pin = true;
        } else {
            tn = (experts % 192 == 0) ? 192u : ((experts % 128 == 0) ? 128u : 64u);
            pn = experts / tn;
            const uint32_t budget = max_aic / pn;
            k_split = (budget >= 4u) ? pick_ksplit(2u) : 1u;
            pm = budget / k_split;
            if (pm == 0)
                pm = 1;
            const bool can_128 = (128ULL * tn * sizeof(float) <= arch2201::kL0CBytes &&
                                  2ULL * (128ULL + tn) * 256ULL * 2ULL <= arch2201::kL1Bytes);
            tm = (can_128 && pm * 128u <= 1280u) ? 128u : 64u;
            prefer_pin = false;
        }
    }

    const uint32_t slice_k = max_slice_k(hidden, k_split);
    const uint64_t w_pin_bytes = uint64_t(tn) * uint64_t(slice_k) * sizeof(bfloat16_t);
    bool pin_w = false;
    uint32_t panel_k = 64;

    if (prefer_pin) {
        for (uint32_t cand : {256u, 128u, 64u}) {
            if (cand > slice_k && cand > 64u)
                continue;
            if (slice_k >= cand && slice_k % cand != 0)
                continue;
            const uint64_t a_bytes =
                uint64_t(kSlots) * uint64_t(tm) * uint64_t(cand) * sizeof(bfloat16_t);
            if (w_pin_bytes + a_bytes <= arch2201::kL1Bytes) {
                pin_w = true;
                panel_k = cand;
                break;
            }
        }
    }
    if (!pin_w) {
        panel_k = 64u;
        for (uint32_t cand : {256u, 128u, 64u}) {
            if (2ULL * (uint64_t(tm) + uint64_t(tn)) * uint64_t(cand) * sizeof(bfloat16_t) <=
                arch2201::kL1Bytes) {
                panel_k = cand;
                break;
            }
        }
    }

    const uint32_t dot_k = (2u * tn * 64u * 2u <= arch2201::kL0BBytes &&
                            2u * tm * 64u * 2u <= arch2201::kL0ABytes && panel_k >= 64u)
                               ? 64u
                               : 32u;

    p.tile_m = tm;
    p.tile_n = tn;
    p.pm = pm;
    p.pn = pn;
    p.k_split = k_split;
    p.panel_k = panel_k;
    p.dot_k = dot_k;
    p.pin_weight_l1 = pin_w;
    p.aic_workers = pm * pn * k_split;
    p.aiv_workers = 2u * p.aic_workers;
    return p;
}
#endif

} // namespace mega_gate
