#pragma once
#include <common/device.h>
#include <qwen4_common/vec_ops.h>
#include <qwen4_gdn/layout.h>

namespace qwen4_gdn::state_scan {
using namespace AscendC;
using namespace qwen4_common;
constexpr uint32_t kHv = QWEN4_GDN_HV;
constexpr uint32_t kStateBf16 = QWEN4_GDN_STATE_BF16;
constexpr uint32_t kHasInit = QWEN4_GDN_HAS_INIT;
constexpr uint32_t kUseStateIdx = QWEN4_GDN_USE_STATE_IDX;
constexpr uint32_t kWorkers = QWEN4_GDN_WORKERS;
using Plan = ScanOutPlan;
static_assert(Plan::fits(), "ScanOutPlan exceeds on-chip memory");

// A pair of independent heads shares a core when there are more heads
// than cores. Issue WS for both before consuming either residual, and dS
// for both before waiting on the next states.
constexpr uint32_t kGroup = scan_heads(kHv, kWorkers);
constexpr uint32_t kGroups = kHv / kGroup;
constexpr uint16_t kFlagSReady = 0;
constexpr uint16_t kFlagWsReady = 2;
constexpr uint16_t kFlagUnewReady = 4;
constexpr uint16_t kFlagDsReady = 6;

__aicore__ inline int32_t first_chunk(__gm__ int32_t *seq, int64_t b) {
    int32_t first = 0;
    for (int64_t i = 0; i < b; ++i) {
        const int32_t len = seq[i + 1] - seq[i];
        if (len > 0)
            first += (len + 63) / 64;
    }
    return first;
}

__aicore__ inline void broadcast_decay(__ubuf__ float *dst, __ubuf__ float *src) {
    asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(dst), reinterpret_cast<__ubuf__ uint32_t *>(src),
             1, 8, 1);
}

// Convert a [Rows,128] FP32 slice directly to [8,Rows,16] BF16. VCONV
// writes four column blocks per instruction. One pad block avoids the slow
// power-of-two destination stride. MTE3 skips it and interleaves the lanes.
template <uint32_t Rows>
__aicore__ inline void publish_nz(__gm__ bfloat16_t *dst, __ubuf__ bfloat16_t *bf,
                                  __ubuf__ float *src) {
    constexpr uint32_t pitch = Rows + 1;
    asc_float2bfloat16_rn(bf, src, Rows, pitch, 1, 1, 16);
    asc_float2bfloat16_rn(bf + 4 * pitch * 16, src + 64, Rows, pitch, 1, 1, 16);
    native_device::pipe_fence<PIPE_V, PIPE_MTE3, 1>();
    asc_copy_ub2gm(dst, bf, 8, Rows, 1, Rows);
}

// WH and dS release the previous H and R slots respectively. A caller's
// tracked snapshot table always retains the original row-major layout.
__aicore__ inline void publish_history(__gm__ bfloat16_t *dst, __ubuf__ bfloat16_t *bf,
                                       __ubuf__ float *src, bool tracked) {
    if (!tracked) {
        publish_nz<Plan::kHRows>(dst, bf, src);
        return;
    }
    asc_float2bfloat16_rn(bf, src, 8192u);
    reset_mask_full();
    native_device::pipe_fence<PIPE_V, PIPE_MTE3, 1>();
    asc_copy_ub2gm(dst, bf, 16384u);
}

__aicore__ inline void aiv_run(GM_ADDR u_, GM_ADDR decay_, GM_ADDR init_s_, GM_ADDR final_s_,
                               GM_ADDR state_idx_, GM_ADDR snapshots, GM_ADDR cu_seqlens_,
                               GM_ADDR ws_, int64_t bs, int64_t slot_stride_elems) {
    const int64_t core = GetBlockIdx() / 2;
    const uint32_t sub = uint32_t(GetBlockIdx() & 1);
    auto u = reinterpret_cast<__gm__ bfloat16_t *>(u_);
    auto g = reinterpret_cast<__gm__ float *>(decay_);
    auto seq = reinterpret_cast<__gm__ int32_t *>(cu_seqlens_);
    auto slots = reinterpret_cast<__gm__ int32_t *>(state_idx_);
    auto ws = reinterpret_cast<__gm__ uint8_t *>(ws_) + core * int64_t(Plan::kWsCoreBytes);
    auto h = reinterpret_cast<__gm__ bfloat16_t *>(snapshots ? snapshots : ws + Plan::ws_h) +
             sub * (snapshots ? 8192 : Plan::kHRows * 16);
    auto vn = reinterpret_cast<__gm__ bfloat16_t *>(ws + Plan::ws_r) + sub * Plan::kRRows * 16;
    auto ws_ws = reinterpret_cast<__gm__ float *>(ws + Plan::ws_ws) + sub * 4096;
    auto ws_ds = reinterpret_cast<__gm__ float *>(ws + Plan::ws_ds) + sub * 8192;
    auto ub_u = native_device::ub_ptr<bfloat16_t>(Plan::ub_u_bf);
    auto ub_v = native_device::ub_ptr<bfloat16_t>(Plan::ub_unew_bf);
    auto ub_s = native_device::ub_ptr<bfloat16_t>(Plan::ub_s_bf);
    auto glast = native_device::ub_ptr<float>(Plan::ub_glast);
    auto decay = glast + 16;
    auto state = native_device::ub_ptr<float>(Plan::ub_s_f);
    auto ds = native_device::ub_ptr<float>(Plan::ub_ds_f);
    auto uf = native_device::ub_ptr<float>(Plan::ub_u_f);
    // Both WH halves fit in the dS buffer before the first state update.
    // This lets MTE2 fetch the second product while V computes the first R.
    auto prod = ds;
    // The first conversion may use the explicit repeat form.
    reset_mask_full();
    dcci(reinterpret_cast<__gm__ int64_t *>(0), cache_line_t::ENTIRE_DATA_CACHE,
         dcci_dst_t::CACHELINE_OUT);
    for (int64_t task = core; task < bs * kGroups; task += kWorkers) {
        const int64_t b = task / kGroups;
        const int32_t nt = (seq[b + 1] - seq[b] + 63) / 64;
        if (nt <= 0)
            continue;
        const int64_t hv = task % kGroups * kGroup;
        const int64_t slot = kUseStateIdx ? int64_t(slots[b]) : b;
        const int64_t s0 = slot * slot_stride_elems + hv * 16384 + sub * 8192;
        int64_t cid = int64_t(first_chunk(seq, b)) * kHv + hv;
#pragma unroll
        for (uint32_t i = 0; i < kGroup; ++i) {
            auto s = state + i * 8192;
            auto bf = ub_s + i * Plan::kHElems;
            if (kHasInit && slot >= 0) {
                const int64_t off = s0 + i * 16384;
                if constexpr (kStateBf16) {
                    asc_copy_gm2ub(bf, reinterpret_cast<__gm__ bfloat16_t *>(init_s_) + off,
                                   16384u);
                    native_device::pipe_fence<PIPE_MTE2, PIPE_V, 0>();
                    asc_bfloat162float(s, bf, 8192u);
                    reset_mask_full();
                    pipe_barrier(PIPE_V);
                } else {
                    asc_copy_gm2ub(s, reinterpret_cast<__gm__ float *>(init_s_) + off, 32768u);
                    native_device::pipe_fence<PIPE_MTE2, PIPE_V, 0>();
                }
            } else {
                asc_duplicate(s, 0.0f, 8192u);
                reset_mask_full();
                pipe_barrier(PIPE_V);
            }
            publish_history(h + ((snapshots ? cid : 0) + i) * 16384, bf, s, snapshots != nullptr);
            CrossCoreSetFlag<2, PIPE_MTE3>(kFlagSReady + i);
        }

        // Split U and WH by token. Each lane writes one half of every
        // 16-column block of R, directly in the Cube's L1 format.
        asc_copy_gm2ub(ub_u, u + cid * 8192 + sub * 4096, kGroup, 256, 256, 0);
        asc_copy_gm2ub(glast, g + cid * 8, kGroup * 32u);
        for (int32_t lc = 0; lc < nt; ++lc, cid += kHv) {
            native_device::pipe_fence<PIPE_MTE2, PIPE_V, 1>();
            // Prepare has already evaluated exp(min(g_cum, 80)) for Qd.
#pragma unroll
            for (uint32_t i = 0; i < kGroup; ++i)
                broadcast_decay(decay + i * 64, glast + i * 8);
            pipe_barrier(PIPE_V);
#pragma unroll
            for (uint32_t i = 0; i < kGroup; ++i) {
                auto s = state + i * 8192;
                asc_mul(s, s, decay + i * 64 + 56, 128, 1, 1, 0, 8, 8, 0);
            }
            asc_bfloat162float(uf, ub_u, 4096u);
            reset_mask_full();
#pragma unroll
            for (uint32_t i = 0; i < kGroup; ++i) {
                CrossCoreWaitFlag<2, PIPE_MTE2>(kFlagWsReady + i);
                asc_copy_gm2ub(prod + i * 4096, ws_ws + i * 8192, 16384u);
                native_device::pipe_fence<PIPE_MTE2, PIPE_V, 1>();
                pipe_barrier(PIPE_V);
                asc_sub(uf, uf, prod + i * 4096, 64, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                publish_nz<Plan::kRRows>(vn + i * 8192, ub_v + i * Plan::kRElems, uf);
                CrossCoreSetFlag<2, PIPE_MTE3>(kFlagUnewReady + i);
                if (i + 1 < kGroup) {
                    pipe_barrier(PIPE_V);
                    asc_bfloat162float(uf, ub_u + 4096, 4096u);
                    reset_mask_full();
                }
            }

            native_device::pipe_fence<PIPE_V, PIPE_MTE2, 1>();
            if (lc + 1 < nt) {
                asc_copy_gm2ub(ub_u, u + (cid + kHv) * 8192 + sub * 4096, kGroup, 256, 256, 0);
                asc_copy_gm2ub(glast, g + (cid + kHv) * 8, kGroup * 32u);
            }
#pragma unroll
            for (uint32_t i = 0; i < kGroup; ++i) {
                auto s = state + i * 8192;
                auto bf = ub_s + i * Plan::kHElems;
                CrossCoreWaitFlag<2, PIPE_MTE2>(kFlagDsReady + i);
                asc_copy_gm2ub(ds, ws_ds + i * 16384, 32768u);
                native_device::pipe_fence<PIPE_MTE2, PIPE_V, 2>();
                asc_add(s, s, ds, 128, 1, 1, 1, 8, 8, 8);
                native_device::pipe_fence<PIPE_V, PIPE_MTE2, 2>();
                pipe_barrier(PIPE_V);
                if (lc + 1 < nt) {
                    publish_history(h + ((snapshots ? cid + kHv : 0) + i) * 16384, bf, s,
                                    snapshots != nullptr);
                    CrossCoreSetFlag<2, PIPE_MTE3>(kFlagSReady + i);
                } else if (slot >= 0) {
                    const int64_t off = s0 + i * 16384;
                    if constexpr (kStateBf16) {
                        asc_float2bfloat16_rn(bf, s, 8192u);
                        reset_mask_full();
                        native_device::pipe_fence<PIPE_V, PIPE_MTE3, 2>();
                        asc_copy_ub2gm(reinterpret_cast<__gm__ bfloat16_t *>(final_s_) + off, bf,
                                       16384u);
                    } else {
                        native_device::pipe_fence<PIPE_V, PIPE_MTE3, 2>();
                        asc_copy_ub2gm(reinterpret_cast<__gm__ float *>(final_s_) + off, s, 32768u);
                    }
                }
            }
        }
        native_device::pipe_fence<PIPE_MTE3, PIPE_V, 3>();
        native_device::pipe_fence<PIPE_MTE3, PIPE_MTE2, 3>();
    }
    native_device::pipe_fence<PIPE_MTE3, PIPE_S, 7>();
}

} // namespace qwen4_gdn::state_scan
