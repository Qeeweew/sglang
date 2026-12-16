#pragma once
// Shared V4.1 (B=4, H=5120) mixed AIC+AIV Cube projection & Sinkhorn pipeline
// used by both mhc/mega_mixed.asc and mhc/stats.asc.
#include <common/cube.h>
#include <mhc/mega_common.h>

namespace mhc {
using namespace AscendC;
using native_device::ub_ptr;

inline constexpr uint32_t kTileRows = MHC_TILE_ROWS;
inline constexpr uint32_t kHalfRows = kTileRows / 2;
inline constexpr uint32_t kL1TileK = MHC_L1_TILE_K;
inline constexpr uint32_t kSplits = MHC_SPLITS;
inline constexpr uint32_t kRowGroups = MHC_ROW_GROUPS;
inline constexpr uint32_t kCubeGroups = kSplits * kRowGroups;
inline constexpr uint32_t kAivWorkers = kCubeGroups * 2;
inline constexpr uint32_t kTileH = mega_tile_h(kSplits);
inline constexpr uint32_t kL1Steps = kTileH / kL1TileK;
inline constexpr uint32_t kMmadChunks = kL1TileK / kMmadK;
inline constexpr uint32_t kFnSlots = kSplits >= 10 ? kMegaBranches : kSlots;

static_assert(kTileRows % kMatrixRows == 0 && kTileRows <= 64);
static_assert(kHalfRows <= 32);
static_assert(kTileH == 256 || kTileH == 512 || kTileH == 1024);
static_assert(kTileH % kL1TileK == 0 && kL1TileK % kMmadK == 0);
static_assert(kSplits == 1 || kSplits == 5 || kSplits == 10 || kSplits == 20);
static_assert(uint64_t(kSlots) * kTileRows * kL1TileK * kFp32Bytes +
                  uint64_t(kFnSlots) * kMegaProjStride * kTileH * kFp32Bytes <=
              arch2201::kL1Bytes);
static_assert(uint64_t(kSlots) * kTileRows * kMmadK * kFp32Bytes <= arch2201::kL0ABytes);
static_assert(uint64_t(kSlots) * kMegaProjStride * kMmadK * kFp32Bytes <= arch2201::kL0BBytes);
static_assert(uint64_t(kTileRows) * kMegaProjStride * kFp32Bytes <= arch2201::kL0CBytes);

enum MegaRingFlag : uint16_t {
    InputReady = 0,
    InputFree = 2,
    ProductReady = 4,
    ProductFree = 6
};

// Shared Sinkhorn / hc_sq UB offsets respected by both MegaMixedUb and StatsUb.
struct MegaSinkhornUb {
    // Bank 0 [0x00000, 0x10000)
    static constexpr uint32_t kSinkBatchA  = 0x00000; // 3072 B -> 0x00C00
    static constexpr uint32_t kSinkTmpA    = 0x00C00; // up to 10*1024 = 10240 B -> 0x03400
    static constexpr uint32_t kRow1ProjBuf = 0x00000; // 20*32*4 = 2560 B -> 0x00A00
    static constexpr uint32_t kHcSqUb      = 0x0AC00; // [64] FP32 (256 B)
    static constexpr uint32_t kHcAcc       = 0x0AE00; // up to [32, 64] FP32 = 8192 B -> 0x0CE00
    static constexpr uint32_t kMode1HcAll  = 0x0AE00; // up to 5*384*4 = 7680 B -> 0x0CC00

    // Bank 1 [0x10000, 0x20000)
    static constexpr uint32_t kSinkConst   = 0x1B800; // 8192 B (BG0) -> 0x1D800

    // Bank 2 [0x20000, 0x2FF00)
    static constexpr uint32_t kSinkBatchB  = 0x20000; // 3072 B -> 0x20C00
    static constexpr uint32_t kSinkTmpB    = 0x20C00; // 5120 B -> 0x22000
    static constexpr uint32_t kRow1Work    = 0x20000; // 1280 B -> 0x20500
};

static_assert(in_ub_bank(MegaSinkhornUb::kMode1HcAll, 8192, 0));
static_assert(in_ub_bank(MegaSinkhornUb::kSinkConst, 8192, 1));

// Even row partition for Mode B2 (kSplits == 1) so all 20 AICs & 40 AIVs stay balanced.
__aicore__ __attribute__((always_inline)) inline void mode2_group_slice(uint64_t rows, uint32_t group, uint64_t &g_begin,
                                         uint64_t &g_rows, uint32_t &tasks) {
    const uint64_t q = rows / kRowGroups;
    const uint64_t rem = rows % kRowGroups;
    g_begin = uint64_t(group) * q + (group < rem ? group : rem);
    g_rows = q + (group < rem ? 1 : 0);
    tasks = uint32_t((g_rows + kTileRows - 1) / kTileRows);
}

class CubeMega {
    static constexpr TEventID kStatePublished = 0;
    static constexpr TEventID kL1ACreditBase = 0; // EVENT_ID 0..1
    static constexpr TEventID kFnCreditBase = 2;  // EVENT_ID 2..3 (kFnSlots == 2)
    static constexpr TEventID kL1AReadyBase = 0;  // EVENT_ID 0..1
    static constexpr TEventID kFnReadyBase = 2;   // EVENT_ID 2..5 (up to 4 slots)
    static constexpr TEventID kOpCreditBase = 0;  // EVENT_ID 0..1
    static constexpr TEventID kOpReadyBase = 0;   // EVENT_ID 0..1
    static constexpr TEventID kProdReady = 0;
    static constexpr TEventID kAccFree = 0;

    static constexpr uint32_t kL1ASlotBytes = kTileRows * kL1TileK * kFp32Bytes;
    static constexpr uint32_t kFnSlotBytes = kMegaProjStride * kTileH * kFp32Bytes;

    __aicore__ static __cbuf__ float *l1a_ptr(uint32_t slot) {
        return reinterpret_cast<__cbuf__ float *>(uint64_t(slot) * kL1ASlotBytes);
    }
    __aicore__ static __cbuf__ float *fn_l1_ptr(uint32_t slot) {
        return reinterpret_cast<__cbuf__ float *>(
            uint64_t(kSlots) * kL1ASlotBytes + uint64_t(slot) * kFnSlotBytes);
    }
    __aicore__ static __ca__ float *l0a_ptr(uint32_t slot) {
        return reinterpret_cast<__ca__ float *>(uint64_t(slot) * kTileRows * kMmadK * kFp32Bytes);
    }
    __aicore__ static __cb__ float *l0b_ptr(uint32_t slot) {
        return reinterpret_cast<__cb__ float *>(
            uint64_t(slot) * kMegaProjStride * kMmadK * kFp32Bytes);
    }
    __aicore__ static __cc__ float *l0c_ptr() {
        return reinterpret_cast<__cc__ float *>(uint64_t(0));
    }

    __aicore__ static void load_fn_branch_2slot(__gm__ float *fn_gm, uint32_t panel,
                                                uint32_t branch, uint32_t fn_slot) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(kFnCreditBase + fn_slot));
        asc_copy_gm2l1_nd2nz(fn_l1_ptr(fn_slot),
                             fn_gm + uint64_t(branch) * kMegaWidth + uint64_t(panel) * kTileH, 1,
                             uint16_t(kMegaProjCols), uint16_t(kTileH), 0,
                             uint16_t(kMegaInputWidth), uint16_t(kMegaProjStride), 1, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(kFnReadyBase + fn_slot));
    }

  public:
    __aicore__ explicit CubeMega() {
        InitSocState();
        SetSaturationFlag<SaturationMode::FLOAT>(false);
        SetHF32Mode(HF32Mode::DISABLE);
        set_l3d_rpt(uint64_t(1) << 16);
        set_fmatrix(uint64_t(kTileRows) | (uint64_t(1) << 16));
        native_device::pipe_fence<PIPE_S, PIPE_MTE1, kStatePublished>();

        asc_set_l0c_copy_params(1, 0, 0);
        pipe_barrier(PIPE_FIX);

        for (uint32_t slot = 0; slot < kSlots; ++slot) {
            set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(kL1ACreditBase + slot));
            if constexpr (kFnSlots == kSlots)
                set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(kFnCreditBase + slot));
            set_flag(PIPE_M, PIPE_MTE1, ::event_t(kOpCreditBase + slot));
        }
        set_flag(PIPE_FIX, PIPE_M, ::event_t(kAccFree));
    }

    __aicore__ void run(GM_ADDR fn_addr, GM_ADDR ws_addr, uint32_t group, uint64_t rows,
                        uint64_t padded_rows) {
        uint32_t split = 0, rg = group, tasks = 0;
        if constexpr (kSplits > 1) {
            const uint32_t row_tiles = uint32_t((rows + kTileRows - 1) / kTileRows);
            split = group / kRowGroups;
            rg = group % kRowGroups;
            tasks = row_tiles > rg ? (row_tiles - rg + kRowGroups - 1) / kRowGroups : 0;
        } else {
            uint64_t g_begin = 0, g_rows = 0;
            mode2_group_slice(rows, group, g_begin, g_rows, tasks);
        }

        auto fn_gm = reinterpret_cast<__gm__ float *>(fn_addr);
        const MegaMixedWorkspaceLayout ws(padded_rows, kTileRows, kSplits, kCubeGroups);
        auto bridge_gm = reinterpret_cast<__gm__ float *>(ws_addr + ws.bridge_offset) +
                         uint64_t(group) * ws.bridge_group_floats;
        auto prod_gm = reinterpret_cast<__gm__ float *>(ws_addr + ws.prod_offset) +
                       uint64_t(group) * ws.prod_group_floats;
        auto proj_gm = reinterpret_cast<__gm__ float *>(ws_addr + ws.proj_offset);

        constexpr uint32_t kPanelsPerTask = kSplits > 1 ? 1 : kMegaPanels;
        const uint32_t total_steps = tasks * kPanelsPerTask;
        constexpr uint32_t kTotalSubTiles = kMegaBranches * kL1Steps;

        // Cols [0..23] of fn_l1 are fully overwritten by nd2nz; cols [24..31] are never read.
        if constexpr (kFnSlots == kMegaBranches) {
            if (tasks > 0) {
#pragma unroll
                for (uint32_t b = 0; b < kMegaBranches; ++b) {
                    asc_copy_gm2l1_nd2nz(fn_l1_ptr(b),
                                         fn_gm + uint64_t(b) * kMegaWidth +
                                             uint64_t(split) * kTileH,
                                         1, uint16_t(kMegaProjCols), uint16_t(kTileH), 0,
                                         uint16_t(kMegaInputWidth), uint16_t(kMegaProjStride), 1,
                                         0);
                    set_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(kFnReadyBase + b));
                }
            }
        }

        for (uint32_t task = 0; task < tasks; ++task) {
            const uint32_t prod_slot = task & 1;
            const uint32_t rt = rg + task * kRowGroups;

            for (uint32_t lp = 0; lp < kPanelsPerTask; ++lp) {
                const uint32_t panel = kSplits > 1 ? split : lp;
                const uint32_t step = task * kPanelsPerTask + lp;
                const uint32_t b_slot = step & 1;
                auto bridge_slot = bridge_gm + uint64_t(b_slot) * ws.bridge_slot_floats;

                if constexpr (kFnSlots == kSlots) {
                    load_fn_branch_2slot(fn_gm, panel, 0, 0);
                    load_fn_branch_2slot(fn_gm, panel, 1, 1);
                }
                CrossCoreWaitFlag<2, PIPE_MTE2>(InputReady + b_slot);

                if (lp == 0)
                    wait_flag(PIPE_FIX, PIPE_M, ::event_t(kAccFree));

                uint32_t op_seq = 0;
                for (uint32_t idx = 0; idx <= kTotalSubTiles; ++idx) {
                    if (idx < kTotalSubTiles) {
                        const uint32_t b = idx / kL1Steps;
                        const uint32_t s = idx % kL1Steps;
                        const uint32_t a_slot = idx & 1;
                        wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(kL1ACreditBase + a_slot));
                        asc_copy_gm2l1_nd2nz(
                            l1a_ptr(a_slot),
                            bridge_slot + uint64_t(b) * kTileRows * kTileH + s * kL1TileK, 1,
                            uint16_t(kTileRows), uint16_t(kL1TileK), 0, uint16_t(kTileH),
                            uint16_t(kTileRows), 1, 0);
                        set_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(kL1AReadyBase + a_slot));

                        if (idx + 1 == kTotalSubTiles && step + kSlots < total_steps)
                            CrossCoreSetFlag<2, PIPE_MTE2>(InputFree + b_slot);
                    }

                    if (idx > 0) {
                        const uint32_t prev = idx - 1;
                        const uint32_t pb = prev / kL1Steps;
                        const uint32_t ps = prev % kL1Steps;
                        const uint32_t pa = prev & 1;
                        const uint32_t pf = (kFnSlots == kMegaBranches) ? pb : (pb & 1);
                        if constexpr (kFnSlots == kMegaBranches) {
                            if (task == 0 && ps == 0)
                                wait_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(kFnReadyBase + pb));
                        } else {
                            if (ps == 0)
                                wait_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(kFnReadyBase + pf));
                        }
                        wait_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(kL1AReadyBase + pa));

#pragma unroll
                        for (uint32_t chunk = 0; chunk < kMmadChunks; ++chunk) {
                            const uint32_t os = (op_seq++) & 1;
                            wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kOpCreditBase + os));
                            asc_copy_l12l0a(l0a_ptr(os), l1a_ptr(pa) + chunk * kMmadK * kTileRows,
                                            kMmadK, kTileRows, 0, 0, 1, 1, 1, 1, 1, 1, false, false,
                                            false, false, kMmadK);
                            asc_copy_l12l0b(
                                l0b_ptr(os),
                                fn_l1_ptr(pf) + (ps * kL1TileK + chunk * kMmadK) * kMegaProjStride,
                                0, uint8_t(kMegaProjStride * kMmadK / (kMatrixRows * kBlockFloats)),
                                1, 0);
                            native_device::pipe_fence<PIPE_MTE1, PIPE_M>(kOpReadyBase + os);
                            const bool init_acc = (lp == 0 && pb == 0 && ps == 0 && chunk == 0);
                            native_device::mmad(l0c_ptr(), l0a_ptr(os), l0b_ptr(os), kTileRows,
                                                kMmadK, kMegaProjStride, 0, init_acc);
                            set_flag(PIPE_M, PIPE_MTE1, ::event_t(kOpCreditBase + os));
                        }
                        set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(kL1ACreditBase + pa));
                        if constexpr (kFnSlots == kSlots) {
                            if (ps + 1 == kL1Steps) {
                                set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(kFnCreditBase + pf));
                                if (pb + 2 < kMegaBranches)
                                    load_fn_branch_2slot(fn_gm, panel, pb + 2, pf);
                            }
                        }
                    }
                }
            }

            native_device::pipe_fence<PIPE_M, PIPE_FIX, kProdReady>();
            if constexpr (kSplits > 1) {
                auto dst = proj_gm +
                           (uint64_t(split) * padded_rows + uint64_t(rt) * kTileRows) *
                               kMegaProjStride;
                asc_copy_l0c2gm(dst, l0c_ptr(), kMegaProjStride, kTileRows, kMegaProjStride,
                                kTileRows, 0, uint64_t(QuantMode_t::NoQuant), 0, false, true);
                set_flag(PIPE_FIX, PIPE_M, ::event_t(kAccFree));
            } else {
                if (task >= kSlots)
                    CrossCoreWaitFlag<2, PIPE_FIX>(ProductFree + prod_slot);
                auto dst = prod_gm + uint64_t(prod_slot) * kTileRows * kMegaProjStride;
                asc_copy_l0c2gm(dst, l0c_ptr(), kMegaProjStride, kTileRows, kMegaProjStride,
                                kTileRows, 0, uint64_t(QuantMode_t::NoQuant), 0, false, true);
                set_flag(PIPE_FIX, PIPE_M, ::event_t(kAccFree));
                CrossCoreSetFlag<2, PIPE_FIX>(ProductReady + prod_slot);
            }
        }

        wait_flag(PIPE_FIX, PIPE_M, ::event_t(kAccFree));
        for (uint32_t slot = 0; slot < kSlots; ++slot) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(kL1ACreditBase + slot));
            if constexpr (kFnSlots == kSlots)
                wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(kFnCreditBase + slot));
            wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kOpCreditBase + slot));
        }

        if constexpr (kSplits > 1) {
            AscendC::SyncAll<false>();
        }

        native_device::pipe_fence<PIPE_MTE2, PIPE_S, 0>();
        native_device::pipe_fence<PIPE_MTE1, PIPE_S, 0>();
        native_device::pipe_fence<PIPE_M, PIPE_S, 0>();
        native_device::pipe_fence<PIPE_FIX, PIPE_S, 0>();
    }
};

// Mode B2 (kSplits == 1) per-task Sinkhorn consuming CubeMega's prod_gm slot.
__aicore__ __attribute__((always_inline)) inline void mega_mode2_sinkhorn(
    __gm__ float *prod_gm, uint32_t prod_slot, uint32_t lane, uint32_t task, uint32_t tasks,
    uint32_t valid_rows, uint64_t aiv_row_base, __ubuf__ float *hc_sq_ub,
    const MegaSinkhornConstUb &sink_c, const MegaSinkhornBatchUb &sink_a,
    const MegaSinkhornBatchUb &sink_b, const MegaSinkhornConstants &sink_sc, float epsilon,
    __gm__ float *next_pre_gm, __gm__ float *next_post_gm, __gm__ float *next_comb_gm) {
    CrossCoreWaitFlag<2, PIPE_MTE2>(ProductReady + prod_slot);
    if (valid_rows > 0) {
        auto p_src = prod_gm + uint64_t(prod_slot) * kTileRows * kMegaProjStride +
                     uint64_t(lane * kHalfRows) * kMegaProjStride;
        constexpr uint32_t kProj8Bytes = 8 * kMegaProjStride * kFp32Bytes;
        native_device::pipe_fence<PIPE_V, PIPE_MTE2, 2>();
        asc_copy_gm2ub(ub_ptr<float>(sink_a.proj), p_src, kProj8Bytes);
        if (valid_rows > 8)
            asc_copy_gm2ub(ub_ptr<float>(sink_b.proj), p_src + 8 * kMegaProjStride, kProj8Bytes);
        if constexpr (kHalfRows > 16) {
            if (valid_rows > 16)
                asc_copy_gm2ub(ub_ptr<float>(MegaSinkhornUb::kSinkTmpA),
                               p_src + 16 * kMegaProjStride, kProj8Bytes);
            if (valid_rows > 24)
                asc_copy_gm2ub(ub_ptr<float>(MegaSinkhornUb::kSinkTmpB),
                               p_src + 24 * kMegaProjStride, kProj8Bytes);
        }
        native_device::pipe_fence<PIPE_MTE2, PIPE_V, 2>();
        if (task + kSlots < tasks)
            CrossCoreSetFlag<2, PIPE_MTE2>(ProductFree + prod_slot);

        auto stat_a = ub_ptr<float>(sink_a.stat);
        auto stat_b = ub_ptr<float>(sink_b.stat);
        {
            const uint32_t valid_a = valid_rows < 8 ? valid_rows : 8;
            const uint32_t valid_b =
                valid_rows > 8 ? (valid_rows < 16 ? valid_rows - 8 : 8) : 0;
            native_device::pipe_fence<PIPE_V, PIPE_S, 0>();
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i)
                stat_a[i] = hc_sq_ub[i];
            if (valid_b > 0) {
#pragma unroll
                for (uint32_t i = 0; i < 8; ++i)
                    stat_b[i] = hc_sq_ub[8 + i];
            }
            native_device::pipe_fence<PIPE_S, PIPE_V, 0>();
            run_sinkhorn_interleaved_2x8(sink_c, sink_a, sink_b, sink_sc, epsilon, aiv_row_base,
                                         valid_a, aiv_row_base + 8, valid_b, next_pre_gm,
                                         next_post_gm, next_comb_gm);
        }
        if constexpr (kHalfRows > 16) {
            if (valid_rows > 16) {
                const uint32_t rem = valid_rows - 16;
                const uint32_t valid_a = rem < 8 ? rem : 8;
                const uint32_t valid_b = rem > 8 ? rem - 8 : 0;
                MegaSinkhornBatchUb sink_a2 = sink_a;
                MegaSinkhornBatchUb sink_b2 = sink_b;
                sink_a2.proj = MegaSinkhornUb::kSinkTmpA;
                sink_b2.proj = MegaSinkhornUb::kSinkTmpB;
                native_device::pipe_fence<PIPE_V, PIPE_S, 0>();
#pragma unroll
                for (uint32_t i = 0; i < 8; ++i)
                    stat_a[i] = hc_sq_ub[16 + i];
                if (valid_b > 0) {
#pragma unroll
                    for (uint32_t i = 0; i < 8; ++i)
                        stat_b[i] = hc_sq_ub[24 + i];
                }
                native_device::pipe_fence<PIPE_S, PIPE_V, 0>();
                run_sinkhorn_interleaved_2x8(sink_c, sink_a2, sink_b2, sink_sc, epsilon,
                                             aiv_row_base + 16, valid_a, aiv_row_base + 24, valid_b,
                                             next_pre_gm, next_post_gm, next_comb_gm);
            }
        }
    } else {
        if (task + kSlots < tasks)
            CrossCoreSetFlag<2, PIPE_MTE2>(ProductFree + prod_slot);
    }
}

// Mode B1 (kSplits > 1) post-SyncAll split-K reduction + Sinkhorn (splits = 20, 10, or 5).
__aicore__ __attribute__((always_inline)) inline void mega_mode1_sinkhorn(
    __gm__ float *ws_proj_gm, __gm__ float *ws_hc_gm, uint32_t rev_id, uint64_t rows,
    uint64_t padded_rows, const MegaSinkhornConstUb &sink_c, const MegaSinkhornBatchUb &sink_a,
    const MegaSinkhornBatchUb &sink_b, const MegaSinkhornConstants &sink_sc, float epsilon,
    __gm__ float *next_pre_gm, __gm__ float *next_post_gm, __gm__ float *next_comb_gm) {
    auto hc_all = ub_ptr<float>(MegaSinkhornUb::kMode1HcAll);
    const uint32_t pr = uint32_t(padded_rows);
    const uint8_t pr_reps = uint8_t(pr / kRepeatFloats);
    const uint64_t num_batches = (rows + 7) / 8;

    if constexpr (kSplits == 20) {
        const uint64_t row = rev_id;
        auto pbuf = ub_ptr<float>(MegaSinkhornUb::kRow1ProjBuf);
        constexpr uint16_t kRowBlks = uint16_t(kMegaProjStride * kFp32Bytes / kDataBlockBytes);
        const uint16_t proj_src_gap = uint16_t((pr - 1) * kRowBlks);

        native_device::pipe_fence<PIPE_V, PIPE_MTE2, 2>();
        asc_copy_gm2ub(pbuf, ws_proj_gm + row * kMegaProjStride, kSplits, kRowBlks, proj_src_gap,
                       0);
        asc_copy_gm2ub(hc_all, ws_hc_gm, kSplits * pr * kFp32Bytes);
        native_device::pipe_fence<PIPE_MTE2, PIPE_V, 2>();

        asc_set_mask_norm();
        asc_set_vector_mask(0, UINT64_MAX);
        asc_add(pbuf, pbuf, pbuf + 10 * 32, 5, 1, 1, 1, 8, 8, 8);
        asc_add(hc_all, hc_all, hc_all + 10 * 64, 10, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        asc_add(pbuf, pbuf, pbuf + 5 * 32, 2, 1, 1, 1, 8, 8, 8);
        asc_add(hc_all, hc_all, hc_all + 5 * 64, 5, 1, 1, 1, 8, 8, 8);
        asc_set_vector_mask(0, 0xFFFFFFFFULL);
        asc_add(pbuf + 4 * 32, pbuf + 4 * 32, pbuf + 9 * 32, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        asc_set_vector_mask(0, UINT64_MAX);
        asc_add(pbuf, pbuf, pbuf + 2 * 32, 1, 1, 1, 1, 8, 8, 8);
        asc_add(hc_all, hc_all, hc_all + 2 * 64, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        asc_add(hc_all, hc_all, hc_all + 1 * 64, 1, 1, 1, 1, 8, 8, 8);
        asc_set_vector_mask(0, 0xFFFFFFFFULL);
        asc_add(pbuf, pbuf, pbuf + 1 * 32, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        asc_set_vector_mask(0, UINT64_MAX);
        asc_add(hc_all, hc_all, hc_all + 4 * 64, 1, 1, 1, 1, 8, 8, 8);
        asc_set_vector_mask(0, 0xFFFFFFFFULL);
        asc_add(pbuf, pbuf, pbuf + 4 * 32, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        native_device::pipe_fence<PIPE_V, PIPE_S, 0>();
        const float hc_val = hc_all[row];
        run_sinkhorn_row1_preloaded(MegaSinkhornUb::kSinkConst, MegaSinkhornUb::kRow1Work, pbuf,
                                    hc_val, sink_sc, epsilon, row, next_pre_gm, next_post_gm,
                                    next_comb_gm);
    } else if constexpr (kSplits == 10) {
        const uint64_t row_a = uint64_t(rev_id) * 8;
        const uint32_t valid_a = uint32_t(rows - row_a < 8 ? rows - row_a : 8);
        auto pa_dst = ub_ptr<float>(sink_a.proj);
        auto pa_tmp = ub_ptr<float>(MegaSinkhornUb::kSinkTmpA);
        constexpr uint16_t kBatchBlks = uint16_t(8 * kMegaProjStride * kFp32Bytes / kDataBlockBytes);
        const uint16_t proj_src_gap = uint16_t((pr - 8) * 4);

        native_device::pipe_fence<PIPE_V, PIPE_MTE2, 2>();
        asc_copy_gm2ub(pa_tmp, ws_proj_gm + row_a * kMegaProjStride, kSplits, kBatchBlks,
                       proj_src_gap, 0);
        asc_copy_gm2ub(hc_all, ws_hc_gm, kSplits * pr * kFp32Bytes);
        native_device::pipe_fence<PIPE_MTE2, PIPE_V, 2>();

        asc_set_mask_norm();
        asc_set_vector_mask(0, UINT64_MAX);
        asc_add(pa_tmp, pa_tmp, pa_tmp + 5 * 256, 20, 1, 1, 1, 8, 8, 8);
        asc_add(hc_all, hc_all, hc_all + 5 * 64, 5, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        asc_add(pa_tmp, pa_tmp, pa_tmp + 2 * 256, 8, 1, 1, 1, 8, 8, 8);
        asc_add(hc_all, hc_all, hc_all + 2 * 64, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        asc_add(pa_tmp, pa_tmp, pa_tmp + 1 * 256, 4, 1, 1, 1, 8, 8, 8);
        asc_add(hc_all, hc_all, hc_all + 1 * 64, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        asc_add(pa_dst, pa_tmp, pa_tmp + 4 * 256, 4, 1, 1, 1, 8, 8, 8);
        asc_add(hc_all, hc_all, hc_all + 4 * 64, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        auto stat_a = ub_ptr<float>(sink_a.stat);
        native_device::pipe_fence<PIPE_V, PIPE_S, 0>();
#pragma unroll
        for (uint32_t i = 0; i < 8; ++i)
            stat_a[i] = hc_all[row_a + i];
        native_device::pipe_fence<PIPE_S, PIPE_V, 0>();

        run_sinkhorn_interleaved_2x8(sink_c, sink_a, sink_b, sink_sc, epsilon, row_a, valid_a, 0,
                                     0, next_pre_gm, next_post_gm, next_comb_gm);
    } else {
        native_device::pipe_fence<PIPE_V, PIPE_MTE2, 2>();
        asc_copy_gm2ub(hc_all, ws_hc_gm, kSplits * pr * kFp32Bytes);
        native_device::pipe_fence<PIPE_MTE2, PIPE_V, 2>();

        asc_set_mask_norm();
        asc_set_vector_mask(0, UINT64_MAX);
        asc_add(hc_all, hc_all, hc_all + pr, pr_reps, 1, 1, 1, kRepeatBlocks, kRepeatBlocks,
                kRepeatBlocks);
        asc_add(hc_all + 2 * pr, hc_all + 2 * pr, hc_all + 3 * pr, pr_reps, 1, 1, 1, kRepeatBlocks,
                kRepeatBlocks, kRepeatBlocks);
        pipe_barrier(PIPE_V);
        asc_add(hc_all, hc_all, hc_all + 2 * pr, pr_reps, 1, 1, 1, kRepeatBlocks, kRepeatBlocks,
                kRepeatBlocks);
        pipe_barrier(PIPE_V);
        asc_add(hc_all, hc_all, hc_all + 4 * pr, pr_reps, 1, 1, 1, kRepeatBlocks, kRepeatBlocks,
                kRepeatBlocks);
        pipe_barrier(PIPE_V);

        constexpr uint16_t kBatchBlks = uint16_t(8 * kMegaProjStride * kFp32Bytes / kDataBlockBytes);
        const uint16_t proj_src_gap = uint16_t((pr - 8) * 4);

        for (uint64_t ba = rev_id; ba < num_batches; ba += 2 * kAivWorkers) {
            const uint64_t row_a = ba * 8;
            const uint32_t valid_a = uint32_t(rows - row_a < 8 ? rows - row_a : 8);
            const uint64_t bb = ba + kAivWorkers;
            const bool has_b = bb < num_batches;
            const uint64_t row_b = has_b ? bb * 8 : 0;
            const uint32_t valid_b = has_b ? uint32_t(rows - row_b < 8 ? rows - row_b : 8) : 0;

            auto pa_dst = ub_ptr<float>(sink_a.proj);
            auto pa_tmp = ub_ptr<float>(MegaSinkhornUb::kSinkTmpA);
            auto pb_dst = ub_ptr<float>(sink_b.proj);
            auto pb_tmp = ub_ptr<float>(MegaSinkhornUb::kSinkTmpB);

            native_device::pipe_fence<PIPE_V, PIPE_MTE2, 2>();
            asc_copy_gm2ub(pa_tmp, ws_proj_gm + row_a * kMegaProjStride, kSplits, kBatchBlks,
                           proj_src_gap, 0);
            if (has_b) {
                asc_copy_gm2ub(pb_tmp, ws_proj_gm + row_b * kMegaProjStride, kSplits, kBatchBlks,
                               proj_src_gap, 0);
            }
            native_device::pipe_fence<PIPE_MTE2, PIPE_V, 2>();

            asc_set_mask_norm();
            asc_set_vector_mask(0, UINT64_MAX);
            asc_add(pa_tmp + 0 * 256, pa_tmp + 0 * 256, pa_tmp + 1 * 256, 4, 1, 1, 1,
                    kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
            asc_add(pa_tmp + 2 * 256, pa_tmp + 2 * 256, pa_tmp + 3 * 256, 4, 1, 1, 1,
                    kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
            if (has_b) {
                asc_add(pb_tmp + 0 * 256, pb_tmp + 0 * 256, pb_tmp + 1 * 256, 4, 1, 1, 1,
                        kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
                asc_add(pb_tmp + 2 * 256, pb_tmp + 2 * 256, pb_tmp + 3 * 256, 4, 1, 1, 1,
                        kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
            }
            pipe_barrier(PIPE_V);
            asc_add(pa_tmp + 0 * 256, pa_tmp + 0 * 256, pa_tmp + 2 * 256, 4, 1, 1, 1,
                    kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
            if (has_b) {
                asc_add(pb_tmp + 0 * 256, pb_tmp + 0 * 256, pb_tmp + 2 * 256, 4, 1, 1, 1,
                        kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
            }
            pipe_barrier(PIPE_V);
            asc_add(pa_dst, pa_tmp + 0 * 256, pa_tmp + 4 * 256, 4, 1, 1, 1, kRepeatBlocks,
                    kRepeatBlocks, kRepeatBlocks);
            if (has_b) {
                asc_add(pb_dst, pb_tmp + 0 * 256, pb_tmp + 4 * 256, 4, 1, 1, 1, kRepeatBlocks,
                        kRepeatBlocks, kRepeatBlocks);
            }
            pipe_barrier(PIPE_V);

            auto stat_a = ub_ptr<float>(sink_a.stat);
            auto stat_b = ub_ptr<float>(sink_b.stat);
            native_device::pipe_fence<PIPE_V, PIPE_S, 0>();
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i)
                stat_a[i] = hc_all[row_a + i];
            if (has_b) {
#pragma unroll
                for (uint32_t i = 0; i < 8; ++i)
                    stat_b[i] = hc_all[row_b + i];
            }
            native_device::pipe_fence<PIPE_S, PIPE_V, 0>();

            run_sinkhorn_interleaved_2x8(sink_c, sink_a, sink_b, sink_sc, epsilon, row_a, valid_a,
                                         row_b, valid_b, next_pre_gm, next_post_gm, next_comb_gm);
        }
    }
}

} // namespace mhc
