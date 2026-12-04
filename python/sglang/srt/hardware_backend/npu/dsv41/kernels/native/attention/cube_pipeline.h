#pragma once
#include <common/cube.h>
#include <common/device.h>
#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include <type_traits>
#include <attention/state.h>

namespace attention {
class CubePipeline {
    const Sources &sources_;
    Workspace workspace_;
    RequestCursor cursor_;
    static constexpr uint32_t kKvSlotBytes = kDotRows * kFeaturePanelColumns * sizeof(BF16);
    int32_t core_, tasks_;
    static constexpr int32_t kCachedProbabilityColumns =
        kCapacity < kWidthCapacity ? kCapacity : kWidthCapacity;
    static constexpr int32_t kQueryProbabilityBytes =
        kTileRows * (kWidth > kCachedProbabilityColumns ? kWidth : kCachedProbabilityColumns) *
        sizeof(BF16);
    static constexpr int32_t kResidentOffset = kQueryProbabilityBytes + 2 * kKvSlotBytes;
    static constexpr int32_t kProbabilityTailOffset =
        kResidentOffset + 2 * kDotRows * kWidth * sizeof(BF16);
    static_assert(kProbabilityTailOffset +
                      (kCapacity > kWidthCapacity ? 2 * kTileRows * kDotRows * sizeof(BF16) : 0) <=
                  arch2201::kL1Bytes);

    bool previous_full_window_[2]{false, false};
    bool l1_busy_ = false;
    bool l0a_busy_ = false;
    bool qk_l0c_pending_ = false;

    static constexpr TEventID kB0ReuseEventBase = 4;

    __aicore__ inline __cbuf__ BF16 *l1_pointer(uint32_t bytes) {
        return reinterpret_cast<__cbuf__ BF16 *>(uint64_t(bytes));
    }
    __aicore__ inline __ca__ BF16 *l0a_pointer(uint32_t bytes) {
        return reinterpret_cast<__ca__ BF16 *>(uint64_t(bytes));
    }
    __aicore__ inline __cb__ BF16 *l0b_pointer(uint32_t slot) {
        return reinterpret_cast<__cb__ BF16 *>(uint64_t(slot * kDotRows * kDotRows * sizeof(BF16)));
    }
    __aicore__ inline __cc__ float *l0c_pointer(uint32_t plane) {
        return reinterpret_cast<__cc__ float *>(
            uint64_t(plane * kTileRows * kDotRows * sizeof(float)));
    }
    __aicore__ __attribute__((always_inline)) void drain_qk_l0c(int32_t tiles) {
        if (!qk_l0c_pending_)
            return;
        for (int32_t tile = max(0, tiles - 2); tile < tiles; ++tile)
            wait_flag(PIPE_FIX, PIPE_M, ::event_t((tile % 2) + 6));
        qk_l0c_pending_ = false;
    }
    __aicore__ __attribute__((always_inline)) void copy_kv_rows(
        __cbuf__ BF16 *dst, __gm__ BF16 *source, int32_t destination, int32_t feature,
        int32_t rows) {
        const uint16_t features = min(kFeaturePanelColumns, kWidth - feature);
        asc_copy_gm2l1_nd2nz(dst + destination * (kDmaBytes / sizeof(BF16)), source + feature, 1,
                             uint16_t(rows), features, 0, uint16_t(kWidth), kDotRows, 1, 0);
    }
    __aicore__ __attribute__((always_inline)) void load_paged(__cbuf__ BF16 *dst,
                                                              const RequestMetadata &m,
                                                              int32_t tile, int32_t feature,
                                                              bool ring, int32_t new_rows) {
        int32_t count = min(kDotRows, max(0, m.visible - tile * kDotRows));
        int32_t position = m.first + tile * kDotRows, destination = 0;
        if (ring) {
            position = max(0, m.right - new_rows);
            count = new_rows;
            destination = position % kDotRows;
        }
        if (!count)
            return;
        auto table = gm_pointer<int32_t>(sources_.table);
        auto kv = gm_pointer<BF16>(sources_.kv);
        int32_t logical_page = kPageShift >= 0 ? position >> kPageShift : position / kPageRows;
        int32_t page_offset = position - logical_page * kPageRows;
        for (;;) {
            const int32_t page =
                table[int64_t(m.batch) * kPageColumns + min(logical_page, kPageColumns - 1)];
            const int32_t chunk = min(count, min(kPageRows - page_offset, kDotRows - destination));
            copy_kv_rows(dst, kv + (int64_t(page) * kPageRows + page_offset) * kWidth, destination,
                         feature, chunk);
            if (count == chunk)
                break;
            count -= chunk;
            page_offset += chunk;
            if (page_offset == kPageRows) {
                ++logical_page;
                page_offset = 0;
            }
            destination = (destination + chunk) % kDotRows;
        }
    }
    // Hoisted 2-panel paged loader: reads page table ONCE for both feature panels [0:256] and
    // [256:512], publishing panel 0 early so MMAD overlaps with panel 1 DMA.
    __aicore__ __attribute__((always_inline)) void load_paged_two_panels(
        __cbuf__ BF16 *dst0, __cbuf__ BF16 *dst1, const RequestMetadata &m, int32_t tile, bool ring,
        int32_t new_rows) {
        int32_t count = min(kDotRows, max(0, m.visible - tile * kDotRows));
        int32_t position = m.first + tile * kDotRows, destination = 0;
        if (ring) {
            position = max(0, m.right - new_rows);
            count = new_rows;
            destination = position % kDotRows;
        }
        if (!count) {
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
            return;
        }
        __gm__ BF16 *srcs[4];
        int32_t dsts[4], rows[4];
        int32_t n = 0;
        auto table = gm_pointer<int32_t>(sources_.table);
        auto kv = gm_pointer<BF16>(sources_.kv);
        int32_t logical_page = kPageShift >= 0 ? position >> kPageShift : position / kPageRows;
        int32_t page_offset = position - logical_page * kPageRows;
        for (;;) {
            const int32_t page =
                table[int64_t(m.batch) * kPageColumns + min(logical_page, kPageColumns - 1)];
            const int32_t chunk = min(count, min(kPageRows - page_offset, kDotRows - destination));
            auto src = kv + (int64_t(page) * kPageRows + page_offset) * kWidth;
            copy_kv_rows(dst0, src, destination, 0, chunk);
            if (n < 4) {
                srcs[n] = src;
                dsts[n] = destination;
                rows[n] = chunk;
            }
            ++n;
            if (count == chunk)
                break;
            count -= chunk;
            page_offset += chunk;
            if (page_offset == kPageRows) {
                ++logical_page;
                page_offset = 0;
            }
            destination = (destination + chunk) % kDotRows;
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        if (n <= 4) {
            for (int32_t i = 0; i < n; ++i)
                copy_kv_rows(dst1, srcs[i], dsts[i], kFeaturePanelColumns, rows[i]);
        } else {
            load_paged(dst1, m, tile, kFeaturePanelColumns, ring, new_rows);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    }
    __aicore__ __attribute__((always_inline)) void load_verify_window(
        __cbuf__ BF16 *dst, const RequestMetadata &m, int32_t feature) {
        if constexpr (kVerifyRingCapacity == 0)
            return;
        if (!m.visible)
            return;
        const int32_t query_begin = gm_pointer<int32_t>(sources_.cu)[m.batch];
        const int32_t prefix = m.right - m.offset - 1;
        const int64_t request = gm_pointer<int64_t>(sources_.verify_requests)[m.batch];
        int32_t position = m.first;
        while (position < m.right) {
            const int32_t destination = kWindowRing ? position % kDotRows : position - m.first;
            const bool pending = position >= prefix;
            const int32_t offset = position % kVerifyRingCapacity;
            const int32_t available =
                pending ? m.right - position : min(prefix - position, kVerifyRingCapacity - offset);
            const int32_t rows = min(available, kDotRows - destination);
            auto source =
                pending ? gm_pointer<BF16>(sources_.verify_pending) +
                              int64_t(query_begin + position - prefix) * kWidth
                        : gm_pointer<BF16>(sources_.kv) + (request * kVerifyRingCapacity + offset) * kWidth;
            copy_kv_rows(dst, source, destination, feature, rows);
            position += rows;
        }
    }
    __aicore__ __attribute__((always_inline)) __cbuf__ BF16 *
    resident_ptr(int32_t task, int32_t tile, int32_t feature, bool single_task) {
        const int32_t resident_slot = single_task ? tile : (task & 1);
        return l1_pointer(kResidentOffset + resident_slot * kDotRows * kWidth * sizeof(BF16) +
                          feature * kDotRows * sizeof(BF16));
    }
    __aicore__ __attribute__((always_inline)) __cbuf__ BF16 *
    load_panel(int32_t task, const RequestMetadata &m, int32_t tile, int32_t feature, int32_t slot,
               int32_t new_rows, bool single_task) {
        const int32_t resident_tiles = single_task ? 2 : 1;
        const bool resident = tile < resident_tiles;
        auto dst = resident ? resident_ptr(task, tile, feature, single_task)
                            : l1_pointer(kQueryProbabilityBytes + slot * kKvSlotBytes);
        if constexpr (kSparse) {
            if (tile > 0) {
                asc_copy_gm2l1_nd2nz(
                    dst, workspace_.gathered(task) + ((tile - 1) * kDotRows * kWidth + feature), 1,
                    kDotRows, uint16_t(min(kFeaturePanelColumns, kWidth - feature)), 0,
                    uint16_t(kWidth), kDotRows, 1, 0);
            } else if constexpr (kVerifyRingCapacity) {
                load_verify_window(dst, m, feature);
            } else {
                load_paged(dst, m, tile, feature, kWindowRing, new_rows);
            }
        } else if constexpr (kVerifyRingCapacity) {
            load_verify_window(dst, m, feature);
        } else {
            load_paged(dst, m, tile, feature, false, new_rows);
        }
        return dst;
    }
    __aicore__ inline void load_left(__ca__ BF16 *dst, __cbuf__ BF16 *src, int32_t depth) {
        if constexpr (kTileRows == kMatrixFractalRows) {
            asc_copy_l12l0a(reinterpret_cast<__ca__ half *>(dst),
                            reinterpret_cast<__cbuf__ half *>(src), 0,
                            uint8_t(kTileRows * depth / kMatrixFractalElements), 1, 0);
        } else {
            asc_copy_l12l0a(reinterpret_cast<__ca__ half *>(dst),
                            reinterpret_cast<__cbuf__ half *>(src), depth, kTileRows, 0, 0, 1, 1, 1,
                            1, 1, 1, false, false, false, false, depth);
        }
    }
    template <class Output>
    __aicore__ __attribute__((always_inline)) void
    store_matrix(__gm__ Output *dst, __cc__ float *src, uint32_t columns, uint32_t stride) {
        constexpr uint64_t quant =
            std::is_same<Output, BF16>::value ? uint64_t(QuantMode_t::F322BF16) : 0;
        asc_copy_l0c2gm(dst, src, uint16_t(columns), uint16_t(kHeads), stride, uint16_t(kTileRows),
                        0, quant, 0, false, true);
    }
    __aicore__ __attribute__((always_inline)) void load_query_into_l0a(int32_t token,
                                                                       int32_t task) {
        auto q_token = gm_pointer<BF16>(sources_.q) + int64_t(token) * kHeads * kWidth;
        constexpr int32_t query_parts = (kWidth + kDotRows - 1) / kDotRows;
        if constexpr (kQRoPE) {
            constexpr int32_t unrot_parts = kUnrotatedWidth / kDotRows;
            if constexpr (kUnrotatedWidth > 0) {
                asc_copy_gm2l1_nd2nz(l1_pointer(0), q_token, 1, uint16_t(kHeads),
                                     uint16_t(kUnrotatedWidth), 0, uint16_t(kWidth),
                                     uint16_t(kTileRows), 1, 0);
            }
            if constexpr (unrot_parts > 0) {
                native_device::pipe_fence<PIPE_MTE2, PIPE_MTE1, kImmediateEvent>();
                if (l0a_busy_) {
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
                    l0a_busy_ = false;
                }
#pragma unroll
                for (int32_t part = 0; part < unrot_parts; ++part) {
                    load_left(l0a_pointer(part * kTileRows * kDotRows * sizeof(BF16)),
                              l1_pointer(part * kTileRows * kDotRows * sizeof(BF16)), kDotRows);
                }
            }
            CrossCoreWaitFlag<2, PIPE_MTE2>(QRoPEReady);
            asc_copy_gm2l1_nd2nz(l1_pointer(uint32_t(kUnrotatedWidth) * kTileRows * sizeof(BF16)),
                                 workspace_.q_rope(task), 1, uint16_t(kHeads), uint16_t(kRoPEDim),
                                 0, uint16_t(kRoPEDim), uint16_t(kTileRows), 1, 0);
            native_device::pipe_fence<PIPE_MTE2, PIPE_MTE1, kImmediateEvent>();
            if (l0a_busy_) {
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
                l0a_busy_ = false;
            }
#pragma unroll
            for (int32_t part = unrot_parts; part < query_parts; ++part) {
                load_left(l0a_pointer(part * kTileRows * kDotRows * sizeof(BF16)),
                          l1_pointer(part * kTileRows * kDotRows * sizeof(BF16)),
                          min(kDotRows, kWidth - part * kDotRows));
            }
        } else {
            asc_copy_gm2l1_nd2nz(l1_pointer(0), q_token, 1, uint16_t(kHeads), uint16_t(kWidth), 0,
                                 uint16_t(kWidth), uint16_t(kTileRows), 1, 0);
            native_device::pipe_fence<PIPE_MTE2, PIPE_MTE1, kImmediateEvent>();
            if (l0a_busy_) {
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
                l0a_busy_ = false;
            }
#pragma unroll
            for (int32_t part = 0; part < kWidthCapacity / kDotRows; ++part) {
                if (part >= query_parts)
                    continue;
                load_left(l0a_pointer(part * kTileRows * kDotRows * sizeof(BF16)),
                          l1_pointer(part * kTileRows * kDotRows * sizeof(BF16)),
                          min(kDotRows, kWidth - part * kDotRows));
            }
        }
    }

    __aicore__ __attribute__((always_inline)) void query_key(int32_t task, bool single_task) {
        const int32_t token = core_ + task * kWorkerBudget;
        const auto m = cursor_.locate(sources_, token);
        int32_t new_window_rows = m.visible;
        if constexpr (kSparse) {
            if (kWindowRing) {
                const bool full = m.visible == min(int32_t(kWindowRows), m.right);
                const int32_t slot = single_task ? 0 : (task & 1);
                if (task >= (single_task ? 1 : 2) && full && previous_full_window_[slot])
                    new_window_rows =
                        min(m.visible, int32_t((single_task ? 1 : 2) * kWorkerBudget));
                previous_full_window_[slot] = full;
            }
        }
        if (l1_busy_) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
            l1_busy_ = false;
        }
        load_query_into_l0a(token, task);

        const int32_t resident_tiles = single_task ? 2 : 1;
        constexpr int32_t tiles = kCapacity / kDotRows;
        constexpr int32_t query_parts = (kWidth + kDotRows - 1) / kDotRows;
        constexpr int32_t panels = (kWidth + kFeaturePanelColumns - 1) / kFeaturePanelColumns;
        for (int32_t tile = 0; tile < tiles; ++tile) {
            if constexpr (kSparse)
                if (tile == 1)
                    CrossCoreWaitFlag<2, PIPE_MTE2>(GatherReady);
            __cbuf__ BF16 *planes[2];
            const bool can_hoist_paged =
                (panels == 2) && (kVerifyRingCapacity == 0) &&
                ((!kSparse && tile < resident_tiles) || (kSparse && tile == 0));
            if (can_hoist_paged) {
                planes[0] = resident_ptr(task, tile, 0, single_task);
                planes[1] = resident_ptr(task, tile, kFeaturePanelColumns, single_task);
                load_paged_two_panels(planes[0], planes[1], m, tile, kSparse && kWindowRing,
                                      new_window_rows);
            } else {
#pragma unroll
                for (int32_t panel = 0; panel < kWidthCapacity / kFeaturePanelColumns; ++panel) {
                    if (panel >= panels)
                        continue;
                    planes[panel] = load_panel(task, m, tile, panel * kFeaturePanelColumns, panel,
                                               new_window_rows, single_task);
                    set_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(panel + 2));
                }
            }
#pragma unroll
            for (int32_t panel = 0; panel < kWidthCapacity / kFeaturePanelColumns; ++panel) {
                if (panel >= panels)
                    continue;
                wait_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(panel + 2));
                const int32_t parts = min(2, query_parts - panel * 2);
#pragma unroll
                for (int32_t part = 0; part < kFeaturePanelColumns / kDotRows; ++part) {
                    if (part >= parts)
                        continue;
                    wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kB0ReuseEventBase + part));
                    const int32_t depth = min(kDotRows, kWidth - (panel * 2 + part) * kDotRows);
                    asc_copy_l12l0b(l0b_pointer(part),
                                    planes[panel] + (part * kDotRows * kDotRows), 0,
                                    uint8_t(kDotRows * depth / kMatrixFractalElements), 1, 0);
                    native_device::pipe_fence<PIPE_MTE1, PIPE_M, kImmediateEvent>();
                    if (!panel && !part) {
                        if (tile == 0)
                            drain_qk_l0c(tiles);
                        else if (tile >= 2)
                            wait_flag(PIPE_FIX, PIPE_M, ::event_t((tile % 2) + 6));
                    }
                    native_device::mmad(
                        l0c_pointer(tile % 2),
                        l0a_pointer((panel * 2 + part) * kTileRows * kDotRows * sizeof(BF16)),
                        l0b_pointer(part), kTileRows, depth, kDotRows, 0, !panel && !part);
                    set_flag(PIPE_M, PIPE_MTE1, ::event_t(kB0ReuseEventBase + part));
                }
            }
            native_device::pipe_fence<PIPE_M, PIPE_FIX, kImmediateEvent>();
            store_matrix(workspace_.scores(task) + (tile * kDotRows), l0c_pointer(tile % 2),
                         kDotRows, kCapacity);
            set_flag(PIPE_FIX, PIPE_M, ::event_t((tile % 2) + 6));
            if (tile >= resident_tiles && tile + 1 < tiles) {
                native_device::pipe_fence<PIPE_MTE1, PIPE_MTE2, kImmediateEvent>();
            }
        }
        qk_l0c_pending_ = true;
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        l1_busy_ = true;
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        l0a_busy_ = true;
        CrossCoreSetFlag<2, PIPE_FIX>(ScoreReady);
    }

    __aicore__ __attribute__((always_inline)) void probability_value(int32_t task,
                                                                     bool single_task) {
        CrossCoreWaitFlag<2, PIPE_MTE2>(ProbabilityReady);
        if (l1_busy_) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
            l1_busy_ = false;
        }
        const int32_t token = core_ + task * kWorkerBudget;
        constexpr int32_t tiles = kCapacity / kDotRows;
        const int32_t resident_tiles = single_task ? 2 : 1;
        RequestMetadata m{};
        if constexpr (!kSparse)
            if (kCapacity > resident_tiles * kDotRows)
                m = cursor_.locate(sources_, token);
        constexpr int32_t cached = kCapacity < kWidthCapacity ? kCapacity : kWidthCapacity;
        asc_copy_gm2l1_nd2nz(l1_pointer(0), workspace_.probabilities(task), 1, uint16_t(kHeads),
                             uint16_t(cached), 0, uint16_t(kCapacity), uint16_t(kTileRows), 1, 0);
        native_device::pipe_fence<PIPE_MTE2, PIPE_MTE1, kImmediateEvent>();
        drain_qk_l0c(tiles);
        if (l0a_busy_) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
            l0a_busy_ = false;
        }
        auto out_token = gm_pointer<BF16>(sources_.out) + int64_t(token) * kHeads * kWidth;
        for (int32_t column = 0; column < kWidth; column += kFeaturePanelColumns) {
            const int32_t panel_cols = min(kFeaturePanelColumns, kWidth - column);
            const int32_t parts = min(2, (panel_cols + kDotRows - 1) / kDotRows);
            for (int32_t step = 0; step <= tiles; ++step) {
                if (step < tiles) {
                    const int32_t slot = step % 2;
                    if (step >= resident_tiles + 2)
                        wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot + 1));
                    if (step >= cached / kDotRows) {
                        asc_copy_gm2l1_nd2nz(l1_pointer(kProbabilityTailOffset +
                                                        slot * kTileRows * kDotRows * sizeof(BF16)),
                                             workspace_.probabilities(task) + (step * kDotRows), 1,
                                             uint16_t(kHeads), kDotRows, 0, uint16_t(kCapacity),
                                             uint16_t(kTileRows), 1, 0);
                    }
                    if (step >= resident_tiles) {
                        load_panel(task, m, step, column, slot, m.visible, single_task);
                        set_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(slot + 1));
                    }
                }
                if (step > 0) {
                    const int32_t tile = step - 1, slot = tile % 2;
                    if (tile >= resident_tiles)
                        wait_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(slot + 1));
                    wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kB0ReuseEventBase));
                    auto p = l1_pointer(tile < cached / kDotRows
                                            ? tile * kTileRows * kDotRows * sizeof(BF16)
                                            : kProbabilityTailOffset +
                                                  slot * kTileRows * kDotRows * sizeof(BF16));
                    auto a = l0a_pointer(((column / kFeaturePanelColumns * tiles + tile) % 2) *
                                         kTileRows * kDotRows * sizeof(BF16));
                    load_left(a, p, kDotRows);
                    auto values =
                        tile < resident_tiles
                            ? resident_ptr(task, tile, column, single_task)
                            : l1_pointer(kQueryProbabilityBytes + slot * kKvSlotBytes);
#pragma unroll
                    for (int32_t part = 0; part < kFeaturePanelColumns / kDotRows; ++part) {
                        if (part >= parts)
                            continue;
                        if (part)
                            wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kB0ReuseEventBase + 1));
                        const int32_t features = min(kDotRows, panel_cols - part * kDotRows);
                        asc_copy_l12l0b(
                            reinterpret_cast<__cb__ half *>(l0b_pointer(part)),
                            reinterpret_cast<__cbuf__ half *>(values + part * kDotRows * kDotRows),
                            features, kDotRows, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true,
                            features);
                        if (part + 1 == parts && tile >= resident_tiles)
                            set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot + 1));
                        native_device::pipe_fence<PIPE_MTE1, PIPE_M, kImmediateEvent>();
                        native_device::mmad(l0c_pointer(part), a, l0b_pointer(part), kTileRows,
                                            kDotRows, features, 0, tile == 0);
                        set_flag(PIPE_M, PIPE_MTE1, ::event_t(kB0ReuseEventBase + part));
                    }
                }
            }
            for (int32_t s = max(resident_tiles, tiles - 2); s < tiles; ++s)
                wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t((s % 2) + 1));
            native_device::pipe_fence<PIPE_M, PIPE_FIX, kImmediateEvent>();
            if constexpr (kORoPE) {
                if (column + panel_cols <= kUnrotatedWidth) {
                    store_matrix<BF16>(out_token + column, l0c_pointer(0), panel_cols, kWidth);
                } else {
                    const int32_t direct_cols = max(0, kUnrotatedWidth - column);
                    const int32_t rope_cols = panel_cols - direct_cols;
                    if (direct_cols > 0)
                        store_matrix<BF16>(out_token + column, l0c_pointer(0), direct_cols, kWidth);
                    store_matrix<float>(workspace_.o_rope(task),
                                        l0c_pointer(0) + kTileRows * direct_cols, rope_cols,
                                        kRoPEDim);
                }
            } else {
                store_matrix<BF16>(out_token + column, l0c_pointer(0), panel_cols, kWidth);
            }
            native_device::pipe_fence<PIPE_FIX, PIPE_M, kImmediateEvent>();
        }
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        l1_busy_ = true;
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        l0a_busy_ = true;
        if constexpr (kORoPE) {
            CrossCoreSetFlag<2, PIPE_FIX>(PVDone);
        } else if constexpr (kSparse) {
            if (!single_task)
                CrossCoreSetFlag<2, PIPE_MTE1>(PVDone);
        }
    }

    __aicore__ __attribute__((always_inline)) void run_split_kv() {
        const int32_t token = core_ >> 1;
        const int32_t split = core_ & 1;
        if (token >= sources_.tokens) {
            AscendC::SyncAll<false>();
            return;
        }

        asc_set_l0c_copy_params(1, 0, 0);
        native_device::pipe_fence<PIPE_S, PIPE_FIX, kImmediateEvent>();
        set_l3d_rpt(uint64_t(1) << 16);
        set_fmatrix(uint64_t(kTileRows) | (uint64_t(1) << 16));
        set_fmatrix_b(uint64_t(kDotRows) | (uint64_t(1) << 16));
        native_device::pipe_fence<PIPE_S, PIPE_MTE1, kImmediateEvent>();

        // Zero-initialize resident slot 0 (Window) for split 0.
        if (split == 0) {
            asc_fill_value_config fill{};
            fill.repeat = 1;
            fill.blk_num = uint16_t(kDotRows * kWidth * sizeof(BF16) / kDmaBytes);
            fill.dst_gap = 0;
            asc_fill_l1(reinterpret_cast<__cbuf__ uint16_t *>(l1_pointer(kResidentOffset)),
                        uint32_t(0), fill);
        }
        if (kTileRows > kHeads) {
            const int32_t depth = max(kWidth, kSplitMaxCapacity);
            asc_fill_value_config fill{};
            fill.repeat = uint16_t(depth / kMatrixFractalRows);
            fill.blk_num = uint16_t(kTileRows - kHeads);
            fill.dst_gap = uint16_t(kHeads);
            asc_fill_l1(reinterpret_cast<__cbuf__ uint16_t *>(l1_pointer(kHeads * kDmaBytes)),
                        uint32_t(0), fill);
        }
        set_flag(PIPE_M, PIPE_MTE1, ::event_t(kB0ReuseEventBase));
        set_flag(PIPE_M, PIPE_MTE1, ::event_t(kB0ReuseEventBase + 1));

        constexpr int32_t half_tiles = (kSelectedRows / 2) / kDotRows;
        const int32_t tiles = (split == 0) ? (1 + half_tiles) : half_tiles;
        const int32_t cap = tiles * kDotRows;
        constexpr int32_t query_parts = (kWidth + kDotRows - 1) / kDotRows;
        constexpr int32_t panels = (kWidth + kFeaturePanelColumns - 1) / kFeaturePanelColumns;

        RequestMetadata m{};
        if (split == 0)
            m = cursor_.locate(sources_, token);

        load_query_into_l0a(token, 0);

        // --- QK ---
        for (int32_t tile = 0; tile < tiles; ++tile) {
            const bool is_window = (split == 0 && tile == 0);
            if ((split == 0 && tile == 1) || (split == 1 && tile == 0))
                CrossCoreWaitFlag<2, PIPE_MTE2>(GatherReady);
            __cbuf__ BF16 *planes[2];
            if (is_window && panels == 2 && kVerifyRingCapacity == 0) {
                planes[0] = resident_ptr(0, 0, 0, true);
                planes[1] = resident_ptr(0, 0, kFeaturePanelColumns, true);
                load_paged_two_panels(planes[0], planes[1], m, 0, false, m.visible);
            } else {
                const int32_t g_tile = (split == 0) ? (tile - 1) : tile;
#pragma unroll
                for (int32_t panel = 0; panel < kWidthCapacity / kFeaturePanelColumns; ++panel) {
                    if (panel >= panels)
                        continue;
                    const int32_t feature = panel * kFeaturePanelColumns;
                    auto dst = (tile < 2)
                                   ? resident_ptr(0, tile, feature, true)
                                   : l1_pointer(kQueryProbabilityBytes + panel * kKvSlotBytes);
                    if (is_window) {
                        if constexpr (kVerifyRingCapacity)
                            load_verify_window(dst, m, feature);
                        else
                            load_paged(dst, m, 0, feature, false, m.visible);
                    } else {
                        asc_copy_gm2l1_nd2nz(
                            dst, workspace_.gathered(0) + (g_tile * kDotRows * kWidth + feature), 1,
                            kDotRows, uint16_t(min(kFeaturePanelColumns, kWidth - feature)), 0,
                            uint16_t(kWidth), kDotRows, 1, 0);
                    }
                    planes[panel] = dst;
                    set_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(panel + 2));
                }
            }
#pragma unroll
            for (int32_t panel = 0; panel < kWidthCapacity / kFeaturePanelColumns; ++panel) {
                if (panel >= panels)
                    continue;
                wait_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(panel + 2));
                const int32_t parts = min(2, query_parts - panel * 2);
#pragma unroll
                for (int32_t part = 0; part < kFeaturePanelColumns / kDotRows; ++part) {
                    if (part >= parts)
                        continue;
                    wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kB0ReuseEventBase + part));
                    const int32_t depth = min(kDotRows, kWidth - (panel * 2 + part) * kDotRows);
                    asc_copy_l12l0b(l0b_pointer(part),
                                    planes[panel] + (part * kDotRows * kDotRows), 0,
                                    uint8_t(kDotRows * depth / kMatrixFractalElements), 1, 0);
                    native_device::pipe_fence<PIPE_MTE1, PIPE_M, kImmediateEvent>();
                    if (!panel && !part && tile >= 2)
                        wait_flag(PIPE_FIX, PIPE_M, ::event_t((tile % 2) + 6));
                    native_device::mmad(
                        l0c_pointer(tile % 2),
                        l0a_pointer((panel * 2 + part) * kTileRows * kDotRows * sizeof(BF16)),
                        l0b_pointer(part), kTileRows, depth, kDotRows, 0, !panel && !part);
                    set_flag(PIPE_M, PIPE_MTE1, ::event_t(kB0ReuseEventBase + part));
                }
            }
            native_device::pipe_fence<PIPE_M, PIPE_FIX, kImmediateEvent>();
            store_matrix(workspace_.scores(0) + (tile * kDotRows), l0c_pointer(tile % 2), kDotRows,
                         cap);
            set_flag(PIPE_FIX, PIPE_M, ::event_t((tile % 2) + 6));
            if (tile >= 2 && tile + 1 < tiles)
                native_device::pipe_fence<PIPE_MTE1, PIPE_MTE2, kImmediateEvent>();
        }
        CrossCoreSetFlag<2, PIPE_FIX>(ScoreReady);

        // --- PV (unnormalized FP32 partial O -> workspace_.split_out(token, split)) ---
        CrossCoreWaitFlag<2, PIPE_MTE2>(ProbabilityReady);
        native_device::pipe_fence<PIPE_MTE1, PIPE_MTE2, kImmediateEvent>();
        asc_copy_gm2l1_nd2nz(l1_pointer(0), workspace_.probabilities(0), 1, uint16_t(kHeads),
                             uint16_t(cap), 0, uint16_t(cap), uint16_t(kTileRows), 1, 0);
        native_device::pipe_fence<PIPE_MTE2, PIPE_MTE1, kImmediateEvent>();
        for (int32_t t = max(0, tiles - 2); t < tiles; ++t)
            wait_flag(PIPE_FIX, PIPE_M, ::event_t((t % 2) + 6));
        native_device::pipe_fence<PIPE_M, PIPE_MTE1, kImmediateEvent>();

        for (int32_t column = 0; column < kWidth; column += kFeaturePanelColumns) {
            const int32_t panel_cols = min(kFeaturePanelColumns, kWidth - column);
            const int32_t parts = min(2, (panel_cols + kDotRows - 1) / kDotRows);
            for (int32_t step = 0; step <= tiles; ++step) {
                if (step < tiles && step >= 2) {
                    const int32_t slot = step % 2;
                    if (step >= 4)
                        wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot + 1));
                    const int32_t g_tile = (split == 0) ? (step - 1) : step;
                    asc_copy_gm2l1_nd2nz(
                        l1_pointer(kQueryProbabilityBytes + slot * kKvSlotBytes),
                        workspace_.gathered(0) + (g_tile * kDotRows * kWidth + column), 1, kDotRows,
                        uint16_t(panel_cols), 0, uint16_t(kWidth), kDotRows, 1, 0);
                    set_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(slot + 1));
                }
                if (step > 0) {
                    const int32_t tile = step - 1, slot = tile % 2;
                    if (tile >= 2)
                        wait_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(slot + 1));
                    wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kB0ReuseEventBase));
                    auto p = l1_pointer(tile * kTileRows * kDotRows * sizeof(BF16));
                    auto a = l0a_pointer(((column / kFeaturePanelColumns * tiles + tile) % 2) *
                                         kTileRows * kDotRows * sizeof(BF16));
                    load_left(a, p, kDotRows);
                    auto values = (tile < 2)
                                      ? resident_ptr(0, tile, column, true)
                                      : l1_pointer(kQueryProbabilityBytes + slot * kKvSlotBytes);
#pragma unroll
                    for (int32_t part = 0; part < kFeaturePanelColumns / kDotRows; ++part) {
                        if (part >= parts)
                            continue;
                        if (part)
                            wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kB0ReuseEventBase + 1));
                        const int32_t features = min(kDotRows, panel_cols - part * kDotRows);
                        asc_copy_l12l0b(
                            reinterpret_cast<__cb__ half *>(l0b_pointer(part)),
                            reinterpret_cast<__cbuf__ half *>(values + part * kDotRows * kDotRows),
                            features, kDotRows, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true,
                            features);
                        if (part + 1 == parts && tile >= 2)
                            set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot + 1));
                        native_device::pipe_fence<PIPE_MTE1, PIPE_M, kImmediateEvent>();
                        native_device::mmad(l0c_pointer(part), a, l0b_pointer(part), kTileRows,
                                            kDotRows, features, 0, tile == 0);
                        set_flag(PIPE_M, PIPE_MTE1, ::event_t(kB0ReuseEventBase + part));
                    }
                }
            }
            for (int32_t s = max(2, tiles - 2); s < tiles; ++s)
                wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t((s % 2) + 1));
            native_device::pipe_fence<PIPE_M, PIPE_FIX, kImmediateEvent>();
            store_matrix<float>(workspace_.split_out(token, split) + column, l0c_pointer(0),
                                panel_cols, kWidth);
            native_device::pipe_fence<PIPE_FIX, PIPE_M, kImmediateEvent>();
        }
        wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kB0ReuseEventBase));
        wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kB0ReuseEventBase + 1));
        native_device::pipe_fence<PIPE_MTE2, PIPE_S, kImmediateEvent>();
        native_device::pipe_fence<PIPE_MTE1, PIPE_S, kImmediateEvent>();
        native_device::pipe_fence<PIPE_M, PIPE_S, kImmediateEvent>();
        native_device::pipe_fence<PIPE_FIX, PIPE_S, kImmediateEvent>();
        AscendC::SyncAll<false>();
    }

  public:
    __aicore__
        __attribute__((always_inline)) explicit CubePipeline(const Sources &args, int32_t actor)
        : sources_(args), workspace_(args, actor), core_(actor) {
        tasks_ = sources_.tokens <= kWorkerBudget
                     ? int32_t(core_ < sources_.tokens)
                     : (max(0, sources_.tokens - core_) + kWorkerBudget - 1) / kWorkerBudget;
    }
    __aicore__ __attribute__((always_inline)) void run() {
        if constexpr (kSplit2) {
            run_split_kv();
            return;
        }
        if (tasks_ <= 0)
            return;
        asc_set_l0c_copy_params(1, 0, 0);
        native_device::pipe_fence<PIPE_S, PIPE_FIX, kImmediateEvent>();
        set_l3d_rpt(uint64_t(1) << 16);
        set_fmatrix(uint64_t(kTileRows) | (uint64_t(1) << 16));
        set_fmatrix_b(uint64_t(kDotRows) | (uint64_t(1) << 16));
        native_device::pipe_fence<PIPE_S, PIPE_MTE1, kImmediateEvent>();

        const int32_t resident_rows =
            (tasks_ == 1) ? min(int32_t(kCapacity), 2 * kDotRows) : 2 * kDotRows;
        {
            asc_fill_value_config fill{};
            fill.repeat = 1;
            fill.blk_num = uint16_t(resident_rows * kWidth * sizeof(BF16) / kDmaBytes);
            fill.dst_gap = 0;
            asc_fill_l1(reinterpret_cast<__cbuf__ uint16_t *>(l1_pointer(kResidentOffset)),
                        uint32_t(0), fill);
        }
        if (kTileRows > kHeads) {
            const int32_t depth = max(kWidth, min(int32_t(kCapacity), kWidthCapacity));
            asc_fill_value_config fill{};
            fill.repeat = uint16_t(depth / kMatrixFractalRows);
            fill.blk_num = uint16_t(kTileRows - kHeads);
            fill.dst_gap = uint16_t(kHeads);
            asc_fill_l1(reinterpret_cast<__cbuf__ uint16_t *>(l1_pointer(kHeads * kDmaBytes)),
                        uint32_t(0), fill);
        }
        if constexpr (!kSparse) {
            const int32_t resident_tiles = (tasks_ == 1) ? 2 : 1;
            if (kCapacity > resident_tiles * kDotRows) {
                asc_fill_value_config fill{};
                fill.repeat = 1;
                fill.blk_num = uint16_t(2 * kKvSlotBytes / kDmaBytes);
                fill.dst_gap = 0;
                asc_fill_l1(
                    reinterpret_cast<__cbuf__ uint16_t *>(l1_pointer(kQueryProbabilityBytes)),
                    uint32_t(0), fill);
            }
        }
        set_flag(PIPE_M, PIPE_MTE1, ::event_t(kB0ReuseEventBase));
        set_flag(PIPE_M, PIPE_MTE1, ::event_t(kB0ReuseEventBase + 1));

        if (tasks_ == 1) {
            query_key(0, true);
            probability_value(0, true);
        } else {
            query_key(0, false);
            for (int32_t t = 1; t < tasks_; ++t) {
                query_key(t, false);
                probability_value(t - 1, false);
            }
            probability_value(tasks_ - 1, false);
        }

        if (l1_busy_)
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        if (l0a_busy_)
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kB0ReuseEventBase));
        wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kB0ReuseEventBase + 1));
        native_device::pipe_fence<PIPE_MTE2, PIPE_S, kImmediateEvent>();
        native_device::pipe_fence<PIPE_MTE1, PIPE_S, kImmediateEvent>();
        native_device::pipe_fence<PIPE_M, PIPE_S, kImmediateEvent>();
        native_device::pipe_fence<PIPE_FIX, PIPE_S, kImmediateEvent>();
    }
};
} // namespace attention
