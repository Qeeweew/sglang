#pragma once
#include <common/cube.h>
#include <common/device.h>
#include <qli/schedule.h>

namespace qli {
class CubePipeline {
    const Sources &args_;
    Workspace workspace_;
    // If a score slot consists of whole MMAD panels, the next panel can
    // overlap the current slot's drain without changing score boundaries.
    static constexpr bool kStreamPanels =
        kBalanceTiles && kPipelinedRightOperands && kKeyTileCapacity % kKeyRows == 0;
    static constexpr uint32_t kKeyEvent = 2;
    static constexpr uint32_t kReluEvent = 2;
    static constexpr uint32_t kQkEvent = 4;
    static constexpr uint32_t kHeadEvent = 5;
    static_assert(kKeySlots == 2 && kReluSlots == 2);

    __aicore__ void load_query(const Task &task) {
        native_device::pipe_fence<PIPE_MTE1, PIPE_MTE2, kImmediateEvent>();
        if (task.queries < kQueries) {
            asc_fill_value_config fill{};
            fill.repeat = 1;
            fill.blk_num = uint16_t(kMatrixRows * kDepth / 32);
            fill.dst_gap = 0;
            asc_fill_l1(l1_pointer<uint16_t>(L1Layout::query), uint32_t(0), fill);
        }
        asc_copy_gm2l1_nd2nz(l1_pointer<int8_t>(L1Layout::query),
                             gm_pointer<int8_t>(args_.q) + (uint64_t(task.row) * kHeads * kDepth),
                             1, uint16_t(task.queries * kHeads), uint16_t(kDepth), 0,
                             uint16_t(kDepth), uint16_t(kMatrixRows), 1, 0);
        CrossCoreWaitFlag<2, PIPE_MTE2>(WeightReady);
        asc_copy_gm2l1_nd2nz(l1_pointer<half>(L1Layout::weights), workspace_.weights(), 1,
                             kCubeRows, uint16_t(kMatrixRows), 0, uint16_t(kMatrixRows), kCubeRows,
                             1, 0);
        CrossCoreSetFlag<2, PIPE_MTE2>(WeightCredit);
        native_device::pipe_fence<PIPE_MTE2, PIPE_MTE1, kImmediateEvent>();
        if constexpr (kCachedLeftOperands) {
            native_device::pipe_fence<PIPE_M, PIPE_MTE1, kImmediateEvent>();
            load_query_operand();
            asc_copy_l12l0a(l0a_pointer<half>(kWeightOperandOffset),
                            l1_pointer<half>(L1Layout::weights), 0, uint8_t(kMatrixRows / 16), 1,
                            0);
        }
    }
    __aicore__ void load_key(const Task &task, uint32_t begin, uint32_t count, uint32_t slot,
                             bool reused) {
        if (reused)
            wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(kKeyEvent + slot));
        auto pages = gm_pointer<int32_t>(args_.pages);
        auto keys = gm_pointer<int8_t>(args_.k);
        const uint16_t padded = uint16_t((count + kCubeRows - 1) / kCubeRows * kCubeRows);
        auto dst_base = l1_pointer<int8_t>(L1Layout::key) + (slot * kKeyRows * kDepth);
        if constexpr (kMode == kConsumerCandidates) {
            if (task.use_sparse) {
                const uint32_t blk_begin = begin / kCandidateBlockTokens;
                const uint32_t blk_count = count / kCandidateBlockTokens;
                auto ublocks = workspace_.union_blocks(task.group_id) + blk_begin;
                uint32_t b_idx = 0;
                while (b_idx < blk_count) {
                    const uint32_t b0 = uint32_t(ublocks[b_idx]);
                    const uint32_t pos0 = b0 * kCandidateBlockTokens;
                    const uint32_t page_col = pos0 / kPageRows;
                    const uint32_t page_row = pos0 - page_col * kPageRows;
                    // Coalesce consecutive candidate blocks within the same physical page.
                    uint32_t run = 1;
                    while (b_idx + run < blk_count &&
                           uint32_t(ublocks[b_idx + run]) == b0 + run &&
                           page_row + (run + 1) * kCandidateBlockTokens <= kPageRows) {
                        ++run;
                    }
                    const uint32_t page = pages[uint64_t(task.batch) * kPageColumns + page_col];
                    const uint32_t rows = run * kCandidateBlockTokens;
                    asc_copy_gm2l1_nd2nz(
                        dst_base + (b_idx * kCandidateBlockTokens) * kInt8DepthAlignment,
                        keys + (uint64_t(page) * kKeyPageStride + uint64_t(page_row) * kDepth), 1,
                        uint16_t(rows), uint16_t(kDepth), 0, uint16_t(kDepth), padded, 1, 0);
                    b_idx += run;
                }
                set_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(kKeyEvent + slot));
                return;
            }
        }
        uint32_t destination = 0;
        while (destination < count) {
            const uint32_t position = begin + destination;
            const uint32_t page_column = position / kPageRows;
            const uint32_t page_row = position - page_column * kPageRows;
            const uint32_t page = pages[uint64_t(task.batch) * kPageColumns + page_column];
            const uint32_t rows = min(count - destination, kPageRows - page_row);
            asc_copy_gm2l1_nd2nz(
                dst_base + destination * kInt8DepthAlignment,
                keys + (uint64_t(page) * kKeyPageStride + uint64_t(page_row) * kDepth), 1,
                uint16_t(rows), uint16_t(kDepth), 0, uint16_t(kDepth), padded, 1, 0);
            destination += rows;
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(kKeyEvent + slot));
    }
    __aicore__ void load_query_operand() {
        asc_copy_l12l0a(l0a_pointer<int8_t>(), l1_pointer<int8_t>(L1Layout::query), kDepth,
                        kMatrixRows, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, false, kDepth);
    }
    template <bool Full>
    __aicore__ void query_key(uint32_t tail_columns, uint32_t slot, bool reused, bool relu_reused) {
        const uint32_t columns = Full ? kKeyRows : tail_columns;
        wait_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(kKeyEvent + slot));
        if constexpr (kPipelinedRightOperands) {
            if (reused)
                wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kQkEvent));
        } else {
            native_device::pipe_fence<PIPE_M, PIPE_MTE1, kImmediateEvent>();
        }
        if constexpr (!kCachedLeftOperands)
            load_query_operand();
        asc_copy_l12l0b(l0b_pointer<int8_t>(),
                        l1_pointer<int8_t>(L1Layout::key) + (slot * kKeyRows * kDepth), 0,
                        uint8_t(((columns + 15) / 16) * (kDepth / 32)), 1, 0);
        set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(kKeyEvent + slot));
        native_device::pipe_fence<PIPE_MTE1, PIPE_M, kImmediateEvent>();
        if constexpr (kPipelinedRightOperands)
            if (reused)
                wait_flag(PIPE_FIX, PIPE_M, ::event_t(kQkEvent));
        native_device::mmad<native_device::MmadColumns::Tail>(
            l0c_pointer<int32_t>(), l0a_pointer<int8_t>(), l0b_pointer<int8_t>(), kMatrixRows,
            kDepth, columns, uint8_t(0), true);
        if constexpr (kPipelinedRightOperands)
            set_flag(PIPE_M, PIPE_MTE1, ::event_t(kQkEvent));
        native_device::pipe_fence<PIPE_M, PIPE_FIX, kImmediateEvent>();
        set_quant_pre(0x3a800000); // exact FP32 1/1024 before FP16 rounding
        if constexpr (kPipelinedRightOperands)
            if (relu_reused)
                wait_flag(PIPE_MTE1, PIPE_FIX, ::event_t(kReluEvent + slot));
        asc_copy_l0c2l1(l1_pointer<half>(L1Layout::relu) +
                            (kPipelinedRightOperands ? slot * kMatrixRows * kKeyRows : 0),
                        l0c_pointer<int32_t>(), uint16_t((columns + 15) / 16 * 16), kMatrixRows,
                        kMatrixRows, kMatrixRows, 0, uint64_t(QuantMode_t::DEQF16), 1, false,
                        false);
        if constexpr (kPipelinedRightOperands) {
            set_flag(PIPE_FIX, PIPE_MTE1, ::event_t(kReluEvent + slot));
            set_flag(PIPE_FIX, PIPE_M, ::event_t(kQkEvent));
        } else {
            native_device::pipe_fence<PIPE_FIX, PIPE_MTE1, kImmediateEvent>();
        }
    }
    __aicore__ void weight_heads(const Task &task, uint32_t columns, uint32_t slot,
                                 uint32_t destination, uint32_t relu_slot, bool reused,
                                 bool wait_credit) {
        if constexpr (kPipelinedRightOperands) {
            if (reused)
                wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kHeadEvent));
            wait_flag(PIPE_FIX, PIPE_MTE1, ::event_t(kReluEvent + relu_slot));
        } else {
            native_device::pipe_fence<PIPE_M, PIPE_MTE1, kImmediateEvent>();
        }
        if constexpr (!kCachedLeftOperands)
            asc_copy_l12l0a(l0a_pointer<half>(), l1_pointer<half>(L1Layout::weights), 0,
                            uint8_t(kMatrixRows / 16), 1, 0);
        const uint16_t padded_columns = (columns + kCubeRows - 1) / kCubeRows * kCubeRows;
        asc_copy_l12l0b(l0b_pointer<half>(kHeadOperandOffset),
                        l1_pointer<half>(L1Layout::relu) +
                            (kPipelinedRightOperands ? relu_slot * kMatrixRows * kKeyRows : 0),
                        padded_columns, kMatrixRows, 0, 0, 1, 1, 1, 1, 1, 1, false, false, true,
                        true, padded_columns);
        if constexpr (kPipelinedRightOperands)
            set_flag(PIPE_MTE1, PIPE_FIX, ::event_t(kReluEvent + relu_slot));
        native_device::pipe_fence<PIPE_MTE1, PIPE_M, kImmediateEvent>();
        auto result = l0c_pointer<float>(kHeadL0COffset);
        if constexpr (kPipelinedRightOperands)
            if (reused)
                wait_flag(PIPE_FIX, PIPE_M, ::event_t(kHeadEvent));
        native_device::mmad<native_device::MmadColumns::Tail>(
            result, l0a_pointer<half>(kWeightOperandOffset), l0b_pointer<half>(kHeadOperandOffset),
            kCubeRows, kMatrixRows, columns, uint8_t(0), true);
        if constexpr (kPipelinedRightOperands)
            set_flag(PIPE_M, PIPE_MTE1, ::event_t(kHeadEvent));
        native_device::pipe_fence<PIPE_M, PIPE_FIX, kImmediateEvent>();
        if (wait_credit)
            CrossCoreWaitFlag<2, PIPE_FIX>(slot ? ScoreCredit1 : ScoreCredit0);
        asc_copy_l0c2gm(workspace_.scores(slot) + destination, result, uint16_t(columns),
                        uint16_t(task.queries), kKeyTileCapacity, kCubeRows, 0,
                        uint64_t(QuantMode_t::NoQuant), 0, false, true);
        if constexpr (kPipelinedRightOperands)
            set_flag(PIPE_FIX, PIPE_M, ::event_t(kHeadEvent));
    }

  public:
    __aicore__ CubePipeline(const Sources &args, uint32_t core)
        : args_(args), workspace_{args, core} {}
    __aicore__ void run() {
        dcci((__gm__ int64_t *)0, cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
        set_fmatrix(uint64_t(kMatrixRows) | (uint64_t(1) << 16));
        set_fmatrix_b(uint64_t(kMatrixRows) | (uint64_t(1) << 16));
        set_l3d_rpt(uint64_t(1) << 16);
        asc_set_l0c_copy_params(1, 0, 0);
        native_device::pipe_fence<PIPE_S, PIPE_MTE1, kImmediateEvent>();
        native_device::pipe_fence<PIPE_S, PIPE_FIX, kImmediateEvent>();
        ScoreCursor cursor(args_, workspace_.core);
        Task task{};
        uint64_t published = 0;
        for (uint64_t ordinal = workspace_.core; cursor.locate(ordinal, task);
             ordinal += kScoreWorkers) {
            if (task.key_begin >= task.key_end)
                continue;
            load_query(task);
            for (uint32_t begin = task.key_begin; begin < task.key_end;) {
                uint32_t slot = published % kScoreSlots;
                bool need_credit = published >= kScoreSlots;
                const uint32_t end = kStreamPanels ? task.key_end
                                                   : min(task.key_end, begin + kKeyTileCapacity);
                load_key(task, begin, min(uint32_t(kKeyRows), end - begin), 0, false);
                uint32_t tile = 0;
                for (uint32_t key = begin; key < end; key += kKeyRows) {
                    const uint32_t columns = min(uint32_t(kKeyRows), end - key);
                    const uint32_t key_slot = tile % kKeySlots;
                    const uint32_t next = key + kKeyRows;
                    if (next < end)
                        load_key(task, next, min(uint32_t(kKeyRows), end - next), 1 - key_slot,
                                 tile != 0);
                    if (key + kKeyRows <= end)
                        query_key<true>(kKeyRows, key_slot, tile != 0, tile >= kReluSlots);
                    else
                        query_key<false>(columns, key_slot, tile != 0, tile >= kReluSlots);
                    if constexpr (kPipelinedRightOperands) {
                        if (tile) {
                            const uint32_t dst = (key - kKeyRows - begin) % kKeyTileCapacity;
                            weight_heads(task, kKeyRows, slot, dst, 1 - key_slot, tile > 1,
                                         need_credit && dst == 0);
                            if constexpr (kStreamPanels) {
                                if (dst + kKeyRows == kKeyTileCapacity) {
                                    CrossCoreSetFlag<2, PIPE_FIX>(slot ? ScoreReady1 : ScoreReady0);
                                    slot = ++published % kScoreSlots;
                                    need_credit = published >= kScoreSlots;
                                }
                            }
                        }
                    } else {
                        weight_heads(task, columns, slot, key - begin, 0, tile != 0,
                                     need_credit && tile == 0);
                    }
                    ++tile;
                }
                if constexpr (kPipelinedRightOperands) {
                    const uint32_t last = (tile - 1) * kKeyRows;
                    const uint32_t dst = last % kKeyTileCapacity;
                    weight_heads(task, end - begin - last, slot, dst, (tile - 1) % kReluSlots,
                                 tile > 1, need_credit && dst == 0);
                    wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kQkEvent));
                    wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kHeadEvent));
                    wait_flag(PIPE_FIX, PIPE_M, ::event_t(kQkEvent));
                    wait_flag(PIPE_FIX, PIPE_M, ::event_t(kHeadEvent));
                    for (uint32_t relu_slot = 0; relu_slot < min(tile, uint32_t(kReluSlots));
                         ++relu_slot)
                        wait_flag(PIPE_MTE1, PIPE_FIX, ::event_t(kReluEvent + relu_slot));
                }
                for (uint32_t key_slot = 0; key_slot < min(tile, uint32_t(kKeySlots)); ++key_slot)
                    wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(kKeyEvent + key_slot));
                CrossCoreSetFlag<2, PIPE_FIX>(slot ? ScoreReady1 : ScoreReady0);
                ++published;
                begin = end;
            }
        }
        for (uint32_t slot = 0; slot < min(published, uint64_t(kScoreSlots)); ++slot)
            CrossCoreWaitFlag<2, PIPE_FIX>(slot ? ScoreCredit1 : ScoreCredit0);
        pipe_barrier(PIPE_ALL);
        if (kBalanceTiles && cursor.partitioned())
            AscendC::SyncAll<false>();
    }
};
} // namespace qli
