#pragma once
#include <common/device.h>
#include <quant_gemm/common/w8a16_decode_core.h>
#include <quant_gemm/w8a16_dense/layout.h>

namespace w8a16 {
using native_device::ub_ptr;
template <bool Tail> class DecodePipeline {
    using Pass = ColumnPass<Tail>;
    static constexpr int kColumns = Pass::width;
    static constexpr Storage kMemory = Pass::memory;
    static constexpr int kLocalBlocks = kColumns / (kVectorActors * kC0);
    __gm__ int8_t *weight_;
    __gm__ half *scales_;
    __gm__ Element *workspace_;
    int bridge_slots_;
    __aicore__ inline void load_panel(const Tile &tile, int generation, int lane) {
        const int slot = generation % kSlots, start = generation % kPanels * kPanelK;
        const int column = tile.batch * kLogicalN + tile.column + lane * kColumns / kVectorActors;
        if (generation >= kSlots) {
            wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
            wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot + kSlots));
        }
        asc_copy_gm2ub(ub_ptr<int8_t>(slot * kMemory.local_elements),
            weight_ + int64_t(column) * kLogicalK + start * kC0,
            uint16_t(kLocalBlocks), uint16_t(kPanelK * kC0 / 32),
            uint16_t((kLogicalK - kPanelK) * kC0 / 32), 0);
        set_flag(PIPE_MTE2, PIPE_V, ::event_t(slot));
        asc_copy_gm2ub(ub_ptr<half>(kMemory.scale_offset + slot * kMemory.scale_stride),
            scales_ + int64_t(column) * (kLogicalK / kGroup) + (start / kGroup) * kC0,
            uint16_t(kLocalBlocks), uint16_t(kPanelGroups),
            uint16_t(kLogicalK / kGroup - kPanelGroups), 0);
        set_flag(PIPE_MTE2, PIPE_V, ::event_t(slot + kSlots));
    }
    __aicore__ inline void decode_chunk(int block, int count) {
        const int generation = block / kSlots, inner = block % kSlots;
        const int slot = generation % kSlots, output_slot = block % kSlots;
        const bool release = inner + 1 == kSlots && generation + kSlots < count;
        decode_w8a16_chunk<kBf16, kPanelK, kRows, kColumns>(
            slot, inner, output_slot, block >= kSlots, release);
    }
    __aicore__ inline void store_chunk(int block, int count, int core, int lane) {
        const int generation = block / kSlots, inner = block % kSlots;
        const int slot = (kDeepBridge || kPairBridge)
                             ? (generation & (bridge_slots_ - 1)) : generation % kSlots;
        const int output_slot = block % kSlots;
        if (kPairBridge && bridge_slots_ == kDecodeSlots) {
            if (!inner && generation >= kDecodeSlots &&
                (generation == kDecodeSlots || (generation & 1)))
                CrossCoreWaitFlag<kGroupFlagMode, PIPE_MTE3>(
                    kSlots + pair_flag(generation - kDecodeSlots));
        } else if constexpr (kDeepBridge) {
            if (!inner && generation >= bridge_slots_)
                CrossCoreWaitFlag<kGroupFlagMode, PIPE_MTE3>(slot + bridge_slots_);
        } else if (!inner && generation >= kSlots) {
            if (slot == 0) CrossCoreWaitFlag<kGroupFlagMode, PIPE_MTE3>(Pass::kPanel0Free);
            else CrossCoreWaitFlag<kGroupFlagMode, PIPE_MTE3>(Pass::kPanel1Free);
        }
        wait_flag(PIPE_V, PIPE_MTE3, ::event_t(output_slot));
        const int64_t destination = (int64_t(core) * bridge_slots_ + slot) * kPanelK * kColumns +
                                    lane * kMemory.local_elements + inner * kMemory.chunk_elements;
        asc_copy_ub2gm(workspace_ + destination,
            ub_ptr<Element>(kMemory.decoded_offset + output_slot * kMemory.chunk_elements * 2),
            uint32_t(kMemory.chunk_elements * 2));
        if (inner + 1 == kSlots) {
            if (kPairBridge && bridge_slots_ == kDecodeSlots) {
                if (!(generation & 1) || generation + 1 == count)
                    CrossCoreSetFlag<kGroupFlagMode, PIPE_MTE3>(pair_flag(generation));
            } else if constexpr (kDeepBridge) CrossCoreSetFlag<kGroupFlagMode, PIPE_MTE3>(slot);
            else if (slot == 0) CrossCoreSetFlag<kGroupFlagMode, PIPE_MTE3>(Pass::kPanel0Ready);
            else CrossCoreSetFlag<kGroupFlagMode, PIPE_MTE3>(Pass::kPanel1Ready);
        }
        if (block + kSlots < count * kSlots) set_flag(PIPE_MTE3, PIPE_V, ::event_t(output_slot));
    }
  public:
    __aicore__ inline void run(GM_ADDR weight, GM_ADDR scales, GM_ADDR workspace,
                               int64_t rows, int slots, bool split) {
        bridge_slots_ = slots;
        weight_ = reinterpret_cast<__gm__ int8_t *>(weight);
        scales_ = reinterpret_cast<__gm__ half *>(scales);
        workspace_ = reinterpret_cast<__gm__ Element *>(workspace);
        const int core = GetBlockIdx() / kVectorActors, lane = GetSubBlockIdx();
        int64_t jobs = (rows + kRows - 1) / kRows * (kLogicalN / kColumns) * kBatches;
        if constexpr (kSplitWave) {
            if (split) jobs = Tail ? 2 * kTailTiles : kWholeTiles;
        }
        const int count = int((jobs - core + kWorkers - 1) / kWorkers) * kPanels;
        asc_set_mask_norm();
        asc_set_vector_mask(UINT64_MAX, UINT64_MAX);
        // Keep unrolled code small: at most eight panel loads and sixteen
        // vector chunks. One wave has a single, constant N tile per worker.
        if constexpr (kDeepBridge) {
            if (slots == kDecodeSlots) {
                const Tile tile = coordinates(core, rows);
                load_panel(tile, 0, lane);
#pragma unroll
                for (int panel = 0; panel < kPanels; ++panel) {
                    if (panel + 1 < kPanels) load_panel(tile, panel + 1, lane);
                    const int block = panel * kSlots;
                    decode_chunk(block, kPanels);
                    if (panel < kDecodeSlots) store_chunk(block, kPanels, core, lane);
                    decode_chunk(block + 1, kPanels);
                    if (panel >= kDecodeSlots) store_chunk(block, kPanels, core, lane);
                    store_chunk(block + 1, kPanels, core, lane);
                }
                native_device::pipe_fence<PIPE_MTE3, PIPE_S, kDrainEvent>();
                return;
            }
        }
        for (int step = 0; step < count * kSlots + kSlots; ++step) {
            const int generation = step / kSlots;
            if (step % kSlots == 0 && generation < count) {
                if constexpr (Tail) load_panel(Pass::half_tile(core, rows), generation, lane);
                else load_panel(coordinates(core + int64_t(generation / kPanels) * kWorkers, rows), generation, lane);
            }
            const bool gm_reuse_wait = step >= (bridge_slots_ + 1) * kSlots &&
                                       (step - kSlots) % kSlots == 0;
            if (step >= kSlots && !gm_reuse_wait) store_chunk(step - kSlots, count, core, lane);
            if (step >= 1 && step - 1 < count * kSlots) decode_chunk(step - 1, count);
            if (gm_reuse_wait) store_chunk(step - kSlots, count, core, lane);
        }
        native_device::pipe_fence<PIPE_MTE3, PIPE_S, kDrainEvent>();
    }
};
} // namespace w8a16
