#pragma once
#include <common/device.h>
#include <quant_gemm/common/bridge.h>
#include <quant_gemm/common/schedule.h>
#include <quant_gemm/common/w8a16_decode_core.h>
#include <quant_gemm/w8a16_grouped/tiling.h>

namespace w8a16_grouped {
using namespace AscendC;
using grouped_gemm::Tile;
using native_device::ub_ptr;

constexpr int kLogicalK = W8A16_GMM_K;
constexpr int kLogicalN = W8A16_GMM_N;
constexpr int kExperts = W8A16_GMM_EXPERTS;
constexpr int kRows = W8A16_GMM_BM;
constexpr int kColumns = W8A16_GMM_BN;
constexpr int kPanelK = W8A16_GMM_BK;
constexpr int kWorkers = W8A16_GMM_WORKERS;
constexpr int kPanels = kLogicalK / kPanelK;
constexpr bool kBf16 = W8A16_GMM_BF16;
constexpr bool kOutputBf16 = W8A16_GMM_OUTPUT_BF16;
#if W8A16_GMM_BF16
using Element = bfloat16_t;
#else
using Element = half;
#endif
#if W8A16_GMM_OUTPUT_BF16
using Output = bfloat16_t;
#else
using Output = half;
#endif
constexpr w8a16::Storage kMemory(kRows, kColumns, kPanelK, kBf16);
static_assert(kMemory.fits() && kLogicalK % kPanelK == 0 && kLogicalN % kColumns == 0);

constexpr int kSlots = w8a16::kSlots;
constexpr int kC0 = w8a16::kC0;
constexpr int kGroup = w8a16::kGroup;
constexpr int kVectorActors = w8a16::kVectorActors;
constexpr int kLocalBlocks = kColumns / (kVectorActors * kC0);
constexpr int kPanelGroups = (kPanelK + kGroup - 1) / kGroup;
constexpr int kPanelElements = kPanelK * kColumns;
constexpr int kPanelBytes = kPanelElements * int(sizeof(Element));
constexpr int kSyncBatch = sync_batch(kRows, kPanelBytes);
constexpr int64_t kCoreWorkspaceElements = workspace_core_elements(kRows, kColumns, kPanelK);
constexpr int kDrainEvent = 7;

class DecodePipeline {
    __gm__ int8_t *weight_;
    __gm__ half *scales_;
    __gm__ Element *workspace_;

    __aicore__ inline void load_panel(const Tile &tile, int generation, int lane) {
        const int slot = generation & 1;
        const int start = (generation % kPanels) * kPanelK;
        const int column = tile.col + lane * (kColumns / kVectorActors);
        if (generation >= kSlots) {
            wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
            wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot + kSlots));
        }
        const int64_t weight_off = int64_t(tile.expert) * kLogicalN * kLogicalK +
                                   int64_t(column) * kLogicalK + int64_t(start) * kC0;
        asc_copy_gm2ub(ub_ptr<int8_t>(slot * kMemory.local_elements),
                       weight_ + weight_off,
                       uint16_t(kLocalBlocks), uint16_t(kPanelK * kC0 / 32),
                       uint16_t((kLogicalK - kPanelK) * kC0 / 32), 0);
        set_flag(PIPE_MTE2, PIPE_V, ::event_t(slot));
        const int64_t scale_off = int64_t(tile.expert) * kLogicalN * (kLogicalK / kGroup) +
                                  int64_t(column) * (kLogicalK / kGroup) +
                                  int64_t(start / kGroup) * kC0;
        asc_copy_gm2ub(ub_ptr<half>(kMemory.scale_offset + slot * kMemory.scale_stride),
                       scales_ + scale_off,
                       uint16_t(kLocalBlocks), uint16_t(kPanelGroups),
                       uint16_t(kLogicalK / kGroup - kPanelGroups), 0);
        set_flag(PIPE_MTE2, PIPE_V, ::event_t(slot + kSlots));
    }

    __aicore__ inline void decode_chunk(int block, int known) {
        const int generation = block / kSlots, inner = block % kSlots;
        const int slot = generation & 1, output_slot = block & 1;
        const bool release = inner + 1 == kSlots && (known < 0 || generation + kSlots < known);
        w8a16::decode_w8a16_chunk<kBf16, kPanelK, kRows, kColumns>(
            slot, inner, output_slot, block >= kSlots, release);
    }

    __aicore__ inline void store_chunk(int block, int count, int core, int lane,
                                       int sync_b, int sync_shift) {
        const int generation = block / kSlots, inner = block % kSlots;
        const int batch = generation >> sync_shift, in_batch = generation & (sync_b - 1);
        const int batch_slot = batch & 1, ws_slot = (batch_slot << sync_shift) + in_batch;
        const int output_slot = block & 1;
        if (!inner && in_batch == 0 && batch >= kSlots)
            grouped_gemm::bridge_wait_free<PIPE_MTE3>(batch_slot);
        wait_flag(PIPE_V, PIPE_MTE3, ::event_t(output_slot));
        const int64_t destination = int64_t(core) * kCoreWorkspaceElements +
                                    int64_t(ws_slot) * kPanelElements +
                                    int64_t(lane) * kMemory.local_elements +
                                    int64_t(inner) * kMemory.chunk_elements;
        asc_copy_ub2gm(workspace_ + destination,
                       ub_ptr<Element>(kMemory.decoded_offset +
                                       output_slot * kMemory.chunk_elements * 2),
                       uint32_t(kMemory.chunk_elements * 2));
        if (inner + 1 == kSlots && (in_batch + 1 == sync_b || (count >= 0 && generation + 1 == count)))
            grouped_gemm::bridge_set_ready<PIPE_MTE3>(batch_slot);
        if (count < 0 || block + kSlots < count * kSlots)
            set_flag(PIPE_MTE3, PIPE_V, ::event_t(output_slot));
    }

  public:
    __aicore__ inline void run(GM_ADDR weight, GM_ADDR scales, GM_ADDR routing, GM_ADDR workspace) {
        weight_ = reinterpret_cast<__gm__ int8_t *>(weight);
        scales_ = reinterpret_cast<__gm__ half *>(scales);
        workspace_ = reinterpret_cast<__gm__ Element *>(workspace);
        const int core = GetBlockIdx() / kVectorActors, lane = GetSubBlockIdx();
        grouped_gemm::Schedule<kRows, kColumns> schedule(
            routing, kExperts, kPanels, kLogicalN, core, kWorkers);
        Tile tile{};
        if (!schedule.next(core, tile))
            return;
        asc_set_mask_norm();
        asc_set_vector_mask(UINT64_MAX, UINT64_MAX);
        const int known = schedule.known_steps(core, kWorkers);
        const int sync_b =
            (kSyncBatch > 1 && known > 0 && known <= kPanels)
                ? (kPanels == 1 ? 1 : (kSyncBatch > 2 ? 2 : kSyncBatch))
                : kSyncBatch;
        const int sync_shift = grouped_gemm::log2_pow2(sync_b);
        const int sync_blocks = kSlots * sync_b;
        int count = known;
        for (int step = 0; count < 0 || step < count * kSlots + kSlots; ++step) {
            const bool load_step = step == 0 || (step & 1) == 1;
            const int generation = (step + 1) / kSlots;
            if (load_step && (count < 0 || generation < count)) {
                if (generation > 0 && generation % kPanels == 0 &&
                    !schedule.next(core + (generation / kPanels) * kWorkers, tile)) {
                    count = generation;
                } else {
                    load_panel(tile, generation, lane);
                }
            }
            const bool credit_wait = step >= kSlots * sync_blocks + kSlots &&
                                     ((step - kSlots) & (sync_blocks - 1)) == 0;
            if (step >= kSlots && !credit_wait)
                store_chunk(step - kSlots, count, core, lane, sync_b, sync_shift);
            if (step >= 1 && (count < 0 || step - 1 < count * kSlots))
                decode_chunk(step - 1, known);
            if (credit_wait)
                store_chunk(step - kSlots, count, core, lane, sync_b, sync_shift);
        }
        const int num_batches = (count + sync_b - 1) >> sync_shift;
        for (int slot = 0; slot < kSlots; ++slot) {
            if (known < 0 && count > slot) {
                wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
                wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot + kSlots));
            }
            if (known < 0 && num_batches > slot)
                grouped_gemm::bridge_wait_free<PIPE_MTE3>(slot);
        }
        if (known < 0 && count > 0)
            native_device::pipe_fence<PIPE_MTE2, PIPE_S, kDrainEvent>();
        native_device::pipe_fence<PIPE_MTE3, PIPE_S, kDrainEvent>();
    }
};
} // namespace w8a16_grouped
