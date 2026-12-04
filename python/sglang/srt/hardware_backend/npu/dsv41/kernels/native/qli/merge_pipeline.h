#pragma once
#include <common/device.h>
#include <qli/rank_pipeline.h>

namespace qli {
// A separate launch is the global publication boundary between K partitions.
class MergePipeline {
    const Sources &args_;
    Workspace workspace_;

    __aicore__ static void merge_sorted_split(__ubuf__ float *accumulator, uint32_t keep,
                                              __ubuf__ float *incoming) {
        // Incoming split is sorted descending; skip immediately if empty or max <= tau.
        native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
        const float max_in = incoming[0];
        const float tau = accumulator[2 * (keep - 1)];
        const int32_t last_id = reinterpret_cast<__ubuf__ int32_t *>(accumulator)[2 * (keep - 1) + 1];
        native_device::pipe_fence<PIPE_S, PIPE_V, kImmediateEvent>();
        if (last_id != -1 && max_in <= tau)
            return;
        if (reinterpret_cast<__ubuf__ int32_t *>(incoming)[1] == -1)
            return;
        static_assert(UbLayout::tokens - UbLayout::sort1 >= 4 * kKeyTileCapacity * sizeof(float));
        RankPipeline::merge(accumulator, keep, incoming, keep, ub_ptr<float>(UbLayout::sort1));
    }

  public:
    __aicore__ explicit MergePipeline(const Sources &args) : args_(args), workspace_{args, 0} {}
    __aicore__ void run() {
        for (uint32_t row = GetBlockIdx(); row < args_.rows; row += kWorkers) {
            auto accumulator = ub_ptr<float>(UbLayout::tokens);
            auto blocks = ub_ptr<float>(UbLayout::mode);
            auto incoming = ub_ptr<float>(UbLayout::sort0);
            RankPipeline::empty(accumulator, kKeep);
            if constexpr (kMode == kSourceCandidates)
                RankPipeline::empty(blocks, kKeyTileCapacity);
            for (uint32_t split = 0; split < kKeySplits; ++split) {
                native_device::pipe_fence<PIPE_V, PIPE_MTE2, kImmediateEvent>();
                asc_copy_gm2ub(incoming, workspace_.ranks(row, split),
                               uint32_t((kKeep * 2) * sizeof(float)));
                native_device::pipe_fence<PIPE_MTE2, PIPE_V, kImmediateEvent>();
                merge_sorted_split(accumulator, kKeep, incoming);
                if constexpr (kMode == kSourceCandidates) {
                    native_device::pipe_fence<PIPE_V, PIPE_MTE2, kImmediateEvent>();
                    asc_copy_gm2ub(incoming, workspace_.ranks(row, split) + (kKeep * 2),
                                   uint32_t((kKeyTileCapacity * 2) * sizeof(float)));
                    native_device::pipe_fence<PIPE_MTE2, PIPE_V, kImmediateEvent>();
                    merge_sorted_split(blocks, kKeyTileCapacity, incoming);
                }
            }
            auto ids = ub_ptr<int32_t>(UbLayout::indices);
            RankPipeline::extract_ids(ids, accumulator, kTopk);
            native_device::pipe_fence<PIPE_V, PIPE_MTE3, kImmediateEvent>();
            asc_copy_ub2gm(gm_pointer<int32_t>(args_.indices) + (uint64_t(row) * kTopk), ids,
                           uint32_t(kTopk * sizeof(int32_t)));
            native_device::pipe_fence<PIPE_MTE3, PIPE_V, kImmediateEvent>();
            if constexpr (kMode == kSourceCandidates) {
                RankPipeline::extract_ids(ids, blocks, kKeyTileCapacity);
                native_device::pipe_fence<PIPE_V, PIPE_MTE3, kImmediateEvent>();
                asc_copy_ub2gm(
                    gm_pointer<int32_t>(args_.candidate_out) + (uint64_t(row) * kKeyTileCapacity),
                    ids, uint32_t(kKeyTileCapacity * sizeof(int32_t)));
                native_device::pipe_fence<PIPE_MTE3, PIPE_V, kImmediateEvent>();
            }
        }
        pipe_barrier(PIPE_ALL);
    }
};
} // namespace qli
