#pragma once
#include <common/cube.h>
#include <common/device.h>
#include <quant_gemm/w8a16_grouped/decode_pipeline.h>

namespace w8a16_grouped {
constexpr int kOperandReuseEventBase = 3;
constexpr int kFootprintRetiredEvent = 5;
constexpr int kMatrixStateEvent = 6;
constexpr int kFixStateEvent = 0;
constexpr int kRightOperandEventBase = kSlots;
constexpr int kAccumulatorContinue = 2;
constexpr int kAccumulatorPublish = 3;
constexpr int kChunks = kPanelK / kMemory.dot_k;
static_assert(kPanelK % kMemory.dot_k == 0);

class CubePipeline {
    __gm__ Element *activation_, *workspace_;
    __gm__ Output *output_;
    int dirty_rows_[kSlots] = {kRows, kRows};
    int fmatrix_rows_ = kRows;

    __aicore__ inline static __cbuf__ Element *activation_l1(int slot) {
        return reinterpret_cast<__cbuf__ Element *>(uint64_t(slot * kMemory.a1_bytes));
    }
    __aicore__ inline static __cbuf__ Element *weight_l1(int slot) {
        return reinterpret_cast<__cbuf__ Element *>(
            uint64_t(kSlots * kMemory.a1_bytes + slot * kMemory.b1_bytes));
    }
    __aicore__ inline static int matrix_rows(int valid) {
        if constexpr (kRows == kC0)
            return kC0;
        return (valid + kC0 - 1) / kC0 * kC0;
    }
    __aicore__ inline void initialize() {
        asc_set_l0c_copy_params(1, 0, 0);
        native_device::pipe_fence<PIPE_S, PIPE_FIX, kFixStateEvent>();
        set_l3d_rpt(uint64_t(1) << 16);
        set_fmatrix(uint64_t(kRows) | (uint64_t(1) << 16));
        set_fmatrix_b(uint64_t(kPanelK) | (uint64_t(1) << 16));
        native_device::pipe_fence<PIPE_S, PIPE_MTE1, kMatrixStateEvent>();
        fmatrix_rows_ = kRows;
    }
    __aicore__ inline void load_panel(const Tile &tile, int generation, int known, int core,
                                      int panel, int sync_b, int sync_shift) {
        const int slot = generation & 1;
        if (generation >= kSlots)
            wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot));
        const int rows = matrix_rows(tile.valid);
        auto a_dst = activation_l1(slot);
        if (tile.valid < rows && dirty_rows_[slot] > tile.valid) {
            asc_fill_value_config fill{};
            fill.repeat = 1;
            fill.blk_num = rows * kPanelK * 2 / 32;
            asc_fill_l1(reinterpret_cast<__cbuf__ uint32_t *>(a_dst), uint32_t(0), fill);
            pipe_barrier(PIPE_MTE2);
            dirty_rows_[slot] = tile.valid;
        } else if (tile.valid > dirty_rows_[slot]) {
            dirty_rows_[slot] = tile.valid;
        }
        asc_copy_gm2l1_nd2nz(
            a_dst, activation_ + int64_t(tile.row) * kLogicalK + panel * kPanelK, 1,
            uint16_t(tile.valid), uint16_t(kPanelK), 0, uint16_t(kLogicalK),
            uint16_t(rows), 1, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(slot));
        if (generation >= kSlots)
            wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot + kRightOperandEventBase));
        const int batch = generation >> sync_shift, in_batch = generation & (sync_b - 1);
        const int batch_slot = batch & 1, ws_slot = (batch_slot << sync_shift) + in_batch;
        if (in_batch == 0)
            grouped_gemm::bridge_wait_ready<PIPE_MTE2>(batch_slot);
        const int64_t source =
            int64_t(core) * kCoreWorkspaceElements + int64_t(ws_slot) * kPanelElements;
        asc_copy_gm2l1(weight_l1(slot), workspace_ + source, uint32_t(kMemory.b1_bytes));
        set_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(slot + kRightOperandEventBase));
        if (in_batch + 1 == sync_b && (known < 0 || ((batch + kSlots) << sync_shift) < known))
            grouped_gemm::bridge_set_free<PIPE_MTE2>(batch_slot);
    }
    __aicore__ inline void compute_panel(const Tile &tile, int generation, int known,
                                         int &previous_rows, int panel) {
        const int slot = generation & 1;
        const int rows = matrix_rows(tile.valid);
        if (!panel && generation > 0 && rows != previous_rows)
            native_device::pipe_fence<PIPE_FIX, PIPE_MTE1, kFootprintRetiredEvent>();
        if (!panel && rows > kC0 && rows != fmatrix_rows_) {
            native_device::pipe_fence<PIPE_MTE1, PIPE_S, kMatrixStateEvent>();
            set_fmatrix(uint64_t(rows) | (uint64_t(1) << 16));
            native_device::pipe_fence<PIPE_S, PIPE_MTE1, kMatrixStateEvent>();
            fmatrix_rows_ = rows;
        }
        if (!panel)
            previous_rows = rows;
        wait_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(slot));
        auto a_src = activation_l1(slot);
        for (int chunk = 0; chunk < kChunks; ++chunk) {
            const int dot = generation * kChunks + chunk, operand_slot = dot & 1;
            auto left = reinterpret_cast<__ca__ Element *>(uint64_t(operand_slot * kMemory.a0_bytes));
            auto right = reinterpret_cast<__cb__ Element *>(uint64_t(operand_slot * kMemory.b0_bytes));
            auto accumulator = reinterpret_cast<__cc__ float *>(uint64_t(0));
            if (dot >= kSlots)
                wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kOperandReuseEventBase + operand_slot));
            if (rows == kC0)
                asc_copy_l12l0a(left, a_src + chunk * kMemory.dot_k * rows, 0,
                                uint8_t(kMemory.dot_k / kC0), 1, 0);
            else
                native_device::load_a16_3d(left, a_src + chunk * kMemory.dot_k * rows,
                                           rows, kMemory.dot_k);
            if (chunk + 1 == kChunks && (known < 0 || generation + kSlots < known))
                set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot));
            if (!chunk)
                wait_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(slot + kRightOperandEventBase));
            native_device::load_b16_transposed(
                right, weight_l1(slot) + chunk * kMemory.dot_k * kC0, kColumns, kMemory.dot_k);
            if (chunk + 1 == kChunks && (known < 0 || generation + kSlots < known))
                set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot + kRightOperandEventBase));
            native_device::pipe_fence<PIPE_MTE1, PIPE_M>(operand_slot);
            const uint8_t unit_flag = panel + 1 == kPanels && chunk + 1 == kChunks
                                          ? kAccumulatorPublish
                                          : kAccumulatorContinue;
            native_device::mmad(accumulator, left, right, rows, kMemory.dot_k, kColumns,
                                unit_flag, panel == 0 && chunk == 0);
            set_flag(PIPE_M, PIPE_MTE1, ::event_t(kOperandReuseEventBase + operand_slot));
        }
        if (panel + 1 == kPanels) {
            constexpr auto quant =
                kOutputBf16 ? QuantMode_t::F322BF16 : QuantMode_t::F322F16;
            copy_matrix_cc_to_gm(output_ + int64_t(tile.row) * kLogicalN + tile.col,
                                 reinterpret_cast<__cc__ float *>(uint64_t(0)), 0,
                                 uint16_t(kColumns), uint16_t(tile.valid), kLogicalN, rows,
                                 kAccumulatorPublish, quant, 0, false, true);
        }
    }
    __aicore__ inline void drain(int known, int count, int dots) {
        for (int slot = 0; slot < kSlots; ++slot) {
            if (known < 0 && count > slot) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot));
                wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot + kRightOperandEventBase));
            }
            if (dots > slot)
                wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kOperandReuseEventBase + slot));
        }
        native_device::pipe_fence<PIPE_MTE2, PIPE_S, kDrainEvent>();
        native_device::pipe_fence<PIPE_MTE1, PIPE_S, kDrainEvent>();
        native_device::pipe_fence<PIPE_M, PIPE_S, kDrainEvent>();
        native_device::pipe_fence<PIPE_FIX, PIPE_S, kDrainEvent>();
    }

  public:
    __aicore__ inline void run(GM_ADDR activation, GM_ADDR routing, GM_ADDR output,
                               GM_ADDR workspace) {
        activation_ = reinterpret_cast<__gm__ Element *>(activation);
        output_ = reinterpret_cast<__gm__ Output *>(output);
        workspace_ = reinterpret_cast<__gm__ Element *>(workspace);
        const int core = GetBlockIdx();
        grouped_gemm::Schedule<kRows, kColumns> schedule(
            routing, kExperts, kPanels, kLogicalN, core, kWorkers);
        Tile next{}, current{};
        if (!schedule.next(core, next))
            return;
        initialize();
        const int known = schedule.known_steps(core, kWorkers);
        const int sync_b =
            (kSyncBatch > 1 && known > 0 && known <= kPanels)
                ? (kPanels == 1 ? 1 : (kSyncBatch > 2 ? 2 : kSyncBatch))
                : kSyncBatch;
        const int sync_shift = grouped_gemm::log2_pow2(sync_b);
        int count = known, dots = 0, previous_rows = kRows;
        for (int step = 0; count < 0 || step <= count; ++step) {
            if (step) {
                const int generation = step - 1;
                compute_panel(current, generation, known, previous_rows, generation % kPanels);
                dots += kChunks;
            }
            if (count < 0 || step < count) {
                const int panel = step % kPanels;
                if (step > 0 && !panel && !schedule.next(core + (step / kPanels) * kWorkers, next)) {
                    count = step;
                    if (known < 0 && count > 0 && (count & (sync_b - 1)) != 0)
                        grouped_gemm::bridge_set_free<PIPE_MTE2>(
                            ((count - 1) >> sync_shift) & 1);
                } else {
                    load_panel(next, step, known, core, panel, sync_b, sync_shift);
                    current = next;
                }
            }
        }
        drain(known, count, dots);
    }
};
} // namespace w8a16_grouped
