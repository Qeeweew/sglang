#pragma once
#include <common/cube.h>
#include <common/device.h>
#include <quant_gemm/common/w8a16_decode_core.h>
#include <quant_gemm/w8a16_dense/layout.h>

namespace w8a16::compact {
// One wave, no recycling between jobs. Each actor stages every INT8 panel
// exactly once in bank 0. Use the first barrier-free conversion size so that
// the consumer can start before the full column tile has been decoded.
constexpr int kPanel = kVectorActors * kSlots * kCastChunkElements;
constexpr int kDepth = kPanel / kColumns;
constexpr int kSteps = kLogicalK / kDepth;
constexpr int kMaxSteps = kUbBankBytes / (kPanel / kVectorActors);
constexpr int kActivation = kRows * kLogicalK;
// Either split a large panel for earlier hand-off, or let the producer
// fill more than two panels without waiting for a GM slot to return.
// The original L0 dot width and the ascending K order are unchanged.
constexpr bool kEligible = kBf16 && W8A16_OUTPUT_BF16 && kBatches == 1 &&
                           kColumnTiles <= kWorkers && kDepth >= kGroup && kDepth <= kPanelK &&
                           kLogicalK % kDepth == 0 && kDepth % kMemory.dot_k == 0 && kSteps >= 2 &&
                           kSteps <= kMaxSteps && (kSteps > kSlots || kDepth < kPanelK) &&
                           2 * (kSlots * kPanel + kActivation) <= arch2201::kL1Bytes;

__aicore__ inline bool enabled(int64_t rows, int64_t capacity) {
    return kEligible && rows <= kRows && capacity >= int64_t(kLogicalN) * kLogicalK;
}

template <int Depth> struct Pipeline {
    static constexpr Storage mem{kRows, kColumns, Depth, true};
    static constexpr int panels = kLogicalK / Depth;
    static constexpr int lane_width = kColumns / kVectorActors;
    static_assert(!kEligible || (mem.fits() && kPanel == kColumns * Depth));
    static_assert(!kEligible || panels + kSlots <= 8);
    static_assert(!kEligible || kRows != kC0 || kActivation * 2 <= arch2201::kL0ABytes);
    static_assert(!kEligible || panels * mem.local_elements <= kUbBankBytes);
    static_assert(!kEligible || mem.scale_offset + panels * mem.scale_stride <= arch2201::kUbBytes);
    static_assert(!kEligible || mem.chunk_elements == kCastChunkElements);

    __aicore__ static inline void load(__gm__ int8_t *w, __gm__ half *s, int panel) {
        constexpr int blocks = lane_width / kC0;
        asc_copy_gm2ub(ub_ptr<half>(mem.scale_offset + panel * mem.scale_stride),
                       s + panel * (Depth / kGroup) * kC0, uint16_t(blocks),
                       uint16_t(Depth / kGroup), uint16_t((kLogicalK - Depth) / kGroup), 0);
        set_flag(PIPE_MTE2, PIPE_V, ::event_t(panel + kSlots));
        asc_copy_gm2ub(ub_ptr<int8_t>(panel * mem.local_elements), w + panel * Depth * kC0,
                       uint16_t(blocks), uint16_t(Depth * kC0 / 32),
                       uint16_t((kLogicalK - Depth) * kC0 / 32), 0);
        set_flag(PIPE_MTE2, PIPE_V, ::event_t(panel));
    }

    __aicore__ static inline void decode(GM_ADDR weight, GM_ADDR scales, GM_ADDR workspace) {
        const int core = GetBlockIdx() / kVectorActors;
        const int lane = GetSubBlockIdx();
        const int col = core * kColumns + lane * lane_width;
        auto w = reinterpret_cast<__gm__ int8_t *>(weight) + int64_t(col) * kLogicalK;
        auto s = reinterpret_cast<__gm__ half *>(scales) + int64_t(col) * (kLogicalK / kGroup);
        auto tmp = reinterpret_cast<__gm__ Element *>(workspace) + core * panels * kPanel +
                   lane * mem.local_elements;
        asc_set_mask_norm();
        asc_set_vector_mask(UINT64_MAX, UINT64_MAX);
        // Load at most one panel ahead. The scale event of panel p is retired
        // by its first chunk before its ID is reused for bytes of panel p+2.
        load(w, s, 0);
#pragma unroll
        for (int p = 0; p < panels; ++p) {
            if (p + 1 < panels)
                load(w, s, p + 1);
#pragma unroll
            for (int chunk = 0; chunk < kSlots; ++chunk) {
                decode_w8a16_chunk<true, Depth, kRows, kColumns>(p, chunk, chunk, p != 0, false);
                wait_flag(PIPE_V, PIPE_MTE3, ::event_t(chunk));
                asc_copy_ub2gm(tmp + p * kPanel + chunk * mem.chunk_elements,
                               ub_ptr<Element>(mem.decoded_offset + chunk * mem.chunk_elements * 2),
                               uint32_t(2 * mem.chunk_elements));
                if (p + 1 < panels)
                    set_flag(PIPE_MTE3, PIPE_V, ::event_t(chunk));
            }
            CrossCoreSetFlag<kGroupFlagMode, PIPE_MTE3>(p);
        }
        native_device::pipe_fence<PIPE_MTE3, PIPE_S, kDrainEvent>();
    }

    __aicore__ static inline void compute(GM_ADDR input, GM_ADDR output, GM_ADDR workspace,
                                          int rows) {
        // A occupies one L1 region for the whole job. Double buffer B in L1
        // only, returning each slot after its last MTE1 import. Each GM panel
        // is published once by the AIV pair, with no wraparound.
        constexpr int dot = kMemory.dot_k;
        constexpr int parts = Depth / dot;
        const int core = GetBlockIdx();
        const int padded = (rows + kC0 - 1) / kC0 * kC0;
        auto x = reinterpret_cast<__gm__ Element *>(input);
        auto y = reinterpret_cast<__gm__ Element *>(output) + core * kColumns;
        auto tmp = reinterpret_cast<__gm__ Element *>(workspace) + core * panels * kPanel;
        auto rhs = reinterpret_cast<__cbuf__ Element *>(uint64_t(0));
        auto lhs = rhs + kSlots * kPanel;
        auto a0 = reinterpret_cast<__ca__ Element *>(uint64_t(0));
        auto b0 = reinterpret_cast<__cb__ Element *>(uint64_t(0));
        auto acc = reinterpret_cast<__cc__ float *>(uint64_t(0));
        asc_set_l0c_copy_params(1, 0, 0);
        native_device::pipe_fence<PIPE_S, PIPE_FIX, 0>();
        set_l3d_rpt(uint64_t(1) << 16);
        set_fmatrix(uint64_t(padded) | (uint64_t(1) << 16));
        set_fmatrix_b(uint64_t(Depth) | (uint64_t(1) << 16));
        native_device::pipe_fence<PIPE_S, PIPE_MTE1, kStateEvent>();
        if (padded != rows) {
            asc_fill_value_config fill{};
            fill.repeat = 1;
            fill.blk_num = padded * kLogicalK * 2 / 32;
            asc_fill_l1(reinterpret_cast<__cbuf__ uint32_t *>(lhs), uint32_t(0), fill);
            pipe_barrier(PIPE_MTE2);
        }
        asc_copy_gm2l1_nd2nz(lhs, x, 1, uint16_t(rows), uint16_t(kLogicalK), 0, uint16_t(kLogicalK),
                             uint16_t(padded), 1, 0);
        native_device::pipe_fence<PIPE_MTE2, PIPE_MTE1, 0>();
        if constexpr (kRows == kC0) {
            asc_copy_l12l0a(a0, lhs, 0, uint8_t(kLogicalK / kC0), 1, 0);
        }
#pragma unroll
        for (int p = 0; p < panels; ++p) {
            const int slot = p % kSlots;
            if (p >= kSlots)
                wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot));
            CrossCoreWaitFlag<kGroupFlagMode, PIPE_MTE2>(p);
            auto src = rhs + slot * kPanel;
            asc_copy_gm2l1(src, tmp + p * kPanel, uint32_t(2 * kPanel));
            set_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(slot));
#pragma unroll
            for (int j = 0; j < parts; ++j) {
                const int i = p * parts + j;
                const int operand = i % kSlots;
                if (i >= kSlots)
                    wait_flag(PIPE_M, PIPE_MTE1, ::event_t(operand));
                auto a = a0 + (kRows == kC0 ? i : operand) * kRows * dot;
                auto b = b0 + operand * kColumns * dot;
                if constexpr (kRows != kC0) {
                    native_device::load_a16_3d(a, lhs + i * dot * padded, padded, dot);
                }
                if (!j)
                    wait_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(slot));
                native_device::load_b16_transposed(b, src + j * dot * kC0, kColumns, dot);
                if (j + 1 == parts && p + kSlots < panels)
                    set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot));
                native_device::pipe_fence<PIPE_MTE1, PIPE_M>(operand);
                const uint8_t unit =
                    i + 1 == panels * parts ? kAccumulatorPublish : kAccumulatorContinue;
                native_device::mmad(acc, a, b, padded, dot, kColumns, unit, i == 0);
                if (i + kSlots < panels * parts)
                    set_flag(PIPE_M, PIPE_MTE1, ::event_t(operand));
            }
        }
        copy_matrix_cc_to_gm(y, acc, 0, uint16_t(kColumns), uint16_t(rows), kLogicalN, padded,
                             kAccumulatorPublish, QuantMode_t::F322BF16, 0, false, true);
        pipe_barrier(PIPE_ALL);
    }
};
} // namespace w8a16::compact
