#pragma once
#include <common/device.h>
#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include <quant_gemm/mxfp4_grouped/layout.h>
#include <quant_gemm/common/schedule.h>

namespace quant_gmm {
using native_device::ub_ptr;
using grouped_gemm::Tile;
using namespace AscendC;
// Native FP16 NZ stream: [owned N16 blocks, StepK, 16]. Input panel credits
// and output byte-chunk credits are independent. Both AIVs publish a panel;
// AIC returns its GM slot only after the ordinary GM->L1 copy completes.
template <class P> class DecodePipeline {
    using Shape = PanelShape<P>;
    static constexpr int kSubVectors = P::AtomElements / kHalfVectorElements;
    static constexpr uint8_t kAtomBlocks = P::AtomElements * kHalfBytes / kDmaBytes;
    // Two even-group halves each execute >= kVectorPipeLatency FP16 repeats (zero PIPE_V barriers).
    static constexpr int kMinSplitGroups = 2 * (arch2201::kVectorPipeLatency / kSubVectors);
    static constexpr int kScaleElements = P::LocalBlocks * P::ScaleGroups * P::C0Elements;
    static constexpr bool kContiguousScales = Shape::step_k == Shape::k || P::ScaleGroups % 2 == 0;
    static constexpr bool kCanInterleaveScales =
        P::UseThreeBank && kContiguousScales &&
        kScaleElements % kHalfVectorElements == 0 && kScaleElements / kHalfVectorElements <= 255 &&
        P::LocalElements == P::Blocks * P::ChunkElements && P::ChunkElements <= P::MicroElements &&
        P::ChunkElements / P::AtomElements >= kMinSplitGroups;
    static_assert(P::Blocks == 2 && kSubVectors == 4 && kAtomBlocks == 32);
    __gm__ uint8_t *packed_, *scales_;
    __gm__ half *workspace_;
    __aicore__ inline void initialize() {
        asc_duplicate(ub_ptr<int16_t>(P::ThresholdOffset), kRankCorrectionBits,
                      uint32_t(P::ThresholdElements));
        asc_sync_pipe(PIPE_V);
        asc_set_mask_norm();
        asc_set_vector_mask(UINT64_MAX, UINT64_MAX);
    }
    __aicore__ inline void unpack_scales(int slot) {
        asc_sync_pipe(PIPE_V);
        auto factors = ub_ptr<half>(P::ScaleOutputOffset);
        auto raw = ub_ptr<uint16_t>(P::ScaleOffset + slot * P::ScaleSlotBytes);
        if constexpr (kContiguousScales)
            asc_uint82half(factors, reinterpret_cast<__ubuf__ uint8_t *>(raw), uint32_t(kScaleElements));
        else
            for (int block = 0; block < P::LocalBlocks; ++block)
                asc_uint82half(factors + block * P::ScaleGroups * P::C0Elements,
                    reinterpret_cast<__ubuf__ uint8_t *>(raw) + block * P::ScaleBlockBytes,
                    uint32_t(P::ScaleGroups * P::C0Elements));
        asc_sync_pipe(PIPE_V);
        asc_half2int16_rn(reinterpret_cast<__ubuf__ int16_t *>(raw), factors, uint32_t(kScaleElements));
        asc_sync_pipe(PIPE_V);
        asc_shiftleft(raw, raw, uint16_t(8), uint32_t(kScaleElements));
        asc_sync_pipe(PIPE_V);
        asc_leakyrelu(factors, reinterpret_cast<__ubuf__ half *>(raw),
                      half(kTaggedScaleCorrection), uint32_t(kScaleElements));
        if constexpr (P::UseThreeBank)
            asc_leakyrelu(ub_ptr<half>(P::ScaleOutputAltOffset), reinterpret_cast<__ubuf__ half *>(raw),
                          half(kTaggedScaleCorrection), uint32_t(kScaleElements));
        asc_set_mask_norm();
        asc_set_vector_mask(UINT64_MAX, UINT64_MAX);
    }
    __aicore__ inline void mul_dual_bg(__ubuf__ half *dst, __ubuf__ half *src,
                                       int start_group, int count_groups) {
        auto s_bg1 = ub_ptr<half>(P::ScaleOutputOffset);
        auto s_bg0 = ub_ptr<half>(P::ScaleOutputAltOffset);
        for (int g = 0; g < count_groups; ) {
            const int abs_g = start_group + g;
            const int step = min(count_groups - g, 8 - (abs_g & 7));
            const bool even = ((abs_g >> 3) & 1) == 0;
            auto s02 = (even ? s_bg0 : s_bg1) + abs_g * P::C0Elements;
            auto s13 = (even ? s_bg1 : s_bg0) + abs_g * P::C0Elements;
#pragma unroll
            for (int sub = 0; sub < kSubVectors; ++sub)
                asc_mul(dst + g * P::AtomElements + sub * kHalfVectorElements,
                        src + g * P::AtomElements + sub * kHalfVectorElements,
                        (sub & 1) ? s13 : s02, uint8_t(step), 1, 1, 0, kAtomBlocks, kAtomBlocks, 1);
            g += step;
        }
    }
    template <bool InterleaveScales>
    __aicore__ inline void decode_micro(__ubuf__ half *decoded, __ubuf__ uint8_t *raw,
                                        int first, int elements, bool release, int slot) {
        const int groups = elements / P::AtomElements;
        auto absolute = ub_ptr<int16_t>(P::AbsoluteOffset);
        auto abs_half = reinterpret_cast<__ubuf__ half *>(absolute);
        auto bits = reinterpret_cast<__ubuf__ int16_t *>(decoded);
        auto thr = ub_ptr<int16_t>(P::ThresholdOffset);
        if (P::UseThreeBank && groups >= kMinSplitGroups) {
            const int gl = (groups / 2) & ~1, gh = groups - gl, el = gl * P::AtomElements;
            const uint8_t rl = uint8_t(gl * kSubVectors), rh = uint8_t(gh * kSubVectors);
            auto factors = ub_ptr<half>(P::ScaleOutputOffset);
            auto raw_scale = ub_ptr<uint16_t>(P::ScaleOffset + slot * P::ScaleSlotBytes);
            constexpr uint8_t s_reps = uint8_t(kScaleElements / kHalfVectorElements);
            asc_int42half(decoded, reinterpret_cast<__ubuf__ int4b_t *>(raw), rl, 1, 1, 8, 2);
            asc_int42half(decoded + el, reinterpret_cast<__ubuf__ int4b_t *>(raw + el / kPackedPerByte), rh, 1, 1, 8, 2);
            if constexpr (!InterleaveScales)
                if (release) set_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
            asc_abs(abs_half, decoded, rl, 1, 1, 8, 8);
            if constexpr (InterleaveScales)
                asc_uint82half(factors, reinterpret_cast<__ubuf__ uint8_t *>(raw_scale), s_reps, 1, 1, 8, 4);
            asc_abs(abs_half + el, decoded + el, rh, 1, 1, 8, 8);
            if constexpr (InterleaveScales)
                asc_half2int16_rn(reinterpret_cast<__ubuf__ int16_t *>(raw_scale), factors, s_reps, 1, 1, 8, 8);
            asc_sub_relu(absolute, absolute, thr, rl, 1, 1, 1, 8, 8, 8);
            if constexpr (InterleaveScales)
                asc_shiftleft(raw_scale, raw_scale, uint32_t(8), s_reps, 1, 1, 8, 8);
            asc_sub_relu(absolute + el, absolute + el, thr, rh, 1, 1, 1, 8, 8, 8);
            asc_add(absolute, bits, absolute, rl, 1, 1, 1, 8, 8, 8);
            if constexpr (InterleaveScales) {
                asc_leakyrelu(factors, reinterpret_cast<__ubuf__ half *>(raw_scale),
                              half(kTaggedScaleCorrection), s_reps, 1, 1, 8, 8);
                asc_leakyrelu(ub_ptr<half>(P::ScaleOutputAltOffset), reinterpret_cast<__ubuf__ half *>(raw_scale),
                              half(kTaggedScaleCorrection), s_reps, 1, 1, 8, 8);
                if (release) set_flag(PIPE_V, PIPE_MTE2, ::event_t(slot + kScaleEventBase));
            }
            asc_add(absolute + el, bits + el, absolute + el, rh, 1, 1, 1, 8, 8, 8);
            const int g0 = first / P::AtomElements;
            mul_dual_bg(decoded, abs_half, g0, gl);
            mul_dual_bg(decoded + el, abs_half + el, g0 + gl, gh);
            return;
        }
        asc_sync_pipe(PIPE_V);
        const uint8_t repeats = elements / kHalfVectorElements;
        asc_int42half(decoded, reinterpret_cast<__ubuf__ int4b_t *>(raw), repeats, 1, 1, 8, 2);
        if (release) set_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
        asc_sync_pipe(PIPE_V);
        asc_abs(abs_half, decoded, repeats, 1, 1, 8, 8);
        asc_sync_pipe(PIPE_V);
        asc_sub_relu(absolute, absolute, thr, repeats, 1, 1, 1, 8, 8, 0);
        asc_sync_pipe(PIPE_V);
        asc_add(absolute, bits, absolute, repeats, 1, 1, 1, 8, 8, 8);
        asc_sync_pipe(PIPE_V);
        auto scale = ub_ptr<half>(P::ScaleOutputOffset) + (first / P::AtomElements) * P::C0Elements;
#pragma unroll
        for (int sub = 0; sub < kSubVectors; ++sub)
            asc_mul(decoded + sub * kHalfVectorElements, abs_half + sub * kHalfVectorElements,
                    scale, uint8_t(groups), 1, 1, 0, kAtomBlocks, kAtomBlocks, 1);
    }
    __aicore__ inline void load_weights(const Tile &tile, int generation, int lane) {
        const int slot = generation & 1;
        if (generation >= kSlots) {
            wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
            wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot + kScaleEventBase));
        }
        const int column = tile.col + lane * (P::Columns / kVectorLanesPerCube);
        const int start = generation % Shape::panels * Shape::step_k;
        const int64_t code_offset = int64_t(tile.expert) * Shape::k * Shape::n / kPackedPerByte +
            int64_t(column) * Shape::k / kPackedPerByte + start * P::C0Elements / kPackedPerByte;
        const int64_t scale_offset = (int64_t(tile.expert) * Shape::k * Shape::n / kScaleGroup +
            int64_t(column) * (Shape::k / kScaleGroup) + start / kScaleGroup * P::C0Elements) * P::ScaleElementBytes;
        if constexpr (Shape::step_k == Shape::k)
            asc_copy_gm2ub_align(ub_ptr<uint8_t>(P::ScaleOffset + slot * P::ScaleSlotBytes),
                scales_ + scale_offset, uint16_t(1),
                uint32_t(P::LocalBlocks * P::ScaleGroups * P::C0Elements), 0, 0, 0, 0);
        else
            asc_copy_gm2ub_align(ub_ptr<uint8_t>(P::ScaleOffset + slot * P::ScaleSlotBytes),
                scales_ + scale_offset, uint16_t(P::LocalBlocks),
                uint32_t(P::ScaleGroups * P::C0Elements * P::ScaleElementBytes), 0, 0,
                uint32_t((Shape::k - Shape::step_k) / kScaleGroup * P::C0Elements * P::ScaleElementBytes), 0);
        set_flag(PIPE_MTE2, PIPE_V, ::event_t(slot + kScaleEventBase));
        asc_copy_gm2ub(ub_ptr<uint8_t>(slot * P::CodeCapacity), packed_ + code_offset,
            uint16_t(P::LocalBlocks), uint16_t(Shape::step_k * P::C0Elements / kPackedPerByte / kDmaBytes),
            uint16_t((Shape::k - Shape::step_k) * P::C0Elements / kPackedPerByte / kDmaBytes), 0);
        set_flag(PIPE_MTE2, PIPE_V, ::event_t(slot));
    }
    __aicore__ inline void compute_block(int block, int known) {
        const int generation = block / P::Blocks, inner = block % P::Blocks;
        const int slot = generation & 1, output_slot = block & 1;
        const int first = inner * P::ChunkElements;
        const bool future = known < 0 || generation + kSlots < known;
        if (block >= kSlots) wait_flag(PIPE_MTE3, PIPE_V, ::event_t(output_slot));
        auto decoded = ub_ptr<half>(P::DecodedOffset + output_slot * P::DecodeCapacity);
        if constexpr (kCanInterleaveScales) {
            if (!inner) {
                wait_flag(PIPE_MTE2, PIPE_V, ::event_t(slot));
                wait_flag(PIPE_MTE2, PIPE_V, ::event_t(slot + kScaleEventBase));
                decode_micro<true>(decoded, ub_ptr<uint8_t>(slot * P::CodeCapacity),
                    0, P::ChunkElements, future, slot);
            } else {
                decode_micro<false>(decoded, ub_ptr<uint8_t>(slot * P::CodeCapacity + first / kPackedPerByte),
                    first, P::ChunkElements, future, slot);
            }
        } else {
            if (!inner) {
                wait_flag(PIPE_MTE2, PIPE_V, ::event_t(slot + kScaleEventBase));
                unpack_scales(slot);
                if (future) set_flag(PIPE_V, PIPE_MTE2, ::event_t(slot + kScaleEventBase));
                wait_flag(PIPE_MTE2, PIPE_V, ::event_t(slot));
            }
            const int elements = min(P::LocalElements - first, P::ChunkElements);
            for (int local = 0; local < elements; local += P::MicroElements) {
                const int count = min(P::MicroElements, elements - local);
                decode_micro<false>(decoded + local,
                    ub_ptr<uint8_t>(slot * P::CodeCapacity + (first + local) / kPackedPerByte),
                    first + local, count, future && inner + 1 == P::Blocks && local + count == elements,
                    slot);
            }
        }
        set_flag(PIPE_V, PIPE_MTE3, ::event_t(output_slot));
    }
    __aicore__ inline void store_block(int block, int count, int core, int lane,
                                       int sync_b, int sync_shift) {
        const int generation = block / P::Blocks, inner = block % P::Blocks;
        const int batch = generation >> sync_shift, in_batch = generation & (sync_b - 1);
        const int batch_slot = batch & 1, ws_slot = (batch_slot << sync_shift) + in_batch;
        const int output_slot = block & 1;
        const int first = inner * P::ChunkElements;
        const int elements = min(P::LocalElements - first, P::ChunkElements);
        if (!inner && in_batch == 0 && batch >= kSlots)
            grouped_gemm::bridge_wait_free<PIPE_MTE3>(batch_slot);
        wait_flag(PIPE_V, PIPE_MTE3, ::event_t(output_slot));
        const int64_t panel_elems = Shape::workspace_panel_bytes / kHalfBytes;
        const int64_t destination =
            int64_t(core) * (P::WorkspaceSlots * panel_elems + Storage::kWorkspaceCorePadElements) +
            int64_t(ws_slot) * panel_elems + lane * P::LocalElements + first;
        asc_copy_ub2gm(workspace_ + destination,
            ub_ptr<half>(P::DecodedOffset + output_slot * P::DecodeCapacity), uint32_t(elements * kHalfBytes));
        if (inner + 1 == P::Blocks && (in_batch + 1 == sync_b || (count >= 0 && generation + 1 == count)))
            grouped_gemm::bridge_set_ready<PIPE_MTE3>(batch_slot);
        if (count < 0 || block + kSlots < count * P::Blocks)
            set_flag(PIPE_MTE3, PIPE_V, ::event_t(output_slot));
    }
  public:
    __aicore__ inline void run(GM_ADDR packed, GM_ADDR scales, GM_ADDR routing, GM_ADDR workspace,
                               int experts, int cores) {
        packed_ = packed; scales_ = scales; workspace_ = reinterpret_cast<__gm__ half *>(workspace);
        const int core = GetBlockIdx() / kVectorLanesPerCube, lane = GetSubBlockIdx();
        grouped_gemm::Schedule<P::Rows, P::Columns> schedule(routing, experts, Shape::panels, Shape::n, core, cores);
        Tile tile{};
        if (!schedule.next(core, tile)) return;
        initialize();
        const int known = schedule.known_steps(core, cores);
        const int sync_b = (P::SyncBatch > 2 && known > 0 && known <= Shape::panels) ? 2 : P::SyncBatch;
        const int sync_shift = grouped_gemm::log2_pow2(sync_b);
        int count = known;
        for (int step = 0; count < 0 || step < count * P::Blocks + kSlots; ++step) {
            const bool load_step = step == 0 || step % P::Blocks == P::Blocks - 1;
            const int generation = (step + 1) / P::Blocks;
            if (load_step && (count < 0 || generation < count)) {
                if (generation % Shape::panels == 0 &&
                    !schedule.next(core + generation / Shape::panels * cores, tile)) count = generation;
                else load_weights(tile, generation, lane);
            }
            const bool credit_wait = step >= kSlots * sync_b * P::Blocks + kSlots &&
                                     ((step - kSlots) & (P::Blocks * sync_b - 1)) == 0;
            if (step >= kSlots && !credit_wait) store_block(step - kSlots, count, core, lane, sync_b, sync_shift);
            if (step >= 1 && (count < 0 || step - 1 < count * P::Blocks)) compute_block(step - 1, known);
            if (credit_wait) store_block(step - kSlots, count, core, lane, sync_b, sync_shift);
        }
        const int num_batches = (count + sync_b - 1) >> sync_shift;
        for (int slot = 0; slot < kSlots; ++slot) {
            if (known < 0 && count > slot) {
                wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
                wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot + kScaleEventBase));
            }
            if (known < 0 && num_batches > slot)
                grouped_gemm::bridge_wait_free<PIPE_MTE3>(slot);
        }
        if (known < 0 && count > 0) {
            native_device::pipe_fence<PIPE_MTE2, PIPE_S, kRetirementEvent>();
        }
        native_device::pipe_fence<PIPE_MTE3, PIPE_S, kRetirementEvent>();
    }
};
} // namespace quant_gmm
