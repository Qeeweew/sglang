#pragma once
#include <common/device.h>
#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include <attention/state.h>

namespace attention {
using native_device::ub_ptr;

class VectorPipeline {
    const Sources &sources_;
    Workspace workspace_;
    RequestCursor cursor_;
    int32_t core_, subblock_, tasks_;
    int32_t compressed_batch_ = -1, compressed_available_ = 0, compressed_residual_ = 0;
    bool rope_in_busy_ = false;
    bool rope_q_out_busy_ = false;
    bool rope_o_out_busy_ = false;

    static constexpr int32_t kLocalHeads = kHeads / 2;
    static constexpr int32_t kHeadTile =
        kLocalHeads < UbLayout::kSoftmaxHeadTile ? kLocalHeads : UbLayout::kSoftmaxHeadTile;
    static constexpr bool kCrossTaskSoftmaxRing =
        !kSparse && !kQNorm && UbLayout::kDoubleBufferSoftmax && (kLocalHeads <= kHeadTile);

    __aicore__ __attribute__((always_inline)) void init_persistent() {
        asc_copy_gm2ub(ub_ptr<float>(UbLayout::sinks),
                       gm_pointer<float>(sources_.sinks) + subblock_ * kLocalHeads,
                       uint32_t(kLocalHeads * sizeof(float)));
        asc_duplicate(ub_ptr<float>(UbLayout::ones), 1.0f, kHeads);
        if constexpr (kAnyRoPE) {
            auto sids = ub_ptr<uint32_t>(UbLayout::swap_ids);
            sids[0] = 4;
            sids[1] = 0;
            sids[2] = 12;
            sids[3] = 8;
            sids[4] = 20;
            sids[5] = 16;
            sids[6] = 28;
            sids[7] = 24;
            auto tids = ub_ptr<uint32_t>(UbLayout::trig_ids);
            tids[0] = 0;
            tids[1] = 0;
            tids[2] = 4;
            tids[3] = 4;
            tids[4] = 8;
            tids[5] = 8;
            tids[6] = 12;
            tids[7] = 12;
            native_device::pipe_fence<PIPE_S, PIPE_V, kImmediateEvent>();
            for (uint32_t n = 8; n < uint32_t(kRoPEDim); n *= 2) {
                asc_add_scalar(reinterpret_cast<__ubuf__ int32_t *>(sids + n),
                               reinterpret_cast<__ubuf__ int32_t *>(sids), int32_t(n * 4), n);
                asc_add_scalar(reinterpret_cast<__ubuf__ int32_t *>(tids + n),
                               reinterpret_cast<__ubuf__ int32_t *>(tids), int32_t(n * 2), n);
                pipe_barrier(PIPE_V);
            }
            for (uint32_t h = 1; h < uint32_t(kLocalHeads); h *= 2) {
                const uint32_t span = min(h, uint32_t(kLocalHeads) - h) * uint32_t(kRoPEDim);
                asc_add_scalar(reinterpret_cast<__ubuf__ int32_t *>(sids + h * kRoPEDim),
                               reinterpret_cast<__ubuf__ int32_t *>(sids),
                               int32_t(h * kRoPEDim * 4), span);
                pipe_barrier(PIPE_V);
            }
        }
        native_device::pipe_fence<PIPE_MTE2, PIPE_V, kImmediateEvent>();
        pipe_barrier(PIPE_V);
    }

    template <bool Inverse>
    __aicore__ __attribute__((always_inline)) void
    apply_rope_fp32_rows(__ubuf__ float *floats, __ubuf__ float *cos_raw, __ubuf__ float *sin_raw,
                         int32_t rows) {
        auto sw = ub_ptr<float>(UbLayout::rope_swapped);
        auto tr_cos = ub_ptr<float>(UbLayout::rope_cos_exp);
        auto tr_sin = ub_ptr<float>(UbLayout::rope_sin_exp);
        auto sids = ub_ptr<uint32_t>(UbLayout::swap_ids);
        auto tids = ub_ptr<uint32_t>(UbLayout::trig_ids);
        const uint32_t n = uint32_t(rows) * uint32_t(kRoPEDim);
        asc_gather(sw, floats, sids, n);
        asc_gather(tr_cos, cos_raw, tids, uint32_t(kRoPEDim));
        asc_gather(tr_sin, sin_raw, tids, uint32_t(kRoPEDim));
        pipe_barrier(PIPE_V);
        asc_set_mask_norm();
        asc_set_vector_mask(0, Inverse ? 0xAAAAAAAAAAAAAAAAULL : 0x5555555555555555ULL);
        asc_mul_scalar(tr_sin, tr_sin, -1.0f, 1, 1, 1, 8, 8);
        asc_set_vector_mask(0, ~uint64_t(0));
        asc_mul(floats, floats, tr_cos, uint8_t(rows), 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        asc_mul(sw, sw, tr_sin, uint8_t(rows), 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        asc_add(floats, floats, sw, n);
    }

    __aicore__ __attribute__((always_inline)) void rope_query_issue_load(int32_t token) {
        if (rope_in_busy_) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
            rope_in_busy_ = false;
        }
        const int32_t head_base = subblock_ * kLocalHeads;
        constexpr uint32_t n = uint32_t(kLocalHeads) * uint32_t(kRoPEDim);
        auto raw = ub_ptr<BF16>(UbLayout::rope_raw);
        auto cos_raw = ub_ptr<float>(UbLayout::rope_cos_raw);
        auto sin_raw = ub_ptr<float>(UbLayout::rope_sin_raw);
        auto q_src =
            gm_pointer<BF16>(sources_.q) + (int64_t(token) * kHeads + head_base) * kWidth +
            kUnrotatedWidth;
        if constexpr (kUnrotatedWidth == 0) {
            asc_copy_gm2ub(raw, q_src, uint32_t(n * sizeof(BF16)));
        } else {
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t *>(raw),
                                 reinterpret_cast<__gm__ uint8_t *>(q_src),
                                 static_cast<uint16_t>(kLocalHeads),
                                 uint32_t(kRoPEDim * sizeof(BF16)), 0, 0,
                                 uint32_t(kUnrotatedWidth * sizeof(BF16)), 0);
        }
        asc_copy_gm2ub(cos_raw, gm_pointer<float>(sources_.cos) + int64_t(token) * (kRoPEDim / 2),
                       uint32_t((kRoPEDim / 2) * sizeof(float)));
        asc_copy_gm2ub(sin_raw, gm_pointer<float>(sources_.sin) + int64_t(token) * (kRoPEDim / 2),
                       uint32_t((kRoPEDim / 2) * sizeof(float)));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    }

    __aicore__ __attribute__((always_inline)) void rope_query_compute_store(int32_t task) {
        constexpr uint32_t n = uint32_t(kLocalHeads) * uint32_t(kRoPEDim);
        auto raw = ub_ptr<BF16>(UbLayout::rope_raw);
        auto floats = ub_ptr<float>(UbLayout::rope_floats);
        auto out = ub_ptr<BF16>(UbLayout::rope_q_out);
        auto cos_raw = ub_ptr<float>(UbLayout::rope_cos_raw);
        auto sin_raw = ub_ptr<float>(UbLayout::rope_sin_raw);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        asc_bfloat162float(floats, raw, n);
        pipe_barrier(PIPE_V);
        apply_rope_fp32_rows<false>(floats, cos_raw, sin_raw, kLocalHeads);
        pipe_barrier(PIPE_V);

        if (rope_q_out_busy_) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            rope_q_out_busy_ = false;
        }
        asc_float2bfloat16_rn(out, floats, n);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        rope_in_busy_ = true;
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);

        asc_copy_ub2gm(workspace_.q_rope(task) + subblock_ * n, out, uint32_t(n * sizeof(BF16)));
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        rope_q_out_busy_ = true;
        CrossCoreSetFlag<2, PIPE_MTE3>(QRoPEReady);
    }

    __aicore__ __attribute__((always_inline)) void rope_query_token(int32_t token, int32_t task) {
        rope_query_issue_load(token);
        rope_query_compute_store(task);
    }

    __aicore__ __attribute__((always_inline)) void rope_query(int32_t task) {
        rope_query_token(core_ + task * kWorkerBudget, task);
    }

    __aicore__ __attribute__((always_inline)) void rope_output_issue_load(int32_t task) {
        CrossCoreWaitFlag<2, PIPE_MTE2>(PVDone);
        if (rope_in_busy_) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
            rope_in_busy_ = false;
        }
        const int32_t token = core_ + task * kWorkerBudget;
        constexpr uint32_t n = uint32_t(kLocalHeads) * uint32_t(kRoPEDim);
        auto floats = ub_ptr<float>(UbLayout::rope_floats);
        auto cos_raw = ub_ptr<float>(UbLayout::rope_cos_raw);
        auto sin_raw = ub_ptr<float>(UbLayout::rope_sin_raw);

        asc_copy_gm2ub(floats, workspace_.o_rope(task) + subblock_ * n,
                       uint32_t(n * sizeof(float)));
        asc_copy_gm2ub(cos_raw, gm_pointer<float>(sources_.cos) + int64_t(token) * (kRoPEDim / 2),
                       uint32_t((kRoPEDim / 2) * sizeof(float)));
        asc_copy_gm2ub(sin_raw, gm_pointer<float>(sources_.sin) + int64_t(token) * (kRoPEDim / 2),
                       uint32_t((kRoPEDim / 2) * sizeof(float)));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    }

    __aicore__ __attribute__((always_inline)) void rope_output_compute_store(int32_t task) {
        const int32_t token = core_ + task * kWorkerBudget;
        const int32_t head_base = subblock_ * kLocalHeads;
        constexpr uint32_t n = uint32_t(kLocalHeads) * uint32_t(kRoPEDim);
        auto floats = ub_ptr<float>(UbLayout::rope_floats);
        auto out = ub_ptr<BF16>(UbLayout::rope_o_out);
        auto cos_raw = ub_ptr<float>(UbLayout::rope_cos_raw);
        auto sin_raw = ub_ptr<float>(UbLayout::rope_sin_raw);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        apply_rope_fp32_rows<true>(floats, cos_raw, sin_raw, kLocalHeads);
        pipe_barrier(PIPE_V);

        if (rope_o_out_busy_) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            rope_o_out_busy_ = false;
        }
        asc_float2bfloat16_rn(out, floats, n);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        rope_in_busy_ = true;
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);

        auto out_dst =
            gm_pointer<BF16>(sources_.out) + (int64_t(token) * kHeads + head_base) * kWidth +
            kUnrotatedWidth;
        if constexpr (kUnrotatedWidth == 0) {
            asc_copy_ub2gm(out_dst, out, uint32_t(n * sizeof(BF16)));
        } else {
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t *>(out_dst),
                                 reinterpret_cast<__ubuf__ uint8_t *>(out),
                                 static_cast<uint16_t>(kLocalHeads),
                                 uint32_t(kRoPEDim * sizeof(BF16)), 0, 0, 0,
                                 uint32_t(kUnrotatedWidth * sizeof(BF16)));
        }
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
        rope_o_out_busy_ = true;
    }

    __aicore__ __attribute__((always_inline)) void rope_output(int32_t task) {
        rope_output_issue_load(task);
        rope_output_compute_store(task);
    }

    template <bool Sum>
    __aicore__ __attribute__((always_inline)) void
    reduce_rows(__ubuf__ float *dst, __ubuf__ float *source, __ubuf__ float *partial, int32_t rows,
                int32_t columns) {
        auto merge = ub_ptr<float>(UbLayout::reduction_merge);
        asc_set_mask_count();
        asc_set_vector_mask(0, rows * columns);
        if constexpr (Sum)
            asc_datablock_reduce_sum(partial, source, 1, 1, 1, 8);
        else
            asc_datablock_reduce_max(partial, source, 1, 1, 1, 8);
        asc_set_mask_norm();
        pipe_barrier(PIPE_V);
        for (int32_t offset = 0; offset < columns / int32_t(kBlockElements);
             offset += int32_t(kVectorElements)) {
            const int32_t count =
                min(int32_t(kVectorElements), columns / int32_t(kBlockElements) - offset);
            auto output = offset ? merge : dst;
            asc_set_vector_mask(0, count == 64 ? ~uint64_t(0) : (uint64_t(1) << count) - 1);
            if constexpr (Sum)
                asc_repeat_reduce_sum(output, partial + offset, uint8_t(rows), 1, 1,
                                      columns / kVectorElements);
            else
                asc_repeat_reduce_max_only_value(output, partial + offset, uint8_t(rows), 1, 1,
                                                 columns / kVectorElements);
            if (offset || columns / int32_t(kBlockElements) <= int32_t(kVectorElements))
                pipe_barrier(PIPE_V);
            if (offset) {
                if constexpr (Sum)
                    asc_add(dst, dst, merge, rows);
                else
                    asc_max(dst, dst, merge, rows);
                pipe_barrier(PIPE_V);
            }
        }
    }

    __aicore__ __attribute__((always_inline)) void compute_q_inv_rms_token(int32_t token) {
        const int32_t head_base = subblock_ * kLocalHeads;
        auto q_bf16 = ub_ptr<BF16>(UbLayout::qnorm_bf16);
        auto q_fp32 = ub_ptr<float>(UbLayout::qnorm_fp32);
        auto q_partial = ub_ptr<float>(UbLayout::qnorm_partial);
        auto q_scale = ub_ptr<float>(UbLayout::q_scale);
        auto ones = ub_ptr<float>(UbLayout::ones);
        auto q_gm = gm_pointer<BF16>(sources_.q) + (int64_t(token) * kHeads + head_base) * kWidth;

        constexpr float inv_width = 1.0f / float(kWidth);
        for (int32_t local = 0; local < kLocalHeads; local += UbLayout::kQNormHeadTile) {
            const int32_t rows = min(UbLayout::kQNormHeadTile, kLocalHeads - local);
            asc_copy_gm2ub(q_bf16, q_gm + int64_t(local) * kWidth,
                           uint32_t(rows * kWidth * sizeof(BF16)));
            native_device::pipe_fence<PIPE_MTE2, PIPE_V, kImmediateEvent>();
            asc_bfloat162float(q_fp32, q_bf16, rows * kWidth);
            pipe_barrier(PIPE_V);
            asc_mul(q_fp32, q_fp32, q_fp32, rows * kWidth);
            pipe_barrier(PIPE_V);
            reduce_rows<true>(q_scale + local, q_fp32, q_partial, rows, kWidth);
            native_device::pipe_fence<PIPE_V, PIPE_MTE2, kImmediateEvent>();
        }
        asc_mul_scalar(q_scale, q_scale, inv_width, kLocalHeads);
        pipe_barrier(PIPE_V);
        asc_add_scalar(q_scale, q_scale, kQNormEps, kLocalHeads);
        pipe_barrier(PIPE_V);
        asc_sqrt(q_scale, q_scale, kLocalHeads);
        pipe_barrier(PIPE_V);
        asc_div(q_scale, ones, q_scale, kLocalHeads);
        pipe_barrier(PIPE_V);
        asc_mul_scalar(q_scale, q_scale, kScale, kLocalHeads);
        pipe_barrier(PIPE_V);
    }

    __aicore__ __attribute__((always_inline)) void compute_q_inv_rms(int32_t task) {
        compute_q_inv_rms_token(core_ + task * kWorkerBudget);
    }

    template <int32_t OwnedRows, bool InterleaveRoPE = false>
    __aicore__ __attribute__((always_inline)) void
    gather_rows_impl(int32_t token, int32_t task, int32_t owned_first, int32_t local_out_first,
                     bool do_o_rope = false, int32_t o_rope_task = 0, bool do_q_rope = false) {
        const auto m = cursor_.locate<false>(sources_, token);
        // Amortize strided FP4 unpacking on long, DMA-aligned tables. A table
        // larger than the persistent slot borrows both gather slots until the
        // vector pipe has resolved the row addresses, and must reload per token.
        constexpr bool packed_rows =
            ATTENTION_PACKED_KV && kCoordinate32 && kCompressedColumns >= kPageTableCapacity &&
            kCompressedColumns % kBlockElements == 0 &&
            uint64_t(kCompressedColumns) * sizeof(int32_t) <= 2 * UbLayout::gather_slot_bytes;
        constexpr bool temporary_table = packed_rows && kCompressedColumns > kPageTableCapacity;
        constexpr bool vector_coordinates =
            packed_rows || (kCoordinate32 && kCompressedColumns <= kPageTableCapacity &&
                            kCompressedColumns % kBlockElements == 0);
        const bool new_request = compressed_batch_ != m.batch;
        auto page_table = ub_ptr<int32_t>(temporary_table ? UbLayout::gather : UbLayout::page_table);
        if (new_request) {
            compressed_batch_ = m.batch;
            compressed_available_ = gm_pointer<int32_t>(sources_.compressed_lengths)[m.batch];
            if constexpr (!kExplicitPositions)
                compressed_residual_ = gm_pointer<int32_t>(sources_.residual)[m.batch];
        }
        if (vector_coordinates && (new_request || temporary_table)) {
            asc_copy_gm2ub(page_table,
                           gm_pointer<int32_t>(sources_.compressed_table) +
                               int64_t(m.batch) * kCompressedColumns,
                           uint32_t(kCompressedColumns * sizeof(int32_t)));
        }
        const int64_t cutoff =
            (kExplicitPositions ? m.position_end
                                : max(int64_t(0), int64_t(compressed_available_) * kRatio +
                                                      compressed_residual_ - m.count + m.offset + 1)) >>
            (kRatio - 1);
        const int32_t limit = min(int64_t(compressed_available_), cutoff),
                      count = min(int32_t(kSelectedRows), limit);
        const int32_t valid_limit =
            min(int64_t(limit), int64_t(kCompressedColumns) * kCompressedPageRows);
        const int32_t valid_owned = max(0, min(OwnedRows, count - owned_first));

        auto local_ids = ub_ptr<int32_t>(UbLayout::indices);
        auto local_coordinates = ub_ptr<int32_t>(UbLayout::row_indices);
        auto bias_ub = ub_ptr<float>(UbLayout::gather_bias);

        asc_copy_gm2ub(local_ids,
                       gm_pointer<int32_t>(sources_.indices) +
                           (int64_t(token) * kSelectedRows + owned_first),
                       uint32_t(OwnedRows * sizeof(int32_t)));
        if (valid_owned >= OwnedRows) {
            asc_duplicate(bias_ub, 0.0f, OwnedRows);
        } else if (valid_owned <= 0) {
            asc_duplicate(bias_ub, -__builtin_inff(), OwnedRows);
        } else {
            asc_duplicate(bias_ub, -__builtin_inff(), OwnedRows);
            pipe_barrier(PIPE_V);
            const int32_t aligned_head = (valid_owned / 8) * 8;
            if (aligned_head > 0)
                asc_duplicate(bias_ub, 0.0f, aligned_head);
        }

        constexpr bool kPow2Owned = (OwnedRows >= 64) && ((OwnedRows & (OwnedRows - 1)) == 0);
        auto offsets = ub_ptr<int32_t>(UbLayout::offsets);
        auto min_buf = offsets;
        auto max_buf = offsets + kSelectedCapacity / 2;
        bool check_vec_minmax = false;

        if (vector_coordinates) {
            native_device::pipe_fence<PIPE_MTE2, PIPE_V, kImmediateEvent>();
            if (new_request && !packed_rows) {
                for (int32_t col = 0; col < 8; ++col)
                    offsets[col] = col;
                native_device::pipe_fence<PIPE_S, PIPE_V, kImmediateEvent>();
                for (int32_t columns = 8; columns < kCompressedColumns; columns *= 2) {
                    asc_add_scalar(offsets + columns, offsets, columns, columns);
                    pipe_barrier(PIPE_V);
                }
                asc_sub(page_table, page_table, offsets, kCompressedColumns);
                pipe_barrier(PIPE_V);
                asc_shiftleft(reinterpret_cast<__ubuf__ uint32_t *>(page_table),
                              reinterpret_cast<__ubuf__ uint32_t *>(page_table),
                              uint32_t(kCoordinateShift), kCompressedColumns);
                pipe_barrier(PIPE_V);
            }
            asc_shiftright(reinterpret_cast<__ubuf__ uint32_t *>(offsets),
                           reinterpret_cast<__ubuf__ uint32_t *>(local_ids),
                           uint32_t(kCoordinateShift), OwnedRows);
            pipe_barrier(PIPE_V);
            asc_min_scalar(offsets, offsets, kCompressedColumns - 1, OwnedRows);
            pipe_barrier(PIPE_V);
            asc_shiftleft(reinterpret_cast<__ubuf__ uint32_t *>(offsets),
                          reinterpret_cast<__ubuf__ uint32_t *>(offsets), uint32_t(2), OwnedRows);
            pipe_barrier(PIPE_V);
            asc_gather(reinterpret_cast<__ubuf__ uint32_t *>(local_coordinates),
                       reinterpret_cast<__ubuf__ uint32_t *>(page_table),
                       reinterpret_cast<__ubuf__ uint32_t *>(offsets), OwnedRows);
            pipe_barrier(PIPE_V);
            if constexpr (packed_rows) {
                // Reconstruct the row directly from the physical page and
                // the low index bits, without materializing page deltas.
                auto low = reinterpret_cast<__ubuf__ uint32_t *>(offsets);
                auto rows = reinterpret_cast<__ubuf__ uint32_t *>(local_coordinates);
                asc_shiftleft(low, reinterpret_cast<__ubuf__ uint32_t *>(local_ids),
                              uint32_t(32 - kCoordinateShift), OwnedRows);
                asc_shiftleft(rows, rows, uint32_t(kCoordinateShift), OwnedRows);
                pipe_barrier(PIPE_V);
                asc_shiftright(low, low, uint32_t(32 - kCoordinateShift), OwnedRows);
                pipe_barrier(PIPE_V);
                asc_add(local_coordinates, local_coordinates, offsets, OwnedRows);
            } else {
                asc_add(local_coordinates, local_coordinates, local_ids, OwnedRows);
            }
            pipe_barrier(PIPE_V);
            if (kCoordinateElements32) {
                asc_mul_scalar(local_coordinates, local_coordinates, int32_t(kWidth), OwnedRows);
                pipe_barrier(PIPE_V);
            }
            if constexpr (packed_rows) {
                static_assert(OwnedRows <= kSelectedCapacity / 2);  // min_buf and max_buf must not overlap.
                if (valid_owned == OwnedRows) {
                    // Build -1 for IDs outside [0,valid_limit), 0 otherwise.
                    // Map rejected rows to reserved row zero and bias them to -inf.
                    asc_min_scalar(min_buf, local_ids, int32_t(0), OwnedRows);
                    asc_min_scalar(max_buf, local_ids, valid_limit - 1, OwnedRows);
                    pipe_barrier(PIPE_V);
                    asc_sub(max_buf, max_buf, local_ids, OwnedRows);
                    pipe_barrier(PIPE_V);
                    asc_min(min_buf, min_buf, max_buf, OwnedRows);
                    pipe_barrier(PIPE_V);
                    asc_max_scalar(min_buf, min_buf, int32_t(-1), OwnedRows);
                    pipe_barrier(PIPE_V);
                    asc_shiftleft(reinterpret_cast<__ubuf__ uint32_t *>(bias_ub),
                                  reinterpret_cast<__ubuf__ uint32_t *>(min_buf), 23u, OwnedRows);
                    asc_add_scalar(max_buf, min_buf, 1, OwnedRows);
                    pipe_barrier(PIPE_V);
                    asc_mul(local_coordinates, local_coordinates, max_buf, OwnedRows);
                }
            } else if constexpr (kPow2Owned) {
                if (valid_owned == OwnedRows) {
                    int32_t span = OwnedRows / 2;
                    asc_min(min_buf, local_ids, local_ids + span, span);
                    asc_max(max_buf, local_ids, local_ids + span, span);
                    pipe_barrier(PIPE_V);
                    while (span > 8) {
                        span >>= 1;
                        asc_min(min_buf, min_buf, min_buf + span, span);
                        asc_max(max_buf, max_buf, max_buf + span, span);
                        pipe_barrier(PIPE_V);
                    }
                    check_vec_minmax = true;
                }
            }
            if constexpr (temporary_table)
                native_device::pipe_fence<PIPE_V, PIPE_MTE2, kImmediateEvent>();
            native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
        } else {
            native_device::pipe_fence<PIPE_MTE2, PIPE_S, kImmediateEvent>();
            native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
        }
        if (valid_owned > 0 && valid_owned < OwnedRows && (valid_owned & 7) != 0) {
            for (int32_t i = (valid_owned & ~7); i < valid_owned; ++i)
                bias_ub[i] = 0.0f;
        }

        bool all_valid = packed_rows && valid_owned == OwnedRows;
        if (check_vec_minmax) {
            all_valid = true;
            for (int32_t i = 0; i < 8; ++i) {
                if (min_buf[i] < 0 || max_buf[i] >= valid_limit) {
                    all_valid = false;
                    break;
                }
            }
        }

        const uint32_t u_valid_limit = uint32_t(max(0, valid_limit));
        auto comp_table_row =
            gm_pointer<int32_t>(sources_.compressed_table) + int64_t(m.batch) * kCompressedColumns;
        constexpr int32_t chunks = OwnedRows / int32_t(kGatherRows);

#if ATTENTION_PACKED_KV
        // Read 256 code bytes and 64 factor bytes from each 320-byte physical row.
        constexpr uint32_t code_bytes = kWidth / 2;
        constexpr uint32_t scale_bytes = kWidth / 16 * sizeof(half);
        constexpr uint32_t row_bytes = code_bytes + scale_bytes;
        constexpr uint32_t base = UbLayout::gather, one = kGatherRows * row_bytes;
        constexpr uint32_t tmp = base + 2 * one + 256, fac = tmp + 16384 + 256;
        constexpr uint32_t thresh = fac + 16384, scales = thresh + 8192;
        constexpr uint32_t output = UbLayout::gather_end, scratch = output + 32768;
        static_assert(kWidth == 512 && kGatherRows == 32);
        static_assert(scales + kGatherRows * scale_bytes <= UbLayout::indices);
        static_assert(scratch + 32768 <= arch2201::kUbBytes);
        // Two 32-row DMA slots. Expand 16 rows at a time, broadcasting one
        // FP16 half-scale per 16 ranks. For |rank| > 4 the FP16 bit delta
        // from 4 doubles, mapping 5,6,7 to 6,8,12 before multiplication.
        auto vals = ub_ptr<half>(tmp);
        auto mag = ub_ptr<int16_t>(tmp);
        auto factor = ub_ptr<half>(fac);
        auto threshold = ub_ptr<int16_t>(thresh);
        auto work = ub_ptr<float>(scratch);
        auto src = gm_pointer<uint8_t>(sources_.compressed);
        asc_set_mask_norm();
        asc_set_vector_mask(UINT64_MAX, UINT64_MAX);
        asc_duplicate(threshold, int16_t(0x4400), 4096u);
        pipe_barrier(PIPE_V);
        for (int i = 1; i <= 2; ++i) {
            set_flag(PIPE_V, PIPE_MTE2, ::event_t(i));
            set_flag(PIPE_MTE3, PIPE_V, ::event_t(i));
        }
        for (int32_t step = 0; step <= chunks; ++step) {
            if (step < chunks) {
                const int32_t slot = step % 2;
                auto p = ub_ptr<uint8_t>(base + slot * one);
                wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot + 1));
                const int local_first = step * 32;
                const int active = max(0, min(32, valid_owned - local_first));
                if (!all_valid && active != 32) {
                    asc_duplicate(reinterpret_cast<__ubuf__ uint16_t *>(p), uint16_t(0), one / 2);
                    native_device::pipe_fence<PIPE_V, PIPE_MTE2, kImmediateEvent>();
                }
                if (packed_rows && all_valid) {
#pragma unroll 4
                    for (uint32_t row = 0; row < kGatherRows; ++row) {
                        int64_t phys = local_coordinates[local_first + row];
                        asc_copy_gm2ub(p + row * row_bytes, src + phys * row_bytes, row_bytes);
                    }
                } else {
                    for (int row = 0; row < active; ++row) {
                        const int j = local_first + row, index = local_ids[j];
                        int64_t phys = 0; // Invalid IDs read the reserved zero row.
                        if (!all_valid && uint32_t(index) >= u_valid_limit) {
                            bias_ub[j] = -__builtin_inff();
                        } else if constexpr (vector_coordinates) {
                            static_assert(!kCoordinateElements32);
                            phys = local_coordinates[j];
                        } else {
                            int page = index / kCompressedPageRows;
                            phys = int64_t(comp_table_row[page]) * kCompressedPageRows +
                                   (index % kCompressedPageRows);
                        }
                        auto in = src + phys * row_bytes;
                        if constexpr (packed_rows) {
                            asc_copy_gm2ub(p + row * row_bytes, in, row_bytes);
                        } else {
                            asc_copy_gm2ub(p + row * code_bytes, in, code_bytes);
                            asc_copy_gm2ub(p + kGatherRows * code_bytes + row * scale_bytes,
                                           in + code_bytes, scale_bytes);
                        }
                    }
                }
                set_flag(PIPE_MTE2, PIPE_V, ::event_t(slot + 1));
                if constexpr (InterleaveRoPE && chunks >= 4) {
                    if (step == 0 && do_o_rope)
                        rope_output_issue_load(o_rope_task);
                }
            }
            if (step > 0) {
                int chunk = step - 1, slot = chunk % 2;
                auto p = ub_ptr<uint8_t>(base + slot * one);
                auto ws = workspace_.gathered(task) + int64_t(local_out_first + chunk * 32) * kWidth;
                wait_flag(PIPE_MTE2, PIPE_V, ::event_t(slot + 1));
                asc_set_mask_norm();
                asc_set_vector_mask(UINT64_MAX, UINT64_MAX);
                // Read one complete physical row per DMA. Collect just the FP16
                // tails for BRCB. Decode the codes in place with a 10-block pitch.
                auto scale_rows = ub_ptr<uint16_t>(scales);
                if constexpr (packed_rows)
                    asc_copy_ub2ub(scale_rows, p + code_bytes, kGatherRows,
                                    scale_bytes / kDmaBytes, code_bytes / kDmaBytes, 0);
    #pragma unroll
                for (uint32_t b = 0; b < 2; ++b) {
                    auto a = ub_ptr<half>(output + b * 16384);
                    auto bits = ub_ptr<int16_t>(output + b * 16384);
                    auto y = ub_ptr<BF16>(output + b * 16384);
                    wait_flag(PIPE_MTE3, PIPE_V, ::event_t(b + 1));
                    if constexpr (packed_rows) {
    #pragma unroll
                        for (uint32_t part = 0; part < 4; ++part)
                            asc_int42half(a + part * 128,
                                          (__ubuf__ int4b_t *)(p + (one / 2) * b + part * (code_bytes / 4)),
                                          16, 1, 1, 32, row_bytes / kDmaBytes);
                        pipe_barrier(PIPE_V);
                    } else {
                        asc_int42half(a, (__ubuf__ int4b_t *)(p + 4096 * b), 32, 1, 1, 8, 2);
                        asc_int42half(a + 4096, (__ubuf__ int4b_t *)(p + 4096 * b + 2048),
                                      32, 1, 1, 8, 2);
                    }
                    asc_abs(vals, a, 32, 1, 1, 8, 8);
                    asc_abs(vals + 4096, a + 4096, 32, 1, 1, 8, 8);
                    auto scale = packed_rows ? scale_rows + 512 * b
                                             : (__ubuf__ uint16_t *)(p + 8192 + 1024 * b);
                    asc_brcb((__ubuf__ uint16_t *)factor, scale, 1, 8, 64);
                    if (b == 1)
                        set_flag(PIPE_V, PIPE_MTE2, ::event_t(slot + 1));
                    asc_sub_relu(mag, mag, threshold, 32, 1, 1, 1, 8, 8, 8);
                    asc_sub_relu(mag + 4096, mag + 4096, threshold, 32, 1, 1, 1, 8, 8, 8);
                    asc_add(mag, bits, mag, 32, 1, 1, 1, 8, 8, 8);
                    asc_add(mag + 4096, bits + 4096, mag + 4096, 32, 1, 1, 1, 8, 8, 8);
                    asc_mul(a, vals, factor, 32, 1, 1, 1, 8, 8, 8);
                    asc_mul(a + 4096, vals + 4096, factor + 4096, 32, 1, 1, 1, 8, 8, 8);
                    asc_half2float(work, a, 64, 1, 1, 8, 4);
                    asc_half2float(work + 4096, a + 4096, 64, 1, 1, 8, 4);
                    asc_float2bfloat16_rn(y, work, 64, 1, 1, 4, 8);
                    asc_float2bfloat16_rn(y + 4096, work + 4096, 64, 1, 1, 4, 8);
                    set_flag(PIPE_V, PIPE_MTE3, ::event_t(b + 1));
                    wait_flag(PIPE_V, PIPE_MTE3, ::event_t(b + 1));
                    asc_copy_ub2gm(ws + b * 8192, y, 16384u);
                    set_flag(PIPE_MTE3, PIPE_V, ::event_t(b + 1));
                }
                asc_set_vector_mask(0, UINT64_MAX);
            }
            if constexpr (InterleaveRoPE && chunks >= 4) {
                if (step == 1 && do_o_rope)
                    rope_output_compute_store(o_rope_task);
                else if (step == 2 && do_q_rope)
                    rope_query_issue_load(token);
                else if (step == 3 && do_q_rope)
                    rope_query_compute_store(task);
            }
        }
        for (int i = 1; i <= 2; ++i) {
            wait_flag(PIPE_V, PIPE_MTE2, ::event_t(i));
            wait_flag(PIPE_MTE3, PIPE_V, ::event_t(i));
        }
#else
        auto compressed_gm = gm_pointer<BF16>(sources_.compressed);
        for (int32_t step = 0; step <= chunks; ++step) {
            if (step < chunks) {
                const int32_t slot = step % 2;
                const int32_t local_first = step * int32_t(kGatherRows);
                auto rows = ub_ptr<BF16>(UbLayout::gather + slot * UbLayout::gather_slot_bytes);
                if (step >= 2) {
                    wait_flag(PIPE_MTE3, PIPE_MTE2, ::event_t(slot + 1));
                    wait_flag(PIPE_MTE3, PIPE_V, ::event_t(slot + 1));
                }

                bool chunk_had_invalid = false;
                if (__builtin_expect(all_valid, 1)) {
                    // Branchless fast path: single UB load per row, zero validity checks, unrolled 4x.
#pragma unroll 4
                    for (int32_t row = 0; row < int32_t(kGatherRows); ++row) {
                        int64_t source = local_coordinates[local_first + row];
                        if constexpr (!kCoordinateElements32)
                            source *= kWidth;
                        asc_copy_gm2ub(rows + row * kWidth, compressed_gm + source,
                                       uint32_t(kWidth * sizeof(BF16)));
                    }
                } else if (local_first + int32_t(kGatherRows) <= valid_owned) {
                    for (int32_t row = 0; row < int32_t(kGatherRows); ++row) {
                        const int32_t local_idx = local_first + row;
                        const int32_t index = local_ids[local_idx];
                        if (__builtin_expect(uint32_t(index) < u_valid_limit, 1)) {
                            int64_t source;
                            if (vector_coordinates) {
                                source = local_coordinates[local_idx];
                                if (!kCoordinateElements32)
                                    source *= kWidth;
                            } else {
                                const int32_t logical_page = kCoordinateShift >= 0
                                                                 ? (index >> kCoordinateShift)
                                                                 : index / kCompressedPageRows;
                                const int32_t page = comp_table_row[logical_page];
                                source = (int64_t(page) * kCompressedPageRows + index -
                                          int64_t(logical_page) * kCompressedPageRows) *
                                         kWidth;
                            }
                            asc_copy_gm2ub(rows + row * kWidth, compressed_gm + source,
                                           uint32_t(kWidth * sizeof(BF16)));
                        } else {
                            bias_ub[local_idx] = -__builtin_inff();
                            asc_duplicate(reinterpret_cast<__ubuf__ uint16_t *>(rows + row * kWidth),
                                          uint16_t(0), kWidth);
                            chunk_had_invalid = true;
                        }
                    }
                } else {
                    asc_duplicate(reinterpret_cast<__ubuf__ uint16_t *>(rows), uint16_t(0),
                                  int32_t(kGatherRows) * kWidth);
                    native_device::pipe_fence<PIPE_V, PIPE_MTE2, kImmediateEvent>();
                    chunk_had_invalid = true;
                    const int32_t active = max(0, min(int32_t(kGatherRows), valid_owned - local_first));
                    for (int32_t row = 0; row < active; ++row) {
                        const int32_t local_idx = local_first + row;
                        const int32_t index = local_ids[local_idx];
                        if (uint32_t(index) < u_valid_limit) {
                            int64_t source;
                            if (vector_coordinates) {
                                source = local_coordinates[local_idx];
                                if (!kCoordinateElements32)
                                    source *= kWidth;
                            } else {
                                const int32_t logical_page = kCoordinateShift >= 0
                                                                 ? (index >> kCoordinateShift)
                                                                 : index / kCompressedPageRows;
                                const int32_t page = comp_table_row[logical_page];
                                source = (int64_t(page) * kCompressedPageRows + index -
                                          int64_t(logical_page) * kCompressedPageRows) *
                                         kWidth;
                            }
                            asc_copy_gm2ub(rows + row * kWidth, compressed_gm + source,
                                           uint32_t(kWidth * sizeof(BF16)));
                        } else {
                            bias_ub[local_idx] = -__builtin_inff();
                        }
                    }
                }
                if (chunk_had_invalid)
                    native_device::pipe_fence<PIPE_V, PIPE_MTE3, kImmediateEvent>();
                if constexpr (InterleaveRoPE && chunks >= 4) {
                    if (step == 0 && do_o_rope) {
                        rope_output_issue_load(o_rope_task);
                    }
                }
                set_flag(PIPE_MTE2, PIPE_MTE3, ::event_t(slot + 1));
            }
            if (step > 0) {
                const int32_t chunk = step - 1, slot = chunk % 2;
                const int32_t first = local_out_first + chunk * int32_t(kGatherRows);
                auto rows = ub_ptr<BF16>(UbLayout::gather + slot * UbLayout::gather_slot_bytes);
                wait_flag(PIPE_MTE2, PIPE_MTE3, ::event_t(slot + 1));
                asc_copy_ub2gm(workspace_.gathered(task) + int64_t(first) * kWidth, rows,
                               uint32_t(kGatherRows * kWidth * sizeof(BF16)));
                set_flag(PIPE_MTE3, PIPE_MTE2, ::event_t(slot + 1));
                set_flag(PIPE_MTE3, PIPE_V, ::event_t(slot + 1));
            }
            if constexpr (InterleaveRoPE && chunks >= 4) {
                if (step == 1 && do_o_rope) {
                    rope_output_compute_store(o_rope_task);
                } else if (step == 2 && do_q_rope) {
                    rope_query_issue_load(token);
                } else if (step == 3 && do_q_rope) {
                    rope_query_compute_store(task);
                }
            }
        }
        for (int32_t c = max(0, chunks - 2); c < chunks; ++c) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, ::event_t((c % 2) + 1));
            wait_flag(PIPE_MTE3, PIPE_V, ::event_t((c % 2) + 1));
        }
#endif
        native_device::pipe_fence<PIPE_S, PIPE_MTE3, kImmediateEvent>();
        asc_copy_ub2gm(workspace_.bias(task) + local_out_first, bias_ub,
                       uint32_t(OwnedRows * sizeof(float)));
        CrossCoreSetFlag<2, PIPE_MTE3>(GatherReady);
        native_device::pipe_fence<PIPE_MTE3, PIPE_V, kImmediateEvent>();
        native_device::pipe_fence<PIPE_MTE3, PIPE_MTE2, kImmediateEvent>();
    }

    __aicore__ __attribute__((always_inline)) void gather_selected_rows(int32_t task) {
        constexpr int32_t owned_rows = kSelectedRows / 2;
        const int32_t first = subblock_ * owned_rows;
        gather_rows_impl<owned_rows, false>(core_ + task * kWorkerBudget, task, first, first);
    }

    __aicore__ __attribute__((always_inline)) void
    gather_selected_rows_with_rope(int32_t task, bool do_o_rope, int32_t o_rope_task,
                                   bool do_q_rope) {
        constexpr int32_t owned_rows = kSelectedRows / 2;
        const int32_t first = subblock_ * owned_rows;
        gather_rows_impl<owned_rows, true>(core_ + task * kWorkerBudget, task, first, first,
                                           do_o_rope, o_rope_task, do_q_rope);
    }

    template <bool Multiply>
    __aicore__ __attribute__((always_inline)) void
    broadcast_rows(__ubuf__ float *matrix, __ubuf__ float *values, int32_t rows, int32_t columns) {
        if (columns > 1024) {
            native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
            for (int32_t row = 0; row < rows; ++row) {
                const float value = values[row];
                if constexpr (Multiply)
                    asc_mul_scalar(matrix + row * columns, matrix + row * columns, value, columns);
                else
                    asc_add_scalar(matrix + row * columns, matrix + row * columns, -value, columns);
            }
            return;
        }
        auto expanded = ub_ptr<float>(UbLayout::broadcast);
        asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(expanded),
                 reinterpret_cast<__ubuf__ uint32_t *>(values), 1, 8, uint8_t((rows + 7) / 8));
        pipe_barrier(PIPE_V);
        asc_set_mask_norm();
        asc_set_vector_mask(0, ~uint64_t(0));
        for (int32_t col = 0; col < columns; col += int32_t(kVectorElements)) {
            const int32_t active = min(int32_t(kVectorElements), columns - col);
            if (active < int32_t(kVectorElements))
                asc_set_vector_mask(0, (uint64_t(1) << active) - 1);
            if constexpr (Multiply)
                asc_mul(matrix + col, matrix + col, expanded, uint8_t(rows), 1, 1, 0,
                        uint8_t(columns / 8), uint8_t(columns / 8), 1);
            else
                asc_sub(matrix + col, matrix + col, expanded, uint8_t(rows), 1, 1, 0,
                        uint8_t(columns / 8), uint8_t(columns / 8), 1);
        }
    }

    __aicore__ __attribute__((always_inline)) void
    softmax_tile_compute(__ubuf__ float *scores, __ubuf__ BF16 *probabilities, __ubuf__ float *bias,
                         int32_t local, int32_t rows, int32_t bias_first) {
        auto maximum = ub_ptr<float>(UbLayout::maximum);
        auto sum = ub_ptr<float>(UbLayout::sum);
        auto sink = ub_ptr<float>(UbLayout::sink);
        auto sink_input = ub_ptr<float>(UbLayout::sinks) + local;
        if constexpr (kHeadTile % 8 != 0) {
            auto sink_aligned = ub_ptr<float>(UbLayout::safe_maximum);
            for (int32_t r = 0; r < rows; ++r)
                sink_aligned[r] = sink_input[r];
            native_device::pipe_fence<PIPE_S, PIPE_V, kImmediateEvent>();
            sink_input = sink_aligned;
        }
        auto ones = ub_ptr<float>(UbLayout::ones);
        auto partial = ub_ptr<float>(UbLayout::partial);

        if constexpr (kQNorm) {
            broadcast_rows<true>(scores, ub_ptr<float>(UbLayout::q_scale) + local, rows, kCapacity);
        } else {
            asc_mul_scalar(scores, scores, kScale, rows * kCapacity);
        }
        pipe_barrier(PIPE_V);
        if (bias_first < kCapacity) {
            if (kCapacity <= 1024) {
                asc_set_mask_norm();
                asc_set_vector_mask(0, ~uint64_t(0));
                for (int32_t col = bias_first; col < kCapacity; col += int32_t(kVectorElements))
                    asc_add(scores + col, scores + col, bias + col, uint8_t(rows), 1, 1, 1,
                            uint8_t(kCapacity / 8), uint8_t(kCapacity / 8), 0);
            } else {
                for (int32_t row = 0; row < rows; ++row)
                    asc_add(scores + row * kCapacity + bias_first,
                            scores + row * kCapacity + bias_first, bias + bias_first,
                            kCapacity - bias_first);
            }
            pipe_barrier(PIPE_V);
        }
        reduce_rows<false>(maximum, scores, partial, rows, kCapacity);
        asc_max(maximum, maximum, sink_input, rows);
        pipe_barrier(PIPE_V);
        asc_sub(sink, sink_input, maximum, rows);
        pipe_barrier(PIPE_V);
        asc_exp(sink, sink, rows);
        broadcast_rows<false>(scores, maximum, rows, kCapacity);
        pipe_barrier(PIPE_V);
        asc_exp(scores, scores, rows * kCapacity);
        pipe_barrier(PIPE_V);
        reduce_rows<true>(sum, scores, partial, rows, kCapacity);
        asc_add(sum, sum, sink, rows);
        pipe_barrier(PIPE_V);
        asc_div(sink, ones, sum, rows);
        pipe_barrier(PIPE_V);
        broadcast_rows<true>(scores, sink, rows, kCapacity);
        pipe_barrier(PIPE_V);
        asc_float2bfloat16_rn(probabilities, scores, rows * kCapacity);
    }

    __aicore__ __attribute__((always_inline)) void softmax(int32_t task) {
        const int32_t token = core_ + task * kWorkerBudget;
        const auto m = cursor_.locate(sources_, token);
        auto bias = ub_ptr<float>(UbLayout::bias);
        constexpr int32_t direct_columns = kSparse ? kSparseWindowCapacity : kCapacity;
        const int32_t bias_first = m.visible < direct_columns ? 0 : direct_columns;
        if (bias_first == 0) {
            asc_duplicate(bias, 0.0f, direct_columns);
            pipe_barrier(PIPE_V);
            for (int32_t column = 0; column < direct_columns; column += int32_t(kVectorElements)) {
                uint64_t valid;
                if (kSparse && kWindowRing) {
                    const int32_t first = m.first % kDotRows;
                    valid = valid_interval(first - column, first + m.visible - column) |
                            valid_interval(-column, first + m.visible - kDotRows - column);
                } else {
                    valid = valid_interval(-column, m.visible - column);
                }
                const uint64_t invalid = ~valid;
                if (invalid) {
                    asc_set_vector_mask(0, invalid);
                    asc_duplicate(bias + column, -__builtin_inff(), 1, 1, 8);
                }
            }
            pipe_barrier(PIPE_V);
        }

        CrossCoreWaitFlag<2, PIPE_MTE2>(ScoreReady);
        if constexpr (kSparse) {
            asc_copy_gm2ub(bias + kSparseWindowCapacity, workspace_.bias(task),
                           uint32_t(kSelectedRows * sizeof(float)));
        }

        if constexpr (kCrossTaskSoftmaxRing) {
            const int32_t slot = task & 1;
            ::event_t ev = ::event_t(slot + 1);
            const int32_t head = subblock_ * kLocalHeads;
            auto scores = ub_ptr<float>(UbLayout::scores + slot * UbLayout::score_tile_bytes);
            auto probabilities =
                ub_ptr<BF16>(UbLayout::probabilities + slot * UbLayout::prob_tile_bytes);
            if (task >= 2)
                wait_flag(PIPE_V, PIPE_MTE2, ev);
            asc_copy_gm2ub(scores, workspace_.scores(task) + head * kCapacity,
                           uint32_t(kLocalHeads * kCapacity * sizeof(float)));
            native_device::pipe_fence<PIPE_MTE2, PIPE_V, kImmediateEvent>();
            if (task >= 2)
                wait_flag(PIPE_MTE3, PIPE_V, ev);
            softmax_tile_compute(scores, probabilities, bias, 0, kLocalHeads, bias_first);
            set_flag(PIPE_V, PIPE_MTE2, ev);
            native_device::pipe_fence<PIPE_V, PIPE_MTE3, kImmediateEvent>();
            asc_copy_ub2gm(workspace_.probabilities(task) + head * kCapacity, probabilities,
                           uint32_t(kLocalHeads * kCapacity * sizeof(BF16)));
            CrossCoreSetFlag<2, PIPE_MTE3>(ProbabilityReady);
            set_flag(PIPE_MTE3, PIPE_V, ev);
            return;
        }

        constexpr int32_t head_tiles = (kLocalHeads + kHeadTile - 1) / kHeadTile;
        if constexpr (UbLayout::kDoubleBufferSoftmax && head_tiles >= 2) {
            for (int32_t ti = 0; ti < min(2, head_tiles); ++ti) {
                const int32_t local = ti * kHeadTile;
                const int32_t rows = min(kHeadTile, kLocalHeads - local);
                const int32_t head = subblock_ * kLocalHeads + local;
                auto scores = ub_ptr<float>(UbLayout::scores + ti * UbLayout::score_tile_bytes);
                asc_copy_gm2ub(scores, workspace_.scores(task) + head * kCapacity,
                               uint32_t(rows * kCapacity * sizeof(float)));
                set_flag(PIPE_MTE2, PIPE_V, ::event_t(ti + 1));
            }
            for (int32_t ti = 0; ti < head_tiles; ++ti) {
                const int32_t slot = ti & 1;
                ::event_t ev = ::event_t(slot + 1);
                const int32_t local = ti * kHeadTile;
                const int32_t rows = min(kHeadTile, kLocalHeads - local);
                const int32_t head = subblock_ * kLocalHeads + local;
                auto scores = ub_ptr<float>(UbLayout::scores + slot * UbLayout::score_tile_bytes);
                auto probabilities =
                    ub_ptr<BF16>(UbLayout::probabilities + slot * UbLayout::prob_tile_bytes);

                wait_flag(PIPE_MTE2, PIPE_V, ev);
                if (ti >= 2)
                    wait_flag(PIPE_MTE3, PIPE_V, ev);
                softmax_tile_compute(scores, probabilities, bias, local, rows, bias_first);
                if (ti + 2 < head_tiles) {
                    set_flag(PIPE_V, PIPE_MTE2, ev);
                    const int32_t next_ti = ti + 2;
                    const int32_t next_local = next_ti * kHeadTile;
                    const int32_t next_rows = min(kHeadTile, kLocalHeads - next_local);
                    const int32_t next_head = subblock_ * kLocalHeads + next_local;
                    wait_flag(PIPE_V, PIPE_MTE2, ev);
                    asc_copy_gm2ub(scores, workspace_.scores(task) + next_head * kCapacity,
                                   uint32_t(next_rows * kCapacity * sizeof(float)));
                    set_flag(PIPE_MTE2, PIPE_V, ev);
                }
                native_device::pipe_fence<PIPE_V, PIPE_MTE3, kImmediateEvent>();
                asc_copy_ub2gm(workspace_.probabilities(task) + head * kCapacity, probabilities,
                               uint32_t(rows * kCapacity * sizeof(BF16)));
                if (ti + 1 == head_tiles)
                    CrossCoreSetFlag<2, PIPE_MTE3>(ProbabilityReady);
                if (ti + 2 < head_tiles)
                    set_flag(PIPE_MTE3, PIPE_V, ev);
            }
            native_device::pipe_fence<PIPE_MTE3, PIPE_V, kImmediateEvent>();
            native_device::pipe_fence<PIPE_MTE3, PIPE_MTE2, kImmediateEvent>();
            native_device::pipe_fence<PIPE_V, PIPE_MTE2, kImmediateEvent>();
            native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
        } else {
            auto scores = ub_ptr<float>(UbLayout::scores);
            auto probabilities = ub_ptr<BF16>(UbLayout::probabilities);
            for (int32_t local = 0; local < kLocalHeads; local += kHeadTile) {
                const int32_t rows = min(kHeadTile, kLocalHeads - local);
                const int32_t head = subblock_ * kLocalHeads + local;
                asc_copy_gm2ub(scores, workspace_.scores(task) + head * kCapacity,
                               uint32_t(rows * kCapacity * sizeof(float)));
                native_device::pipe_fence<PIPE_MTE2, PIPE_V, kImmediateEvent>();
                softmax_tile_compute(scores, probabilities, bias, local, rows, bias_first);
                native_device::pipe_fence<PIPE_V, PIPE_MTE3, kImmediateEvent>();
                asc_copy_ub2gm(workspace_.probabilities(task) + head * kCapacity, probabilities,
                               uint32_t(rows * kCapacity * sizeof(BF16)));
                if (local + rows == kLocalHeads)
                    CrossCoreSetFlag<2, PIPE_MTE3>(ProbabilityReady);
                native_device::pipe_fence<PIPE_MTE3, PIPE_V, kImmediateEvent>();
                native_device::pipe_fence<PIPE_V, PIPE_MTE2, kImmediateEvent>();
            }
            native_device::pipe_fence<PIPE_MTE3, PIPE_MTE2, kImmediateEvent>();
            native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
        }
    }

    __aicore__ __attribute__((always_inline)) void run_split_kv() {
        const int32_t token = core_ >> 1;
        const int32_t split = core_ & 1;
        if (token >= sources_.tokens) {
            AscendC::SyncAll<false>();
            return;
        }

        init_persistent();
        if constexpr (kQRoPE)
            rope_query_token(token, 0);

        constexpr int32_t half_selected = kSelectedRows / 2;
        constexpr int32_t owned_rows = half_selected / 2;
        const int32_t global_first = split * half_selected + subblock_ * owned_rows;
        const int32_t local_first = subblock_ * owned_rows;
        gather_rows_impl<owned_rows>(token, 0, global_first, local_first);

        if constexpr (kQNorm)
            compute_q_inv_rms_token(token);

        // --- Split Softmax (unnormalized P = exp(s - max) with early PV wakeup) ---
        const int32_t cap = (split == 0) ? (kSparseWindowCapacity + half_selected) : half_selected;
        auto bias = ub_ptr<float>(UbLayout::bias);
        int32_t bias_first = 0;
        if (split == 0) {
            const auto m = cursor_.locate(sources_, token);
            bias_first = m.visible < kSparseWindowCapacity ? 0 : kSparseWindowCapacity;
            if (bias_first == 0) {
                asc_duplicate(bias, 0.0f, kSparseWindowCapacity);
                pipe_barrier(PIPE_V);
                for (int32_t column = 0; column < kSparseWindowCapacity;
                     column += int32_t(kVectorElements)) {
                    const uint64_t valid = valid_interval(-column, m.visible - column);
                    const uint64_t invalid = ~valid;
                    if (invalid) {
                        asc_set_vector_mask(0, invalid);
                        asc_duplicate(bias + column, -__builtin_inff(), 1, 1, 8);
                    }
                }
                pipe_barrier(PIPE_V);
            }
        }

        CrossCoreWaitFlag<2, PIPE_MTE2>(ScoreReady);
        asc_copy_gm2ub(bias + (split == 0 ? kSparseWindowCapacity : 0), workspace_.bias(0),
                       uint32_t(half_selected * sizeof(float)));
        auto scores = ub_ptr<float>(UbLayout::scores);
        auto probabilities = ub_ptr<BF16>(UbLayout::probabilities);
        const int32_t head = subblock_ * kLocalHeads;
        asc_copy_gm2ub(scores, workspace_.scores(0) + head * cap,
                       uint32_t(kLocalHeads * cap * sizeof(float)));
        native_device::pipe_fence<PIPE_MTE2, PIPE_V, kImmediateEvent>();

        if constexpr (kQNorm) {
            broadcast_rows<true>(scores, ub_ptr<float>(UbLayout::q_scale), kLocalHeads, cap);
        } else {
            asc_mul_scalar(scores, scores, kScale, kLocalHeads * cap);
        }
        pipe_barrier(PIPE_V);
        asc_set_mask_norm();
        asc_set_vector_mask(0, ~uint64_t(0));
        for (int32_t col = bias_first; col < cap; col += int32_t(kVectorElements))
            asc_add(scores + col, scores + col, bias + col, uint8_t(kLocalHeads), 1, 1, 1,
                    uint8_t(cap / 8), uint8_t(cap / 8), 0);
        pipe_barrier(PIPE_V);

        auto maximum = ub_ptr<float>(UbLayout::maximum);
        auto safe_max = ub_ptr<float>(UbLayout::safe_maximum);
        auto sum = ub_ptr<float>(UbLayout::sum);
        auto sink = ub_ptr<float>(UbLayout::sink);
        auto sink_input = ub_ptr<float>(UbLayout::sinks);
        auto partial = ub_ptr<float>(UbLayout::partial);

        reduce_rows<false>(maximum, scores, partial, kLocalHeads, cap);
        if (split == 0) {
            asc_max(maximum, maximum, sink_input, kLocalHeads);
            pipe_barrier(PIPE_V);
            asc_sub(sink, sink_input, maximum, kLocalHeads);
            pipe_barrier(PIPE_V);
            asc_exp(sink, sink, kLocalHeads);
            broadcast_rows<false>(scores, maximum, kLocalHeads, cap);
        } else {
            // Clamp all-masked -inf maximum so (-inf) - safe_max = -inf -> exp = 0.0f (never NaN).
            asc_max_scalar(safe_max, maximum, -1.0e30f, kLocalHeads);
            pipe_barrier(PIPE_V);
            broadcast_rows<false>(scores, safe_max, kLocalHeads, cap);
        }
        pipe_barrier(PIPE_V);
        asc_exp(scores, scores, kLocalHeads * cap);
        pipe_barrier(PIPE_V);
        asc_float2bfloat16_rn(probabilities, scores, kLocalHeads * cap);
        native_device::pipe_fence<PIPE_V, PIPE_MTE3, kImmediateEvent>();
        asc_copy_ub2gm(workspace_.probabilities(0) + head * cap, probabilities,
                       uint32_t(kLocalHeads * cap * sizeof(BF16)));
        CrossCoreSetFlag<2, PIPE_MTE3>(ProbabilityReady);

        reduce_rows<true>(sum, scores, partial, kLocalHeads, cap);
        if (split == 0) {
            asc_add(sum, sum, sink, kLocalHeads);
            pipe_barrier(PIPE_V);
        }
        native_device::pipe_fence<PIPE_V, PIPE_MTE3, kImmediateEvent>();
        asc_copy_ub2gm(workspace_.split_max(token, split) + head, maximum,
                       uint32_t(kLocalHeads * sizeof(float)));
        asc_copy_ub2gm(workspace_.split_sum(token, split) + head, sum,
                       uint32_t(kLocalHeads * sizeof(float)));

        // Preload O-RoPE trig while waiting for AIC PV and global AIV SyncAll.
        if constexpr (kORoPE) {
            if (rope_in_busy_) {
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
                rope_in_busy_ = false;
            }
            asc_copy_gm2ub(ub_ptr<float>(UbLayout::rope_cos_raw),
                           gm_pointer<float>(sources_.cos) + int64_t(token) * (kRoPEDim / 2),
                           uint32_t((kRoPEDim / 2) * sizeof(float)));
            asc_copy_gm2ub(ub_ptr<float>(UbLayout::rope_sin_raw),
                           gm_pointer<float>(sources_.sin) + int64_t(token) * (kRoPEDim / 2),
                           uint32_t((kRoPEDim / 2) * sizeof(float)));
        }

        native_device::pipe_fence<PIPE_MTE2, PIPE_S, kImmediateEvent>();
        native_device::pipe_fence<PIPE_MTE3, PIPE_S, kImmediateEvent>();
        native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
        AscendC::SyncAll<false>();

        // --- 4-AIV Collaborative Online-Softmax Merge + In-UB Inverse O-RoPE ---
        const int32_t quad_id = split * 2 + subblock_;
        constexpr int32_t quad_heads = kHeads / 4;
        const int32_t head_start = quad_id * quad_heads;

        auto o0 = ub_ptr<float>(UbLayout::merge_o0);
        auto o1 = ub_ptr<float>(UbLayout::merge_o1);
        auto out_bf16 = ub_ptr<BF16>(UbLayout::merge_out);
        auto m0 = ub_ptr<float>(UbLayout::merge_m0);
        auto s0 = ub_ptr<float>(UbLayout::merge_s0);
        auto m1 = ub_ptr<float>(UbLayout::merge_m1);
        auto s1 = ub_ptr<float>(UbLayout::merge_s1);
        auto m_max = ub_ptr<float>(UbLayout::merge_m);
        auto a0 = ub_ptr<float>(UbLayout::merge_a0);
        auto a1 = ub_ptr<float>(UbLayout::merge_a1);
        auto denom = ub_ptr<float>(UbLayout::merge_denom);
        auto inv = ub_ptr<float>(UbLayout::merge_inv);
        auto w0 = ub_ptr<float>(UbLayout::merge_w0);
        auto w1 = ub_ptr<float>(UbLayout::merge_w1);
        auto brcb0 = ub_ptr<float>(UbLayout::merge_brcb0);
        auto brcb1 = ub_ptr<float>(UbLayout::merge_brcb1);
        auto ones = ub_ptr<float>(UbLayout::ones);

        asc_copy_gm2ub(m0, workspace_.split_max(token, 0), uint32_t(kHeads * sizeof(float)));
        asc_copy_gm2ub(s0, workspace_.split_sum(token, 0), uint32_t(kHeads * sizeof(float)));
        asc_copy_gm2ub(m1, workspace_.split_max(token, 1), uint32_t(kHeads * sizeof(float)));
        asc_copy_gm2ub(s1, workspace_.split_sum(token, 1), uint32_t(kHeads * sizeof(float)));
        asc_copy_gm2ub(o0, workspace_.split_out(token, 0) + head_start * kWidth,
                       uint32_t(quad_heads * kWidth * sizeof(float)));
        asc_copy_gm2ub(o1, workspace_.split_out(token, 1) + head_start * kWidth,
                       uint32_t(quad_heads * kWidth * sizeof(float)));
        native_device::pipe_fence<PIPE_MTE2, PIPE_V, kImmediateEvent>();

        asc_max(m_max, m0, m1, kHeads);
        pipe_barrier(PIPE_V);
        asc_sub(a0, m0, m_max, kHeads);
        asc_sub(a1, m1, m_max, kHeads);
        pipe_barrier(PIPE_V);
        asc_exp(a0, a0, kHeads);
        asc_exp(a1, a1, kHeads);
        pipe_barrier(PIPE_V);
        asc_mul(w0, a0, s0, kHeads);
        asc_mul(w1, a1, s1, kHeads);
        pipe_barrier(PIPE_V);
        asc_add(denom, w0, w1, kHeads);
        pipe_barrier(PIPE_V);
        asc_div(inv, ones, denom, kHeads);
        pipe_barrier(PIPE_V);
        asc_mul(w0, a0, inv, kHeads);
        asc_mul(w1, a1, inv, kHeads);
        pipe_barrier(PIPE_V);
        asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(brcb0),
                 reinterpret_cast<__ubuf__ uint32_t *>(w0), 1, 8, uint8_t((kHeads + 7) / 8));
        asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(brcb1),
                 reinterpret_cast<__ubuf__ uint32_t *>(w1), 1, 8, uint8_t((kHeads + 7) / 8));
        pipe_barrier(PIPE_V);

        auto bw0 = brcb0 + head_start * 8;
        auto bw1 = brcb1 + head_start * 8;
        asc_set_mask_norm();
        asc_set_vector_mask(0, ~uint64_t(0));
        for (int32_t col = 0; col < kWidth; col += int32_t(kVectorElements)) {
            const int32_t active = min(int32_t(kVectorElements), kWidth - col);
            if (active < int32_t(kVectorElements))
                asc_set_vector_mask(0, (uint64_t(1) << active) - 1);
            asc_mul(o0 + col, o0 + col, bw0, uint8_t(quad_heads), 1, 1, 0, uint8_t(kWidth / 8),
                    uint8_t(kWidth / 8), 1);
            asc_mul(o1 + col, o1 + col, bw1, uint8_t(quad_heads), 1, 1, 0, uint8_t(kWidth / 8),
                    uint8_t(kWidth / 8), 1);
        }
        pipe_barrier(PIPE_V);
        asc_add(o0, o0, o1, quad_heads * kWidth);
        pipe_barrier(PIPE_V);

        if constexpr (kORoPE) {
            auto cos_raw = ub_ptr<float>(UbLayout::rope_cos_raw);
            auto sin_raw = ub_ptr<float>(UbLayout::rope_sin_raw);
            if constexpr (kUnrotatedWidth == 0) {
                apply_rope_fp32_rows<true>(o0, cos_raw, sin_raw, quad_heads);
                pipe_barrier(PIPE_V);
            } else {
                auto rope_f = ub_ptr<float>(UbLayout::rope_floats);
                asc_copy_ub2ub(rope_f, o0 + kUnrotatedWidth, uint16_t(quad_heads),
                               uint16_t(kRoPEDim * sizeof(float) / kDmaBytes),
                               uint16_t(kUnrotatedWidth * sizeof(float) / kDmaBytes), 0);
                pipe_barrier(PIPE_V);
                apply_rope_fp32_rows<true>(rope_f, cos_raw, sin_raw, quad_heads);
                pipe_barrier(PIPE_V);
                asc_copy_ub2ub(o0 + kUnrotatedWidth, rope_f, uint16_t(quad_heads),
                               uint16_t(kRoPEDim * sizeof(float) / kDmaBytes), 0,
                               uint16_t(kUnrotatedWidth * sizeof(float) / kDmaBytes));
                pipe_barrier(PIPE_V);
            }
        }

        asc_float2bfloat16_rn(out_bf16, o0, quad_heads * kWidth);
        native_device::pipe_fence<PIPE_V, PIPE_MTE3, kImmediateEvent>();
        asc_copy_ub2gm(gm_pointer<BF16>(sources_.out) +
                           (int64_t(token) * kHeads + head_start) * kWidth,
                       out_bf16, uint32_t(quad_heads * kWidth * sizeof(BF16)));

        if (rope_in_busy_)
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        if (rope_q_out_busy_)
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        if (rope_o_out_busy_)
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
        native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
        native_device::pipe_fence<PIPE_MTE2, PIPE_S, kImmediateEvent>();
        native_device::pipe_fence<PIPE_MTE3, PIPE_S, kImmediateEvent>();
    }

  public:
    __aicore__
        __attribute__((always_inline)) explicit VectorPipeline(const Sources &args, int32_t actor,
                                                               int32_t subblock)
        : sources_(args), workspace_(args, actor), core_(actor), subblock_(subblock) {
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
        init_persistent();

        if (tasks_ == 1) {
            if constexpr (kQRoPE)
                rope_query(0);
            if constexpr (kSparse)
                gather_selected_rows(0);
            if constexpr (kQNorm)
                compute_q_inv_rms(0);
            softmax(0);
            if constexpr (kORoPE)
                rope_output(0);
        } else {
            if constexpr (kQRoPE)
                rope_query(0);
            if constexpr (kSparse)
                gather_selected_rows(0);
            if constexpr (kQRoPE)
                rope_query(1);
            if constexpr (kSparse)
                gather_selected_rows(1);

            constexpr bool kInterleaveSparseRoPE =
                kSparse && kAnyRoPE && ((kSelectedRows / 2) / int32_t(kGatherRows) >= 4);
            for (int32_t t = 0; t < tasks_; ++t) {
                if constexpr (kQNorm)
                    compute_q_inv_rms(t);
                softmax(t);
                if constexpr (kInterleaveSparseRoPE) {
                    if (t + 2 < tasks_) {
                        if (t > 0 && !kORoPE)
                            CrossCoreWaitFlag<2, PIPE_MTE3>(PVDone);
                        gather_selected_rows_with_rope(t + 2, (t > 0) && kORoPE, t - 1, kQRoPE);
                    } else if (t > 0) {
                        if constexpr (kORoPE)
                            rope_output(t - 1);
                        else
                            CrossCoreWaitFlag<2, PIPE_MTE3>(PVDone);
                    }
                } else {
                    if (t > 0) {
                        if constexpr (kORoPE)
                            rope_output(t - 1);
                        else if constexpr (kSparse)
                            CrossCoreWaitFlag<2, PIPE_MTE3>(PVDone);
                    }
                    if (t + 2 < tasks_) {
                        if constexpr (kQRoPE)
                            rope_query(t + 2);
                        if constexpr (kSparse)
                            gather_selected_rows(t + 2);
                    }
                }
            }
            if constexpr (kORoPE)
                rope_output(tasks_ - 1);
            else if constexpr (kSparse)
                CrossCoreWaitFlag<2, PIPE_MTE3>(PVDone);
        }

        if constexpr (kCrossTaskSoftmaxRing) {
            for (int32_t s = 0; s < min(tasks_, 2); ++s) {
                wait_flag(PIPE_V, PIPE_MTE2, ::event_t(s + 1));
                wait_flag(PIPE_MTE3, PIPE_V, ::event_t(s + 1));
            }
        }
        if (rope_in_busy_)
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        if (rope_q_out_busy_)
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        if (rope_o_out_busy_)
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);

        native_device::pipe_fence<PIPE_V, PIPE_S, kImmediateEvent>();
        native_device::pipe_fence<PIPE_MTE2, PIPE_S, kImmediateEvent>();
        native_device::pipe_fence<PIPE_MTE3, PIPE_S, kImmediateEvent>();
    }
};
} // namespace attention
