#pragma once
#include <cstdint>
#include <qwen4_ple/layout.h>

namespace qwen4_ple {

// ---------------------------------------------------------------------------
// 4. Fused Decode PLE Short-Conv Plan (conv + shift + track + SiLU + residual)
// ---------------------------------------------------------------------------
template <uint32_t KernelSize, uint32_t Dilation, bool StateIsF32>
struct ShortConvDecodeFusedPlan {
    static constexpr uint32_t kK = KernelSize;
    static constexpr uint32_t kDil = Dilation;
    static constexpr uint32_t kL = (KernelSize - 1u) * Dilation;
    static constexpr uint32_t kLBuf = (kL > 0u) ? kL : 1u;
    static constexpr uint32_t kTapK = (KernelSize > 1u) ? (KernelSize - 1u) : 1u;
    static constexpr uint32_t kTileC = (StateIsF32 && kL > 8u) ? 128u : 256u;
    static constexpr uint32_t kCReps = kTileC / kFp32VecElems;
    static constexpr uint32_t kStateElemBytes = StateIsF32 ? 4u : 2u;

    static constexpr uint32_t kStateBytes =
        dev_align_up(kTileC * kLBuf * kStateElemBytes, kDmaBlockBytes);
    static constexpr uint32_t kXInStateBytes = kTileC * kStateElemBytes;
    static constexpr uint32_t kXbfBytes = kTileC * uint32_t(sizeof(uint16_t));
    static constexpr uint32_t kXOffInSlot = kStateBytes;
    static constexpr uint32_t kXbfOffInSlot =
        StateIsF32 ? (kXOffInSlot + kXInStateBytes) : kXOffInSlot;
    static constexpr uint32_t kResOffInSlot = kXbfOffInSlot + kXbfBytes;
    static constexpr uint32_t kSlotInBytes =
        dev_align_up(kResOffInSlot + kXbfBytes, kUbBgPeriod);

    static constexpr uint32_t kWbfBytes =
        dev_align_up(kTileC * kK * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kShiftOffBytes =
        dev_align_up(kTileC * kLBuf * uint32_t(sizeof(uint32_t)), kUbBgPeriod);
    static constexpr uint32_t kTapOffBytes =
        dev_align_up(kTapK * kTileC * uint32_t(sizeof(uint32_t)), kUbBgPeriod);
    static constexpr uint32_t kWOffBytes =
        dev_align_up(kK * kTileC * uint32_t(sizeof(uint32_t)), kUbBgPeriod);
    static constexpr uint32_t kVecF32Bytes =
        dev_align_up(kTileC * uint32_t(sizeof(float)), kUbBgPeriod);
    static constexpr uint32_t kTapBfBytes =
        dev_align_up(kTapK * kTileC * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kTapF32Bytes = kK * kVecF32Bytes;
    static constexpr uint32_t kOutBfBytes = dev_align_up(kXbfBytes, kUbBgPeriod);
    static constexpr uint32_t kStateOutBytes = dev_align_up(kStateBytes, kUbBgPeriod);

    // Bank 0: double-buffered MTE2 inputs + weights + precomputed gather tables
    static constexpr uint32_t slot_in_0 = 0u;
    static constexpr uint32_t slot_in_1 = slot_in_0 + kSlotInBytes;
    static constexpr uint32_t w_bf = slot_in_1 + kSlotInBytes;
    static constexpr uint32_t shift_off = align_bg0(w_bf + kWbfBytes);
    static constexpr uint32_t tap_off = align_bg0(shift_off + kShiftOffBytes);
    static constexpr uint32_t w_off = align_bg0(tap_off + kTapOffBytes);
    static constexpr uint32_t bank0_end = w_off + kWOffBytes;

    // Bank 1: Vector FP32 operands & scratch (BG0 primary, BG1 product/silu tmp)
    static constexpr uint32_t tap_bf = kUbBankBytes;
    static constexpr uint32_t tap_f = align_bg0(tap_bf + kTapBfBytes);
    static constexpr uint32_t res_f = align_bg0(tap_f + kTapF32Bytes);
    static constexpr uint32_t w_raw_f = align_bg0(res_f + kVecF32Bytes);
    static constexpr uint32_t prod_f = align_bg1(w_raw_f + kTapF32Bytes);
    static constexpr uint32_t tmp_f = align_bg1(prod_f + kVecF32Bytes);
    static constexpr uint32_t bank1_end = tmp_f + kVecF32Bytes;

    // Bank 2: Vector accum (BG0), ones (BG0), weights (BG1), double-buffered MTE3 outputs
    static constexpr uint32_t acc_f = 2u * kUbBankBytes;
    static constexpr uint32_t ones = align_bg0(acc_f + kVecF32Bytes);
    static constexpr uint32_t w_tap_f = align_bg1(ones + kVecBlockBytes);
    static constexpr uint32_t out_bf_0 = align_bg0(w_tap_f + kTapF32Bytes);
    static constexpr uint32_t out_bf_1 = align_bg0(out_bf_0 + kOutBfBytes);
    static constexpr uint32_t new_state_0 = align_bg0(out_bf_1 + kOutBfBytes);
    static constexpr uint32_t new_state_1 = align_bg0(new_state_0 + kStateOutBytes);
    static constexpr uint32_t bank2_end = new_state_1 + kStateOutBytes;

    static constexpr bool fits() {
        return in_bank(slot_in_0, kSlotInBytes, 0u) && in_bank(slot_in_1, kSlotInBytes, 0u) &&
               in_bank(w_bf, kWbfBytes, 0u) && in_bank(shift_off, kShiftOffBytes, 0u) &&
               in_bank(tap_off, kTapOffBytes, 0u) && in_bank(w_off, kWOffBytes, 0u) &&
               in_bank(tap_bf, kTapBfBytes, 1u) && in_bank(tap_f, kTapF32Bytes, 1u) &&
               in_bank(res_f, kVecF32Bytes, 1u) && in_bank(w_raw_f, kTapF32Bytes, 1u) &&
               in_bank(prod_f, kVecF32Bytes, 1u) && in_bank(tmp_f, kVecF32Bytes, 1u) &&
               in_bank(acc_f, kVecF32Bytes, 2u) && in_bank(ones, kVecBlockBytes, 2u) &&
               in_bank(w_tap_f, kTapF32Bytes, 2u) && in_bank(out_bf_0, kOutBfBytes, 2u) &&
               in_bank(out_bf_1, kOutBfBytes, 2u) &&
               in_bank(new_state_0, kStateOutBytes, 2u) &&
               in_bank(new_state_1, kStateOutBytes, 2u) &&
               is_bg(tap_f, 0u) && is_bg(res_f, 0u) && is_bg(prod_f, 1u) && is_bg(tmp_f, 1u) &&
               is_bg(acc_f, 0u) && is_bg(ones, 0u) && is_bg(w_tap_f, 1u);
    }
};

// ---------------------------------------------------------------------------
// 5. Fused Verify PLE Short-Conv Plan (batched W-step conv + SiLU + intermediate)
// ---------------------------------------------------------------------------
template <uint32_t KernelSize, uint32_t Dilation, uint32_t SlotW, bool WinIsF32>
struct ShortConvVerifyFusedPlan {
    static constexpr uint32_t kK = KernelSize;
    static constexpr uint32_t kDil = Dilation;
    static constexpr uint32_t kL = (KernelSize - 1u) * Dilation;
    static constexpr uint32_t kLBuf = (kL > 0u) ? kL : 1u;
    static constexpr uint32_t kTapK = (KernelSize > 1u) ? (KernelSize - 1u) : 1u;
    static constexpr uint32_t kSlotW = SlotW;
    static constexpr uint32_t kTileC = (WinIsF32 || kL > 12u || SlotW > 4u) ? 128u : 256u;
    static constexpr uint32_t kCReps = kTileC / kFp32VecElems;
    static constexpr uint32_t kWinElemBytes = WinIsF32 ? 4u : 2u;

    static constexpr uint32_t kWinStateBytes =
        dev_align_up(kTileC * kLBuf * kWinElemBytes, kDmaBlockBytes);
    static constexpr uint32_t kWinXBytes = kTileC * kWinElemBytes;
    static constexpr uint32_t kWinSlotBytes =
        dev_align_up(kWinStateBytes + kWinXBytes, kUbBgPeriod);

    static constexpr uint32_t kXChunkBytes = kSlotW * kTileC * uint32_t(sizeof(uint16_t));
    static constexpr uint32_t kXOffInSlot = kWinStateBytes;
    static constexpr uint32_t kResOffInSlot = kXOffInSlot + kXChunkBytes;
    static constexpr uint32_t kSlotInBytes =
        dev_align_up(kResOffInSlot + kXChunkBytes, kUbBgPeriod);

    static constexpr uint32_t kWbfBytes =
        dev_align_up(kTileC * kK * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kShiftOffBytes =
        dev_align_up(kTileC * kLBuf * uint32_t(sizeof(uint32_t)), kUbBgPeriod);
    static constexpr uint32_t kTapOffBytes =
        dev_align_up(kTapK * kTileC * uint32_t(sizeof(uint32_t)), kUbBgPeriod);
    static constexpr uint32_t kWOffBytes =
        dev_align_up(kK * kTileC * uint32_t(sizeof(uint32_t)), kUbBgPeriod);
    static constexpr uint32_t kVecF32Bytes =
        dev_align_up(kTileC * uint32_t(sizeof(float)), kUbBgPeriod);
    static constexpr uint32_t kChunkF32Bytes = kSlotW * kVecF32Bytes;
    static constexpr uint32_t kAllTapBfBytes =
        dev_align_up(kSlotW * kTapK * kTileC * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kAllTapF32Bytes = kSlotW * kTapK * kVecF32Bytes;
    static constexpr uint32_t kWTapF32Bytes = kK * kVecF32Bytes;
    static constexpr uint32_t kOutChunkBytes = dev_align_up(kXChunkBytes, kUbBgPeriod);
    static constexpr uint32_t kZeroStateBytes = dev_align_up(kWinStateBytes, kUbBgPeriod);
    static constexpr uint32_t kStateCastBytes =
        dev_align_up(kTileC * kLBuf * uint32_t(sizeof(uint16_t)), kUbBgPeriod);

    // Bank 0: double-buffered MTE2 inputs + weights + gather tables
    static constexpr uint32_t slot_in_0 = 0u;
    static constexpr uint32_t slot_in_1 = slot_in_0 + kSlotInBytes;
    static constexpr uint32_t w_bf = slot_in_1 + kSlotInBytes;
    static constexpr uint32_t shift_off = align_bg0(w_bf + kWbfBytes);
    static constexpr uint32_t tap_off = align_bg0(shift_off + kShiftOffBytes);
    static constexpr uint32_t w_off = align_bg0(tap_off + kTapOffBytes);
    static constexpr uint32_t bank0_end = w_off + kWOffBytes;

    // Bank 1: batched W-step taps, x_f, res_f (BG0), prod_f/tmp_f (BG1), state_cast_bf
    // Note: w_raw_f aliases tap_f during weight load (disjoint lifetime).
    static constexpr uint32_t tap_bf = kUbBankBytes;
    static constexpr uint32_t tap_f = align_bg0(tap_bf + kAllTapBfBytes);
    static constexpr uint32_t w_raw_f = tap_f;
    static constexpr uint32_t x_f = align_bg0(tap_f + kAllTapF32Bytes);
    static constexpr uint32_t res_f = align_bg0(x_f + kChunkF32Bytes);
    static constexpr uint32_t prod_f = align_bg1(res_f + kChunkF32Bytes);
    static constexpr uint32_t state_cast_bf = align_bg0(prod_f + kChunkF32Bytes);
    static constexpr uint32_t bank1_end = state_cast_bf + kStateCastBytes;

    // Bank 2: batched W-step acc_f (BG0), ones (BG0), weights (BG1), out_bf, cur_win, zero_state
    static constexpr uint32_t acc_f = 2u * kUbBankBytes;
    static constexpr uint32_t ones = align_bg0(acc_f + kChunkF32Bytes);
    static constexpr uint32_t w_tap_f = align_bg1(ones + kVecBlockBytes);
    static constexpr uint32_t out_bf_0 = align_bg0(w_tap_f + kWTapF32Bytes);
    static constexpr uint32_t out_bf_1 = align_bg0(out_bf_0 + kOutChunkBytes);
    static constexpr uint32_t cur_win_0 = align_bg0(out_bf_1 + kOutChunkBytes);
    static constexpr uint32_t cur_win_1 = align_bg0(cur_win_0 + kWinSlotBytes);
    static constexpr uint32_t zero_state = align_bg0(cur_win_1 + kWinSlotBytes);
    static constexpr uint32_t bank2_end = zero_state + kZeroStateBytes;

    static constexpr bool fits() {
        return in_bank(slot_in_0, kSlotInBytes, 0u) && in_bank(slot_in_1, kSlotInBytes, 0u) &&
               in_bank(w_bf, kWbfBytes, 0u) && in_bank(shift_off, kShiftOffBytes, 0u) &&
               in_bank(tap_off, kTapOffBytes, 0u) && in_bank(w_off, kWOffBytes, 0u) &&
               in_bank(tap_bf, kAllTapBfBytes, 1u) && in_bank(tap_f, kAllTapF32Bytes, 1u) &&
               in_bank(w_raw_f, kWTapF32Bytes, 1u) && in_bank(x_f, kChunkF32Bytes, 1u) &&
               in_bank(res_f, kChunkF32Bytes, 1u) && in_bank(prod_f, kChunkF32Bytes, 1u) &&
               in_bank(state_cast_bf, kStateCastBytes, 1u) &&
               in_bank(acc_f, kChunkF32Bytes, 2u) && in_bank(ones, kVecBlockBytes, 2u) &&
               in_bank(w_tap_f, kWTapF32Bytes, 2u) && in_bank(out_bf_0, kOutChunkBytes, 2u) &&
               in_bank(out_bf_1, kOutChunkBytes, 2u) &&
               in_bank(cur_win_0, kWinSlotBytes, 2u) &&
               in_bank(cur_win_1, kWinSlotBytes, 2u) &&
               in_bank(zero_state, kZeroStateBytes, 2u) &&
               is_bg(tap_f, 0u) && is_bg(x_f, 0u) && is_bg(res_f, 0u) && is_bg(prod_f, 1u) &&
               is_bg(acc_f, 0u) && is_bg(ones, 0u) && is_bg(w_tap_f, 1u);
    }
};

// ---------------------------------------------------------------------------
// 6. Standalone Short-Conv State Advance Plan (pure 16-bit BF16/FP16)
// ---------------------------------------------------------------------------
template <uint32_t StateLen> struct ShortConvStatePlan {
    static constexpr uint32_t kL = StateLen;
    static constexpr uint32_t kTileC = 256u;
    static constexpr uint32_t kStateBytes =
        dev_align_up(kTileC * kL * uint32_t(sizeof(uint16_t)), kDmaBlockBytes);
    static constexpr uint32_t kXOffInSlot = kStateBytes;
    static constexpr uint32_t kXBytes = kTileC * uint32_t(sizeof(uint16_t));
    static constexpr uint32_t kSlotInBytes = dev_align_up(kXOffInSlot + kXBytes, kUbBgPeriod);
    static constexpr uint32_t kCiBytes =
        dev_align_up(kTileC * (kL + 1u) * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kNewStateBytes = dev_align_up(kStateBytes, kUbBgPeriod);
    static constexpr uint32_t kCiOffBytes =
        dev_align_up(kTileC * (kL + 1u) * uint32_t(sizeof(uint32_t)), kUbBgPeriod);
    static constexpr uint32_t kShiftOffBytes =
        dev_align_up(kTileC * kL * uint32_t(sizeof(uint32_t)), kUbBgPeriod);

    // Bank 0: double-buffered MTE2 inputs + gather index tables
    static constexpr uint32_t slot_in_0 = 0u;
    static constexpr uint32_t slot_in_1 = slot_in_0 + kSlotInBytes;
    static constexpr uint32_t ci_off = align_bg0(slot_in_1 + kSlotInBytes);
    static constexpr uint32_t shift_off = align_bg0(ci_off + kCiOffBytes);

    // Bank 1: double-buffered conv_input MTE3 output [kTileC, L + 1]
    static constexpr uint32_t ci_out_0 = kUbBankBytes;
    static constexpr uint32_t ci_out_1 = align_bg0(ci_out_0 + kCiBytes);

    // Bank 2: double-buffered shifted state MTE3 output [kTileC, L]
    static constexpr uint32_t st_out_0 = 2u * kUbBankBytes;
    static constexpr uint32_t st_out_1 = align_bg0(st_out_0 + kNewStateBytes);

    static constexpr bool fits() {
        return in_bank(slot_in_0, kSlotInBytes, 0u) && in_bank(slot_in_1, kSlotInBytes, 0u) &&
               in_bank(ci_off, kCiOffBytes, 0u) && in_bank(shift_off, kShiftOffBytes, 0u) &&
               in_bank(ci_out_0, kCiBytes, 1u) && in_bank(ci_out_1, kCiBytes, 1u) &&
               in_bank(st_out_0, kNewStateBytes, 2u) && in_bank(st_out_1, kNewStateBytes, 2u);
    }
};

// ---------------------------------------------------------------------------
// 7. Fused Varlen Prefill Short-Conv Plan (channel-major streaming, zero transpose)
// ---------------------------------------------------------------------------
template <uint32_t KernelSize, uint32_t Dilation, bool StateIsF32>
struct ShortConvVarlenPlan {
    static constexpr uint32_t kK = KernelSize;
    static constexpr uint32_t kDil = Dilation;
    static constexpr uint32_t kL = (KernelSize - 1u) * Dilation;
    static constexpr uint32_t kLBuf = (kL > 0u) ? kL : 1u;
    static constexpr uint32_t kTileC = (StateIsF32 && kL > 8u) ? 128u : 256u;
    static constexpr uint32_t kCReps = kTileC / kFp32VecElems;
    static constexpr uint32_t kTileT = (!StateIsF32 && kL <= 12u && kK <= 6u) ? 16u : 8u;
    static constexpr uint32_t kStateElemBytes = StateIsF32 ? 4u : 2u;

    static constexpr uint32_t kChunkBfBytes =
        dev_align_up(kTileT * kTileC * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kChunkF32Bytes =
        dev_align_up(kTileT * kTileC * uint32_t(sizeof(float)), kUbBgPeriod);
    static constexpr uint32_t kVecF32Bytes =
        dev_align_up(kTileC * uint32_t(sizeof(float)), kUbBgPeriod);
    static constexpr uint32_t kStateBytes =
        dev_align_up(kTileC * kLBuf * kStateElemBytes, kUbBgPeriod);
    static constexpr uint32_t kWinF32Bytes =
        dev_align_up((kLBuf + kTileT) * kTileC * uint32_t(sizeof(float)), kUbBgPeriod);
    static constexpr uint32_t kWbfBytes =
        dev_align_up(kTileC * kK * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kWfBytes = kK * kVecF32Bytes;
    static constexpr uint32_t kWOffBytes =
        dev_align_up(kK * kTileC * uint32_t(sizeof(uint32_t)), kUbBgPeriod);
    static constexpr uint32_t kPackOffBytes =
        dev_align_up(kTileC * kLBuf * uint32_t(sizeof(uint32_t)), kUbBgPeriod);
    static constexpr uint32_t kUnpackOffBytes =
        dev_align_up(kTileC * uint32_t(sizeof(uint32_t)), kUbBgPeriod);

    // Bank 0: double-buffered x/res MTE2 + state_in + weights + gather tables
    static constexpr uint32_t x_bf_0 = 0u;
    static constexpr uint32_t x_bf_1 = x_bf_0 + kChunkBfBytes;
    static constexpr uint32_t res_bf_0 = x_bf_1 + kChunkBfBytes;
    static constexpr uint32_t res_bf_1 = res_bf_0 + kChunkBfBytes;
    static constexpr uint32_t state_in = align_bg0(res_bf_1 + kChunkBfBytes);
    static constexpr uint32_t w_bf = align_bg0(state_in + kStateBytes);
    static constexpr uint32_t w_off = align_bg0(w_bf + kWbfBytes);
    static constexpr uint32_t pack_off = align_bg0(w_off + kWOffBytes);
    static constexpr uint32_t unpack_base = align_bg0(pack_off + kPackOffBytes);
    static constexpr uint32_t unpack_off = align_bg0(unpack_base + kUnpackOffBytes);
    static constexpr uint32_t bank0_end = unpack_off + kUnpackOffBytes;

    // Bank 1: sliding FP32 window + residual + prod_f (aliases tmp_f and w_raw_f)
    static constexpr uint32_t win_f = kUbBankBytes;
    static constexpr uint32_t res_f = align_bg0(win_f + kWinF32Bytes);
    static constexpr uint32_t prod_f = align_bg1(res_f + kChunkF32Bytes);
    static constexpr uint32_t tmp_f = prod_f;
    static constexpr uint32_t w_raw_f = prod_f;
    static constexpr uint32_t bank1_end = prod_f + kChunkF32Bytes;

    // Bank 2: accum + ones + weights + double-buffered out_bf + state writeback scratch
    static constexpr uint32_t acc_f = 2u * kUbBankBytes;
    static constexpr uint32_t ones = align_bg0(acc_f + kChunkF32Bytes);
    static constexpr uint32_t w_tap_f = align_bg1(ones + kVecBlockBytes);
    static constexpr uint32_t out_bf_0 = align_bg0(w_tap_f + kWfBytes);
    static constexpr uint32_t out_bf_1 = align_bg0(out_bf_0 + kChunkBfBytes);
    static constexpr uint32_t state_tmp_bf = align_bg0(out_bf_1 + kChunkBfBytes);
    static constexpr uint32_t state_out = align_bg0(state_tmp_bf + kStateBytes);
    static constexpr uint32_t bank2_end = state_out + kStateBytes;

    static constexpr bool fits() {
        return in_bank(x_bf_0, kChunkBfBytes, 0u) && in_bank(x_bf_1, kChunkBfBytes, 0u) &&
               in_bank(res_bf_0, kChunkBfBytes, 0u) && in_bank(res_bf_1, kChunkBfBytes, 0u) &&
               in_bank(state_in, kStateBytes, 0u) && in_bank(w_bf, kWbfBytes, 0u) &&
               in_bank(w_off, kWOffBytes, 0u) && in_bank(pack_off, kPackOffBytes, 0u) &&
               in_bank(unpack_base, kUnpackOffBytes, 0u) &&
               in_bank(unpack_off, kUnpackOffBytes, 0u) &&
               in_bank(win_f, kWinF32Bytes, 1u) && in_bank(res_f, kChunkF32Bytes, 1u) &&
               in_bank(w_raw_f, kWfBytes, 1u) && in_bank(prod_f, kChunkF32Bytes, 1u) &&
               in_bank(acc_f, kChunkF32Bytes, 2u) && in_bank(ones, kVecBlockBytes, 2u) &&
               in_bank(w_tap_f, kWfBytes, 2u) && in_bank(out_bf_0, kChunkBfBytes, 2u) &&
               in_bank(out_bf_1, kChunkBfBytes, 2u) &&
               in_bank(state_tmp_bf, kStateBytes, 2u) && in_bank(state_out, kStateBytes, 2u) &&
               is_bg(win_f, 0u) && is_bg(res_f, 0u) && is_bg(prod_f, 1u) &&
               is_bg(acc_f, 0u) && is_bg(ones, 0u) && is_bg(w_tap_f, 1u);
    }
};

// ---------------------------------------------------------------------------
// 8. PLE Gate Reduce & Gate Value Plan (3-Bank, value cached per token across HC)
// ---------------------------------------------------------------------------
template <uint32_t HiddenSize> struct PleGatePlan {
    static constexpr uint32_t kD = HiddenSize;
    static constexpr bool kSinglePass =
        (HiddenSize <= 4096u) && ((HiddenSize % kFp32VecElems) == 0u);
    static constexpr uint32_t kTileElems = kSinglePass ? HiddenSize : 2048u;
    static constexpr uint32_t kBfBytes =
        dev_align_up(kTileElems * uint32_t(sizeof(uint16_t)), kUbBgPeriod);
    static constexpr uint32_t kF32Bytes =
        dev_align_up(kTileElems * uint32_t(sizeof(float)), kUbBgPeriod);

    // Bank 0: double-buffered MTE2 inputs (k, q, v)
    static constexpr uint32_t k_bf_0 = 0u;
    static constexpr uint32_t k_bf_1 = k_bf_0 + kBfBytes;
    static constexpr uint32_t q_bf_0 = k_bf_1 + kBfBytes;
    static constexpr uint32_t q_bf_1 = q_bf_0 + kBfBytes;
    static constexpr uint32_t v_bf_0 = q_bf_1 + kBfBytes;
    static constexpr uint32_t v_bf_1 = v_bf_0 + kBfBytes;

    // Bank 1: FP32 k, v (cached per token), prod (all BG0)
    static constexpr uint32_t k_f = kUbBankBytes;
    static constexpr uint32_t v_f = align_bg0(k_f + kF32Bytes);
    static constexpr uint32_t prod_f = align_bg0(v_f + kF32Bytes);

    // Bank 2: FP32 q (BG1), stat (BG0), ones (BG1), double-buffered out_bf
    static constexpr uint32_t q_f = align_bg1(2u * kUbBankBytes);
    static constexpr uint32_t stat = align_bg0(q_f + kF32Bytes);
    static constexpr uint32_t ones = align_bg1(stat + kVecBlockBytes);
    static constexpr uint32_t out_bf_0 = align_bg0(ones + kVecBlockBytes);
    static constexpr uint32_t out_bf_1 = align_bg0(out_bf_0 + kBfBytes);

    static constexpr bool fits() {
        return in_bank(k_bf_0, kBfBytes, 0u) && in_bank(k_bf_1, kBfBytes, 0u) &&
               in_bank(q_bf_0, kBfBytes, 0u) && in_bank(q_bf_1, kBfBytes, 0u) &&
               in_bank(v_bf_0, kBfBytes, 0u) && in_bank(v_bf_1, kBfBytes, 0u) &&
               in_bank(k_f, kF32Bytes, 1u) && in_bank(v_f, kF32Bytes, 1u) &&
               in_bank(prod_f, kF32Bytes, 1u) && in_bank(q_f, kF32Bytes, 2u) &&
               in_bank(stat, kVecBlockBytes, 2u) && in_bank(ones, kVecBlockBytes, 2u) &&
               in_bank(out_bf_0, kBfBytes, 2u) && in_bank(out_bf_1, kBfBytes, 2u) &&
               is_bg(k_f, 0u) && is_bg(v_f, 0u) && is_bg(prod_f, 0u) && is_bg(q_f, 1u) &&
               is_bg(stat, 0u) && is_bg(ones, 1u);
    }
};

// ---------------------------------------------------------------------------
// 9. Fused Sigmoid-Mul & Broadcast Sigmoid-Mul Plan (BF16/FP16, 3-Bank)
// ---------------------------------------------------------------------------
struct SigmoidMulPlan {
    static constexpr uint32_t kTileElems = 4096u;
    static constexpr uint32_t kTileReps = kTileElems / kFp32VecElems;
    static constexpr uint32_t kHalfBytes = kTileElems * uint32_t(sizeof(uint16_t));
    static constexpr uint32_t kF32Bytes = kTileElems * uint32_t(sizeof(float));

    // Bank 0: double-buffered MTE2 attn_in and gate_in
    static constexpr uint32_t attn_in_0 = 0u;
    static constexpr uint32_t attn_in_1 = attn_in_0 + kHalfBytes;
    static constexpr uint32_t gate_in_0 = attn_in_1 + kHalfBytes;
    static constexpr uint32_t gate_in_1 = gate_in_0 + kHalfBytes;

    // Bank 1: FP32 attn_f (BG0), ones (BG0), stat (BG0)
    static constexpr uint32_t attn_f = kUbBankBytes;
    static constexpr uint32_t ones = align_bg0(attn_f + kF32Bytes);
    static constexpr uint32_t stat = align_bg0(ones + kVecBlockBytes);

    // Bank 2: FP32 sig_f (BG1), double-buffered MTE3 out, round_tmp
    static constexpr uint32_t sig_f = align_bg1(2u * kUbBankBytes);
    static constexpr uint32_t out_0 = align_bg0(sig_f + kF32Bytes);
    static constexpr uint32_t out_1 = align_bg0(out_0 + kHalfBytes);
    static constexpr uint32_t round_tmp = align_bg0(out_1 + kHalfBytes);

    static constexpr bool fits() {
        return in_bank(attn_in_0, kHalfBytes, 0u) && in_bank(attn_in_1, kHalfBytes, 0u) &&
               in_bank(gate_in_0, kHalfBytes, 0u) && in_bank(gate_in_1, kHalfBytes, 0u) &&
               in_bank(attn_f, kF32Bytes, 1u) && in_bank(ones, kVecBlockBytes, 1u) &&
               in_bank(stat, kVecBlockBytes, 1u) && in_bank(sig_f, kF32Bytes, 2u) &&
               in_bank(out_0, kHalfBytes, 2u) && in_bank(out_1, kHalfBytes, 2u) &&
               in_bank(round_tmp, kHalfBytes, 2u) &&
               is_bg(attn_f, 0u) && is_bg(ones, 0u) && is_bg(sig_f, 1u);
    }
};

} // namespace qwen4_ple
