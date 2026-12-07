#pragma once
#include <common/arch2201.h>
#include <h32_quant/launch.h>
#include <cstdint>

namespace h32_quant {
inline constexpr uint64_t kUbBankBytes = 65536ULL;   // 64 KiB physical UB bank
inline constexpr uint64_t kUbBgBytes = 256ULL;       // 256 B Bank Group width
inline constexpr uint64_t kUbBgPeriod = 512ULL;      // BG0 / BG1 alternation period
inline constexpr uint32_t kScaleBatchRows = 64;

constexpr uint64_t align_up_u64(uint64_t v, uint64_t a) { return (v + a - 1ULL) & ~(a - 1ULL); }

constexpr uint32_t choose_h32_batch_rows(uint32_t width) {
    if (width <= 1024u)
        return 8u;
    if (width <= 2560u)
        return 4u;
    if (width <= 5120u)
        return 2u;
    return 1u;
}

constexpr uint32_t choose_swiglu_batch_rows(uint32_t width) {
    if (width <= 1024u)
        return 4u;
    if (width <= 2560u)
        return 2u;
    return 1u;
}

// Zero-conflict 3-Bank UB layout for standalone H32 Quant (Pure AIV v2).
// - Bank 0 [0x00000, 0x10000): A_lo (BG0), A_hi (BG1), red0
//   Tail reuses A_lo (scaled f32 -> Bank 1 s16 -> Bank 0 f16 -> Bank 1 nat_f16 -> Bank 2 s8).
// - Bank 1 [0x10000, 0x20000): B_lo (BG0; also Stage-4 contiguous & tr_in_dst & s16/nat_f16),
//                              B_hi (BG1), red1
// - Bank 2 [0x20000, 0x30000): raw[0/1] (bf16/fp16), codes[0/1] (int8), stat, scales[0/1]
struct H32UbLayout {
    uint32_t width;
    uint32_t batch_rows;
    uint32_t r1_stride; // floats per row after /8 datablock reduce (32B aligned)
    uint32_t r2_stride; // floats per row after /64 datablock reduce (32B aligned)

    uint64_t a_lo;
    uint64_t a_hi;
    uint64_t red0;
    uint64_t bank0_end;

    uint64_t b_lo;
    uint64_t b_hi;
    uint64_t red1;
    uint64_t bank1_end;

    uint64_t raw0;
    uint64_t raw1;
    uint64_t codes0;
    uint64_t codes1;
    uint64_t stat;
    uint64_t scales0;
    uint64_t scales1;
    uint64_t bank2_end;

    constexpr H32UbLayout(uint32_t w, uint32_t r)
        : width(w),
          batch_rows(r),
          r1_stride(((w / 8u + 7u) / 8u) * 8u),
          r2_stride(((w / 64u + 7u) / 8u) * 8u),
          a_lo(0ULL),
          a_hi(align_up_u64(uint64_t(r) * uint64_t(w) * 2ULL, kUbBgPeriod) + kUbBgBytes),
          red0(align_up_u64(a_hi + uint64_t(r) * uint64_t(w) * 2ULL, kUbBgPeriod)),
          bank0_end(red0 + align_up_u64(uint64_t(r) * uint64_t(r1_stride) * 4ULL, 32ULL)),
          b_lo(kUbBankBytes),
          b_hi(kUbBankBytes + align_up_u64(uint64_t(r) * uint64_t(w) * 2ULL, kUbBgPeriod) +
               kUbBgBytes),
          red1(align_up_u64(b_hi + uint64_t(r) * uint64_t(w) * 2ULL, kUbBgPeriod)),
          bank1_end(red1 + align_up_u64(uint64_t(r) * uint64_t(r1_stride) * 4ULL, 32ULL)),
          raw0(2ULL * kUbBankBytes),
          raw1(raw0 + align_up_u64(uint64_t(r) * uint64_t(w) * 2ULL, 32ULL)),
          codes0(raw1 + align_up_u64(uint64_t(r) * uint64_t(w) * 2ULL, 32ULL)),
          codes1(codes0 + align_up_u64(uint64_t(r) * uint64_t(w), 32ULL)),
          stat(codes1 + align_up_u64(uint64_t(r) * uint64_t(w), 32ULL)),
          scales0(stat + align_up_u64(uint64_t(r) * 32ULL, 32ULL)),
          scales1(scales0 + uint64_t(kScaleBatchRows) * 4ULL),
          bank2_end(scales1 + uint64_t(kScaleBatchRows) * 4ULL) {}

    constexpr bool valid(uint32_t hadamard_size = 32u) const {
        const uint64_t full_fp32 = uint64_t(batch_rows) * uint64_t(width) * 4ULL;
        const bool bank0_ok = bank0_end <= kUbBankBytes && full_fp32 <= red0;
        const bool bank1_ok =
            bank1_end <= 2ULL * kUbBankBytes && (kUbBankBytes + full_fp32) <= red1;
        const bool bank2_ok = bank2_end <= arch2201::kUbBytes;
        const bool bg_ok = (a_lo & (kUbBgPeriod - 1ULL)) == 0ULL &&
                           (a_hi & (kUbBgPeriod - 1ULL)) == kUbBgBytes &&
                           (b_lo & (kUbBgPeriod - 1ULL)) == 0ULL &&
                           (b_hi & (kUbBgPeriod - 1ULL)) == kUbBgBytes;
        const uint32_t panels = batch_rows * (width / kPanelElements);
        const bool panels_ok = (hadamard_size == 128u ? 2u * panels : panels) <= 255u;
        const bool reps_ok = (batch_rows * (width / 2u)) / 64u <= 255u;
        return bank0_ok && bank1_ok && bank2_ok && bg_ok && panels_ok && reps_ok;
    }
};

// Zero-conflict 3-Bank UB layout for Fused PackedClippedSwiGLU + H32 Quant (interleaved=True).
// - Bank 0 [0x00000, 0x10000): gate_lo/A_lo (BG0), gate_hi/A_hi (BG1),
//                              den_lo (BG1!), den_hi (BG0!), red0
//   Notice gate_lo(BG0) / den_lo(BG1) and gate_hi(BG1) / den_hi(BG0) are strictly opposite BGs!
// - Bank 1 [0x10000, 0x20000): up_lo/B_lo (BG0; also Stage-4 contiguous), up_hi/B_hi (BG1),
//                              tmp_lo (BG1!), tmp_hi (BG0!), red1
//   Notice tmp_lo(BG1) * up_lo(BG0) and tmp_hi(BG0) * up_hi(BG1) are strictly opposite BGs!
// - Bank 2 [0x20000, 0x30000): raw_gu[0/1] (2*W*2B), codes[0/1] (W*1B), stat, scales[0/1]
struct SwiGluH32UbLayout {
    uint32_t width;
    uint32_t batch_rows;
    uint32_t r1_stride;
    uint32_t r2_stride;

    uint64_t a_lo;
    uint64_t a_hi;
    uint64_t den_lo;
    uint64_t den_hi;
    uint64_t red0;
    uint64_t bank0_end;

    uint64_t b_lo;
    uint64_t b_hi;
    uint64_t tmp_lo;
    uint64_t tmp_hi;
    uint64_t red1;
    uint64_t bank1_end;

    uint64_t raw0;
    uint64_t raw1;
    uint64_t codes0;
    uint64_t codes1;
    uint64_t stat;
    uint64_t scales0;
    uint64_t scales1;
    uint64_t bank2_end;

    constexpr SwiGluH32UbLayout(uint32_t w, uint32_t r)
        : width(w),
          batch_rows(r),
          r1_stride(((w / 8u + 7u) / 8u) * 8u),
          r2_stride(((w / 64u + 7u) / 8u) * 8u),
          a_lo(0ULL),
          a_hi(align_up_u64(uint64_t(r) * uint64_t(w) * 2ULL, kUbBgPeriod) + kUbBgBytes),
          den_lo(align_up_u64(a_hi + uint64_t(r) * uint64_t(w) * 2ULL, kUbBgPeriod) + kUbBgBytes),
          den_hi(align_up_u64(den_lo + uint64_t(r) * uint64_t(w) * 2ULL, kUbBgPeriod)),
          red0(align_up_u64(den_hi + uint64_t(r) * uint64_t(w) * 2ULL, 32ULL)),
          bank0_end(red0 + align_up_u64(uint64_t(r) * uint64_t(r2_stride) * 4ULL, 32ULL)),
          b_lo(kUbBankBytes),
          b_hi(kUbBankBytes + align_up_u64(uint64_t(r) * uint64_t(w) * 2ULL, kUbBgPeriod) +
               kUbBgBytes),
          tmp_lo(align_up_u64(b_hi + uint64_t(r) * uint64_t(w) * 2ULL, kUbBgPeriod) + kUbBgBytes),
          tmp_hi(align_up_u64(tmp_lo + uint64_t(r) * uint64_t(w) * 2ULL, kUbBgPeriod)),
          red1(align_up_u64(tmp_hi + uint64_t(r) * uint64_t(w) * 2ULL, 32ULL)),
          bank1_end(red1 + align_up_u64(uint64_t(r) * uint64_t(r1_stride) * 4ULL, 32ULL)),
          raw0(2ULL * kUbBankBytes),
          raw1(raw0 + align_up_u64(uint64_t(r) * uint64_t(w) * 4ULL, 32ULL)),
          codes0(raw1 + align_up_u64(uint64_t(r) * uint64_t(w) * 4ULL, 32ULL)),
          codes1(codes0 + align_up_u64(uint64_t(r) * uint64_t(w), 32ULL)),
          stat(codes1 + align_up_u64(uint64_t(r) * uint64_t(w), 32ULL)),
          scales0(stat + align_up_u64(uint64_t(r) * 32ULL, 32ULL)),
          scales1(scales0 + uint64_t(kScaleBatchRows) * 4ULL),
          bank2_end(scales1 + uint64_t(kScaleBatchRows) * 4ULL) {}

    constexpr bool valid(uint32_t hadamard_size = 32u) const {
        const uint64_t full_fp32 = uint64_t(batch_rows) * uint64_t(width) * 4ULL;
        const bool bank0_ok = bank0_end <= kUbBankBytes && full_fp32 <= red0;
        const bool bank1_ok =
            bank1_end <= 2ULL * kUbBankBytes && (kUbBankBytes + full_fp32) <= red1;
        const bool bank2_ok = bank2_end <= arch2201::kUbBytes;
        const bool bg_ok = (a_lo & (kUbBgPeriod - 1ULL)) == 0ULL &&
                           (a_hi & (kUbBgPeriod - 1ULL)) == kUbBgBytes &&
                           (den_lo & (kUbBgPeriod - 1ULL)) == kUbBgBytes &&
                           (den_hi & (kUbBgPeriod - 1ULL)) == 0ULL &&
                           (b_lo & (kUbBgPeriod - 1ULL)) == 0ULL &&
                           (b_hi & (kUbBgPeriod - 1ULL)) == kUbBgBytes &&
                           (tmp_lo & (kUbBgPeriod - 1ULL)) == kUbBgBytes &&
                           (tmp_hi & (kUbBgPeriod - 1ULL)) == 0ULL;
        const uint32_t panels = batch_rows * (width / kPanelElements);
        const bool panels_ok = (hadamard_size == 128u ? 2u * panels : panels) <= 255u;
        const bool reps_ok = (batch_rows * (width / 2u)) / 64u <= 255u;
        return bank0_ok && bank1_ok && bank2_ok && bg_ok && panels_ok && reps_ok;
    }
};
} // namespace h32_quant
