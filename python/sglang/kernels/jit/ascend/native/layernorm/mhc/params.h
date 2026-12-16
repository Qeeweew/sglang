#pragma once
#include <common/arch2201.h>
#include <cstdint>

namespace mhc {
#if defined(__NPU_ARCH__)
#define MHC_API __aicore__
#else
#define MHC_API
#endif
// Storage capacities follow one 32-byte FP32 block, one 256-byte Vector
// repeat and the arch2201 matrix fractal. None is a model/request dimension.
inline constexpr uint32_t kDataBlockBytes = 32;
inline constexpr uint32_t kVectorRepeatBytes = 256;
inline constexpr uint32_t kFp32Bytes = sizeof(float);
inline constexpr uint32_t kBf16Bytes = sizeof(uint16_t); // BF16 wire storage is sixteen bits.
inline constexpr uint32_t kIndexBytes = sizeof(uint32_t);
inline constexpr uint32_t kRepeatBlocks = kVectorRepeatBytes / kDataBlockBytes;
inline constexpr uint32_t kBlockFloats = kDataBlockBytes / sizeof(float);
inline constexpr uint32_t kRepeatFloats = kVectorRepeatBytes / sizeof(float);
inline constexpr uint32_t kMatrixRows = 16;
inline constexpr uint32_t kMmadK = kRepeatFloats;
inline constexpr uint32_t kSlots = 2;
inline constexpr uint32_t kBranchCapacity = kBlockFloats;
// Two r64 panels are the normalization reduction contract; independent
// runtime column tiling may use more panels when resident storage requires it.
inline constexpr uint32_t kSinkhornIterations = 20;
inline constexpr uint32_t kHiddenWidthAlignment = 2 * kRepeatFloats;
inline constexpr uint32_t kHiddenWidthCapacity = 2 * kRepeatFloats * kRepeatFloats;
inline constexpr uint32_t kBankPhaseBytes = kDataBlockBytes;
MHC_API inline constexpr uint32_t round_up(uint32_t v, uint32_t a) {
    return (v + a - 1) / a * a;
}
MHC_API inline constexpr uint32_t round_down(uint32_t v, uint32_t a) {
    return v / a * a;
}
struct StateParams {
    uint64_t rows;
    uint32_t width, branches, column_tile, column_tiles, column, output_columns;
};
// Whole-row collapse/normalization, with a runtime column tile when full-row
// activation storage does not fit. BF16 collapsed state and FP32 norm weight
// remain resident while activations are tiled.
struct CombineLayout {
    uint32_t raw, streams, total, work, rounded, weight, scratch, stat, bytes;
    MHC_API constexpr CombineLayout(uint32_t b, uint32_t h, uint32_t t)
        : raw(0), streams(b * t * kBf16Bytes),
          total(streams + (b * t > h / 2 ? b * t : h / 2) * kFp32Bytes),
          work(total + (t > h / 2 ? t : h / 2) * kFp32Bytes + kBankPhaseBytes),
          rounded(work + (t > h / 2 ? t : h / 2) * kFp32Bytes + kBankPhaseBytes),
          weight(rounded + h * kBf16Bytes), scratch(weight + h * kFp32Bytes + kBankPhaseBytes),
          stat(scratch + 2 * kRepeatFloats * kFp32Bytes),
          bytes(stat + 2 * kRepeatFloats * kFp32Bytes) {}
};
struct PostLayout {
    uint32_t raw, rawx, packed, streams, value, total, work;
    uint32_t coefficients, post, bytes;
    MHC_API constexpr PostLayout(uint32_t b, uint32_t t)
        : raw(0), rawx(b * t * kBf16Bytes), packed(rawx + t * kBf16Bytes),
          streams(packed + t * kBf16Bytes), value(streams + b * t * kFp32Bytes),
          total(value + t * kFp32Bytes + kBankPhaseBytes),
          work(total + t * kFp32Bytes + kBankPhaseBytes),
          coefficients(work + t * kFp32Bytes + kBankPhaseBytes),
          post(coefficients + round_up(b * b, kBlockFloats) * kFp32Bytes),
          bytes(post + kDataBlockBytes) {}
};
struct MeanLayout {
    uint32_t raw, packed, total, value, bytes;
    MHC_API constexpr MeanLayout(uint32_t b, uint32_t t, uint32_t slots = kSlots)
        : raw(0), packed(slots * b * t * kBf16Bytes), total(packed + slots * t * kBf16Bytes),
          value(total + t * kFp32Bytes + kBankPhaseBytes), bytes(value + t * kFp32Bytes) {}
};
#if !defined(__NPU_ARCH__)
inline uint32_t mean_tile(uint32_t b, uint32_t h) {
    // One equal column panel per raw slot balances the two-slot pipeline;
    // actual branches/width may require a smaller resource-valid extent.
    uint32_t t = round_up((h + kSlots - 1) / kSlots, kRepeatFloats);
    while (MeanLayout(b, t).bytes > arch2201::kUbBytes)
        t -= kRepeatFloats;
    return t;
}
inline uint32_t combine_tile(uint32_t b, uint32_t h) {
    uint32_t t = h;
    while (CombineLayout(b, h, t).bytes > arch2201::kUbBytes)
        t -= kRepeatFloats;
    return t;
}
inline uint32_t post_tile(uint64_t rows, uint32_t b, uint32_t h, uint32_t cores) {
    uint32_t t = h;
    while (PostLayout(b, t).bytes > arch2201::kUbBytes)
        t -= kRepeatFloats;
    // Tiny rows expose one column partition per independent destination
    // stream; larger row batches amortize coefficient loads across columns.
    uint32_t desired = rows <= kSlots ? cores / b : (cores + rows - 1) / rows;
    if (!desired)
        desired = 1;
    if (rows > kSlots && desired > b)
        desired = b;
    const uint32_t parallel = round_up((h + desired - 1) / desired, kRepeatFloats);
    if (parallel < t)
        t = parallel;
    return t;
}
#endif
#undef MHC_API
} // namespace mhc
