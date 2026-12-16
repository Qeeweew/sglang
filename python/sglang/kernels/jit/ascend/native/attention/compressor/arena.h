#pragma once
#include <kernel_operator.h>
#include <compressor/params.h>

namespace compressor {
// Private address maps. Payload and metadata lifetimes are disjoint; no allocator or hidden events.
template <int Ratio> struct PrepareArena {
    static_assert(Ratio == 1 || Ratio == 2);
    static constexpr uint32_t kBf16Bytes = kWidthCapacityElements * sizeof(uint16_t);
    static constexpr uint32_t kFloatBytes = kWidthCapacityElements * sizeof(float);
    static constexpr uint32_t kRaw = 0;
    static constexpr uint32_t kPacked = kRaw + kBf16Bytes;
    static constexpr uint32_t kFirst = kPacked + kBf16Bytes;
    static constexpr uint32_t kSecond = kFirst + kFloatBytes;
    static constexpr uint32_t kScore0 = kSecond + (Ratio == 2 ? kFloatBytes : 0);
    static constexpr uint32_t kScore1 = kScore0 + kFloatBytes;
    static constexpr uint32_t kWork = kScore1 + kFloatBytes;
    static constexpr uint32_t kWeight = kWork + (Ratio == 2 ? kFloatBytes : 0);
    static constexpr uint32_t kStats = kWeight + kFloatBytes;
    static constexpr uint32_t kRefinement = kStats + kDmaAlignmentBytes;
    static constexpr uint32_t kReciprocal = kRefinement + 2 * kDmaAlignmentBytes;
    static constexpr uint32_t kMetadata = kReciprocal + (Ratio == 2 ? kFloatBytes : 0);
    static constexpr uint32_t kMetadataBytes = 512; // two 32-entry INT64 position spans
    static_assert(kMetadata + kMetadataBytes <= arch2201::kUbBytes);
};

// 3-Bank (64 KiB) conflict-free UB layout with explicit BG0/BG1 parity for fused prepare+RoPE+scatter.
template <int Ratio, int Width> struct PrepareRopeScatterArena {
    static_assert(Ratio == 1 || Ratio == 2);
    static_assert(Width > 0 && Width <= kWidthCapacityElements &&
                  Width % kWidthAlignmentElements == 0);
    static constexpr uint32_t kMetaChunk = 32; // 32 * 8B = 256B per metadata span
    static constexpr uint32_t kBg = arch2201::kUbBankGroupBytes;       // 256 B
    static constexpr uint32_t kBgPair = 2 * arch2201::kUbBankGroupBytes; // 512 B
    static constexpr uint32_t kBf16Span =
        ((uint32_t(Width) * sizeof(uint16_t) + kBgPair - 1) / kBgPair) * kBgPair;
    static constexpr uint32_t kFloatSpan =
        ((uint32_t(Width) * sizeof(float) + kBgPair - 1) / kBgPair) * kBgPair;

    // Bank 0 [0x00000, 0x10000): raw (C1), packed (pre-RoPE latent), zero_bf16, first (BG0), weight (BG1)
    static constexpr uint32_t kRaw = 0;
    static constexpr uint32_t kPacked = kRaw + (Ratio == 1 ? kBf16Span : 0);
    static constexpr uint32_t kZeroBf16 = kPacked + kBf16Span;
    static constexpr uint32_t kFirst = kZeroBf16 + kBf16Span;
    static constexpr uint32_t kWeight = kFirst + kFloatSpan + kBg;
    static constexpr uint32_t kBank0End = kWeight + kFloatSpan;
    static_assert(kBank0End <= arch2201::kUbBankBytes);
    static_assert((kFirst & (kBgPair - 1)) == 0);
    static_assert((kWeight & (kBgPair - 1)) == kBg);

    // Bank 1 [0x10000, 0x20000): score0 (BG0), second (C2, BG1), reciprocal (C2, BG0),
    //                            packed_rot (BG0), rope_tail (BG0)
    static constexpr uint32_t kBank1Base = arch2201::kUbBankBytes;
    static constexpr uint32_t kScore0 = kBank1Base;
    static constexpr uint32_t kSecond = kScore0 + kFloatSpan + kBg;
    static constexpr uint32_t kReciprocal = kSecond + (Ratio == 2 ? kFloatSpan + kBg : kBg);
    static constexpr uint32_t kPackedRot = kReciprocal + (Ratio == 2 ? kFloatSpan : 0);
    static constexpr uint32_t kRopeTail = kPackedRot + kBgPair;
    static constexpr uint32_t kBank1End = kRopeTail + kBgPair;
    static_assert(kBank1End <= 2 * arch2201::kUbBankBytes);
    static_assert((kScore0 & (kBgPair - 1)) == 0);
    static_assert((kSecond & (kBgPair - 1)) == kBg);
    static_assert((kReciprocal & (kBgPair - 1)) == 0);
    static_assert((kRopeTail & (kBgPair - 1)) == 0);

    // Bank 2 [0x20000, arch2201::kUbBytes): score1 (BG1), work (BG0), stats, RoPE tables/scratch,
    //                                       chunked full_slots + metadata buffers
    static constexpr uint32_t kBank2Base = 2 * arch2201::kUbBankBytes;
    static constexpr uint32_t kScore1 = kBank2Base + kBg;
    static constexpr uint32_t kWork = kScore1 + kFloatSpan + kBg;
    static constexpr uint32_t kStats = kWork + kFloatSpan;
    static constexpr uint32_t kRopeRaw = kStats + kBgPair;
    static constexpr uint32_t kRopeCos = kRopeRaw + kBgPair;
    static constexpr uint32_t kRopeSin = kRopeCos + kBgPair;
    static constexpr uint32_t kRopeSwapped = kRopeSin + kBgPair + kBg;
    static constexpr uint32_t kRopeSigns = kRopeSwapped + kBg;
    static constexpr uint32_t kRopeOffsets = kRopeSigns + kBgPair;
    static constexpr uint32_t kFullSlotsUb = kRopeOffsets + kBgPair;
    static constexpr uint32_t kMetadata = kFullSlotsUb + kMetaChunk * sizeof(int64_t);
    static constexpr uint32_t kMetadataBytes = 3 * kMetaChunk * sizeof(int64_t);
    static_assert(kMetadata + kMetadataBytes <= arch2201::kUbBytes);
    static_assert((kScore1 & (kBgPair - 1)) == kBg);
    static_assert((kWork & (kBgPair - 1)) == 0);
    static_assert((kRopeCos & (kBgPair - 1)) == 0);
    static_assert((kRopeSin & (kBgPair - 1)) == 0);
    static_assert((kRopeSwapped & (kBgPair - 1)) == kBg);
    static_assert((kRopeSigns & (kBgPair - 1)) == 0);
};

} // namespace compressor
