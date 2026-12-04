#pragma once
#include <cstdint>

namespace qwen4_common {

constexpr uint32_t kUbBytes = 196352;
constexpr uint32_t kUbBankBytes = 65536;
constexpr uint32_t kDmaBlockBytes = 32;
constexpr uint32_t kVecBlockBytes = 256;
constexpr uint32_t kFp32VecElems = 64;
constexpr uint32_t kFp16VecElems = 128;
constexpr uint32_t kRepeatBlocks = 8;
constexpr uint32_t kFractalElems = 256;
constexpr uint32_t kL1Bytes = 524288;
constexpr uint32_t kL0ABytes = 65536;
constexpr uint32_t kL0BBytes = 65536;
constexpr uint32_t kL0CBytes = 131072;

constexpr uint32_t align_up(uint32_t n, uint32_t a) { return ((n + a - 1u) / a) * a; }

// Keep per-core workspace stride an odd multiple of 16 KiB to avoid L2 slice aliasing.
constexpr uint32_t odd_16k_stride(uint32_t bytes) {
    const uint32_t k16 = 16384u;
    const uint32_t a = align_up(bytes, k16);
    return ((a / k16) & 1u) ? a : (a + k16);
}

constexpr bool in_bank(uint32_t offset, uint32_t bytes, uint32_t bank) {
    const uint32_t lo = bank * kUbBankBytes;
    const uint32_t hi = (bank == 2u) ? kUbBytes : ((bank + 1u) * kUbBankBytes);
    return (offset >= lo) && (offset + bytes <= hi);
}

constexpr bool is_bg(uint32_t offset, uint32_t bg) { return ((offset & 511u) == (bg * 256u)); }

} // namespace qwen4_common
