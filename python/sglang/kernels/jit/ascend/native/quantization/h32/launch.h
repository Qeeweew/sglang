#pragma once
#include <cstdint>

namespace h32_quant {
inline constexpr uint32_t kPanelElements = 256;
inline constexpr uint32_t kMinWidthAlign = 64;
inline constexpr uint32_t kMaxWidth = 8192;
inline constexpr uint32_t kMaxSwiGluWidth = 5120;

constexpr uint32_t padded_width(uint32_t width) {
    return ((width + kPanelElements - 1u) / kPanelElements) * kPanelElements;
}
constexpr bool valid_hadamard(int64_t hadamard_size) {
    return hadamard_size == 32 || hadamard_size == 128;
}
constexpr bool valid_width(int64_t width, bool interleaved = false, int64_t hadamard_size = 32) {
    if (!valid_hadamard(hadamard_size))
        return false;
    if (width < kMinWidthAlign || width > kMaxWidth || width % kMinWidthAlign != 0)
        return false;
    if (hadamard_size == 128 && width % 128 != 0)
        return false;
    if (interleaved && width % kPanelElements != 0)
        return false;
    return padded_width(uint32_t(width)) <= kMaxWidth;
}
constexpr bool valid_swiglu_width(int64_t width, bool interleaved = true,
                                  int64_t hadamard_size = 32) {
    if (!valid_hadamard(hadamard_size))
        return false;
    if (width < kMinWidthAlign || width > kMaxSwiGluWidth || width % kMinWidthAlign != 0)
        return false;
    if (hadamard_size == 128 && width % 128 != 0)
        return false;
    if (interleaved && width % kPanelElements != 0)
        return false;
    return padded_width(uint32_t(width)) <= kMaxSwiGluWidth;
}
constexpr bool is_clipped_limit(double limit) {
    return limit > 0.0 && limit < 1e9;
}
void launch(void *stream, uint32_t workers, uint32_t width, bool bf16, bool interleaved,
            uint8_t *input, uint8_t *codes, uint8_t *scales, uint8_t *count, int64_t rows,
            uint32_t hadamard_size = 32);
void launch_swiglu(void *stream, uint32_t workers, uint32_t width, bool bf16, bool interleaved,
                   uint8_t *gate_up, uint8_t *codes, uint8_t *scales, uint8_t *count,
                   float limit, int64_t rows, uint32_t hadamard_size = 32);
} // namespace h32_quant
