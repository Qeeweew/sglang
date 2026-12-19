#pragma once

#include <mhc/mega_common.h>

namespace mhc::resident {
// Each AIC owns one [24, 1024] FP32 fn slice. The two AIVs feed 32 rows
// per panel and each finish up to one vector repeat of output rows.
inline constexpr uint32_t kSlice = kMegaTileH;
inline constexpr uint32_t kGroups = kMegaInputWidth / kSlice;
inline constexpr uint32_t kLanes = 2;
inline constexpr uint32_t kWorkers = kGroups * kLanes;
inline constexpr uint32_t kPanelRows = 2 * kMatrixRows;
inline constexpr uint32_t kWindowRows = kWorkers * kRepeatFloats;
inline constexpr uint32_t kRingSlots = 4;

// GM layout in FP32 elements: skew each group's ring by one cache line,
// then store packed [group, padded_rows, 24] dots and [group, padded_rows] norms.
inline constexpr uint32_t kRingFloats =
    kRingSlots * kPanelRows * kSlice + kMegaWsAlign / kFp32Bytes;
inline constexpr uint32_t kDots = kGroups * kRingFloats;
static_assert(kGroups == 20 && kGroups * kSlice == kMegaInputWidth);
static_assert(kWindowRows % kPanelRows == 0);

#if !defined(__NPU_ARCH__)
inline bool enabled(const MegaParams &p) {
    // Keep short requests on the smaller 16-row panels. Require the full
    // fixed split-K grid, including both AIVs for every AIC.
    return p.rows > kPanelRows && p.cube_cores == kGroups && p.vector_cores == kWorkers;
}
inline uint64_t workspace_bytes(const MegaParams &p) {
    if (!enabled(p))
        return mega_workspace_bytes(p);
    const uint64_t pitch =
        p.rows >= kWindowRows ? kWindowRows : mega_align_up(p.rows, kRepeatFloats);
    return (kDots + kGroups * pitch * (kMegaProjCols + 1)) * kFp32Bytes;
}
#endif
} // namespace mhc::resident
