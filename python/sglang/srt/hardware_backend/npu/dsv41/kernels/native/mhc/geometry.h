#pragma once
#include <mhc/params.h>
namespace mhc {
inline constexpr uint32_t kBranches = MHC_BRANCHES, kWidth = MHC_WIDTH;
inline constexpr uint32_t kWorkers = MHC_WORKERS;
inline constexpr uint32_t kColumnTile = MHC_COLUMN_TILE;
inline constexpr uint32_t kColumnTiles = (kWidth + kColumnTile - 1) / kColumnTile;
inline constexpr uint32_t kOutputColumns = MHC_OUTPUT_COLUMNS;
inline constexpr StateParams kStatePlan{0,            kWidth, kBranches, kColumnTile,
                                        kColumnTiles, 0,      kOutputColumns};
inline constexpr float kInverseWidth = 1.0f / kWidth;
} // namespace mhc
