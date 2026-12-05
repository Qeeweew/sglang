#pragma once
#include <cstdint>
#include <common/arch2201.h>
#include <quant_gemm/common/bridge.h>
#include <quant_gemm/common/w8a16_storage.h>

namespace w8a16_grouped {
inline constexpr int kDecodeBatchBudgetBytes = 512 * int(arch2201::kKiB);

struct Arguments {
    void *stream;
    uintptr_t activation, weight, scales, routing, output, workspace, bypass_alias;
    int k, n, experts, bm, bn, bk, workers;
    bool bf16, output_bf16;
};

constexpr int decode_sync_batch(int panel_bytes) {
    int b = 1;
    while (b * 2 <= grouped_gemm::kMaxPow2SyncBatch &&
           (b * 2) * panel_bytes <= kDecodeBatchBudgetBytes)
        b *= 2;
    return b;
}

constexpr int sync_batch(int bm, int panel_bytes) {
    return bm == 16 ? decode_sync_batch(panel_bytes) : 2;
}

constexpr int workspace_slots(int bm, int panel_bytes) {
    return w8a16::kSlots * sync_batch(bm, panel_bytes);
}

constexpr int kWorkspaceCorePadElements = grouped_gemm::kBridgeCorePadBytes / 2;

constexpr int64_t workspace_core_elements(int bm, int bn, int bk) {
    const int64_t panel_elems = int64_t(bk) * bn;
    return int64_t(workspace_slots(bm, int(panel_elems * 2))) * panel_elems +
           kWorkspaceCorePadElements;
}

constexpr int64_t workspace_elements(int workers, int bm, int bn, int bk) {
    return int64_t(workers) * workspace_core_elements(bm, bn, bk);
}

constexpr bool valid_tile(int64_t k, int64_t n, int64_t bm, int64_t bn, int64_t bk, bool bf16) {
    return k > 0 && k <= UINT16_MAX && k % w8a16::kGroup == 0 &&
           n > 0 && n <= INT32_MAX && n % 64 == 0 &&
           (bm == 16 || bm == 32 || bm == 64 || bm == 128 || bm == 256) &&
           (bn == 64 || bn == 128 || bn == 256) && n % bn == 0 &&
           (bk == 256 || bk == 512) && k % bk == 0 &&
           w8a16::Storage(int(bm), int(bn), int(bk), bf16).fits();
}
} // namespace w8a16_grouped
