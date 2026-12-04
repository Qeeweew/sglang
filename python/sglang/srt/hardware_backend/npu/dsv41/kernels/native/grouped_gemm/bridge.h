#pragma once
#include <cstdint>
#include <common/arch2201.h>

namespace grouped_gemm {
// Batched AIV->AIC panel bridge: amortizes global FFTS+ CrossCore sync latency
// while keeping each core's ping-pong workspace L2-resident and bank-skewed.
inline constexpr int kBridgeSlots = 2;
inline constexpr int kBridgeCorePadBytes = 16 * int(arch2201::kKiB);
inline constexpr int kBridgeBatchBudgetBytes = 1024 * int(arch2201::kKiB);
inline constexpr int kMaxPow2SyncBatch = 8;

// Largest divisor of `panels` fitting the per-batch L2 budget.
constexpr int tile_sync_batch(int panels, int panel_bytes) {
    for (int b = panels; b >= 2; --b)
        if (panels % b == 0 && b * panel_bytes <= kBridgeBatchBudgetBytes)
            return b;
    return 1;
}

// Largest power of two up to kMaxPow2SyncBatch fitting the per-batch L2 budget.
constexpr int pow2_sync_batch(int panel_bytes) {
    int b = 1;
    while (b * 2 <= kMaxPow2SyncBatch && (b * 2) * panel_bytes <= kBridgeBatchBudgetBytes)
        b *= 2;
    return b;
}

#if defined(__NPU_ARCH__)
#include <kernel_operator.h>
inline constexpr int kBridgeFlagMode = 2;
enum BridgeFlag : uint16_t { kReady0 = 0, kReady1 = 1, kFree0 = 2, kFree1 = 3 };

__aicore__ inline constexpr int log2_pow2(int x) {
    return x == 8 ? 3 : x == 4 ? 2 : x == 2 ? 1 : 0;
}

template <pipe_t Pipe>
__aicore__ inline void bridge_wait_ready(int batch_slot) {
    if (batch_slot == 0) AscendC::CrossCoreWaitFlag<kBridgeFlagMode, Pipe>(kReady0);
    else AscendC::CrossCoreWaitFlag<kBridgeFlagMode, Pipe>(kReady1);
}
template <pipe_t Pipe>
__aicore__ inline void bridge_set_ready(int batch_slot) {
    if (batch_slot == 0) AscendC::CrossCoreSetFlag<kBridgeFlagMode, Pipe>(kReady0);
    else AscendC::CrossCoreSetFlag<kBridgeFlagMode, Pipe>(kReady1);
}
template <pipe_t Pipe>
__aicore__ inline void bridge_wait_free(int batch_slot) {
    if (batch_slot == 0) AscendC::CrossCoreWaitFlag<kBridgeFlagMode, Pipe>(kFree0);
    else AscendC::CrossCoreWaitFlag<kBridgeFlagMode, Pipe>(kFree1);
}
template <pipe_t Pipe>
__aicore__ inline void bridge_set_free(int batch_slot) {
    if (batch_slot == 0) AscendC::CrossCoreSetFlag<kBridgeFlagMode, Pipe>(kFree0);
    else AscendC::CrossCoreSetFlag<kBridgeFlagMode, Pipe>(kFree1);
}
#endif
} // namespace grouped_gemm
