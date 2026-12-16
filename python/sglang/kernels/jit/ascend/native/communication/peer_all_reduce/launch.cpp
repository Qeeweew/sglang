#include "launch.h"
#include "layout.h"
#include "jit.h"
#include "actual_entry.h"
#include "torch.h"

namespace {
template <class... Args>
void launch_peer_workers(native_jit::Kernel &kernel, void *stream, uint32_t workers,
                         const Args &...args) {
    kernel.launch_persistent<native_jit::BlockSchedule::Batch>(stream, workers, args...);
}

native_jit::Kernel &group_gather_entry() {
    static thread_local native_jit::Kernel kernel(
        "peer_group_gather", "peer_all_reduce/group_gather.asc", {"--cce-auto-sync=off"},
        peer_all_reduce::kWorkers);
    return kernel;
}

native_jit::Kernel &moe_entry(bool finalize, bool bf16 = false) {
    static thread_local native_jit::ActualEntries<2> entries;
    return entries.get({finalize, bf16}, [&] {
        constexpr uint32_t workers = peer_all_reduce::kMoeReturnWorkers;
        std::vector<std::string> flags{"--cce-auto-sync=off"};
        if (bf16) flags.emplace_back("-DPEER_ROUTED_BF16=1");
        flags.emplace_back("-DPEER_MOE_WORKERS=" + std::to_string(workers));
        flags.emplace_back(std::string("-DPEER_FINALIZE=") + (finalize ? "1" : "0"));
        return std::make_unique<native_jit::Kernel>(finalize ? "peer_moe_finalize_return"
                                                             : "peer_moe_return",
                                                    "peer_all_reduce/moe.asc", flags,
                                                    workers);
    });
}
} // namespace

void prepare_peer_group_gather() {
    group_gather_entry().prepare();
}

void launch_peer_group_gather(void *stream, void *in_a, void *in_b, void *out_a, void *out_b,
                              void *local, void *peer, uint32_t rank, uint32_t outer,
                              uint32_t local_rows, uint32_t valid_rows, uint32_t row_bytes_a,
                              uint32_t row_bytes_b, bool skip_own_output) {
    launch_peer_workers(group_gather_entry(), stream, peer_all_reduce::kWorkers, in_a, in_b, out_a,
                        out_b, local, peer, rank, outer, local_rows, valid_rows, row_bytes_a,
                        row_bytes_b, uint32_t(skip_own_output));
}

void prepare_peer_moe() {
    moe_entry(false).prepare();
    moe_entry(true).prepare();
    moe_entry(true, true).prepare();
}

void launch_peer_moe(void *stream, void *input, void *inverse, void *ids, void *weights,
                     void *shared, void *output, void *local, void *table, uint32_t rank,
                     uint32_t rows, uint32_t topk, bool finalize, bool routed_bf16) {
    launch_peer_workers(moe_entry(finalize, routed_bf16), stream,
                        peer_all_reduce::kMoeReturnWorkers, input, inverse, ids, weights, shared,
                        output, local, table, rank, rows, topk);
}

TORCH_LIBRARY_FRAGMENT(sglang_ascend, m) {
    m.def("precompile_peer_all_reduce() -> ()", [] {
        prepare_peer_group_gather();
        prepare_peer_moe();
    });
}
