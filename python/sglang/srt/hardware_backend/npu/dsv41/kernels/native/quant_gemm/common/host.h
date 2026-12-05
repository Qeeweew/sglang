#pragma once
#include <common/grouped_metadata.h>
#include <common/torch.h>
#include <string>
#include <unordered_map>

namespace grouped_gemm {
inline int64_t mixed_cores(int64_t device) {
    thread_local std::unordered_map<int64_t, int64_t> validated;
    if (const auto found = validated.find(device); found != validated.end())
        return found->second;
    c10_npu::NPUGuard guard(at::Device(c10::DeviceType::PrivateUse1, device));
    const auto cores = native_host::core_count(device, true);
    const char *soc = aclrtGetSocName();
    TORCH_CHECK(soc && std::string(soc).find("Ascend910B") == 0 &&
                    native_host::core_count(device) == 2 * cores,
                "grouped GEMM requires Ascend 910B mixed cores");
    return validated.emplace(device, cores).first->second;
}

inline void check_routing(const at::Tensor &routing, int64_t experts, const at::Device &device) {
    native_host::check(routing, at::kInt, device);
    TORCH_CHECK_VALUE(routing.dim() == 1 &&
                          routing.numel() >= grouped_metadata::kWords * (1 + experts),
                      "compact metadata capacity must cover all experts");
}
} // namespace grouped_gemm
