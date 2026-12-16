#include "launch.h"
#include <algorithm>
#include <cmath>
#include <common/jit.h>
#include <common/l2_bypass.h>
#include <common/torch.h>
#include <common/workspace.h>
#include <quant_gemm/common/host.h>
#include <torch_npu/csrc/core/npu/NPUGraphsUtils.h>

namespace quant_gemm {
namespace {
using namespace native_host;

// ---------------- W8A16 Dense GEMM + Weight Quantizer (BF16/FP16) ----------------
namespace dense {
void quantize_weight(const at::Tensor &weight, const at::Tensor &out, const at::Tensor &scales) {
    TORCH_CHECK_VALUE(weight.dim() == 2, "weight quantization requires [N,K]");
    auto rows = weight.size(0), k = weight.size(1);
    TORCH_CHECK_VALUE(rows > 0 && k > 0 && k <= INT32_MAX && k % w8a16::kGroup == 0,
                      "weight quantization requires positive N and K256 alignment");
    auto device = weight.device();
    TORCH_CHECK_VALUE(weight.scalar_type() == at::kBFloat16 || weight.scalar_type() == at::kHalf,
                      "weight quantization requires BF16 or FP16 input");
    const bool fp16 = weight.scalar_type() == at::kHalf;
    check(weight, weight.scalar_type(), device);
    check(out, at::kChar, device, {rows, k});
    check(scales, at::kHalf, device, {k / w8a16::kGroup, rows});
    disjoint({out, scales}, {weight});
    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    for (const auto &tensor : {weight, out, scales})
        record(tensor, stream);
    w8a16::QuantizeSources sources{uintptr_t(ptr(weight)), uintptr_t(ptr(out)),
                                   uintptr_t(ptr(scales)), rows};
    w8a16_quantize_launch(stream.stream(), sources, int(k), core_count(device.index()), fp16);
}

struct Problem {
    int64_t rows, k, n, batches;
    bool bf16;
};

struct TilePlan {
    int64_t bm, bn, bk;
};

Problem check_inputs(const at::Tensor &x, const at::Tensor &w, const at::Tensor &s) {
    TORCH_CHECK_VALUE(x.dim() == 2 || x.dim() == 3, "W8A16 input requires [M,K] or [M,B,K]");
    const auto m = x.size(0), k = x.size(-1), batches = x.dim() == 3 ? x.size(1) : 1;
    TORCH_CHECK_VALUE(w.dim() == 3 && w.size(2) == w8a16::kC0 && batches > 0 &&
                          w.size(0) % batches == 0,
                      "W8A16 repacked weights require [B*N/16,K,16]");
    const auto n = w.size(0) / batches * w8a16::kC0;
    TORCH_CHECK_VALUE(k > 0 && k <= UINT16_MAX && k % w8a16::kGroup == 0 &&
                          n > 0 && n <= INT32_MAX && n % 128 == 0 &&
                          batches * k <= UINT16_MAX && uint64_t(batches) * n <= UINT32_MAX / 2,
                      "W8A16 requires G256 K, N128, uint16 ND2NZ input stride and uint32 output byte stride");
    auto device = x.device();
    TORCH_CHECK_VALUE(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf,
                      "W8A16 requires BF16/FP16 activation and output");
    check(x, x.scalar_type(), device);
    check(w, at::kChar, device, {batches * n / w8a16::kC0, k, w8a16::kC0});
    check(s, at::kHalf, device, {batches * n / w8a16::kC0, k / w8a16::kGroup, w8a16::kC0});
    return {m, k, n, batches, x.scalar_type() == at::kBFloat16};
}

TilePlan select_plan(const Problem &problem, int64_t workers, std::optional<int64_t> block_m,
                     std::optional<int64_t> block_n, std::optional<int64_t> block_k) {
    const auto [rows, k, n, batches, bf16] = problem;
    const int64_t default_m = rows <= 16 ? 16 : rows <= 64 ? 64 : 256;
    if (!block_m && !block_n && !block_k && rows > 0 && rows <= 256) {
        const auto bm = rows > 64 && rows <= 128 ? 128 : default_m;
        constexpr int64_t panel_issue_cost = 128 * 256;
        TilePlan best{bm, 64, 256};
        int64_t best_cost = INT64_MAX;
        for (int64_t bn : {256, 128, 64}) {
            for (int64_t bk : {512, 256}) {
                if (n % bn || k % bk || !w8a16::Storage(bm, bn, bk, bf16).fits())
                    continue;
                const auto jobs = batches * (n / bn);
                const auto waves = (jobs + workers - 1) / workers;
                const auto cost = waves * (k / bk) * (bn * bk + panel_issue_cost);
                if (cost < best_cost) {
                    best = {bm, bn, bk};
                    best_cost = cost;
                }
            }
        }
        return best;
    }

    const auto bm = block_m.value_or(default_m), bk = block_k.value_or(256);
    if (block_n)
        return {bm, *block_n, bk};
    TORCH_CHECK_VALUE(bm > 0, "invalid W8A16 tile plan");
    const auto row_tiles = std::max<int64_t>(1, rows / bm + (rows % bm != 0));
    for (int64_t bn : {256, 128}) {
        if ((bn < 256 || (bm <= 128 && bk <= 256)) && n % bn == 0 &&
            row_tiles * batches * (n / bn) >= workers)
            return {bm, bn, bk};
    }
    return {bm, 64, bk};
}

void check_plan(const Problem &problem, const TilePlan &plan) {
    const auto [bm, bn, bk] = plan;
    TORCH_CHECK_VALUE((bm == 16 || bm == 32 || bm == 64 || bm == 128 || bm == 256) &&
                          (bn == 64 || bn == 128 || bn == 256) && problem.n % bn == 0 &&
                          (bk == 128 || bk == 256 || bk == 512) && problem.k % bk == 0,
                      "invalid W8A16 tile plan");
    TORCH_CHECK_VALUE(w8a16::Storage(bm, bn, bk, problem.bf16).fits(),
                      "W8A16 tile exceeds arch2201 resource budget");
}

int64_t worker_count(const at::Device &device) {
    const auto workers = core_count(device.index(), true);
    TORCH_CHECK_VALUE(core_count(device.index()) == w8a16::kVectorActors * workers,
                      "W8A16 requires two AIV per AIC");
    return workers;
}

void launch_gemm(const at::Tensor &x, const at::Tensor &w, const at::Tensor &s,
                 const at::Tensor &out, const std::optional<at::Tensor> &workspace,
                 const Problem &problem, const TilePlan &plan, int64_t workers) {
    const auto [m, k, n, batches, bf16] = problem;
    const auto [bm, bn, bk] = plan;
    const auto device = x.device();
    TORCH_CHECK_VALUE(out.scalar_type() == x.scalar_type() || out.scalar_type() == at::kBFloat16,
                      "W8A16 output must match the activation or be BF16");
    check(out, out.scalar_type(), device);
    TORCH_CHECK_VALUE(out.sizes() == (x.dim() == 3 ? at::IntArrayRef({m, batches, n})
                                                   : at::IntArrayRef({m, n})),
                      "W8A16 output shape differs");
    for (const auto &tensor : {x, w, s, out})
        TORCH_CHECK_VALUE(uintptr_t(ptr(tensor)) % (w8a16::kC0 * sizeof(at::Half)) == 0,
                          "W8A16 GM pointers require 32-byte alignment");
    const auto active = std::min(workers, w8a16::jobs(m, n, batches, bm, bn));
    const auto count = active * w8a16::kSlots * bn * bk;
    if (workspace) {
        check(*workspace, x.scalar_type(), device);
        TORCH_CHECK_VALUE(workspace->numel() >= count, "W8A16 workspace is too small");
        TORCH_CHECK_VALUE(uintptr_t(ptr(workspace)) % (w8a16::kC0 * sizeof(at::Half)) == 0,
                          "W8A16 workspace requires 32-byte alignment");
    }
    disjoint({out, workspace}, {x, w, s});
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    const auto acl_stream = stream.stream();
    const LaunchWorkspace scratch(workspace, count * x.element_size(), acl_stream);
    for (const auto &t : {x, w, s, out})
        record(t, stream);
    track(workspace, stream);
    const auto alias = l2_bypass_alias(device.index());
    const uint64_t weight_alias = (m > 0 && m <= bm) ? alias : 0;
    const uint64_t output_bytes = uint64_t(m) * uint64_t(batches) * uint64_t(n) * out.element_size();
    const uint64_t output_alias = output_bytes >= arch2201::kOutputBypassBytes ? alias : 0;
    w8a16::Arguments a{uintptr_t(ptr(x)), uintptr_t(ptr(w)) + weight_alias, uintptr_t(ptr(s)),
                       uintptr_t(ptr(out)) + output_alias, uintptr_t(scratch.data()), m,
                       int(k), int(n), int(batches), int(bm), int(bn), int(bk), int(workers), bf16,
                       out.scalar_type() == at::kBFloat16, workspace ? workspace->numel() : count};
    w8a16_dense_launch(acl_stream, a);
}

void gemm(const at::Tensor &x, const at::Tensor &w, const at::Tensor &s,
          const at::Tensor &out, const std::optional<at::Tensor> &workspace,
          int64_t bm, int64_t bn, int64_t bk) {
    const auto problem = check_inputs(x, w, s);
    const TilePlan plan{bm, bn, bk};
    check_plan(problem, plan);
    c10_npu::NPUGuard guard(x.device());
    launch_gemm(x, w, s, out, workspace, problem, plan, worker_count(x.device()));
}

std::tuple<at::Tensor, int64_t, int64_t, int64_t>
prepare_gemm(const at::Tensor &x, const at::Tensor &w, const at::Tensor &s,
             const std::optional<at::Tensor> &out, const std::optional<at::Tensor> &workspace,
             std::optional<int64_t> block_m, std::optional<int64_t> block_n,
             std::optional<int64_t> block_k) {
    const auto problem = check_inputs(x, w, s);
    c10_npu::NPUGuard guard(x.device());
    TORCH_CHECK(c10_npu::currentStreamCaptureStatusMayInitCtx() == c10_npu::CaptureStatus::None,
                "bind W8A16 and warm up before Graph capture");
    const auto workers = worker_count(x.device());
    const auto plan = select_plan(problem, workers, block_m, block_n, block_k);
    check_plan(problem, plan);
    auto output_shape = x.sizes().vec();
    output_shape.back() = problem.n;
    auto output = out ? *out : at::empty(output_shape, x.options());
    native_jit::PrepareOnlyScope prepare;
    launch_gemm(x, w, s, output, workspace, problem, plan, workers);
    return {output, plan.bm, plan.bn, plan.bk};
}
} // namespace dense

// ---------------- W8A16 G256 Quant Grouped GEMM (BF16/FP16) ----------------
namespace w8a16_gmm {
struct Problem {
    int64_t rows, k, n, experts;
    bool bf16;
};

struct TilePlan {
    int64_t bm, bn, bk;
};

Problem check_inputs(const at::Tensor &x, const at::Tensor &w, const at::Tensor &s,
                     const at::Tensor &routing) {
    TORCH_CHECK_VALUE(x.dim() == 2 && w.dim() == 4 && s.dim() == 4,
                      "W8A16 grouped GEMM requires x[M,K], w[E,N/16,K,16], s[E,N/16,K/256,16]");
    const auto rows = x.size(0), k = x.size(1), experts = w.size(0);
    TORCH_CHECK_VALUE(experts > 0 && experts <= INT32_MAX && w.size(3) == w8a16::kC0 &&
                          k > 0 && k <= UINT16_MAX && k % w8a16::kGroup == 0,
                      "invalid W8A16 grouped GEMM shape/alignment");
    const auto n = w.size(1) * w8a16::kC0;
    TORCH_CHECK_VALUE(n > 0 && n <= INT32_MAX && n % 64 == 0,
                      "W8A16 grouped GEMM requires N aligned to 64");
    const auto device = x.device();
    TORCH_CHECK_VALUE(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf,
                      "W8A16 grouped GEMM requires BF16 or FP16 activations");
    check(x, x.scalar_type(), device, {rows, k});
    check(w, at::kChar, device, {experts, n / w8a16::kC0, k, w8a16::kC0});
    check(s, at::kHalf, device, {experts, n / w8a16::kC0, k / w8a16::kGroup, w8a16::kC0});
    grouped_gemm::check_routing(routing, experts, device);
    return {rows, k, n, experts, x.scalar_type() == at::kBFloat16};
}

TilePlan select_plan(int64_t k, int64_t n, int64_t experts, int64_t rows, double mean,
                     int64_t bound, int64_t workers, bool bf16) {
    TORCH_CHECK_VALUE(k > 0 && k <= UINT16_MAX && k % w8a16::kGroup == 0 &&
                          n > 0 && n <= INT32_MAX && n % 64 == 0 && experts > 0 && workers > 0 &&
                          std::isfinite(mean) && mean >= 0 && bound >= 0,
                      "invalid W8A16 grouped select_plan arguments");
    const double eff_mean = std::min(mean, double(bound));
    // Tier 4: Very deep prefill (mean >= 384). Choose between (256,128,256) and (128,256,256)
    // by balancing activation reload cost (cheap when total activations fit in 192 MiB L2)
    // against INT8 weight dequant + L2 bridge traffic. At mean ~256 (8K chunks) with skewed
    // real-world routing, (128,256,256) has half the N-tile FIXPIPE count and lower tail waste.
    if (eff_mean >= 384.0) {
        const bool ok256 = w8a16_grouped::valid_tile(k, n, 256, 128, 256, bf16);
        const bool ok128 = w8a16_grouped::valid_tile(k, n, 128, 256, 256, bf16);
        if (ok256 && ok128) {
            constexpr int64_t kL2ActBudgetBytes = 96 * 1024 * 1024;
            const double a_weight =
                (int64_t(rows) * k * 2 <= kL2ActBudgetBytes) ? 0.25 : 1.0;
            auto prefill_cost = [&](int64_t bm, int64_t bn) {
                const double a_reloads = double(n / bn);
                const double b_reloads = std::ceil(eff_mean / double(bm));
                const double a_traffic = a_weight * a_reloads * (eff_mean * double(k) * 2.0);
                const double b_traffic = 1.5 * b_reloads * (double(k) * double(n));
                const double fix_cost =
                    (k <= 256 ? 0.5 : 0.1) * b_reloads * (eff_mean * double(n) * 2.0);
                return a_traffic + b_traffic + fix_cost;
            };
            return prefill_cost(256, 128) < prefill_cost(128, 256) ? TilePlan{256, 128, 256}
                                                                   : TilePlan{128, 256, 256};
        }
        if (ok256)
            return {256, 128, 256};
    }
    // Tier 3: Large prefill / big verify (mean >= 64 -> BM=128, BN=256 fills 128 KiB L0C)
    if (eff_mean >= 64.0) {
        for (int64_t bn : {256, 128, 64})
            if (w8a16_grouped::valid_tile(k, n, 128, bn, 256, bf16))
                return {128, bn, 256};
    }
    // Tier 2: Mid-batch / high-BS MTP verify (6 <= mean < 64 -> BM=64 avoids splitting
    // 17..64-row hot experts under skewed routing; prefer BK=512 whenever valid for 8 KiB bursts).
    if (eff_mean > 16.0 || (bound > 16 && eff_mean >= 6.0)) {
        if (w8a16_grouped::valid_tile(k, n, 64, 128, 512, bf16))
            return {64, 128, 512};
        for (int64_t bn : {256, 128, 64})
            if (w8a16_grouped::valid_tile(k, n, 64, bn, 256, bf16))
                return {64, bn, 256};
    }
    // Tier 1: Decode (BM=16) - optimize HBM bandwidth utilization and worker wave balance.
    // Very small decode batches (rows <= 16, e.g. BS=1..2) benefit strongly from BN=64 for
    // finer 20-core wave balance and half the initial AIV->AIC panel fill latency.
    if (rows <= 16) {
        for (int64_t bk : {512, 256})
            if (w8a16_grouped::valid_tile(k, n, 16, 64, bk, bf16))
                return {16, 64, bk};
    }
    // BK=512 doubles contiguous GM2UB burst length (8 KiB vs 4 KiB) and halves panel transitions.
    const int64_t est_active = std::clamp<int64_t>(
        eff_mean > 0.0 ? int64_t(std::ceil(double(rows) / eff_mean)) : std::min(rows, experts),
        1, experts);
    constexpr int64_t kPanelIssueCost = 128 * 256;
    constexpr int64_t kShortBurstPenalty = 32 * 256;
    constexpr int64_t kTileEpilogueCost = 64 * 256;
    TilePlan best{16, 64, 256};
    double best_cost = 1e30;
    for (int64_t bn : {256, 128, 64}) {
        for (int64_t bk : {512, 256}) {
            if (!w8a16_grouped::valid_tile(k, n, 16, bn, bk, bf16))
                continue;
            const int64_t jobs = est_active * (n / bn);
            const int64_t waves = (jobs + workers - 1) / workers;
            const int64_t active_workers = std::min(jobs, workers);
            const int64_t burst_pen = (bk <= 256) ? kShortBurstPenalty : 0;
            const double work =
                double(waves) *
                (double(k / bk) * double(bn * bk + kPanelIssueCost + burst_pen) +
                 double(kTileEpilogueCost));
            const double cost = work * (double(workers) / double(active_workers));
            if (cost < best_cost) {
                best = {16, bn, bk};
                best_cost = cost;
            }
        }
    }
    return best;
}

void launch(const at::Tensor &x, const at::Tensor &w, const at::Tensor &s,
            const at::Tensor &routing, const at::Tensor &out,
            const std::optional<at::Tensor> &workspace, const Problem &problem,
            const TilePlan &plan, int64_t workers) {
    const auto [rows, k, n, experts, bf16] = problem;
    const auto [bm, bn, bk] = plan;
    TORCH_CHECK_VALUE(w8a16_grouped::valid_tile(k, n, bm, bn, bk, bf16),
                      "unsupported W8A16 grouped GEMM tile plan");
    const auto device = x.device();
    TORCH_CHECK_VALUE(out.scalar_type() == x.scalar_type() || out.scalar_type() == at::kBFloat16,
                      "W8A16 grouped output must match activation or be BF16");
    check(out, out.scalar_type(), device, {rows, n});
    if (rows == 0)
        return;
    for (const auto &tensor : {x, w, s, routing, out})
        TORCH_CHECK_VALUE(uintptr_t(ptr(tensor)) % (w8a16::kC0 * sizeof(at::Half)) == 0,
                          "W8A16 grouped GEMM GM pointers require 32-byte alignment");
    const int64_t ws_elems = w8a16_grouped::workspace_elements(int(workers), int(bm), int(bn), int(bk));
    if (workspace) {
        check(*workspace, x.scalar_type(), device);
        TORCH_CHECK_VALUE(workspace->numel() >= ws_elems,
                          "W8A16 grouped workspace requires at least ", ws_elems, " elements");
        TORCH_CHECK_VALUE(uintptr_t(ptr(workspace)) % (w8a16::kC0 * sizeof(at::Half)) == 0,
                          "W8A16 grouped workspace requires 32-byte alignment");
    }
    disjoint({out, workspace}, {x, w, s, routing});
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    const auto acl_stream = stream.stream();
    const LaunchWorkspace scratch(workspace, ws_elems * x.element_size(), acl_stream);
    for (const auto &t : {x, w, s, routing, out})
        record(t, stream);
    track(workspace, stream);
    const auto alias = l2_bypass_alias(device.index());
    w8a16_grouped::Arguments args{};
    args.stream = acl_stream;
    args.activation = uintptr_t(ptr(x));
    args.weight = uintptr_t(ptr(w));
    args.scales = uintptr_t(ptr(s));
    args.routing = uintptr_t(ptr(routing));
    args.output = uintptr_t(ptr(out));
    args.workspace = uintptr_t(scratch.data());
    args.bypass_alias = uintptr_t(alias);
    args.k = int(k);
    args.n = int(n);
    args.experts = int(experts);
    args.bm = int(bm);
    args.bn = int(bn);
    args.bk = int(bk);
    args.workers = int(workers);
    args.bf16 = bf16;
    args.output_bf16 = out.scalar_type() == at::kBFloat16;
    w8a16_grouped_launch(args);
}

void run(const at::Tensor &x, const at::Tensor &w, const at::Tensor &s,
         const at::Tensor &routing, const at::Tensor &out,
         const std::optional<at::Tensor> &workspace, int64_t bm, int64_t bn, int64_t bk) {
    const auto problem = check_inputs(x, w, s, routing);
    c10_npu::NPUGuard guard(x.device());
    launch(x, w, s, routing, out, workspace, problem, {bm, bn, bk},
           grouped_gemm::mixed_cores(x.device().index()));
}

std::tuple<int64_t, int64_t, int64_t>
prepare(const at::Tensor &x, const at::Tensor &w, const at::Tensor &s,
        const at::Tensor &routing, const at::Tensor &out,
        const std::optional<at::Tensor> &workspace, std::optional<int64_t> block_m,
        std::optional<int64_t> block_n, std::optional<int64_t> block_k,
        std::optional<double> mean_rows, std::optional<int64_t> bound_rows) {
    const auto problem = check_inputs(x, w, s, routing);
    c10_npu::NPUGuard guard(x.device());
    TORCH_CHECK(c10_npu::currentStreamCaptureStatusMayInitCtx() == c10_npu::CaptureStatus::None,
                "prepare W8A16 grouped GEMM before Graph capture");
    const auto workers = grouped_gemm::mixed_cores(x.device().index());
    TilePlan plan{};
    if (block_m && block_n && block_k) {
        plan = {*block_m, *block_n, *block_k};
    } else {
        const auto bound = bound_rows.value_or(problem.rows);
        const auto mean =
            mean_rows.value_or(problem.experts > 0 ? double(problem.rows) / double(problem.experts)
                                                   : 0.0);
        plan = select_plan(problem.k, problem.n, problem.experts, problem.rows, mean, bound,
                           workers, problem.bf16);
        if (block_m)
            plan.bm = *block_m;
        if (block_n)
            plan.bn = *block_n;
        if (block_k)
            plan.bk = *block_k;
    }
    native_jit::PrepareOnlyScope scope;
    build_grouped_metadata_prepare();
    if (problem.rows > 0) {
        launch(x, w, s, routing, out, workspace, problem, plan, workers);
    } else {
        TORCH_CHECK_VALUE(w8a16_grouped::valid_tile(problem.k, problem.n, plan.bm, plan.bn,
                                                    plan.bk, problem.bf16),
                          "unsupported W8A16 grouped GEMM tile plan");
        w8a16_grouped::Arguments args{};
        args.k = int(problem.k);
        args.n = int(problem.n);
        args.experts = int(problem.experts);
        args.bm = int(plan.bm);
        args.bn = int(plan.bn);
        args.bk = int(plan.bk);
        args.workers = int(workers);
        args.bf16 = problem.bf16;
        args.output_bf16 = out.scalar_type() == at::kBFloat16;
        w8a16_grouped_launch(args);
    }
    return {plan.bm, plan.bn, plan.bk};
}

void build_metadata(const at::Tensor &expert_tokens, const at::Tensor &metadata,
                    int64_t group_list_type) {
    TORCH_CHECK_VALUE(expert_tokens.dim() == 1 && expert_tokens.size(0) > 0 &&
                          expert_tokens.size(0) <= 4096,
                      "expert_tokens must be 1D with 1..4096 experts");
    TORCH_CHECK_VALUE(group_list_type == 0 || group_list_type == 1,
                      "group_list_type must be 0 (cumsum) or 1 (counts)");
    const auto experts = expert_tokens.size(0);
    const auto device = expert_tokens.device();
    TORCH_CHECK_VALUE(expert_tokens.scalar_type() == at::kLong ||
                          expert_tokens.scalar_type() == at::kInt,
                      "expert_tokens must be int32 or int64");
    check(expert_tokens, expert_tokens.scalar_type(), device);
    grouped_gemm::check_routing(metadata, experts, device);
    disjoint({metadata}, {expert_tokens});
    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    record(expert_tokens, stream);
    record(metadata, stream);
    build_grouped_metadata_launch(stream.stream(), uintptr_t(ptr(expert_tokens)),
                                  uintptr_t(ptr(metadata)), int(experts), int(group_list_type),
                                  expert_tokens.scalar_type() == at::kLong);
}
} // namespace w8a16_gmm

// ---------------- MXFP4 Grouped GEMM (DSV4.1) ----------------
namespace mxfp4 {
using namespace quant_gmm;

Geometry checked_geometry(int64_t k, int64_t n, int64_t bm) {
    TORCH_CHECK_VALUE(k > 0 && k <= UINT16_MAX && n > 0 && n <= INT32_MAX,
                      "positive K <= UINT16_MAX (ND2NZ source stride) and INT32 N required");
    const auto g = geometry(k, n, bm);
    TORCH_CHECK_VALUE(g[K], "K group32 / N block64 geometry and BM 16/128/256 required");
    return g;
}

std::vector<Geometry> geometries(int64_t k, int64_t n, int64_t bm = 0) {
    std::vector<Geometry> result;
    for (int v :
         {Storage::kDecodeTileRows, Storage::kPrefillTileRows, Storage::kWidePrefillTileRows}) {
        if (bm && bm != v)
            continue;
        result.push_back(checked_geometry(k, n, v));
    }
    TORCH_CHECK_VALUE(!result.empty(), "BM must be 0 (automatic), 16, 128 or 256");
    return result;
}

std::vector<int64_t> geometry_config(int64_t k, int64_t n, int64_t bm) {
    const auto g = geometries(k, n, bm)[0];
    return {g.values, g.values + Fields};
}

int64_t select_config(int64_t k, int64_t n, int64_t rows, double mean, int64_t bound,
                      int64_t cores) {
    const auto gs = geometries(k, n);
    TORCH_CHECK_VALUE(std::isfinite(mean) && mean >= 0 && bound >= 0 && bound <= rows && cores > 0,
                      "valid host-known expert row bounds required");
    auto find_bm = [&](int bm) -> const Geometry & {
        for (const auto &g : gs)
            if (g[BM] == bm)
                return g;
        TORCH_CHECK(false, "complete native grouped GEMM tiling required");
    };
    mean = std::min(mean, double(bound));
    const auto &compact = find_bm(Storage::kPrefillTileRows);
    if (mean < Storage::kPrefillTileRows) {
        constexpr int kFullAcc = arch2201::kL0CBytes / sizeof(float);
        if (bound > Storage::kDecodeTileRows &&
            (compact[BM] * compact[BN] == kFullAcc || mean >= 2 * Storage::kFractalRows))
            return Storage::kPrefillTileRows;
        return Storage::kDecodeTileRows;
    }
    const auto &wide = find_bm(Storage::kWidePrefillTileRows);
    return compact[BM] * compact[BN] >= wide[BM] * wide[BN] ? Storage::kPrefillTileRows
                                                            : Storage::kWidePrefillTileRows;
}

void run(const at::Tensor &x, const at::Tensor &packed, const at::Tensor &scales,
         const at::Tensor &routing, const at::Tensor &out,
         const std::optional<at::Tensor> &workspace, int64_t bm) {
    TORCH_CHECK_VALUE(x.dim() == 2 && out.dim() == 2 && packed.dim() == 2 && packed.size(0) > 0 &&
                          packed.size(0) <= INT32_MAX,
                      "matrix inputs and positive expert count required");
    const auto g = checked_geometry(x.size(1), out.size(1), bm ? bm : Storage::kDecodeTileRows);
    const auto rows = x.size(0), experts = packed.size(0);
    const auto device = x.device();
    check(x, at::kHalf, device, {rows, g[K]});
    check(packed, at::kInt, device, {experts, g[K] * g[N] / Storage::kCodesPerInt32});
    check(scales, at::kByte, device, {experts, g[K] * g[N] / Storage::kScaleGroup});
    check(out, at::kHalf, device, {rows, g[N]});
    grouped_gemm::check_routing(routing, experts, device);
    c10_npu::NPUGuard guard(device);
    const auto cores = grouped_gemm::mixed_cores(device.index());
    const int64_t panel_bytes = g[STEP_K] * g[BN] * Storage::kHalfBytes;
    const int64_t count =
        cores * (Storage::workspace_slots(int(g[BM]), int(panel_bytes)) * g[STEP_K] * g[BN] +
                 Storage::kWorkspaceCorePadElements);
    if (workspace) {
        check(*workspace, at::kHalf, device);
        TORCH_CHECK_VALUE(workspace->numel() >= count, "workspace needs ", count, " FP16 elements");
    }
    disjoint({out, workspace}, {x, packed, scales, routing});
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    const auto acl_stream = stream.stream();
    const LaunchWorkspace scratch(workspace, count * sizeof(at::Half), acl_stream);
    for (const auto &t : {x, packed, scales, routing, out})
        record(t, stream);
    track(workspace, stream);
    const auto alias = l2_bypass_alias(device.index());
    const auto output_alias = g[BM] >= Storage::kPrefillTileRows ? alias : 0;
    Arguments args{};
    args.stream = acl_stream;
    args.cores = cores;
    args.experts = experts;
    args.activation = ptr(x);
    args.packed = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(packed.data_ptr()) + alias);
    args.scales = ptr(scales);
    args.routing = ptr(routing);
    args.output =
        reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(out.data_ptr()) + output_alias);
    args.workspace = scratch.data();
    args.config = {int(g[K]), int(g[N])};
    args.tile_rows = int(g[BM]);
    args.tile_columns = int(g[BN]);
    mxfp4_grouped_launch(args);
}
} // namespace mxfp4

// ---------------- INT4 G32 A8 Grouped GEMM (DSV4.1) ----------------
namespace g32 {
using namespace int4_g32_a8;

void run(const at::Tensor &activation, const at::Tensor &codes, const at::Tensor &factors,
         const at::Tensor &channel, const at::Tensor &token, const at::Tensor &routing,
         const at::Tensor &output, const at::Tensor &scratch, bool prepare) {
    const auto device = activation.device();
    TORCH_CHECK_VALUE(activation.dim() == 2 && channel.dim() == 2, "expected matrices");
    const auto count = activation.size(0), depth = activation.size(1);
    const auto experts = channel.size(0), width = channel.size(1);
    TORCH_CHECK_VALUE(valid_geometry(depth, width) && experts > 0 &&
                          experts <= INT32_MAX / grouped_metadata::kWords - 1 &&
                          count <= INT32_MAX - tile_rows(depth, width),
                      "unsupported decode geometry");
    check(activation, at::kChar, device, {count, depth});
    auto check_weight = [&](const at::Tensor &t, at::ScalarType dtype,
                            at::IntArrayRef expected_shape) {
        TORCH_CHECK_VALUE(t.device() == device || t.device().is_cpu(),
                          "G32 weight tensor must reside on the active NPU or mapped host memory");
        TORCH_CHECK_VALUE(t.scalar_type() == dtype && t.is_contiguous(),
                          "G32 weight tensor has unexpected dtype or contiguity");
        if (!expected_shape.empty()) {
            TORCH_CHECK_VALUE(t.sizes() == expected_shape, "G32 weight tensor shape mismatch");
        }
    };
    check_weight(channel, at::kFloat, {experts, width});
    check_weight(codes, at::kByte, {experts, width * depth / 2});
    check_weight(factors, at::kByte, {experts, width * depth / 32});
    check(token, at::kFloat, device, {count});
    const bool bf16 = output.scalar_type() == at::kBFloat16;
    check(output, bf16 ? at::kBFloat16 : at::kHalf, device, {count, width});
    grouped_gemm::check_routing(routing, experts, device);
    c10_npu::NPUGuard guard(device);
    const int workers = int(grouped_gemm::mixed_cores(device.index()));
    const int columns = tile_columns(depth, width), panel = panel_depth(depth, columns);
    const int local = columns / 2 * panel, dot = dot_depth(columns);
    const int64_t tasks = count * (width / columns);
    const int64_t serials = ((tasks + workers - 1) / workers) * (depth / panel) *
                            std::max(local / quantum_size(local), (panel + dot - 1) / dot);
    TORCH_CHECK_VALUE(tasks <= INT32_MAX - workers && serials <= INT32_MAX - slots,
                      "decode schedule exceeds INT32 range");
    check(scratch, at::kByte, device);
    TORCH_CHECK_VALUE(scratch.numel() >= scratch_bytes(depth, width, workers),
                      "insufficient panel workspace");
    disjoint({output, scratch}, {activation, codes, factors, channel, token, routing});
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    uint8_t *codes_ptr = mapped(codes);
    uint8_t *factors_ptr = mapped(factors);
    uint8_t *channel_ptr = mapped(channel);
    TORCH_CHECK_VALUE(uintptr_t(codes_ptr) % 32 == 0 && uintptr_t(factors_ptr) % 32 == 0 &&
                          uintptr_t(channel_ptr) % 32 == 0,
                      "unaligned weight tensor base");
    for (const auto &tensor : {activation, token, routing, output, scratch}) {
        TORCH_CHECK_VALUE(tensor.is_same(token) || uintptr_t(ptr(tensor)) % 32 == 0,
                          "unaligned tensor base");
        record(tensor, stream);
    }
    for (const auto &tensor : {codes, factors, channel}) {
        if (!tensor.device().is_cpu()) {
            record(tensor, stream);
        }
    }
    // L2 bypass alias applies only to HBM addresses; host-mapped PCIe pointers must stay unshifted.
    const auto alias = codes.device().is_cpu() ? uintptr_t(0) : uintptr_t(l2_bypass_alias(device.index()));
    const Inputs inputs{
        uintptr_t(ptr(activation)), uintptr_t(codes_ptr),    uintptr_t(factors_ptr),
        uintptr_t(channel_ptr),     uintptr_t(ptr(token)),   uintptr_t(ptr(routing)),
        uintptr_t(ptr(output)),     uintptr_t(ptr(scratch)), uintptr_t(alias),
        int(experts)};
    if (prepare) {
        native_jit::PrepareOnlyScope scope;
        int4_g32_grouped_launch(stream.stream(), depth, width, workers, inputs, bf16);
    } else {
        int4_g32_grouped_launch(stream.stream(), depth, width, workers, inputs, bf16);
    }
}
} // namespace g32
} // namespace

TORCH_LIBRARY_FRAGMENT(sglang_ascend, m) {
    // Shared W8A16 G256 Dense + Quantizer
    m.def("quantize_g256_weight(Tensor weight, Tensor(a!) out, Tensor(b!) scales) -> ()",
          &dense::quantize_weight);
    m.def("w8a16(Tensor x, Tensor weight, Tensor scales, Tensor(a!) out, Tensor(b!)? workspace, "
          "int bm, int bn, int bk) -> ()",
          &dense::gemm);
    m.def("prepare_w8a16(Tensor x, Tensor weight, Tensor scales, Tensor(a)? out=None, "
          "Tensor(b)? workspace=None, int? bm=None, int? bn=None, int? bk=None) "
          "-> (Tensor(a), int, int, int)",
          &dense::prepare_gemm);

    // Shared W8A16 G256 Grouped GEMM + Routing Metadata Bridge
    m.def("build_grouped_metadata(Tensor expert_tokens, Tensor(a!) metadata, "
          "int group_list_type=0) -> ()",
          &w8a16_gmm::build_metadata);
    m.def("w8a16_grouped_select(int k, int n, int experts, int rows, float mean, int bound, "
          "int workers, bool bf16=True) -> (int, int, int)",
          [](int64_t k, int64_t n, int64_t experts, int64_t rows, double mean, int64_t bound,
             int64_t workers, bool bf16) -> std::tuple<int64_t, int64_t, int64_t> {
              const auto p =
                  w8a16_gmm::select_plan(k, n, experts, rows, mean, bound, workers, bf16);
              return {p.bm, p.bn, p.bk};
          });
    m.def("prepare_w8a16_grouped(Tensor x, Tensor weight, Tensor scales, Tensor routing, "
          "Tensor(a!) out, Tensor(b!)? workspace=None, int? bm=None, int? bn=None, int? bk=None, "
          "float? mean_rows=None, int? bound_rows=None) -> (int, int, int)",
          &w8a16_gmm::prepare);
    m.def("w8a16_grouped(Tensor x, Tensor weight, Tensor scales, Tensor routing, Tensor(a!) out, "
          "Tensor(b!)? workspace, int bm, int bn, int bk) -> ()",
          &w8a16_gmm::run);

    // Existing DSV4.1 MXFP4 & INT4 G32 Grouped GEMM (preserved ABI)
    m.def("quant_gmm_geometry(int k, int n, int bm) -> int[]", &mxfp4::geometry_config);
    m.def("quant_gmm_select(int k, int n, int rows, float mean, int bound, int cores) -> int",
          &mxfp4::select_config);
    m.def("quant_gmm_cores(int device) -> int", &grouped_gemm::mixed_cores);
    m.def("prepare_quant_gmm(Tensor x, Tensor packed, Tensor scales, Tensor routing, "
          "Tensor(a!) out, Tensor(b!)? workspace, int bm) -> ()",
          [](const at::Tensor &x, const at::Tensor &packed, const at::Tensor &scales,
             const at::Tensor &routing, const at::Tensor &out,
             const std::optional<at::Tensor> &workspace, int64_t bm) {
              native_jit::PrepareOnlyScope prepare;
              mxfp4::run(x, packed, scales, routing, out, workspace, bm);
          });
    m.def("quant_gmm(Tensor x, Tensor packed, Tensor scales, Tensor routing, "
          "Tensor(a!) out, Tensor(b!)? workspace, int bm) -> ()",
          &mxfp4::run);
    m.def("int4_g32_a8(Tensor activation, Tensor codes, Tensor factors, Tensor channel, Tensor "
          "token, Tensor routing, Tensor(a!) output, Tensor(b!) scratch, bool prepare=False) -> ()",
          &g32::run);
    m.def("int4_g32_a8_scratch(int depth, int width, int device) -> int",
          [](int64_t depth, int64_t width, int64_t device) {
              TORCH_CHECK_VALUE(int4_g32_a8::valid_geometry(depth, width), "unsupported geometry");
              return int4_g32_a8::scratch_bytes(depth, width, int(grouped_gemm::mixed_cores(device)));
          });
}
} // namespace quant_gemm
