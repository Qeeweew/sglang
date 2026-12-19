#include "launch.h"
#include "stats_resident.h"
#include "actual_entry.h"
#include "torch.h"
#include <algorithm>
namespace {
using native_jit::Kernel;
using namespace mhc;
enum class Flow : uint32_t {
    Combine,
    Collapse,
    Mean,
    Post,
    MegaMixed,
    StatsMixed,
    StatsResident
};
using Entries = native_jit::ActualEntries<12>;
// Flags are built inside the cache miss creator, never on hot launch.
template <class Flags>
Kernel &actual_entry(const Entries::Key &key, const char *tag, const char *source, uint32_t workers,
                     Flags make_flags) {
    static thread_local Entries entries;
    return entries.get(key, [&] {
        auto flags = make_flags();
        flags.emplace_back("--cce-auto-sync=off");
        return std::make_unique<Kernel>(tag, source, flags, workers);
    });
}
void field(std::vector<std::string> &flags, const char *name, uint64_t value) {
    flags.emplace_back(std::string("-DMHC_") + name + "=" + std::to_string(value));
}
std::vector<std::string> common(uint32_t branches, uint32_t width, uint32_t workers) {
    std::vector<std::string> flags;
    field(flags, "BRANCHES", branches);
    field(flags, "WIDTH", width);
    field(flags, "WORKERS", workers);
    return flags;
}
Kernel &state_entry(const StateParams &p, uint32_t workers, Flow flow, bool initial = false,
                    bool normalize = false) {
    const bool single_mean = flow == Flow::Mean && p.rows * p.column_tiles <= workers;
    const Entries::Key key{uint64_t(flow), single_mean,
                           p.branches,
                           p.width,
                           p.column_tile,
                           workers,
                           flow == Flow::Mean ? p.output_columns : 0,
                           initial,
                           normalize};
    const char *tag = flow == Flow::Combine    ? "mhc_combine"
                      : flow == Flow::Collapse ? "mhc_collapse"
                      : flow == Flow::Mean     ? "mhc_mean"
                                               : "mhc_post";
    return actual_entry(key, tag, "mhc/state.asc", workers, [&] {
        auto flags = common(p.branches, p.width, workers);
        field(flags, "COLUMN_TILE", p.column_tile);
        field(flags, "OUTPUT_COLUMNS", p.output_columns);
        field(flags, "INITIAL", initial);
        field(flags, "NORMALIZE", normalize);
        if (flow == Flow::Combine)
            flags.emplace_back("-DMHC_COMBINE=1");
        else if (flow == Flow::Collapse)
            flags.emplace_back("-DMHC_COLLAPSE=1");
        else if (flow == Flow::Mean) {
            flags.emplace_back("-DMHC_MEAN=1");
            if (single_mean)
                flags.emplace_back("-DMHC_MEAN_SINGLE_TILE=1");
        }
        return flags;
    });
}
Kernel &mixed_entry(const MegaParams &p, bool stats_only) {
    const uint32_t workers = p.splits * p.row_groups;
    const Entries::Key key{uint64_t(stats_only ? Flow::StatsMixed : Flow::MegaMixed),
                           kMegaBranches,
                           kMegaWidth,
                           p.tile_rows,
                           p.l1_tile_k,
                           p.splits,
                           p.row_groups,
                           workers};
    const char *tag = stats_only
                          ? (p.splits > 1 ? "mhc_stats_mixed_split" : "mhc_stats_mixed")
                          : (p.splits > 1 ? "mhc_mega_mixed_split" : "mhc_mega_mixed");
    const char *source = stats_only ? "mhc/stats.asc" : "mhc/mega_mixed.asc";
    return actual_entry(key, tag, source, workers, [&] {
        auto flags = common(kMegaBranches, kMegaWidth, workers);
        field(flags, "TILE_ROWS", p.tile_rows);
        field(flags, "L1_TILE_K", p.l1_tile_k);
        field(flags, "SPLITS", p.splits);
        field(flags, "ROW_GROUPS", p.row_groups);
        return flags;
    });
}
} // namespace
extern "C" void dsv41_mhc_stats_launch(void *stream, uint8_t *residual, uint8_t *fn,
                                       uint8_t *scale, uint8_t *base, uint8_t *pre, uint8_t *post,
                                       uint8_t *comb, uint8_t *workspace, mhc::MegaParams plan) {
    if (resident::enabled(plan)) {
        constexpr uint32_t groups = resident::kGroups;
        auto &kernel = actual_entry({uint64_t(Flow::StatsResident), groups}, "mhc_stats_resident",
                                    "mhc/stats_resident.asc", groups, [] {
                                        return common(kMegaBranches, kMegaWidth, groups);
                                    });
        kernel.launch_persistent(stream, groups, residual, fn, scale, base, pre, post, comb,
                                 workspace, plan.epsilon, plan.rows);
        return;
    }
    auto &kernel = mixed_entry(plan, true);
    const uint64_t workers = uint64_t(plan.splits) * plan.row_groups;
    const uint64_t jobs =
        plan.rows == 0 ? 0 : (plan.splits > 1 ? workers : std::min<uint64_t>(workers, plan.rows));
    kernel.launch_persistent(stream, jobs, residual, fn, scale, base, pre, post, comb, workspace,
                             plan.epsilon, plan.rows, plan.padded_rows);
}
extern "C" void dsv41_mhc_combine_launch(void *stream, uint32_t blocks, uint8_t *r, uint8_t *pre,
                                         uint8_t *weight, uint8_t *out, mhc::StateParams plan,
                                         bool initial, bool normalize) {
    auto &kernel = state_entry(
        plan, blocks, !initial && !normalize ? Flow::Collapse : Flow::Combine, initial, normalize);
    const uint64_t jobs = !initial && !normalize ? plan.rows * plan.column_tiles : plan.rows;
    if (!initial && !normalize)
        kernel.launch_persistent(stream, jobs, r, pre, out, plan.rows);
    else
        kernel.launch_persistent(stream, jobs, r, pre, weight, out, plan.rows);
}
extern "C" void dsv41_mhc_post_launch(void *stream, uint32_t blocks, uint8_t *x, uint8_t *r,
                                      uint8_t *postp, uint8_t *comb, uint8_t *updated,
                                      mhc::StateParams plan) {
    auto &kernel = state_entry(plan, blocks, Flow::Post);
    const uint64_t jobs = plan.rows * plan.column_tiles;
    kernel.launch_persistent(stream, jobs, x, r, postp, comb, updated, plan.rows);
}
extern "C" void dsv41_mhc_mean_launch(void *stream, uint32_t blocks, uint8_t *r, uint8_t *out,
                                      mhc::StateParams plan) {
    state_entry(plan, blocks, Flow::Mean)
        .launch_persistent(stream, plan.rows * plan.column_tiles, r, out, plan.column, plan.rows);
}
extern "C" void dsv41_mhc_mega_launch(void *stream, uint8_t *x, uint8_t *residual, uint8_t *pre,
                                      uint8_t *post, uint8_t *comb, uint8_t *weight, uint8_t *fn,
                                      uint8_t *scale, uint8_t *base, uint8_t *updated, uint8_t *out,
                                      uint8_t *next_pre, uint8_t *next_post, uint8_t *next_comb,
                                      uint8_t *workspace, mhc::MegaParams plan) {
    auto &kernel = mixed_entry(plan, false);
    const uint64_t workers = uint64_t(plan.splits) * plan.row_groups;
    const uint64_t jobs =
        plan.rows == 0 ? 0 : (plan.splits > 1 ? workers : std::min<uint64_t>(workers, plan.rows));
    kernel.launch_persistent(stream, jobs, x, residual, pre, post, comb, weight, fn, scale, base,
                             updated, out, next_pre, next_post, next_comb, workspace, plan.epsilon,
                             plan.rows, plan.padded_rows);
}
