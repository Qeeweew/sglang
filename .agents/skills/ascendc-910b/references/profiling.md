# Locate the limiting resource

## Set the measurement boundary

Use task duration for one kernel. For a stage, retain the sum of task times, first-to-last span and stream dependencies. For concurrent streams, follow the critical path. If device time is stable but gaps between launches grow, inspect host submission, communication and synchronization. Measure user-visible latency separately.

Pin device, artifact, input distribution, dtype, layout, groups, cache state and warmup. Exclude compilation and setup unless they are part of the requested latency. Validate any existing baseline against the current input and scope. When only current performance is requested, report it directly.

## Capture and reduce

Use an assigned device and independent output directories. Check `msprof --help` for the installed release. The examples use CANN 9.1. Ordinary msprof exports include an op summary. The separate `msprof op` workflow has different instrumentation.

```bash
msprof --output="$PROFILE_DIR" --task-time=on --aic-metrics=PipeUtilization \
  python3 "$WORKLOAD"
msprof --output="$MEM_DIR" --task-time=on --aic-metrics=MemoryAccess \
  --sys-hardware-mem=on --sys-hardware-mem-freq=100 python3 "$WORKLOAD"
```

Run the [offline reducer](../scripts/pmu.py) from the skill directory. Select a unique operator substring, the exact number of matching warmup tasks to drop, and the expected remaining count. Check timestamps against the measured window first. Extra validation calls after the window must be excluded.

```bash
python3 scripts/pmu.py "$OP_SUMMARY_CSV" --kernel "$KERNEL" --skip "$WARMUPS" --expect "$COUNT"
```

Use one capture, rank, device, stream and kernel with one row per device task. Resolve duplicate names, task ID wraparound or per-core rows before reduction. Treat missing counters and sentinel values as unavailable. The script reports JSON and keeps different captures separate.

| Question | Counter group | Inspect |
|---|---|---|
| Which engine dominates? | PipeUtilization | Absolute time, fraction of role time and fraction of total task time |
| How much work was issued? | ArithmeticUtilization, MemoryL0, MemoryUB | Cross-check against shapes, padding, repeats and transformations |
| Is UB contention plausible? | ResourceConflictRatio | Vary one [address phase](aiv-microarch.md) while holding work constant |
| What traffic reaches the core interface? | MemoryAccess, L2Cache, Memory | Separate endpoint DMA, requests and cache hits. Check device support |
| How much reaches HBM? | System memory counters | Sum controllers at each timestamp over an isolated window |

For a role, use `sum(engine time) / sum(role time)`. For task occupancy use `sum(engine time) / sum(task duration)`. Keep the absolute numerator. Occupancy can increase because the kernel got shorter or because transfers got slower. Different engines overlap. Scalar time includes stalls and issue backpressure. Check the last worker when average role time falls well below elapsed time.

## Compute the budget

Count useful work, issued work and bytes per memory level separately. Count matrix FMA as two FLOPs. Include padding and reloaded operands in issued work. An intermediate GM buffer contributes one write and every subsequent read. L1 → L0 transfers count against MTE1 separately.

```text
GB/s                     = bytes / (microseconds × 1e3)
TFLOP/s                  = FLOPs / (microseconds × 1e6)
compute service estimate = issued FLOPs / measured FLOP/s at matching precision
memory service estimate  = bytes at this level / measured bytes/s for this access mix
```

Combine demand on the same engine. Take the maximum over independent resources and check loop dependencies, fill and drain using [pipeline design](pipelines.md). With fixed service time on a pipe, useful FLOPs divided by that time bounds what overlap alone can deliver. Layout changes or contention can change the service time itself.

### Separate core traffic, L2 and HBM

- CANN 9.1 arch2201 MemoryAccess labels transfer counts as KB but scales them as KiB. Compare GM → L1, GM → UB, UB → GM and L0C → GM against expected DMA payload. Use the AIC/AIV `read/write_main_memory_datas` counters for a separate view of core-side requests. Adding the two views double-counts traffic. Request granularity, Scalar accesses and notifications can explain small differences.
- Measure HBM at the controllers. Include complete sampling intervals wholly inside the time window, report coverage and match units and channel count against the installed HbmModel. Repeat short workloads continuously if necessary. Account for host DDR separately when accessing mapped host memory.
- `hit / (hit + miss_allocate)` describes only the selected events. Bypass can change the denominator. Leave N/A unavailable. A high hit ratio says little about cache-port saturation. Compare read, write and aggregate rates against [matched microbenchmarks](copy.md).

## Choose the next experiment

| Observation | Discriminating test |
|---|---|
| MTE2 is busy while Matrix waits | Compare contiguous, strided and ND2NZ loads. Check alignment, prefetch issue and L1 release |
| MTE1 is busy | Count L0A and L0B loads separately. Verify transpose, reuse and fractal addresses |
| L2 hits are frequent but progress is slow | Keep payload fixed. Vary working set, group pitch, active groups or handoff depth separately |
| Several engines are idle | Trace the first missing ready token, blocking Scalar wait or delayed buffer return |
| One wait shrinks but elapsed time barely changes | Check downstream waits and the interval across several consecutive completions |

For diagnosis, isolate one stage in a scratch build while preserving the relevant topology and handoffs. Verify that the compiler retained the work. A wait can include producer latency, queuing and unrelated concurrent work. Differences between a handshake-only probe and a full kernel cannot isolate one flag's latency. Validate the final result without instrumentation.
