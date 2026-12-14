---
name: ascendc-910b
description: Develop, debug and tune Ascend C kernels on Ascend 910B. Use for Cube and Vector instruction selection, DMA and UB layout, pipeline scheduling with event IDs, mixed AIC/AIV synchronization, msprof analysis and NPU Graph validation.
---

# Ascend C on 910B

**Keep the limiting compute or transfer engine doing useful work throughout steady state.** Work out when that engine needs its next input and when it needs space for its next result. Those deadlines determine the overlap. Overlapping lifetimes determine buffer depth. Events enforce the resulting dependencies.

1. **Measure the right work.** Pin the shape distribution, layout, numerical contract and timing window. Count issued work, including padding and repeated transfers. Use elapsed time and absolute engine times to identify the limiting resource.
2. **Schedule around that resource.** Draw a few successive tiles. If it waits for input, issue the producer earlier. If it waits for space, release the buffer after its last reader. If it is already busy, reduce its work or improve its throughput.
3. **Derive storage and synchronization.** Count live generations separately in GM, L1, L0 and UB. Assign ready and reuse events, then trace fill, steady state, tails and drain.
4. **Verify the change.** Check outputs, event balance and replay with changed inputs. Recheck elapsed time on the target workload without instrumentation. Bound conclusions to the measured scope.

| Work to do | Open |
|---|---|
| Choose a tile interval and derive a multi-buffer schedule | [Pipeline design](references/pipelines.md) |
| Check execution roles, memory capacities and units | [Hardware model](references/hardware-model.md) |
| Select MTE2/MTE1 instructions or measure L2 traffic | [Copies and bandwidth](references/copy.md) |
| Estimate vector cost or diagnose UB conflicts | [Vector throughput and layout](references/aiv-microarch.md) |
| Identify the critical path from a trace | [Profiling](references/profiling.md) |
| Implement a kernel and integrate it with JIT or Graph | [Development](references/development.md) |
| Verify overloads, target support or reference implementations | [SDK and source map](references/links.md) |

Use the project's device allocation and build procedure. The bundled probes run independently of the model. Keep samples, traces and workload-specific conclusions in the experiment directory.
