# From an operator contract to a tested kernel

## Define what must stay invariant

Write down logical shapes, storage layout, strides, dtype, alignment, supported ranges, valid lengths, aliasing, output ownership and any state updates. Include accumulation precision, conversion rounding, saturation, clamping, special values and reduction order in the numerical contract. Build an independent reference. Test element placement separately from arithmetic.

Start with the project's actual entry points. A typical division of responsibilities is a tensor wrapper for eligibility and workspace, a host binding for validation and dispatch, a launch layer for compilation and grid selection, and a device entry for state and pipelining. Share layout formulas between host allocation and device addressing. Keep the events governing a buffer close to the code that owns it.

## Make specialization pay for itself

| Decision | Representation |
|---|---|
| Dtype, physical layout, fixed stride, tile plan, slot depth and worker budget | Bounded set of build or JIT choices |
| Buffer offsets, repeat counts and pitch implied by the plan | Compile-time expressions derived from those choices |
| GM addresses, live length, batch size and device metadata | Runtime arguments |
| Actual work assignment, tail width and dynamic indices | Runtime control flow |

Inspect generated code for integer division, copies of parameter structures, template expansion, loop unrolling and register spills. A host-side constant does not guarantee device constant propagation. Put only independent code-generation decisions in the JIT key.

For an FP16 tile with M rows, N columns, a depth K panel and reduction chunk k, separate the number of live generations at each level. Ignoring padding, the following is an initial byte budget.

```text
L1  = 2 × (depth_A × M × K + depth_B × K × N)
L0A = 2 × depth_a × M × k
L0B = 2 × depth_b × k × N
L0C = 4 × depth_c × M × N          for FP32 accumulation
```

Derive depths from the [target interval](pipelines.md). Add fractal padding, required alignment, temporary storage and reserved space. Use static assertions for capacity and ranges that must be disjoint. Only alias storage with proven nonoverlapping lifetimes. Keep allocated extent and valid extent distinct.

## Bind memory and check instructions

Use `<c_api/asc_simd.h>` for bare instructions. Local pointer values represent offsets in their own address spaces.

```cpp
auto input = reinterpret_cast<__ubuf__ half *>(uint64_t(input_offset_bytes));
auto operand = reinterpret_cast<__cbuf__ half *>(uint64_t(operand_offset_bytes));
```

Use sufficiently wide arithmetic for GM offsets before multiplying strides. Check the chosen overload in the [installed SDK](links.md). In particular, verify bytes versus elements, DMA lengths and gaps, repeat widths, masks, source and destination strides, transpose semantics, padding, register state and any implicit synchronization. See [copy selection](copy.md).

Initialize mask, atomic, matrix and conversion state required by the entry. Restore state before later stages that depend on a different mode. When using explicit events, compile with the intended auto-sync setting and include synchronization introduced by higher-level helpers in the schedule.

Keep device helpers compatible with the installed bisheng version. Use `__aicore__ inline` helpers for device work. Check device annotations on constexpr functions and lambdas. Pipe arguments in cross-core templates need compile-time values. Avoid unsupported host library constructs in device code.

## Map workers consistently

For a persistent cyclic assignment with worker budget W, worker b handles `b, b + W, b + 2W, ...`. When the host knows the number of jobs, launching `min(jobs, W)` workers covers this assignment. With device-side counts, launch a sufficient upper bound and guard inactive work. Preserve required metadata writes for empty results.

A mixed grid counts cooperating groups. Apply the same mapping to every role, workspace offset, lookahead and deferred write. Separate the maximum allocation from the active grid. Trace small jobs, uneven tails and the last worker explicitly.

## Prepare before capture

1. Select the plan, check the host ABI, build or look up the binary, and load its handle in the target context.
2. Include device source, headers, SDK, compiler and effective flags in cache identity. Use bounded build parallelism and atomic publication. Keep cold compile time separate from warmed execution.
3. Allocate workspace with sufficient lifetime, warm all required specializations and obtain the current stream at each launch. Respect allocator stream ownership and completion before recycling storage.
4. Capture only operations supported by the target runtime. Keep captured handles and addresses live. Graph-aware allocation can be used when its lifetime is guaranteed.

Replay uses captured addresses and by-value arguments. Mutate permitted inputs and device metadata in place, test different live lengths within capacity, then restore the original input. Changing a host variable does not rewrite a captured scalar. Keep read-only weights unchanged.

## Check in order

- Compare addresses and layout with an asymmetric pattern, then numerical output with the independent reference.
- Include empty, one-tile and partial work, several slot wraps, full-wave boundaries and guard regions. Exercise inactive lanes and special values when supported.
- Repeat on a non-default stream. Verify changed-input replay and temporary-buffer lifetimes.
- Record artifact identity, numerical error and [timing scope](profiling.md). Inspect the loaded binary if source changes appear to have no effect.
