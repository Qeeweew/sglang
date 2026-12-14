# Design the pipeline around the limiting engine

## 1. Set a target interval

The initiation interval (II) is the time between consecutive tiles entering the same stage in steady state. A good schedule keeps the limiting engine supplied with ready inputs and free output space. Faster stages have slack. Spending that slack on a larger transfer, an earlier prefetch or less synchronization can improve the whole kernel.

Choose one unit of progress, such as a completed output tile per worker. Measure or estimate the service demand on every engine **per unit**. Add work sharing a pipe, including separate operand loads and tail padding. Account for the common L2 port budget at the actual read/write mix. For concurrent workers, compare chip-wide traffic against chip-wide bandwidth.

```text
resource bound    = max(service time required on each shared resource)
recurrence bound  = max(dependency loop latency / tiles advanced by that loop)
target II         ≥ max(resource bound, recurrence bound)
elapsed for N     ≈ first completion + (N − 1) × measured II
```

The last line assumes a regular stream. Measure startup, drain and load imbalance separately for short or irregular work. A wait that includes concurrent work is already part of the schedule. Adding it as a service demand would count time twice.

| What interrupts the limiting engine? | First change to test |
|---|---|
| Input arrives late | Start its DMA, address calculation or upstream compute earlier |
| Output space is occupied | Move the last read earlier, or keep another generation live |
| No instruction is queued | Move independent issue before a blocking Scalar wait |
| Every tile is busy but slow | Cut redundant transfers, improve instruction shape or reuse data |
| One worker finishes much later | Check tail widths, assignment periodicity and partial waves |

## 2. Draw a schedule before allocating buffers

Suppose a load takes 3 time units, Vector takes 5, and a store takes 2. With serialized stages each tile takes 10. To keep Vector busy, start a computation every 5 units. Here is one feasible plan with independent input and output buffers. Intervals are half open.

| Tile | MTE2 writes input | Vector reads input and writes output | MTE3 reads output |
|---|---|---|---|
| 0 | [0, 3) | [3, 8) | [8, 10) |
| 1 | [5, 8) | [8, 13) | [13, 15) |
| 2 | [10, 13) | [13, 18) | [18, 20) |

At time 5, MTE2 must start input 1 while Vector still reads input 0. With only one input slot, MTE2 waits until 8 and Vector goes idle from 8 to 11. At time 8, Vector must start output 1 while MTE3 still reads output 0. A single output slot also creates a gap. Two input slots and two output slots remove both conflicts. Vector stays busy from 3 to 18. The three tiles finish in 20 units.

**Change the bottleneck and redo the calculation.** For load/compute/store costs of 6/3/2, target II is 6. Schedule loads at 0, 6, 12 and computations at 6, 12, 18. The input lives for 9 units and the output for 5. Two input slots and one output slot suffice in this ideal schedule. The goal is now back-to-back MTE2 transfers.

## 3. Derive the number of live generations

For each physical buffer, mark the start of the first write and the completion of the last read. Count overlapping intervals, including accesses in neighboring tiles. For regular round-robin reuse with fixed lifetime L, start with `depth = ceil(L / II)`. Include handoff latency if it delays safe reuse. Verify the exact timeline for variable tails, multiple readers and aliasing.

- With in-place computation, extend the input lifetime through the last output DMA. In the first example, two shared slots would have exactly zero slack at reuse.
- Track each level independently. One L1 panel may feed several L0 chunks. Three GM slots can feed two UB slots. Size each ring from its own live range and advance its index only when its producer actually runs.
- If the required slots do not fit, change tiling, shorten a lifetime or move a reuse boundary. Extra slots consume capacity and may increase cache pressure. They cannot make a saturated pipe process more bytes per cycle.

## 4. Encode only the necessary ordering

A local event is identified by the actor, source pipe, destination pipe and numeric ID. Give simultaneously outstanding generations on the same directed pipe pair distinct IDs. Opposite directions can reuse a number. Check reserved IDs and the selected API's range on the target SDK. Local IDs 0–7 are common on arch2201. Cross-core flags have a separate protocol.

| Storage | Ready edge | Reuse edge and release point |
|---|---|---|
| UB input | MTE2 → V | V → MTE2 after the last vector read |
| UB output | V → MTE3 | MTE3 → V after the last store reads UB |
| L1 panel | MTE2 → MTE1 | MTE1 → MTE2 after the final operand load |
| L0A/B | MTE1 → M | M → MTE1 after the last consuming MMAD |
| L0C | M → FIX | FIX → M after the accumulator is consumed |

Put a set after the last relevant producer operation, and the wait immediately before the first conflicting consumer access. Consecutive set and wait instructions on different pipes can still allow the Scalar front end to issue later work. A full-pipe barrier in the steady loop discards that freedom.

The first example translates to the following schematic issue loop. The variables `input` and `output` denote separate, non-overlapping UB regions. The operation helpers issue asynchronous instructions.

```cpp
for (uint32_t i = 0; i < count; ++i) {
    auto s = i % InDepth;
    auto t = i % OutDepth;
    auto in_id = ::event_t(s);
    auto out_id = ::event_t(t);

    if (i >= InDepth)
        wait_flag(PIPE_V, PIPE_MTE2, in_id);
    load(input[s], i);
    set_flag(PIPE_MTE2, PIPE_V, in_id);

    if (i >= OutDepth)
        wait_flag(PIPE_MTE3, PIPE_V, out_id);
    wait_flag(PIPE_MTE2, PIPE_V, in_id);
    compute(output[t], input[s]);
    if (i + InDepth < count)
        set_flag(PIPE_V, PIPE_MTE2, in_id);
    set_flag(PIPE_V, PIPE_MTE3, out_id);

    wait_flag(PIPE_V, PIPE_MTE3, out_id);
    store(i, output[t]);
    if (i + OutDepth < count)
        set_flag(PIPE_MTE3, PIPE_V, out_id);
}
```

The first write to each slot skips the reuse wait. A producer sends a reuse token only for an actual successor. For N tiles and depth D, expect N ready pairs and `max(N − D, 0)` reuse pairs per resource. An alternative is to seed D free tokens, return one per tile and drain D at exit. Use one consistent protocol. Retire final outstanding instructions according to the entry contract. A barrier cannot consume a leftover flag.

If Vector does no work on these bytes, the last UB reader is MTE3. Use MTE2 → MTE3 and the reverse reuse edge. See `vector_io` in [the runnable probe](../scripts/copy_bw.asc).

## 5. Apply the same reasoning across engines and cores

**Cube.** If MTE2 limits progress, release L1 when the last MTE1 read completes, even if MMAD is still running on L0. If Matrix limits progress, preload L0 for the next MMAD and overlap FIX with another accumulator. Keep reused operands live. Reset an accumulator only on the first reduction chunk. Avoid assigning the same MTE1 → M event to independent live A and B transfers.

**UnitFlag.** An eligible MMAD/FIX sequence can use the hardware unit protocol. An arch2201 pattern uses MMAD flag 2 on intermediate chunks, 3 on the final chunk and a matching FIX flag 3. Verify traversal order, output mode and the number of published and consumed units, especially for partial rows. Otherwise retain explicit M ↔ FIX events. L1, L0 operands and cross-core output publication still need their own ordering.

**One AIC and two AIVs.** In the probe's mode-2 relay, the AIVs write disjoint halves of GM slot `s = generation % D`. Each publishes ready ID `s` on MTE3. The AIC waits for both producers, copies to L1 and releases ID `4+s` on MTE2 if another write will occur. Each AIV can prefetch into a free UB slot before waiting to overwrite GM. This example uses D from 1 to 4. Verify participation and fanout for other modes. A lane with no valid tail elements may still owe a notification.

**Scalar.** Inspect `WaitEventImpl` for the installed target. Some cross-core waits on dav_c220 lower to `wait_flag_dev` and block issue. Queue independent work before that point. Distinguish instruction submission, DMA completion and the peer's return from wait.

**Task boundaries.** When independent rows repeatedly drain and refill, move the next row's first stage ahead of the previous row's last consumer if the operands permit it. Keep both rows' live indices, output identities, tail widths and reduction states. Carry slot parity as `next_first = (first + produced_tiles) % D`. Reset only after a complete drain. Preserve the reduction order within each row.

## 6. Validate that the gap closed

Trace 0, 1, D−1, D, D+1, several wraps, odd and even tails, inactive lanes and partial final waves. Check every live slot and each outstanding token. Test changed-input replay. For periodic work of period P and assignment step S, a worker visits only `P / gcd(P, S)` phases. Check late workers separately.

Use a diagnostic copy to timestamp existing waits with `get_sys_cnt()` without inserting new full barriers. Measure several consecutive starts or completions of the limiting stage. A shorter wait can simply move the stall to the next input. Confirm the change with uninstrumented elapsed time and [absolute pipe times](profiling.md).
