# Vector throughput and UB layout

## Estimate service time

Start with the number of **native repeats** the instruction issues. A full 256 B arithmetic repeat usually covers 64 FP32 elements or 128 FP16 elements. The two conversions below each process 64 elements. Count reduction inputs. A partial final mask can still occupy a repeat.

The table gives steady-state slopes measured with 1 and 40 active AIVs on Ascend 910B3 with CANN 9.1. Entries are cycles **per native repeat on one AIV**, rounded to the supported rate. Use the fast layout described below. Fixed costs, DMA, waits and short dependent instruction chains must be accounted for separately.

| Instruction family | FP32 cycles | FP16 cycles | Elements per cycle, FP32 / FP16 |
|---|---:|---:|---:|
| `vabs`, `vadds`, `vmuls`, `vadd`, `vsub`, `vmax`, `vmin`, `vsubrelu` | 1 | 1 | 64 / 128 |
| `vmul`, square, `vaxpy` | 1 | 1 | 64 / 128 |
| `vrec`, `vrsqrt` | 1 | 1 | 64 / 128 |
| `vexp`, `vdiv`, `vsqrt` | 2 | 4 | 32 / 32 |
| `vmadd`, `vmla` with accumulator reuse | 4 | 4 | 16 / 32 |
| `vcmax`, `vcmin` (value only), `vcadd` | 7 | 7 | ≈9.14 / ≈18.29 |

For 8,064 elements, FP32 `vexp` issues 126 repeats at 2 cycles each. FP16 issues 63 repeats at 4 cycles each. Both need about 252 service cycles. FP16 can reduce transfer volume even when it leaves that compute time unchanged.

- **Conversion.** FP32 → FP16 round-to-nearest takes about `ceil(R / 2)` cycles for R repeats. The steady rate is 128 elements/cycle. FP16 → FP32 takes about R cycles, or 64 elements/cycle.
- **Fixed cost.** With a Vector barrier after every instruction, the fitted intercept increased by about 20 cycles for `vabs` and 28 for `vexp`. Accumulator tests included a barrier and had about 26 fixed cycles per iteration. Apply fixed costs per instruction where relevant, not per repeat.
- **Numerics.** `vrec` and `vrsqrt` are approximate. Check the error budget, zeros, signs, subnormals, infinities and NaNs before using them. Changing precision, replacing division with multiplication by a reciprocal, or splitting a fused operation may change rounding. Keep the caller's numerical contract.

## Predict address conflicts

For aligned full repeats on this target, use three 64 KiB UB banks as the placement model. Within each bank the 256 B phase is `(offset_bytes >> 8) & 1`. Track the actual addresses used in each repeat. For stride s in 32 B blocks, repeat j starts at `base + 32 * s * j`. A stride of 8 flips phase every repeat. A stride of 0 keeps it fixed.

| Access pattern | Observed cycles per native repeat for either type |
|---|---|
| `vmul`, distinct inputs | 1 for opposite source phases, 2 for equal phases. A same-source square measured 1 |
| `vaxpy` | 1 when input and accumulator phases differ, 2 when they match |
| `vmadd` or `vmla`, all operands advancing | 4 with mixed phases, 6 with all three equal |
| Same operations, second source repeat stride 0 | 4 with opposite first-source and accumulator phases, 5 with equal phases |

Start by separating simultaneous MTE2 writes, Vector accesses and MTE3 reads across banks. Disjoint byte ranges can still contend. For two advancing sources, try shifting one by 256 B. For a broadcast source, follow the relative phase across repeats. Splitting at a multiple of 512 B preserves the starting phase. Recheck usable capacity and overlap after padding.

Validate with `ResourceConflictRatio`, absolute Vector time and kernel time. The vector conflict counters alone cannot establish DMA utilization. A smaller tile can reduce conflicts yet introduce more loads and handshakes.

## Protect dependencies

With manual synchronization, retain the required barriers for RAW, WAR and WAW hazards. Interleave independent branches or stages when possible. For disjoint halves, consider `op1(L), op1(H), op2(L), op2(H)` if dependencies permit. A throughput measurement cannot establish a safe producer-to-consumer delay. Test the shortest repeat count, partial masks and long streams after any scheduling change.

## Recalibrate on the target

Use the same single-device setup as the [copy probe](copy.md). Install msprof and use Python 3.10+ with NumPy, PyTorch and torch_npu. From the skill directory, choose a new output directory for each run.

```bash
python3 scripts/vector_rate.py --cores 1 --ops abs mul exp convert --out /tmp/asc-rate
python3 scripts/vector_rate.py --cores 40 --out /tmp/asc-rate-full
```

[The driver](../scripts/vector_rate.py) builds [the AIV kernel](../scripts/vector_rate.asc), checks output values, and profiles paired launches with PipeUtilization. It reads hardware cycles directly. For each repeat count R, divide `aiv_total_cycles` by the number of active blocks and compute

```text
cost(R) = median((cycles_2048 − cycles_256) / (2048 − 256))
cost(R) ≈ fixed + cycles_per_repeat × R + odd_repeat_cycles × (R mod 2)
```

Pairing removes one-time setup, transfers and drain. Fitting across repeat counts separates per-iteration costs from sustained throughput. The odd term captures the conversion tail and the alternating cost of some broadcasts. In `rates.csv`, dtype is the input type. Phase bit 0 selects the second source's starting phase, bit 1 selects the destination's, and the first source starts at phase 0. Check residuals and repeatability before using a simple rate. For a common 64-element basis use `cycles_per_64`.
