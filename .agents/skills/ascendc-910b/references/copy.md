# Select and measure data movement

## Select by source and consumer layout

| Path | Start with | Verify |
|---|---|---|
| GM → L1, unchanged layout | `asc_copy_gm2l1` | Three arguments use bytes. Six arguments depend on pointer type |
| GM → L1, ND input | `asc_copy_gm2l1_nd2nz` | N, D, source pitch, NZ column pitch, matrix count and matrix stride |
| GM → L0A/B | `asc_copy_gm2l0a`, `asc_copy_gm2l0b` | Operand format, repeat limit, and reload cost if reuse through L1 is lost |
| L1 → L0A/B | Load2D, `_trans` or Load3D overloads of `asc_copy_l12l0a/b` | Fractal order, transpose, start, extent, channels and feature-map state |
| GM ↔ UB | `asc_copy_gm2ub`, `asc_copy_ub2gm` | Contiguous bytes per burst, gaps, count and tail access |

### Overload trap

On CANN 9.1 arch2201, the following calls select different instructions. Both copy eight 512 B regions, skipping 512 B between them, provided the FP16 data already has the required layout. Inspect the installed [C API declarations and implementation](links.md) when changing pointer type.

```cpp
// dst and src are half pointers. The void-pointer overload uses 32 B blocks.
asc_copy_gm2l1(static_cast<__cbuf__ void *>(dst), static_cast<__gm__ void *>(src),
               8, 16, 16, 0);  // burst count, length, source gap, destination gap
// The typed overload uses 512 B FP16 fractals.
asc_copy_gm2l1(dst, src, 0, uint8_t(8), 2, 0);  // base index, count, source stride, destination gap
```

Write the addresses of two successive fractals and the first after a column change. Check `(base + row * pitch) % 512` across the panel. A fractal stride cannot express arbitrary byte gaps. Load3D has its own input layout contract. Verify element order with asymmetric data.

A three-argument `asc_copy_gm2ub` on this target truncates the byte count to whole 32 B blocks. A 34 B transfer moves 32 B. For a partial block use a supported aligned-copy interface with the actual source length and room for destination padding. Never round up into unreadable source memory.

## Choose a starting point

Hot FP16 reference rates on a 910B3 with CANN 9.1, 20 groups of one AIC and two AIVs, 64 KiB per group per transfer. Each active AIV handles 32 KiB. Each row measures one direction in isolation. GM → L0 rereads a fixed source. L1 → L0 reuses an already loaded panel.

| Path | Approximate chip-wide TB/s | When to test it |
|---|---:|---|
| GM → L1 continuous / fractal | 4.8 / 4.8 | Layout is already usable |
| GM → L1 ND2NZ single / batched | 3.7 / 3.7 | Source needs conversion |
| GM → L0A / L0B | 5.6 / 4.5 | Little reuse, suitable source format |
| L1 → L0A / L0B | 8.9 / 4.5 | Measure A and B separately. Tested 2D, transpose and 3D paths were close within each destination |
| GM → UB / UB → GM | 5.4 / 3.8 | Measure one-way service before testing overlap |

**Alignment.** In a 64 KiB ND2NZ test with 256 FP16 columns, a 32 B shift from a 512 B aligned source reduced throughput from about 3.7 to 0.92 TB/s. Plain contiguous copies were much less sensitive. For strided reads, test contiguous segments of at least 512 B where the layout permits. Keep useful bytes constant when comparing alternatives.

**Concurrency.** With hot independent AIC reads and AIV copies, a 2:1 read/write workload sustained about 7 TB/s combined, around 4.65 read and 2.32 write. This is a measured operating point. Use comparable directions, transfer sizes and core counts. With a real producer-consumer link, sweep slot count and transfer size together. Small handoffs can remain issue-bound even with more slots.

**Working set.** Count all simultaneously active inputs, outputs and shared slots. Compare a hot ring with a rotating large ring and check HBM counters. To test address concentration, vary the per-group pitch alone. Verify the effect of a power-of-two stride before attributing a slowdown to conflicts. For streaming inputs, evaluate supported bypass policies separately from the shared workspace.

## Reproduce

Use the project's device reservation procedure. Load CANN with `bisheng`, `ld.lld`, AscendCL, NumPy, PyTorch and torch_npu available. Run from the skill directory with one assigned device visible. Use a new output directory per run.

```bash
python3 scripts/copy_bw.py --suite smoke --groups 1 --out /tmp/asc-smoke
python3 scripts/copy_bw.py --suite cube --ops gm_l1 nd_nz nd_batch --out /tmp/asc-cube
python3 scripts/copy_bw.py --suite l2 --ops v_copy mix_copy mix_nz --out /tmp/asc-l2
python3 scripts/copy_bw.py --suite relay --out /tmp/asc-relay
```

- [copy_bw.py](../scripts/copy_bw.py) builds the [standalone kernel](../scripts/copy_bw.asc). Use `smoke` for one shape per path, `scale` for 64 KiB with variable `--groups`, and `all` for the cube, L2 and relay sweeps. The largest ring uses about 1 GiB of device tensors plus host storage. Use `--ops` to narrow the sweep.
- `v_copy` forwards data using one or two UB slots. `v_rw` uses independent read and write sources. `mix_copy` adds concurrent AIC reads. `mix_nz` uses AIC ND2NZ. In `relay` and `relay_nz` the AIC consumes actual AIV output with one to four GM slots and two UB slots.
- The probe checks values outside timing. It exposes L0 through multiplication by an identity matrix and FIX. Use `--mib 128 --rounds 11` for the reference settings. Check stability by varying work per launch.
- In `summary.csv`, `kib` is KiB per group per leg per iteration. `cols` counts FP16 elements, `stride` is a source pitch multiplier and `offset` is a source byte offset. `read`, `write` and `mte1` are payload bytes per launch. `TBs` divides their sum by median device time. Compare P10 and P90. The timing includes any initial panel fill, which is excluded from loop payload.
