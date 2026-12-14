# Ascend 910B execution model

The target is arch2201. An AI Core operating in Cube mode (AIC) and a vector core (AIV) have separate local storage and execution resources. Scalar issues instructions into queues. Issuing a copy does not imply that its bytes are ready. A previously issued operation can keep running while Scalar waits.

## Follow a tile

| Role | Input | Compute | Output |
|---|---|---|---|
| AIC | GM → MTE2 → L1 → MTE1 → L0A/B | Matrix multiplies L0A and L0B into L0C | FIX transfers or converts the accumulator to GM or L1 |
| AIV | GM → MTE2 → UB | Vector operates on UB | MTE3 writes UB to GM |

These are common paths. Some formats also support direct GM → L0 transfers. Check the actual overload, alignment and instruction for the target architecture in the [SDK](links.md). Transfers with the same engine name on separate cores can contend for the same cache or memory interface.

A mixed 1C2V kernel can have the AIVs prepare future inputs while the AIC computes and returns earlier results. The two roles can exchange data through a shared GM workspace with a publication and reuse protocol. A hot workspace still consumes cache bandwidth. Count each write and each reader.

## Scope and capacity

| Address space | Scope | Common usable budget on arch2201 | C++ qualifier |
|---|---|---:|---|
| GM | Device or mapped memory | Allocation size | `__gm__` |
| L2 | Shared cache | Depends on device and other users | Accessed through the memory path |
| UB | Per AIV | 192 KiB − 256 B = 196,352 B | `__ubuf__` |
| L1 | Per AIC | 512 KiB − 256 B = 524,032 B | `__cbuf__` |
| L0A, L0B | Per AIC, separate | 65,536 B each | `__ca__`, `__cb__` |
| L0C | Per AIC | 131,072 B | `__cc__` |

Check the SDK's `include/utils/base/sys_constants.h`. Subtract any extra scratch, alignment gaps and runtime reservations. Pointers into different local spaces can have the same numeric offset. Local memory on another core is a different allocation.

- **UB.** Reason about the three 64 KiB banks and the alternating 256 B bank-group phases at the time of each access. See [vector layout](aiv-microarch.md).
- **L1 and L0.** Match the input layout of the next instruction. A contiguous ND matrix and a sequence of packed 16×16 FP16 fractals can have identical byte counts and different element order.
- **L2 and HBM.** Separate chip-wide core requests from controller bytes. Registered host memory also involves host DDR and the interconnect. Check the platform's cache policy before using bypass aliases or hints.

## Launch geometry

A common 910B3 has 20 AICs and 40 AIVs. Query available resources at preparation time. For the bundled 1C2V probe, the AIC group is `GetBlockIdx()`, the AIV group is `GetBlockIdx() / 2`, and `GetSubBlockIdx()` selects the lane. Check the kernel type and launch ABI before reusing this mapping. An AIV-only launch counts vector cores directly.

Use one consistent mapping for the host grid, all device roles, future prefetch addresses and workspace offsets. See [development](development.md) for partial waves.

## Units that affect scheduling

- A 32 B DMA block, a 256 B full-width vector repeat and a 512 B FP16 matrix fractal describe different interfaces. Conversion and reduction instructions can use different input and output footprints.
- On the tested 910B3, `get_sys_cnt()` is a 50 MHz system timer. At 1.8 GHz, a tick spans 36 core cycles. Frequency can change. Prefer PMU core cycles for instruction throughput and use the system timer for longer intervals.
- Compare a per-core byte count with per-core bandwidth. Use aggregate bytes for chip-wide throughput. Add service demands on the same pipe before deriving the [target tile interval](pipelines.md).
