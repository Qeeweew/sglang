# DeepSeek V4.1 on Ascend 910B

This backend serves DeepSeek V4.1 on Ascend 910B. Routed MXFP4 experts remain
compressed on the NPUs, and Engram uses registered compressed host tables.
See the [910B deployment guide](../../../../../../examples/ascend/deepseek_v41/README.md)
for the Docker build, topology selection, and benchmarks.

The current target is Ascend 910B3, CANN 9.1, and a Torch/Torch-NPU installation
with matching ABIs. Native host compilation requires GCC 13+, CMake 3.22+,
CANN development headers, and libnuma (used for registered Engram memory).
The source checkpoint has FP8 dense weights with 32x32 E8M0 scales and MXFP4
routed experts. The backend also recognizes the target-only
[`quarot_h32_int4_g32_v1` export](../../../../../../examples/ascend/deepseek_v41/quarot-g32.md).

## Layout

| Path | Responsibility |
| --- | --- |
| `attention/` | Attention, Q/K projections, BF16 KV and INT8 Indexer pools |
| `prefill/` | CED prefill and bounded SWA replay |
| `dspark/` | Draft attention, KV injection and target verification |
| `moe.py`, `parallel.py` | Resident MXFP4 experts, bounded scratch and DP collectives |
| `checkpoint.py`, `dense_weights.py`, `linear.py`, `engram.py` | Checkpoint loading and persistent weight layouts |
| `sglang.kernels.ops` | Python operator contracts and prepared invocations |
| `sglang.kernels.jit.ascend.native` | Ascend C sources, C++ bindings, and launch plans |
| `sglang.kernels.jit.ascend.runtime` | Library loading and explicit device preparation |
| `sglang.kernels.jit.ascend.builders` | Incremental host builds and immutable publication |
| repository `3rdparty/deepjit` | Pinned compiler/cache/loader dependency |

The adapters are wired at SGLang definitions and factories. There is no global
patch installer or runtime Python source rewriting. Set `SGLANG_DSV41_910B=1`
before importing SGLang to select this implementation. Other launches retain
their existing implementations.

## Prepare the container environment

Run these commands from the SGLang repository root:

```bash
bash examples/ascend/deepseek_v41/prepare_env.sh
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export DSV41_PYTHON="$PWD/build/dsv41-venv/bin/python"
"$DSV41_PYTHON" -m sglang.kernels.jit.ascend.build \
  --output "$PWD/build/dsv41" --jobs 2
```

The environment script exposes the installed NPU wheels and installs `blake3`
and the V4.1 `deepseek-recipe==0.2.0` prompt/parser dependency. Set
`DSV41_BASE_PYTHON` or `DSV41_VENV` to select another base interpreter or
environment directory. `DSV41_PYTHON` can select an existing environment.
The launch check verifies that SGLang imports from this checkout.

## Serve on eight NPUs

```bash
export DSV41_MODEL_PATH=/path/to/DeepSeek-V4.1-checkpoint
bash examples/ascend/deepseek_v41/serve.sh --check-only
bash examples/ascend/deepseek_v41/serve.sh
# For attention DP4/TP2
DSV41_ATTN_DP_SIZE=4 bash examples/ascend/deepseek_v41/serve.sh
```

Both profiles use MoE EP8, separate shared experts, DSpark, CED, encoder and
decoder SWA replay, and target/draft NPU Graph. Attention DP8/TP1 uses a 4,096-token
local prefill chunk. Attention DP4/TP2 uses 8,192. Both default to a 1,048,576-token
context limit, 64 global running requests, automatic KV sizing, and memory fraction 0.88.

`serve.sh` defaults to `DSV41_ATTN_DP_SIZE=4` with `SGLANG_OPT_DSV41_GROUP_CP2_DP2=1`,
running interleaved prefill and request-sharded decode, target verify, and draft
on the DP4 service profile (set `SGLANG_OPT_DSV41_GROUP_CP2_DP2=0` for Attention TP2). Each lane uses all
attention heads and returns its own rows from EP8. The vocabulary head,
embedding, and Markov output weights retain their existing shards. Group
collectives gather model outputs and mirror changes to the request caches.
With `SGLANG_OPT_DSV41_NPU_PEER_COMM=1`, the TP2 gather writes compressor
projections and paired model outputs directly to their destination tensors,
and gathers SWA updates in layer-major order. Forward, verify commit, and
target-hidden injection use separate IPC communicators. Draft KV injection
projects half the rows per lane, then gathers the rotated KV before updating
the mirrored draft buffers. HCCL handles peer-disabled, multi-stream,
cross-host, and over-capacity calls. This mode requires TP8, attention DP4/CP1, EP8, MoE A2A
`none`, and `--enable-dp-lm-head`. A step coordinated with prefill uses the prefill
MoE layout so all ranks enter the same collectives.

For a smaller HTTP smoke check, the context and request budgets can be overridden:

```bash
DSV41_CONTEXT_LENGTH=8192 DSV41_MAX_TOTAL_TOKENS=8192 \
DSV41_MAX_RUNNING_REQUESTS=8 DSV41_PREFILL_CHUNK_SIZE=4096 \
  bash examples/ascend/deepseek_v41/serve.sh
"$DSV41_PYTHON" examples/ascend/deepseek_v41/smoke.py
```

Add `--parallel-requests 8 --prefix-replay --output build/checks/dsv41-http.json`
to the smoke command to check concurrent generation and a repeated long prompt.

Weight loading uses SGLang's progress display on rank 0, with separate target
and draft bars that advance as tensors are consumed. Normal logs keep model
and memory summaries; `--log-level debug` also shows per-layer expert storage,
Engram backing details, and checkpoint read timings.

With the source checkpoint, target/draft dense and shared expert weights use W8A16 G256. Checkpoint FP8
weights are converted to INT8 at load time, then repacked with raw FP16
scales into N16 layout. Dense layers and the model boundary stay BF16. MoE EP8 input gather uses
default HCCL `all_gather_into_tensor`, while the local shared expert runs
independently on an auxiliary NPU stream during decode/verify
(`SGLANG_OPT_DSV41_NPU_MOE_OVERLAP=1`, default) and joins before the 40-worker
TP1 `PeerMoE` return boundary (`peer_moe_finalize_return`), which writes the
combined BF16 output directly for the decoupled closed-loop `mega_mhc` kernel. Source MXFP4 routed experts use
FP16 activations for both target and draft projections and write FP16 for
FP32 weighted combine; shared is added once on its owner at the return boundary.

The G32 checkpoint instead selects signed INT4 × INT8 grouped GEMM for the
target experts without any environment switch. Both shared and routed target
projections use fused FP32 block-Hadamard + per-token A8. Shared weights use
per-output-channel W8 and native Torch-NPU `npu_quant_matmul`. Draft/MTP is
unmodified. G32 routed weight reads use the same L2 bypass as MXFP4. Both
gate/up projections, the SwiGLU output and both down projections use BF16.
The routed GEMMs apply FP32 channel and token scales before rounding to BF16.
In deep prefill (>= 3 M-tiles per active expert), G32 routed weight reads stay
cached in L2 for cross-M-tile reuse and large prefill outputs bypass L2.

W8A16 uses two Vector lanes per Cube. Each lane loads INT8 and FP16 scales,
then writes the decoded panel to a double-buffered GM workspace. Cube imports
it into L1 before reusing the slot. Every row tile decodes the weight again;
the workspace round trip alone moves four logical bytes per weight element
per row tile. These bytes need not reach HBM if the workspace hits in L2.
For a single row tile, automatic planning compares the weight work and
number of K panels on the busiest Cube, rather than requiring a full first
wave. Explicit plans and multi-row-tile prefill keep the previous selection.
Native prepare selects and validates the tile, allocates missing output, and
prepares the JIT entry before Graph capture. Launch uses the returned tile and
requests scratch for the active Cube workers, retaining both slots per worker.

W8A16, grouped GEMM, attention, QLI, mHC projection, router bucketing and
DSpark schedule allocate private scratch in the C++ launch on the current
stream. Prepare does not reserve these buffers. `raw_alloc_with_stream` uses
the same Torch-NPU caching allocator as tensor allocations without constructing
a temporary tensor. Sequential operators can reuse its storage; during capture
the graph pool owns the recorded addresses. Replay does not allocate scratch.
Explicit buffers, where supported, are caller-owned and must survive captured use.
Do not overlap replays that alias a shared graph pool. Outputs and state that
cross operator boundaries (including routing metadata, peer communication and
KV) retain their existing ownership and ordering contracts.

Attention and C1/C2 KV use BF16. Indexer keys use INT8 with FP16 scales.
Engram tables retain FP8/E8M0 storage on the host. The resident MoE route
uses Vector TopK followed by one local bucket kernel with INT32 metadata.
Grouped GEMM bypasses L2 for packed MXFP4 weight reads in decode and prefill.
The FP16 handoff between AIV and AIC stays cached. This avoids filling L2
with streamed weights but can increase HBM reads when weights would otherwise
be reused from L2 across M tiles or calls.

Resident MoE prefill processes at most 8,192 tokens per window. Scratch covers
all six routing slots per token, and kernels read the live EP row count on
device. CP2+DP2 SUM_LEN prefill skips idle EP rank blocks during MoE compute
and restores the full layout for reduce-scatter.
Bounded replay uses the model's approximate SWA recovery. In the 1017 layout,
layer 20 writes compressed KV and index keys for the uncached suffix and
builds SWA KV for the whole extend, including encoder replay rows. Its Indexer
queries, attention and MoE run on the decoder replay tail. Those queries use
the source's full SWA history and the original per-request window floors.
The backend identifies contiguous tails from the scheduler's CPU lengths and
copies the slice so the compact rows can outlive the full prefill allocation.
Disjoint tails and masked SWA history use the shared `row_copy` kernels. Gather
fills invalid rows. Scatter skips invalid indices and writes repeated
destinations in source order.

With request-private SWA enabled, DSpark target verification reads accepted
history from each layer's ring and the current six provisional rows from the
verify bucket. Accept commits only the selected prefix to the ring. The standard
910B serve profile enables both optimizations with the native build in `build/dsv41`.

## Native operator library

[`components.json`](../../../../kernels/jit/ascend/native/components.json) maps each
component to its source directory and any files it shares across operator groups.
DeepJIT uses the component-relative names in the published snapshot. Python
operators live in `sglang.kernels.ops`. In each component, `binding.cpp` checks tensor
contracts, `launch.cpp` selects a prepared kernel on the current stream, and
the `.asc` entry runs the device pipeline.

| Computation | Native components |
| --- | --- |
| Dense and expert projections | `projection`, `quant_gemm` (`w8a16_dense` / `w8a16_grouped` INT8 G256 BF16/FP16, `mxfp4_grouped`, and `int4_g32_grouped`) |
| Indexed row gather and scatter | `row_copy` |
| Format conversion | `fp8_weight`, `mxfp4_weight`, `h32_quant` (H32 transform and token quantization for both shared and routed projections) |
| Attention, KV and index selection | `attention`, `qli`, `position_quant`, `compressor`, `page_metadata` |
| Routing, activation and model-specific operations | `router`, `moe_routes`, `elementwise`, `mhc`, `engram`, `engram_ops` |
| Speculative decoding and communication | `dspark_schedule`, `dspark_markov`, `peer_all_reduce` |

`quant_gemm/common/schedule.h` maps compact route records to the same sequence of
tiles on the Cube and both Vector lanes across all grouped expert formats, using
wave-rotated contiguous N-tile chunks in prefill when `Ntiles` is a multiple of
the worker count to avoid cold-activation L2 stampedes and preserve L1
activation reuse. `quant_gemm/common/bridge.h` shares the batched cross-core panel
handoff and per-core L2 stride skew across formats.
`common/cube.h` owns the 910B short-MMAD barrier and the 16-bit L1 operand
imports. `common/device.h` supplies typed UB byte offsets and immediate
same-core event handoffs. Each pipeline assigns its own event IDs and owns its
split-phase and cross-core synchronization. On the host, `common/actual_entry.h`
caches geometry-specialized JIT handles per thread.

## Build and deployment boundaries

ABI 43 registers operators under `torch.ops.sglang_ascend` and custom classes
under `torch.classes.sglang_ascend`. Rebuild the extension and restart workers
when upgrading from an earlier ABI.

The native builder publishes `libdsv41_kernels.so`, its manifest, and source
snapshots under immutable version directories. Keep the whole publication,
not just the shared library. `DSV41_NATIVE_DIR` chooses a publication;
`DSV41_JIT_CACHE_DIR` chooses a cache shared by the ranks on the node.

Native ABI 38 decouples `peer_all_reduce` (`peer_moe_finalize_return` TP1 EP8 direct-write return) from `mhc` so all target layers run closed-loop `mega_mhc`, and unifies `mhc_stats` onto the shared V4.1 mixed AIC+AIV Cube+Sinkhorn pipeline. Native ABI 36 adds QLI group-union sparse consumer indexing (`qli_union_bytes`, `union_buffer`, `reuse_union`) with 1M+ windowed bitmap support, asymmetric L0C `kQueries=6` packing, and zero-loss threshold TopK (ABI 35 added fused KV norm+RoPE+store, dual BF16 scatter, compressor prepare+RoPE+scatter, and fused index K norm+RoPE+quant+scatter). The library
also exposes TP2 Peer Group Gather with 8 MiB IPC regions (added in ABI 33)
and indexed row gather and scatter, and attention accepts a verify ring
argument. CMake builds the host extension. The router produces grouped GEMM
metadata on the device.
AICore kernels compile through DeepJIT for the model geometries actually bound.
Prepare and warm them before Graph capture; hot calls and replay do not compile.
Warm eager prefill and encoder replay geometries as well before measuring
performance; their first use may prepare additional JIT entries.
A cold cache needs the CANN compiler. Rebuild when Torch ABI, bindings, SDK, or
vendored headers change, and restart the processes after rebuilding.

`AscendMarkovStep` uses the optional `dspark_markov` component on either side
of the existing candidate all-gather. For greedy FP32 steps without saved
logits the local kernel reads row-strided BF16/FP32 logits and bias, adds in
FP32 and selects the first winning token in each vocabulary tile. Wide shards
reduce tile winners on the same device before exchanging the usual single
`(score, bitcast token ID)` per row. The final rank merge emits INT64 tokens.
There is no TP-specific path. Sampled steps, saved logits and unsupported
types use the original Torch local selection; strided gathered packets use
the original Torch merge. Compatible publications fall back for each missing
optional operator. Use the ordinary eager draft warmup or explicitly prepare with
`torch.ops.sglang_ascend.precompile_dspark_markov()` on the initialized current NPU
before standalone Graph capture.

Target attention uses `elementwise.split_rms_norm` (dispatcher:
`torch.ops.sglang_ascend.split_rms_norm`) for packed WQKV-A. In one launch, paired
vector workers normalize the two row segments using their own weights and
epsilons. Outputs are contiguous BF16 matrices; WQ-B, the indexer and the
KV path consume them unchanged. Both target prepare entry points share this
path. The adapter keeps the vendor norms for separate projections, older
publications, unsupported layouts/widths, and above the measured 2,048-row
range. An eager warmup prepares the JIT; for direct graph capture, use
`precompile_elementwise("split_rms_norm", rows, q_width, vector_cores,
second_width=kv_width)` before capture.

Wheel/sdist build hooks copy DeepJIT into package data, including its license
and source identity. Editable checkouts use the single root `3rdparty` tree.
Native source and CMake files are package data; host binaries are built for the
deployment environment and are not committed.

Validation commands and current coverage are documented in
[`test/ascend/dsv41/README.md`](../../../../../../test/ascend/dsv41/README.md).
