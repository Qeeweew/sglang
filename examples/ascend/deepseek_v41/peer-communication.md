# 910B 上的 TP2 组内收集与 EP8 MoE 返回

设置 `SGLANG_OPT_DSV41_NPU_PEER_COMM=1`，使用 `serve.sh` 的默认 `DP4(CP2/DP2) + EP8` 或 `DP8/TP1 + EP8` 配置。前者默认开启 `SGLANG_OPT_DSV41_GROUP_CP2_DP2=1`，Attention DP4 分四组，每组两卡，组内 Prefill 用 CP2、Decode 用 DP2（Attention TP=1）；关闭该开关回退传统 DP4/TP2 时，Attention TP2 AllReduce 与 MoE 返回自动回退 HCCL。该通信开关默认关闭，便于与 HCCL 做同配置 A/B。需要重新构建 native 扩展：

```bash
PYTHONPATH=python build/dsv41-venv/bin/python -m sglang.srt.hardware_backend.npu.dsv41.kernels.build \
  --output build/dsv41 --jobs 4
SGLANG_OPT_DSV41_NPU_PEER_COMM=1 DSV41_ATTN_DP_SIZE=4 \
  bash examples/ascend/deepseek_v41/serve.sh
```

DP8 使用相同开关，并设置 `DSV41_ATTN_DP_SIZE=8`。第一次 EP gather 传 BF16。原 MXFP4 target 在 router 之后将 shared/routed 输入转为 FP16，routed down 输出 FP16。G32 target 的 routed down 输出 BF16。两种格式的 shared down 输出和 peer 传输的 partial 均为 BF16。

支持同一主机、每进程一张 910B、BF16 ND 张量、hidden=5120。EP8 MoE 返回按本卡 padded token 行数判断容量，每卡最多 128 行（全局 1,024 行），超出容量时自动使用 HCCL ReduceScatter。并发 forward / multi-stream 路径保留 HCCL；共享一个 communicator 的 eager 调用与 Graph replay 必须串行，所有 rank 的 collective 顺序一致。

## EP8 MoE 返回与 TP2 Group Gather（与 mHC 完全解耦）

1. **EP8 MoE 返回（`peer_moe_finalize_return` / `peer_moe_return`）**：
   - route combine 在 FP32 中按原顺序加权，直接将本卡有激活路由的 BF16 partial 写入 16 MiB IPC 通信区，并在每个 channel 信号上携带活性行位图跳过空行。
   - 每张卡仅读取自己负责的 1..128 行对应的 8 份贡献（按 `(rank + step) % 8` 错位预取，跳过未激活 rank），严格按 rank 顺序在 FP32 中求和并舍入到 BF16，再加一次本地 shared expert，**直接写出到目标 `output [rows, 5120]`**（无中间 returned 缓冲和 TP2 restore 搬运）。
   - 该核仅负责通信、combine 与 shared add，**不耦合 mHC**；其输出 `y [rows, 5120]` 驻留在 192 MiB L2 Cache，紧接着由独立的 `mega_mhc` 核闭环完成残差更新、下层输入 RMSNorm 与下层 `next_stats` 投影/Sinkhorn。
   - MoE 输入使用默认 HCCL `all_gather_into_tensor`；固定尺寸 Decode/Verify 在辅助流异步执行本地 Shared Expert（`SGLANG_OPT_DSV41_NPU_MOE_OVERLAP=1`，默认开启），在 MoE 返回前汇合。
2. **TP2 Group Gather（`peer_group_gather`）**：
   - 在 `DP4(CP2/DP2)` 拓扑下，组内两卡使用 8 MiB IPC 区域直接将压缩器投影、Target 与 Draft 模型出口以及 SWA 更新写入目标布局，双张量调用直接写入独立输出，省略奇数批次 padding。
   - Peer 通信关闭、跨主机、多流 forward 或超出 8 MiB 有效负载容量时自动回退 HCCL；交错 Prefill 的模型边界继续使用 HCCL。

## 数据和同步

每组 communicator 的资源由 RuntimeContext 持有。TP2 Group Gather 和 EP8 MoE 返回分别使用每卡 8 MiB 和 16 MiB 的独立 ACL 区域，避免导出 PyTorch allocator 中同页的其他数据。使用 ACL export key、bare TGID 白名单和带 peer access 的 import。Group Gather 为 forward、verify commit 和 Draft KV 注入分别持有 communicator。地址表、IPC 映射、编译和 kernel handle 都在 eager warmup 中准备，capture / replay 只发射算子。

TP2 Group Gather 使用 16 个 AIV worker，EP8 MoE 返回使用 40 个 AIV worker，启动时均指定批调度（`schemMode=1`）：等本卡有足够资源再整组调度，避免部分 worker 已经开始轮询、其余 worker 却因争用无法运行。此设置不影响非 peer 算子。

每条控制信号独占 512 字节。设备维护 epoch，Graph replay 不需要 CPU 修改计数。首轮 epoch 为 1；只有 leader 跨卡检查上一轮 `free`，避免所有 AIV 争用同一控制行；未完成的 collective 在设备端超时后 trap，不返回部分结果。

销毁时先退休设备工作，CPU group barrier，关闭全部 import，再 barrier，最后关闭 export 和释放 allocation。必须先退休引用这些地址的 Graph，再销毁 group / RuntimeContext。

## 验证与测量

公共入口在 `sglang.kernels.ops.communication.npu_peer_collectives`（`npu_peer_group_gather`、`npu_peer_moe_return`）；group 与缓冲区管理在 `srt.hardware_backend.npu.dsv41.peer_collectives`。

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
peer_native_dir=$(dirname -- "$(readlink -e -- build/dsv41/libdsv41_kernels.so)")
PYTHONPATH=python TASK_QUEUE_ENABLE=0 OMP_NUM_THREADS=1 \
DSV41_NATIVE_DIR="$peer_native_dir" \
  build/dsv41-venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=8 \
  test/manual/kernels/bench_npu_peer_all_reduce.py \
  --stress 512 --iterations 50 --output build/perf/peer-collectives.json
```

在两张空闲卡上单独验证 TP2 Group Gather、Graph replay 和 Draft KV 注入（先用 `npu-smi info` 确认卡空闲）：

```bash
ASCEND_RT_VISIBLE_DEVICES=6,7 PYTHONPATH=python:test/ascend TASK_QUEUE_ENABLE=0 \
SGLANG_DSV41_910B=1 DSV41_NATIVE_DIR=build/dsv41 \
  build/dsv41-venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 \
  --module dsv41.kernels.operators.test_peer_group_gather
```
