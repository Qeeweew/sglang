# 流水与同步设计

## 从缓冲区所有权开始

每个缓冲区都有生产者、消费者和允许覆盖的条件。先列出两个表，再安排指令发射顺序。

| buffer | 空间/类型 | offset bytes | capacity bytes | 对齐 | 生产者→消费者 | 归还条件 |
|---|---|---|---|---|---|---|
| input[s] | UB | 静态公式 | tile容量 | SDK要求 | MTE2→V | V末次读取完成 |
| output[s] | UB | 静态公式 | tile容量 | SDK要求 | V→MTE3 | MTE3读取完成 |

| actor | producer pipe→consumer pipe | ID | 保护对象 | 首次状态 | 发布/等待位置 | 尾轮处理 |
|---|---|---|---|---|---|---|
| AIV | MTE2→V | 按slot分配 | input ready | 待生产 | copy后/compute前 | 消费实际ready |
| AIV | V→MTE2 | 按slot分配 | input reuse | free或首用豁免 | 末次读取后/覆盖前 | 退休pending credit |

事件身份按 actor、producer pipe、consumer pipe、ID 共同确定。相同 pipe pair 中同时存活的代次使用独立 ID。arch2201 常见本地事件范围为0..7，实际分配按所选 SDK 指令合同确定。

## 同步的层级

| 原语 | 建立的关系 |
|---|---|
| `pipe_barrier(pipe)` / `asc_sync_pipe(pipe)` | 指定引擎内部需要显式序列化的依赖 |
| `set_flag(src,dst,id)` / `wait_flag(src,dst,id)` | 同一角色内跨引擎生产完成与消费依赖 |
| `CrossCoreSetFlag` / `CrossCoreWaitFlag` | 对应 mode 与拓扑的跨核通知/等待 |
| MMAD/FIX 的 unit flag | 矩阵计算与结果搬出指令定义的协作协议 |
| host stream event | 任务完成与跨 stream 的依赖 |

set 在生产者引擎前序工作完成后发布 token。wait 约束消费者的后续工作。Scalar 可以提前发射独立工作，形成多个引擎的重叠。

## AIV：MTE2、Vector、MTE3 三阶段

每个 slot 对输入和输出分别维护 ready 与 reuse：

```text
输入：MTE2写入 → ready → Vector读取 → reuse → 下次MTE2覆盖
输出：Vector写入 → ready → MTE3读取 → reuse → 下次Vector覆盖
```

以下示例只处理完整 tile：`kTileBytes` 是编译期长度，GM 源范围足够且按元素对齐，UB 目的地址按 32 B 对齐。910B 三参 `asc_copy_gm2ub` 的长度单位是字节，但只能搬运完整的 32 B 块。

```cpp
static_assert(kTileBytes > 0 && kTileBytes % 32 == 0);
asc_copy_gm2ub(input_ub, input_gm, kTileBytes);
set_flag(PIPE_MTE2, PIPE_V, ::event_t(kInputReady));
wait_flag(PIPE_MTE2, PIPE_V, ::event_t(kInputReady));
// 此处发射读取 input_ub 的 Vector 指令。
```

尾块若只有 34 B，CANN 9.1.0 的上述实现按 `size / 32` 发射，只会搬 32 B；事件只保证顺序，不会补搬。改用 `asc_copy_gm2ub_align` 按实际有效字节数搬运，UB 为对齐填充留足空间，后续 Vector 只消费有效元素。不要把 GM 读取长度向上取整到 64 B。

slot 复用的另一方向同样显式建立：

```cpp
// Vector 对 input_ub 的最后读取已经排入。
set_flag(PIPE_V, PIPE_MTE2, ::event_t(kInputReusable));
// 下一次覆盖 input_ub 前：
wait_flag(PIPE_V, PIPE_MTE2, ::event_t(kInputReusable));
```

双缓冲的逻辑排布：

| 阶段 | MTE2 | Vector | MTE3 |
|---|---|---|---|
| 填充 | load0 | — | — |
| 进入稳态 | load1 | compute0 | — |
| 稳态 | load2 | compute1 | store0 |
| 稳态 | load3 | compute2 | store1 |
| 排空 | — | compute last | store last−1 |
| 完成 | — | — | store last |

表中阶段表达依赖次序。实际时间由各引擎服务需求决定。输入和输出采用独立 span，便于分别管理存活区间和提前归还。

## AIC：输入分层流水与结果流水

```text
GM ─MTE2→ L1[p] ─MTE1→ L0A/B[q] ─MMAD→ L0C ─FIX→ GM
```

| 资源 | ready关系 | reuse关系 |
|---|---|---|
| L1 panel | MTE2→MTE1 | MTE1末次读取→MTE2 |
| L0A/B operand | MTE1→M | MMAD消费完成→MTE1 |
| L0C accumulator | MMAD/FIX指令发布协议 | FIX消费完成及状态更新要求 |

L1 panel generation 与 L0 operand generation 分别计数。一次 panel 导入可能服务多个矩阵计算 chunk，各层 slot 根据本层代次轮转。

矩阵状态包括累加初始化、有效extent、LoadData布局、转置、padding/boundary和FIX转换模式。Scalar寄存器设置按对应引擎的可见性要求建立依赖。unit flag 的数值和时序从目标指令合同选取。

## AIC/AIV 之间的交接

为共享区的每个 slot 建立 `ready[s]` 与 `free[s]`：

```mermaid
sequenceDiagram
    participant P as 生产者组
    participant W as 共享slot
    participant C as 消费者组
    P->>W: 写入本代数据
    P-->>C: 写入完成后发布ready
    C->>W: 等ready后读取
    C-->>P: 最后读取完成后发布free
    P->>W: 等free后写入下一代
```

多个生产者共同填充一个slot时，ready覆盖整个生产者集合；各自写入范围、通知计数、接收者与fanout按mixed mode协议对应。消费者导入完成后可归还共享区，后续计算使用片上副本。

本地事件与跨核flag分开列表。共享slot代次、片上slot代次和输出代次分别推导，资源归还点对应实际最后读取。

## Scalar等待与发射顺序

arch2201 的部分 cross-core wait 实现落到 `wait_flag_dev`，会阻塞 Scalar。通知可以排在生产者 DMA 队列之后，但 wait API 的 pipe 参数不代表等待也由该引擎独立推进；以目标 SDK 实现或生成指令为准。因此既要看“引擎等什么”，也要看“Scalar 在等待之前已经发出了什么”。

将独立的下一阶段工作先排入对应引擎，再在实际消费/覆盖的位置等待，可让设备在Scalar等待时继续执行已发出的工作。

常见安排：

- 先排入已有数据的计算，再等下一份数据ready。
- 先排入另一输出slot的计算，再等当前共享slot归还。
- 在最后一次读取后尽早归还上游资源。

## 调整交接粒度与打破跨核同步墙

arch2201 上全局跨核 flag 握手（`CrossCoreSetFlag` / `CrossCoreWaitFlag`）存在固定延迟（910B3 实测约微秒级，~`1.1 µs`/次量级）。当单次交接的数据块较小、每核迭代轮数较多（如低算术强度的流式负载）时，逐块同步会直接成为吞吐墙，即使计算与 HBM 均未饱和，流水利用率也会被死锁在较低平台。

通用优化思路：

- **受 L2 预算约束的批量交接（Batched Handoff）**：在双槽结构下将多个连续 panel 打包为一个同步批（`2 槽 × SyncBatch × panel`），每批只做一次 `ready / free` 跨核握手，把同步次数缩减数倍。单批工作集上限应受片上 **L2 驻留预算**约束（确保全核 `workers × 2 × batch_bytes` 仍能被 L2 兜住，不溢出退化为额外 HBM 读写）；同时对总轮数极少（如单 tile）的核自动回退小批量，避免首块等待时间被放大。
- **分开验证改动变量**：将“多加 slot”“合并 `ready`”“合并 `free`”拆开对照。增加 slot 只提供前探深度、不减同步次数；合并 `ready` 延后首块可见时间；合并 `free` 延后归还。用同 payload 对照分别检查短流延迟、长流吞吐、scratch 容量与缓存占用，再到真实算子验收。测量方法见 [HBM、L2 与跨核等待](profiling.md#区分-hbm-l2-与跨核等待)。

## L2 缓存策略、多核步长与片上复用思路

### 1. 多核共享区步长打散（规避 L2 Slice / Set 别名冲突）

当多个协作组共享一块连续 GM workspace，且每核步长恰好是大 2 的幂（如 `256 KiB`、`512 KiB`、`1–2 MiB`）时，所有核在同一时刻读写各自 `slot 0` 的地址低位完全一致，会集中打到同一批 L2 Slice / Cache Set，造成“L2 命中率极高但延迟反而变慢”的内部排队现象。

- **解决思路**：在每核 workspace 步长末尾追加一个小的填充偏移（典型如 **`16 KiB`**），使原本为偶数倍 `16 KiB` 的单核步长变成奇数倍（与任意 $2^k$ 互质），且跨度不小于 4 KiB 页及常见单次 DMA burst 宽度。全卡额外内存仅数百 KiB，即可将多核并发读写均匀打散到全部 L2 Slice/Set。

### 2. 按复用度分层的条件 L2 Bypass

核心原则：**让“一次性流式大流量”绕过 L2，把 L2 留给“跨核/跨波次复用”的热数据（如跨核 bridge、共享激活）**。

- **只读流式权重**：当平均每份权重仅被读取极少数次（如单 M-tile 或每组行数很少的流式阶段）时，启用 L2 bypass 防止冲刷片上共享区；当多个 M-tile 跨核复用同一份权重（如大 M 阶段配合局部性 swizzle）时，应关闭 bypass 以利用 L2 命中。
- **写回型大输出**：当单次算子的输出字节数较大（如达到数十 MiB，足以冲刷 L2 有效工作集）时，对输出写回启用 L2 bypass，避免 write-allocate 把 L2 中正在使用的激活和跨核 bridge 驱逐出去。
- **反例边界**：不要对小粒度、跨步读的辅助数据（如短缩放因子条带）盲目启用 L2 bypass，实测往往损害小读效率。

### 3. 减少搬运次数与碎片

- **激活/输入 L1 常驻与全深度导入**：当单核在相同输入上遍历多个输出列块、且完整输入深度可装入 L1 剩余空间时，优先一次导入并常驻（或双缓冲全深度一次 `ND2NZ`），省去逐 panel 重复导入与碎片化格式转换。
- **大块连续写桥 + 消费端整理**：尽量让生产端按大块连续写出共享区，消费端用少量大 burst strided copy 装入 L1 完成交错/排布，减少碎 DMA 描述符开销。
- **提前预取与热循环标量轻量化**：在事件槽位允许前提下尽早发射下一代输入搬运以掩盖 HBM 延迟；热循环内用递推计数器替代高频取模和整数除法。

## 首轮、稳态与尾轮

首轮选择一种明确协议：预置free token，或让首次使用直接生产。稳态每次发布都有对应消费。尾轮根据实际pending状态退休资源。

分别推演0、1、2、3及多波任务，检查：

1. 实际参与的actor集合与任务映射。
2. 每个slot首次生产、最后消费和下一次覆盖。
3. 尾部尚未消费的ready/free。
4. 最后一次DMA、计算、FIX及消费credit的引擎退休。
5. 下一次调用或Graph replay开始时的状态。

auto-sync是入口编译计划的一部分。显式同步计划覆盖数据依赖、寄存器状态、scratch和尾部消费者；编译选项与资源方案一起记录。

## 调试时沿生命周期定位

| 现象 | 检查方向 |
|---|---|
| 第二次调用/replay异常 | 尾部token、mask/atomic状态、资源退休 |
| 多次slot轮转后异常 | 代次映射、复用时机、buffer别名 |
| 特定尾部任务挂起 | actor参与集合、条件分支、pending credit |
| 计算引擎出现空洞 | Scalar等待位置、预取发射位置、生产者负载 |
| MTE1服务时间异常 | 布局、矩阵寄存器、transpose和stride单位 |
