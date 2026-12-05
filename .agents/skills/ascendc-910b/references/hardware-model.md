# 910B 硬件编程模型

## 执行模型

Ascend 910B 的目标架构为 arch2201。Cube 与 Vector 使用分离的执行资源；Scalar 负责控制流和指令发射，多个硬件引擎异步执行各自工作。

| 角色/引擎 | 工作 | 相关资源 |
|---|---|---|
| AIC | 矩阵执行角色 | L1、L0A、L0B、L0C，矩阵与相关搬运流水 |
| AIV | 向量执行角色 | UB，Vector、Scalar 与相关搬运流水 |
| Scalar / S | 循环、分支、地址、寄存器设置、引擎指令发射 | Scalar 寄存器和控制状态 |
| MTE2 | 从 GM 导入数据到 UB 或 L1 | 输入缓冲区 |
| MTE1 | 从 L1 导入或变换矩阵操作数到 L0A/B | 矩阵输入缓冲区 |
| Matrix / M | MMAD 矩阵乘与累加 | L0A/B 输入、L0C 累加器 |
| Vector / V | 向量算术、转换、比较、归约等 | UB |
| MTE3 | 从 UB 导出数据到 GM | 输出缓冲区 |
| Fixpipe / FIX | 从 L0C 导出结果，执行相应转换和布局处理 | L0C、GM |

上表描述常用编程路径。具体指令的地址空间、dtype 与格式支持从目标 SDK 的 arch2201 分支查询。

Scalar 执行一条 C++ 调用，通常是在对应引擎上发出指令。后续语句执行时，前面的 DMA 或计算可能仍在进行。引擎间的数据依赖通过事件建立。

## AIC/AIV 协作

mixed 入口可使用 `__mix__(1, 2)` 表达一个 AIC 与两个 AIV 的协作组，通过 `ASCEND_IS_AIC` 和 `ASCEND_IS_AIV` 区分角色。

三个角色可以同时处理不同代次的数据。例如 AIV 准备下一块数据时，AIC 计算当前块。角色间的交接需要明确的共享存储、发布协议与资源归还条件。

910B3 常见配置为 20 AIC 与 40 AIV（AIV 主频约 1.80 GHz，`get_sys_cnt()` 频率 50 MHz，1 tick ≈ 36 AIV cycles）。prepare 阶段查询可用能力，选择本入口的 worker 预算。AIV-only、AIC-only 和 mixed 分别按其 launch ABI 解释 grid；mixed 的任务映射以完整协作组为单位。

block ID、sub-block ID 与协作组的对应关系也由执行模式决定。在 host launch 和 device 地址计算中使用同一套映射。

## 存储层级

| 空间 | 物理量级 | CANN arch2201 常规可用预算 | 地址限定符 |
|---|---:|---:|---|
| GM | 实际设备或映射地址空间 | 按实际分配 | `__gm__` |
| L2 Cache | 全局访存缓存层 | 按设备规格 | 由访存路径使用 |
| UB | 每 AIV 192 KiB | 192 KiB − 256 B = 196352 B | `__ubuf__` |
| L1 | 512 KiB | 512 KiB − 256 B = 524032 B | `__cbuf__` |
| L0A | 64 KiB | 65536 B | `__ca__` |
| L0B | 64 KiB | 65536 B | `__cb__` |
| L0C | 128 KiB | 131072 B | `__cc__` |

容量常量可在 SDK `include/utils/base/sys_constants.h` 的 arch2201 分支核对。实际资源表还应纳入选用 API 的 scratch、保留区和对齐要求。

UB、L1 与 L0 是显式规划的局部存储。需要注意两层关键物理特性：

- **UB 物理分区**：单 AIV 的 192 KiB UB 划分为 **3 个 64 KiB 物理 Bank**，Bank 内每 **256 B** 交替划分 **BG0 / BG1**。异管线并发（MTE2/V/MTE3）和双源向量读写需按 Bank 与 BG 隔离，否则易触发显著冲突，细则见 [AIV 微架构与优化](aiv-microarch.md)。
- **L2 Cache 与旁路机制**：L2 为全局访存缓存层，命中与驱逐直接影响物理 HBM 流量。910B 支持通过 runtime 接口（如 `rtGetL2CacheOffset`）为指定 GM 指针叠加旁路别名偏移，让一次性流式流量绕过 L2 分配；同时 L2 内部多 Slice/Bank 并发对多核大 2 的幂次步长敏感，设计共享区步长时需规避别名冲突。GM 地址还可能指向注册 host memory，此时访问路径涉及 host DDR 和互连。

## 常用数据路径

```mermaid
flowchart LR
    G[GM] -->|AIV MTE2| UI[UB 输入]
    UI -->|Vector| UO[UB 输出]
    UO -->|AIV MTE3| O[GM]
    G -->|AIC MTE2| L[L1]
    L -->|MTE1| AB[L0A / L0B]
    AB -->|MMAD| C[L0C]
    C -->|Fixpipe| O
```

mixed 可通过具有明确所有权的 GM workspace 交接数据。为每条交接边标出生产完成、消费开始、末次读取和允许覆盖的时刻。

不同层级的资源可以在不同时间归还：

- UB 输入在 Vector 最后读取完成后归还。
- UB 输出在 MTE3 读取完成后归还。
- GM 交接区在消费者导入片上存储完成后归还。
- L1 在 MTE1 最后读取完成后归还。
- L0A/B 在 MMAD 消费完成后归还。
- L0C 按 MMAD/FIX 发布与消费协议归还。

## 并行的四个层级

| 层级 | 重叠方式 | 依赖机制 |
|---|---|---|
| 同一角色的硬件引擎 | MTE2 导入下一块，V/M 计算当前块，MTE3/FIX 导出上一块 | 本地 pipe event、独立缓冲区 |
| 同一 mixed 组的 AIC/AIV | 不同角色处理不同代次 | 跨核 flag、共享区所有权 |
| 多个 block/协作组 | 分配独立任务，persistent 循环处理后续任务 | 任务映射、分片与必要的交接协议 |
| host 与多个 stream/任务 | 准备、搬运、设备执行重叠 | stream event、异步资源生命周期 |

Graph 记录并重放任务依赖，减少提交成本。kernel 内部的引擎关系仍由 device 程序的资源与同步决定。

## 流水吞吐模型

先按共享引擎合并每个 tile 的服务需求。理想稳态间隔接近最长服务阶段：

`interval ≈ max(T_MTE2, T_compute, T_store, 其他共享资源服务时间)`

总时间还包含首轮填充、尾轮排空、串行依赖、Scalar 发射、资源争用和负载不均。多个生产者共同发布数据时，由最晚到达者决定消费开始时间。

例如 load=4、compute=7、store=3 个抽象时间单位，串行每块14，理想稳态间隔7。处理3块约为 `4+7+3+2×7=28`。这说明流水同时影响稳态吞吐和短任务的填充/排空占比。
