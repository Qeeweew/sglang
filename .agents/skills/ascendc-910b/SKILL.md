---
name: ascendc-910b
description: 在 Ascend 910B 上用裸 Ascend C 开发和优化算子。适用于定位 AIC/AIV 瓶颈、选择搬运指令、用 event ID 设计多级流水、排查跨核同步与 UB 冲突，以及用 msprof、微测和 Graph replay 验证结果。
---

# Ascend C · 910B

先固定目标形状、布局、精度与计时范围。优化已有核时，找出限制下次发射或覆盖的那条依赖。先核对现有证据，再决定是否需要占卡。

| 当前问题 | 直接入口 |
|---|---|
| 引擎、存储层级、片上容量 | [硬件模型](references/hardware-model.md) |
| MTE2、MTE1 指令选择，L2 带宽、步长与对齐 | [搬运选型与微测](references/copy.md) · [实卡脚本](scripts/copy_bw.py) |
| 双缓冲、跨 stage 预取、跨核交接、UnitFlag、尾轮挂起 | [事件与流水](references/pipelines.md) · [可编译示例](scripts/copy_bw.asc) |
| Vector 吞吐、精度、Bank 与 Bank Group | [AIV 微架构](references/aiv-microarch.md) |
| 任务时间、PMU 分母、分层流量与带宽上限 | [性能定位](references/profiling.md) · [离线汇总](scripts/pmu.py) |
| 接口、构建、DeepJIT、异步与 Graph | [开发流程](references/development.md) |
| 核对 SDK 和实用模板 | [外部参考](references/links.md) |

## 工作顺序

1. **算清工作量。** 分开有效和补齐后的 FLOP。按指令列出每条路径的字节数，GM 中转计一次写和一次读。记录任务耗时、同一角色各引擎的绝对时间和核间不均衡。
2. **选一个可检验的改动。** 指明能省掉哪次搬运，或把哪条独立指令移到哪个 wait 之前。若要测上限，匹配活跃核数、读写比例、工作集、指令和交接协议。
3. **先排资源，再排发射。** 为每个缓冲列出代次、首次写入、最后读取与归还事件。按实际非空任务检查首轮、稳态、跨行和排空。保护数值合同和调用方的布局约定。
4. **回到目标负载。** 用独立参考验输出，覆盖短尾、换输入重放和非默认流。用无插桩耗时验收。分开报告主核、阶段和服务指标，按用户要求选择测量范围。

沿用项目的设备租约、构建入口与数据权限。把原始 trace、样本和项目结论留在实验目录。技能只保留通用方法和可复跑工具。
