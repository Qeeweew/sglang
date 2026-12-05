# 外部参考

## Ascend C 与 CANN

| 参考 | 用途 |
|---|---|
| [Ascend C 开发文档](https://www.hiascend.com/document/redirect/CannCommunityOpdevAscendC) | 编程模型、指令能力、同步及API合同 |
| [昇腾文档中心](https://www.hiascend.com/document) | 对应CANN版本的工具与性能分析文档 |
| [asc-devkit 完整仓库](https://gitcode.com/cann/asc-devkit) | 裸C API、SDK实现、示例和文档 |
| [C API入口](https://gitcode.com/cann/asc-devkit/blob/v9.1.0/include/c_api/asc_simd.h) | API分组和架构分支 |
| [同步接口](https://gitcode.com/cann/asc-devkit/blob/v9.1.0/include/c_api/sync/sync.h) | 本地/跨角色同步公开入口 |
| [arch2201 C API实现](https://gitcode.com/cann/asc-devkit/tree/v9.1.0/impl/c_api/instr_impl/npu_arch_2201) | 指令参数、附带同步和实际硬件路径 |
| [GM→UB 搬运约束](https://gitcode.com/cann/asc-devkit/blob/v9.1.0/docs/api/SIMD-API/C-API/vector_datamove/asc_copy_gm2ub/asc_copy_gm2ub_arch_2201.md) | 三参重载的长度、地址对齐要求 |
| [资源常量](https://gitcode.com/cann/asc-devkit/blob/v9.1.0/include/utils/base/sys_constants.h) | UB/L1/L0容量与保留区 |

以上 SDK 路径固定到 CANN `v9.1.0`。优先查本机安装的头文件或已有 checkout；需要拉取源码时可直接 `git clone --depth 1 --branch v9.1.0 https://gitcode.com/cann/asc-devkit.git`。若目标 SDK 不同，换成匹配的 tag，核对 arch2201 的实现并记录实际 commit，不以 `master` 推断旧版本行为。

## C++模板与流水组织

| 参考 | 用途 |
|---|---|
| [CATLASS 完整仓库](https://gitcode.com/cann/catlass) | Kernel/Block/Tile分层、模板策略、资源与流水 |
| [A2硬件基础](https://gitcode.com/cann/catlass/blob/master/docs/zh/2_Design/01_kernel_design/00_basics/atlasA2_hardware_info.md) | 存储层级与硬件概念 |
| [A2矩阵指令与布局](https://gitcode.com/cann/catlass/blob/master/docs/zh/2_Design/01_kernel_design/00_basics/atlasA2_gemm_instruction_set.md) | 分形、导入、转置与dtype关系 |
| [矩阵block组件](https://gitcode.com/cann/catlass/tree/master/include/catlass/gemm/block) | 多级buffer与引擎重叠的模板组织 |
| [架构组件](https://gitcode.com/cann/catlass/tree/master/include/catlass/arch) | 硬件资源和跨核同步表达 |

按Atlas A2/910B相关分支阅读，提取模板分层、资源公式和同步结构。

## 完整算子工程

| 参考 | 用途 |
|---|---|
| [ops-transformer 完整仓库](https://gitcode.com/cann/ops-transformer) | host/device工程分工、构建和验证组织 |
| [AICore开发指南](https://gitcode.com/cann/ops-transformer/blob/master/docs/zh/develop/aicore_develop_guide.md) | 工程入口、开发步骤与交付结构 |
| [arch22代码入口](https://gitcode.com/cann/ops-transformer/tree/master/attention/flash_attention_score/op_kernel/arch22) | 按硬件问题检索角色分工、存储路径与事件使用 |

## 微架构标定参考

| 参考 | 用途 |
|---|---|
| [910B3 AIV 向量标定与优化指南（Gist）](https://gist.github.com/Qeeweew/256b0d22b303dce7fc10049504bc46f9) | 910B3（`dav-c220-vec`）向量指令吞吐、精度、UB 3-Bank/BG 与 `PIPE_V` 消屏障真机标定原稿（已提炼至 [aiv-microarch.md](aiv-microarch.md)） |

查阅重点是硬件路径、接口单位、事件作用域、编译架构和工程组织。相应源码通过以上链接访问。
