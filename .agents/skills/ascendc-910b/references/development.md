# 裸 API 与 C++ 模板开发流程

## 接口与数值合同

从调用方定义输入输出：逻辑shape、物理layout/stride、dtype、地址对齐、支持的格式倍数、有效范围、状态更新与输出所有权。

精度合同包含累加类型、中间存储类型、转换舍入、饱和、clamp、NaN/Inf及特殊编码语义。独立reference按数学和数据格式生成期望结果，布局验证与数值验证分别进行。

## 源码职责划分

下面以 SGLang 的 Torch binding + DeepJIT 接入为例说明职责，不是 910B 要求的目录结构。其他工程沿用自己的构建与发射入口。

```text
ops/<op>.py                 张量接口、显式准备、调用者资源
native/<op>/binding.cpp      Torch注册、接口检查、当前stream
native/<op>/launch.h         精简host ABI
native/<op>/launch.cpp       JIT配置、prepare、发射
native/<op>/<op>.asc         device入口、状态初始化、主流水
native/<op>/layout.h         模板布局与资源公式
native/<op>/*_pipeline.h     复杂流水中的完整私有阶段
tests/references/           独立数值参考
tests/                      数值、异步生命周期、Graph
benchmarks/                 输入fixture、采集、离线分析
```

按复杂度选择文件数量。简单入口可直接容纳完整流水；复杂入口按完整阶段拆分，使事件发布、等待和资源归还在代码中可顺序阅读。

公共层适合类型、格式、单位、架构常量和纯计算helper。各流水的缓冲区与事件所有权留在对应组件。

## 参数分类与模板设计

| 类型 | 内容 | 表达 |
|---|---|---|
| 稳定配置 | dtype、布局、固定stride、模型几何、有限tile计划、slot数、worker预算 | JIT key、编译参数、模板参数 |
| 编译期派生 | repeat数、buffer容量、偏移、workspace pitch | constexpr公式 |
| runtime输入 | GM地址、请求M/T/batch、live长度、设备metadata内容 | 参数或设备张量 |
| runtime派生 | 当前任务、有效extent、尾块和动态索引 | 必要的host/device计算 |

JIT key表达独立且实际影响代码生成的配置，派生量沿公式计算。同一有限资源计划处理不同请求extent，便于复用产物。

模板参数直接参与device表达式。例如布局类型可以计算各层容量：

```cpp
template<int Rows, int Columns, int Depth, int DotDepth>
struct TileLayout {
    static constexpr int kSlots = 2;
    static constexpr int kL1Bytes =
        kSlots * (Rows * Depth + Depth * Columns) * sizeof(half);
    static constexpr int kL0ABytes = kSlots * Rows * DotDepth * sizeof(half);
    static constexpr int kL0BBytes = kSlots * DotDepth * Columns * sizeof(half);
    static constexpr int kL0CBytes = Rows * Columns * sizeof(float);
};
```

这是资源公式示例。实际布局补齐硬件分形、指令对齐、保留区和scratch，使用static_assert检查预算及重叠。

host const、只读参数包和constexpr函数的调用值仍可能是runtime。通过生成代码确认常量传播、地址除法、packet复制、代码体积和循环展开结果。对短小固定指令结构选择展开，对较长循环保留有界循环。

## 裸 Ascend C API 编码

公共C API入口为`<c_api/asc_simd.h>`。根据任务查找vector/cube compute、datamove和sync接口，沿arch2201实现核对指令语义。

在阶段开始绑定带正确地址空间的指针：

```cpp
auto input_ub = reinterpret_cast<__ubuf__ half *>(uint64_t(kInputOffsetBytes));
auto operand_l1 = reinterpret_cast<__cbuf__ half *>(uint64_t(kOperandOffsetBytes));
```

这些数值表示对应局部存储空间中的静态偏移。GM偏移使用覆盖实际寻址范围的整数；repeat、burst、stride等字段按SDK规定的位宽与单位传入。

每次选API时核对：

- 源/目标空间、dtype与布局。
- bytes、elements、32B-block、fractal与repeat的单位。
- 长度、repeat、stride的范围。
- 转置、tail和padding的读取/写入范围。
- mask模式、原子模式、浮点转换状态。
- scratch、寄存器副作用、附带同步。

原始非同步指令与手工事件一起组成明确的流水。选择同步版本或局部C++ SDK API时，把其附带依赖和资源纳入同一事件/内存表。

Vector代码明确使用normal/count mask、有效lane和repeat stride，局部状态调整结束后恢复入口约定。硬件默认状态与实际需要的初始化由入口统一建立。

设备侧编译需遵守 `bisheng` 限制：避免依赖不支持的宿主标准库设施（如 `<initializer_list>`）；`__global__` 内不写无 `__aicore__` 标注的 lambda，辅助逻辑统一抽为 `__aicore__ inline` 函数；供设备侧调用的 `constexpr` 辅助函数在 `__NPU_ARCH__` 下须带 `__aicore__` 标注；`CrossCoreSetFlag/WaitFlag` 等原语的 pipe 参数须以编译期 `pipe_t` 模板参数传入。

## 资源与调度

为UB、L1、L0A/B/C和GM workspace给出唯一布局公式、容量、对齐和存活区间。buffer别名按区间复用。硬件分配容量与当前有效extent分别表达，尾块使用实际有效范围。

persistent调度区分prepare选定的最大worker预算W、runtime发射grid与任务数：

```text
循环分配：job = block_id; job < jobs; job += W
jobs < W：发射jobs个首波worker
jobs >= W：发射完整W个worker
```

连续分片按非空分片映射发射。设备metadata决定任务归属时，按可覆盖全部任务的上界选择grid。mixed按完整协作组映射；workspace容量与编译计划使用一致的worker预算。空输出的metadata写入按接口保留所需writer。

事件规划按[流水文档](pipelines.md)完成，首轮、稳态、尾轮与下一次调用使用同一协议。

## SGLang 接入示例：DeepJIT

host扩展负责编译Torch binding、接口检查和发射代码；device入口通过DeepJIT按实际配置编译、缓存与加载。

prepare阶段：选择配置→计算资源→编译/命中缓存→在正确context加载→持有handle→准备workspace→预热。

运行阶段：取得当前stream→读取已准备入口→传入runtime地址/extent→发射。

源码组织使用真实`.asc`与C++头文件，模板与编译宏承载有限配置。依赖签名覆盖device源码、项目头、SDK、编译器和有效flags。共享缓存通过完整身份区分产物，发布采用不可覆盖路径与原子完成。

PCH降低SDK解析成本，编译并发使用有界worker，加载在所属context进行。冷准备时间、缓存命中时间和device任务时间分别记录。

## Graph与异步资源

进入 capture 前完成必要的编译、加载和首次初始化，不要指望 replay 重跑 host 侧准备逻辑。被捕获的 kernel handle 和 buffer 地址在 Graph 生命周期内保持有效。若框架分配器支持 capture，可在 capture 内分配输出并持有它；replay 复用捕获的地址，不会再执行一次 `at::empty`。

当前stream在每次发射时取得。跨stream调用记录所需依赖；eager异步context、pinned memory和临时资源按完成事件退休。

测试时原地更新输入与权重，重复 replay 并对照独立参考。若有效长度来自设备端 metadata，可在捕获容量内改变其值并验证尾部；若是捕获时按值传入的 host 参数，改 Python 变量不会改变同一张图的发射参数。固定形状的图也不因此支持任意 shape。

## 验证与优化迭代

验证顺序：独立参考→格式与数值→边界/尾块/空工作→canary→重复调用→非默认stream→changed-input Graph→最终产物profiling。

资源或同步变更重点覆盖0/1/2/3和多波任务。API整理先保持数学顺序、tile、slot与lookahead，性能调整按单个瓶颈假设迭代。

交付记录接口、精度、产物身份、测试结果及性能范围；多缓冲或跨核流水附资源/事件表，使用 JIT 时附实际配置数。实验输出集中存放，便于与对应源码和编译配置复核。
