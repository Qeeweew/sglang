# 搬运指令选型与实卡微测

## 先按布局选指令

| 路径 | 起点 | 最容易忽略的参数 |
|---|---|---|
| GM → L1，布局不变 | `asc_copy_gm2l1` 连续或多 burst | 三参长度用 B。六参要确认指针重载 |
| GM → L1，ND 输入 | `asc_copy_gm2l1_nd2nz` | N、D、源行距、NZ 列距和多矩阵步长分别推导。实测单矩阵和批量两种发射 |
| GM → L0A/B | `asc_copy_gm2l0a/b` | 已符合操作数布局且很少复用时试。计入无法常驻 L1 造成的重读 |
| L1 → L0A/B | `asc_copy_l12l0a/b`、`_trans`、Load3D | 核对分形内顺序与分形之间的次序。Load3D 核对 fmatrix、channel、起点、扩展尺寸和转置 |
| GM ↔ UB | `asc_copy_gm2ub`、`asc_copy_ub2gm` | 优先合并物理连续区间。变步长时分别记录每 burst 有效长度、gap 和指令数 |

**容易静默出错的重载。** 在 CANN 9.1 / arch2201 上，下面两条 GM→L1 调用的后四个参数含义不同。以 FP16 为例，普通 DMA 按 32 B 块计，Load2D 每次取一个 16×16 分形，即 512 B。先核对 `asc/include/c_api/cube_datamove/cube_datamove.h` 及 `asc/impl/c_api/instr_impl/npu_arch_2201`。

```cpp
// dst and src are half pointers. Copy 8 rows of 512 B, skipping 512 B per row.
asc_copy_gm2l1(static_cast<__cbuf__ void *>(dst), static_cast<__gm__ void *>(src),
               8, 16, 16, 0);   // n_burst, len_burst, src_gap, dst_gap
asc_copy_gm2l1(dst, src, 0, uint8_t(8), 2, 0);  // base_idx, repeat, src_stride, dst_gap
```

起点能对齐不代表后续行都对齐。逐行检查 `(base + i * pitch) % 512`。分形步长表达不了任意字节间距，Load3D 也有自己的输入布局约束。画出前两个分形和换列后的地址，再用非对称数据校验。不要仅用常数填充或只验最终总和。

## 选择起测点

下表是 910B3、CANN 9.1、FP16、20 组 1C2V 的**热数据参考**。每组每次 64 KiB，单侧 AIV 各 32 KiB，表中是全卡单向有效 TB/s。L1→L0 重复使用已载入的面板，GM→L0 复用同一源块。各行独立测量，不能叠加成一个 kernel 的峰值。

| 路径 | 实测量级 | 选择建议 |
|---|---:|---|
| GM→L1 连续 / 分形 | 4.8 / 4.8 | 已排好布局时先测连续搬入 |
| GM→L1 ND2NZ 单矩阵 / 分批 | 3.7 / 3.7 | 先看基址与行宽，再调 batch |
| GM→L0A / L0B | 5.6 / 4.5 | 分别对照直接读与 L1 复用 |
| L1→L0A / L0B | 8.9 / 4.5 | 测试范围内 2D、分形转置和 3D 接近，A/B 端口应分开建模 |
| GM→UB / UB→GM | 5.4 / 3.8 | 分开记读写，再测并行 |

- **对齐和连续长度。** 在本次扫描中，64 KiB ND2NZ 的输入起点偏移 32 B 时约 0.92 TB/s，512 B 对齐约 3.7 TB/s。普通连续读差异小得多。隔行读先试每段至少 512 B，过短的 burst 即使总量很大也可能很慢。避免为了对齐而读取无效地址。
- **L2 并发。** 热工作集、独立地址、AIC 读与两侧 AIV 拷贝并发时，2 读 1 写合计实测约 7 TB/s，读约 4.65、写约 2.32。该值只适合相近比例和指令。需要中转时再测真实 ready/free 交接，分别扫块大小与槽数。单独提高某一引擎忙碌率可能只会增加排队。
- **工作集。** 计算所有参与组同时触达的读写区总量，区分重复读取、独立输出和共享环。用热环、轮转大环和 HBM 计数核对缓存影响。怀疑跨核地址集中时单独改变每组 pitch，测量后再决定是否加 padding。偶数倍步长本身不能证明冲突。对仅使用一次的流式数据可测试 SDK 支持的 bypass，保留热共享区策略不变。

## 如何复跑

在已分配的单卡环境中加载 CANN，准备 `bisheng`、`ld.lld`、AscendCL、NumPy、PyTorch 和 torch_npu。使用项目要求的设备租约与可见卡设置。以下路径相对技能目录。每次指定新输出目录，脚本只使用逻辑卡 0。

```bash
python3 scripts/copy_bw.py --suite smoke --groups 1 --out /tmp/asc-smoke
python3 scripts/copy_bw.py --suite cube --ops gm_l1 nd_nz nd_batch --out /tmp/asc-cube
python3 scripts/copy_bw.py --suite l2 --ops v_copy mix_copy mix_nz --out /tmp/asc-l2
python3 scripts/copy_bw.py --suite relay --out /tmp/asc-relay
```

- [copy_bw.py](../scripts/copy_bw.py) 编译[独立内核](../scripts/copy_bw.asc)。`smoke` 每条路径一个形状，`scale` 固定 64 KiB 配合 `--groups` 扫核数，`all` 包含 cube、l2 和 relay。大工作集扫描会分配约 1 GiB 设备张量和额外主机缓冲，资源有限时先用 `--ops` 缩小范围。
- `v_copy` 用 1/2 个 UB 槽转发，`v_rw` 读写独立地址。`mix_copy` 增加独立 AIC 读，`mix_nz` 让 AIC 做 ND2NZ。`relay` 和 `relay_nz` 让 AIC 消费 AIV 实际写出的数据，扫描 1–4 个 GM 槽，UB 仍为双槽。
- 每个形状在计时外校验数据。L0 用单位矩阵乘和 FIX 导出。校验失败先修正地址和事件。计时使用同流设备事件，预热后打乱顺序。复现实测可用 `--mib 128 --rounds 11`。单次过短时增大 `--mib` 检查吞吐是否稳定。
- 看 `summary.csv` 的中位数和 P10/P90。`kib` 是每组每次每条路径的 KiB，`cols` 是 FP16 元素数，`stride` 为源步长倍数，`offset` 为源起点偏移字节。`read/write/mte1` 是一次发射的有效字节数，`TBs` 是该行各项之和除以时间。MTE1 的一次预装和纯写的初始填充计入时间，不计入循环字节。基准只给目标条件下的可达值，切换 dtype、核数或工作集后重新测量。
