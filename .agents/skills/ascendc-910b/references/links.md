# SDK and source map

Start from the SDK installed on the target. Confirm the compiler, architecture, include paths and selected overload before borrowing an instruction sequence. The upstream SDK links below are pinned to CANN 9.1.0. Match the tag to the installed release when it differs.

## Trace an instruction

1. Start with [asc_simd.h](https://gitcode.com/cann/asc-devkit/blob/v9.1.0/include/c_api/asc_simd.h) and the relevant declaration in `include/c_api`. Check pointer types and address spaces.
2. Follow the selected overload into the [arch2201 implementation](https://gitcode.com/cann/asc-devkit/tree/v9.1.0/impl/c_api/instr_impl/npu_arch_2201). Look for implicit synchronization, casts, truncation, layout conversion and register updates.
3. Compare with the instruction contract and emitted code. For cross-core waits also inspect `impl/basic_api/dav_c220/kernel_operator_sync_impl.h`. For counter units consult the installed profiler's `analysis/msconfig/ai_core_config.py`.

| Reference | Use |
|---|---|
| [Ascend C developer documentation](https://www.hiascend.com/document/redirect/CannCommunityOpdevAscendC) | Programming model and instruction contracts |
| [Ascend documentation center](https://www.hiascend.com/document) | CANN versions and profiling tools |
| [Ascend C development kit](https://gitcode.com/cann/asc-devkit) | Public headers, implementation and examples |
| [Synchronization declarations](https://gitcode.com/cann/asc-devkit/blob/v9.1.0/include/c_api/sync/sync.h) | Event and barrier APIs |
| [GM to UB reference](https://gitcode.com/cann/asc-devkit/blob/v9.1.0/docs/api/SIMD-API/C-API/vector_datamove/asc_copy_gm2ub/asc_copy_gm2ub_arch_2201.md) | Byte counts and alignment |
| [System constants](https://gitcode.com/cann/asc-devkit/blob/v9.1.0/include/utils/base/sys_constants.h) | Local capacities and reserved bytes |

## Find implementation patterns

Use the A2/910B paths in [CATLASS](https://gitcode.com/cann/catlass) for [memory hierarchy](https://gitcode.com/cann/catlass/blob/master/docs/zh/2_Design/01_kernel_design/00_basics/atlasA2_hardware_info.md), [matrix layouts](https://gitcode.com/cann/catlass/blob/master/docs/zh/2_Design/01_kernel_design/00_basics/atlasA2_gemm_instruction_set.md), [block templates](https://gitcode.com/cann/catlass/tree/master/include/catlass/gemm/block) and [architecture helpers](https://gitcode.com/cann/catlass/tree/master/include/catlass/arch).

For complete operators, see [ops-transformer](https://gitcode.com/cann/ops-transformer), its [AI Core development guide](https://gitcode.com/cann/ops-transformer/blob/master/docs/zh/develop/aicore_develop_guide.md) and [arch22 examples](https://gitcode.com/cann/ops-transformer/tree/master/attention/flash_attention_score/op_kernel/arch22). Check the release before copying any assumptions about flags or resource limits.

The [earlier AIV microarchitecture notes](https://gist.github.com/Qeeweew/256b0d22b303dce7fc10049504bc46f9) provide background on UB layout and numerical behavior. Use the [repeat calibration](aiv-microarch.md) for measured instruction rates and units.
