# Qwen4 QSA on Ascend 910B

Set `SGLANG_NPU_QSA_FP4_KV=1` before starting a 910B worker to select the
experimental cache for the target and NEXTN draft models. Keep the model
and the logical KV input dtype at BF16. The native library must include
`qwen4_qsa_fp4_store`. Restart with the variable unset to use the default
BF16 cache and E4M3 fake quantization.

This option changes rounding and can change generated tokens. Use it on a
single NPU with the Qwen4 Top512 profile, compression ratio 4, 16 Q heads,
2 KV heads and D=256. Both pools must be local. The layout has no PD or
external KV transfer format. The indexer and GDN state are unchanged.

## Cache format

Each K or V head starts with all physical slots' packed codes, followed
by all slots' FP16 factors. A slot uses 128 bytes of codes and 32 bytes of
factors. This gives 640 bytes per token per layer across both heads and K/V,
compared with 2048 bytes in BF16. Include the padding page in capacity.
A slot move or backup must preserve both planes.

For each group of 16 values, round `clamp(amax / 6, 2^-9, 448)` directly to
FP16 to obtain S. Quantize the normalized values to the E2M1 grid with ties
to even. Signed INT4 ranks 0 through ±7 encode magnitudes 0, 0.5, 1, 1.5, 2,
3, 4 and 6. Even lanes occupy the low nibble. Store S/2 so the AIV can
multiply corrected magnitudes 0, 1, 2, 3, 4, 6, 8 and 12 directly by each
broadcast factor. The packed bytes are private to these kernels.

## Execution and tests

- `fp4_pool.py` and `qwen4_qsa/fp4_store.asc` write both K and V in one
  launch. Skip masked slots and merge consecutive physical writes.
- `qwen4_qsa/fp4_gather.h` unpacks the selected slots into the existing
  1C2V attention pipeline. Prefill uses physical block bases and a live
  length. Arbitrary slots retain duplicates and holes. Only the current
  panels are expanded.
- QK and PV take FP16 operands with FP32 accumulation. Online softmax
  uses FP32, with P rounded to FP16 before PV. Gates and outputs use BF16.
- Run `test/ascend/qwen4/test_qwen4_qsa_fp4.py` with the native library
  built on 910B. The tests check the byte layout, masked commit, movement,
  recovery, wide draft rows and graph replay after changing inputs.
