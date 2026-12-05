"""Correctness, edge-case, and NPUGraph tests for W8A16 INT8 G256 grouped GEMM."""

from __future__ import annotations

import pytest
import torch
import torch_npu

from sglang.srt.hardware_backend.npu.quantization.w8a16_g256.ops import (
    W8A16GroupedGemmOp,
    build_grouped_metadata,
    quantize_and_repack_2d,
    quantize_and_repack_3d,
)


def _reference_dequant_3d(
    packed_w: torch.Tensor, packed_s: torch.Tensor, act_dtype: torch.dtype
) -> torch.Tensor:
    """Exact dequant matching AIV decode_w8a16_chunk: half(q) * scale16 -> act_dtype."""
    e, nb, k, c0 = packed_w.shape
    w = packed_w.permute(0, 1, 3, 2).reshape(e, nb * c0, k)
    s = packed_s.permute(0, 1, 3, 2).reshape(e, nb * c0, k // 256)
    s_exp = s.repeat_interleave(256, dim=-1)
    deq_f16 = w.to(torch.float16) * s_exp
    if act_dtype == torch.bfloat16:
        return deq_f16.float().to(torch.bfloat16)
    return deq_f16


def _reference_grouped_gemm(
    x: torch.Tensor,
    w_deq: torch.Tensor,
    counts: list[int],
    output_dtype: torch.dtype,
) -> torch.Tensor:
    out = torch.empty((x.shape[0], w_deq.shape[1]), dtype=output_dtype, device=x.device)
    offset = 0
    for expert, cnt in enumerate(counts):
        if cnt <= 0:
            continue
        x_e = x[offset : offset + cnt].float()
        w_e = w_deq[expert].float()
        out[offset : offset + cnt] = (x_e @ w_e.t()).to(output_dtype)
        offset += cnt
    return out


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_quantize_g256_bf16_and_fp16(dtype):
    torch.manual_seed(0)
    w = torch.randn((256, 512), dtype=dtype, device="npu") * 0.5
    packed_w, packed_s = quantize_and_repack_2d(w)
    assert packed_w.shape == (16, 512, 16) and packed_w.dtype == torch.int8
    assert packed_s.shape == (16, 2, 16) and packed_s.dtype == torch.float16
    deq = _reference_dequant_3d(packed_w.unsqueeze(0), packed_s.unsqueeze(0), dtype)[0]
    err = (deq.float() - w.float()).pow(2).sum().item()
    sig = w.float().pow(2).sum().item()
    sqnr = 10.0 * torch.log10(torch.tensor(sig / max(err, 1e-30))).item()
    assert sqnr > 41.0, f"unexpectedly low SQNR {sqnr:.2f} dB for {dtype}"


@pytest.mark.parametrize("token_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("group_list_type", [0, 1])
def test_build_grouped_metadata(token_dtype, group_list_type):
    counts = [0, 3, 0, 17, 0, 0, 1, 64] + [0] * 248
    t_counts = torch.tensor(counts, dtype=token_dtype, device="npu")
    inp = t_counts.cumsum(0) if group_list_type == 0 else t_counts
    meta = build_grouped_metadata(inp, group_list_type=group_list_type)
    torch.npu.synchronize()
    host = meta.cpu().tolist()
    assert host[:4] == [4, 85, 0, 1]
    assert host[4:20] == [1, 0, 3, 0, 3, 3, 17, 0, 6, 20, 1, 0, 7, 21, 64, 0]

    # Empty all-zero routing
    zeros = torch.zeros((256,), dtype=token_dtype, device="npu")
    meta_z = build_grouped_metadata(zeros, group_list_type=group_list_type)
    torch.npu.synchronize()
    assert meta_z[:4].cpu().tolist() == [0, 0, 0, 1]


@pytest.mark.parametrize("act_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "k,n,experts,bm,bn,bk,counts_pattern",
    [
        # Decode single-panel K=256 (Qwen4 TP=2 gmm2) with sparse BS=1 & skewed
        (256, 2048, 256, 16, 128, 256, "sparse8"),
        (256, 2048, 256, 16, 256, 256, "sparse8"),
        (256, 2048, 256, 16, 128, 256, "single1"),
        # Decode multi-panel K=2048 (Qwen4 TP=2 gmm1) with BK=512 and BK=256
        (2048, 512, 256, 16, 128, 512, "sparse8"),
        (2048, 512, 256, 16, 64, 512, "sparse8"),
        (2048, 512, 256, 16, 256, 256, "skewed_mid"),
        # Mid-batch BM=64 with non-16-aligned rows (1, 17, 31, 63, 64, 65)
        (2048, 512, 32, 64, 256, 256, "non_aligned"),
        (256, 2048, 32, 64, 256, 256, "non_aligned"),
        # Large-batch BM=128 (full 128 KiB L0C)
        (2048, 512, 16, 128, 256, 256, "large_128"),
        (256, 2048, 16, 128, 256, 256, "large_128"),
        # Deep-prefill BM=256, BN=128 (full 128 KiB L0C, half weight traffic)
        (2048, 512, 16, 256, 128, 256, "deep_256"),
        (256, 2048, 16, 256, 128, 256, "deep_256"),
        # TP=1 Qwen4 gmm1 & gmm2 shapes (BS=1 BN=64, Decode BN=128/BK=512, MTP BM=64/BK=512, Prefill)
        (2048, 1024, 16, 16, 64, 512, "sparse8"),
        (2048, 1024, 16, 16, 128, 512, "sparse8"),
        (2048, 1024, 16, 64, 128, 512, "non_aligned"),
        (512, 2048, 16, 16, 64, 512, "sparse8"),
        (512, 2048, 16, 64, 128, 512, "non_aligned"),
        (512, 2048, 16, 256, 128, 256, "deep_256"),
    ],
)
def test_w8a16_grouped_numerics(act_dtype, k, n, experts, bm, bn, bk, counts_pattern):
    torch.manual_seed(42)
    counts = [0] * experts
    if counts_pattern == "single1":
        counts[7] = 1
    elif counts_pattern == "sparse8":
        for i, c in enumerate([1, 1, 2, 1, 3, 1, 1, 2]):
            counts[(i * 19 + 3) % experts] = c
    elif counts_pattern == "skewed_mid":
        for i in range(min(24, experts)):
            counts[(i * 7 + 1) % experts] = (i % 5) + 1
    elif counts_pattern == "non_aligned":
        for i, c in enumerate([1, 17, 31, 63, 64, 65, 15, 16, 48, 19]):
            counts[(i * 3) % experts] = c
    elif counts_pattern == "large_128":
        for i in range(experts):
            counts[i] = 130 + (i % 5) * 17
    elif counts_pattern == "deep_256":
        for i in range(experts):
            counts[i] = 257 + (i % 4) * 33

    total_rows = sum(counts)
    w_fp = torch.randn((experts, n, k), dtype=act_dtype, device="npu") * 0.25
    packed_w, packed_s = quantize_and_repack_3d(w_fp, chunk_experts=16)
    x = torch.randn((total_rows, k), dtype=act_dtype, device="npu") * 0.5
    t_counts = torch.tensor(counts, dtype=torch.int64, device="npu")
    routing = build_grouped_metadata(t_counts, group_list_type=1)

    op = W8A16GroupedGemmOp()
    out = op.apply(
        x, packed_w, packed_s, routing, block_m=bm, block_n=bn, block_k=bk
    )
    torch.npu.synchronize()

    w_deq = _reference_dequant_3d(packed_w, packed_s, act_dtype)
    ref = _reference_grouped_gemm(x, w_deq, counts, act_dtype)
    assert out.dtype == act_dtype and out.shape == ref.shape
    rtol = 1e-2 if act_dtype == torch.bfloat16 else 3e-3
    atol = 2e-2 if act_dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out.float(), ref.float(), rtol=rtol, atol=atol)


def test_w8a16_grouped_fp16_to_bf16_and_empty():
    torch.manual_seed(7)
    experts, k, n = 16, 512, 256
    w_fp = torch.randn((experts, n, k), dtype=torch.float16, device="npu") * 0.25
    packed_w, packed_s = quantize_and_repack_3d(w_fp)
    op = W8A16GroupedGemmOp()

    # Empty active routing with non-empty M buffer
    x = torch.randn((16, k), dtype=torch.float16, device="npu")
    zero_routing = build_grouped_metadata(
        torch.zeros((experts,), dtype=torch.int64, device="npu"), group_list_type=1
    )
    out = torch.full((16, n), 1.25, dtype=torch.bfloat16, device="npu")
    op.apply(x, packed_w, packed_s, zero_routing, out=out, block_m=16, block_n=128, block_k=256)
    torch.npu.synchronize()
    assert bool((out == 1.25).all())

    # FP16 activation -> BF16 output
    counts = [0] * experts
    counts[2], counts[9] = 5, 11
    routing = build_grouped_metadata(
        torch.tensor(counts, dtype=torch.int64, device="npu"), group_list_type=1
    )
    op.apply(x, packed_w, packed_s, routing, out=out, block_m=16, block_n=128, block_k=256)
    torch.npu.synchronize()
    w_deq = _reference_dequant_3d(packed_w, packed_s, torch.float16)
    ref = _reference_grouped_gemm(x, w_deq, counts, torch.bfloat16)
    torch.testing.assert_close(out.float(), ref.float(), rtol=1e-2, atol=2e-2)


@pytest.mark.parametrize("act_dtype", [torch.bfloat16, torch.float16])
def test_w8a16_grouped_npu_graph_capture_and_mutated_replay(act_dtype):
    """Verify NPUGraph capture and replay with changing activations & routing tables."""
    torch.manual_seed(123)
    experts, k, n, rows = 64, 2048, 512, 32
    w_fp = torch.randn((experts, n, k), dtype=act_dtype, device="npu") * 0.2
    packed_w, packed_s = quantize_and_repack_3d(w_fp)
    w_deq = _reference_dequant_3d(packed_w, packed_s, act_dtype)

    x_buf = torch.randn((rows, k), dtype=act_dtype, device="npu") * 0.5
    counts_buf = torch.zeros((experts,), dtype=torch.int64, device="npu")
    meta_buf = torch.empty((4 * (experts + 1),), dtype=torch.int32, device="npu")
    out_buf = torch.empty((rows, n), dtype=act_dtype, device="npu")

    counts_init = [0] * experts
    for i in range(8):
        counts_init[i * 7] = 4
    counts_buf.copy_(torch.tensor(counts_init, dtype=torch.int64))

    op = W8A16GroupedGemmOp()
    # Warmup outside capture
    build_grouped_metadata(counts_buf, meta_buf, group_list_type=1)
    op.apply(x_buf, packed_w, packed_s, meta_buf, out=out_buf)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        build_grouped_metadata(counts_buf, meta_buf, group_list_type=1)
        op.apply(x_buf, packed_w, packed_s, meta_buf, out=out_buf)

    # Replay 1..3 with completely different activations and routing distributions
    for step in range(3):
        x_new = torch.randn((rows, k), dtype=act_dtype, device="npu") * 0.5
        counts_new = [0] * experts
        if step == 0:
            counts_new[3] = 15
            counts_new[19] = 17
        elif step == 1:
            for e in range(32):
                counts_new[(e * 2 + 1) % experts] = 1
        else:
            counts_new[63] = 32
        x_buf.copy_(x_new)
        counts_buf.copy_(torch.tensor(counts_new, dtype=torch.int64))
        graph.replay()
        torch.npu.synchronize()
        ref = _reference_grouped_gemm(x_buf, w_deq, counts_new, act_dtype)
        rtol = 1e-2 if act_dtype == torch.bfloat16 else 3e-3
        atol = 2e-2 if act_dtype == torch.bfloat16 else 5e-3
        torch.testing.assert_close(out_buf.float(), ref.float(), rtol=rtol, atol=atol)


def test_w8a16_grouped_select_plan_tp1_and_tp2():
    op = W8A16GroupedGemmOp()
    dev = torch.device("npu:0")
    # TP=1 gmm1 (K=2048, N=1024) & gmm2 (K=512, N=2048)
    assert op.select_plan(2048, 1024, 256, 8, device=dev, bf16=True) == (16, 64, 512)
    assert op.select_plan(512, 2048, 256, 8, device=dev, bf16=True) == (16, 64, 512)
    assert op.select_plan(2048, 1024, 256, 1024, device=dev, bf16=True) == (16, 128, 512)
    assert op.select_plan(512, 2048, 256, 1024, device=dev, bf16=True) == (16, 128, 512)
    assert op.select_plan(2048, 1024, 256, 2048, device=dev, bf16=True) == (64, 128, 512)
    assert op.select_plan(512, 2048, 256, 2048, device=dev, bf16=True) == (64, 128, 512)
    assert op.select_plan(2048, 1024, 256, 65536, device=dev, bf16=True) == (128, 256, 256)
    assert op.select_plan(512, 2048, 256, 65536, device=dev, bf16=True) == (128, 256, 256)
    # TP=2 gmm1 (K=2048, N=512) & gmm2 (K=256, N=2048)
    assert op.select_plan(2048, 512, 256, 8, device=dev, bf16=True) == (16, 64, 512)
    assert op.select_plan(256, 2048, 256, 8, device=dev, bf16=True) == (16, 64, 256)
    assert op.select_plan(2048, 512, 256, 1024, device=dev, bf16=True) == (16, 128, 512)
    assert op.select_plan(256, 2048, 256, 1024, device=dev, bf16=True) == (16, 256, 256)
    assert op.select_plan(256, 2048, 256, 2048, device=dev, bf16=True) == (64, 256, 256)
