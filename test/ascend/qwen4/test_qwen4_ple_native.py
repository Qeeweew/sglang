"""Bare Ascend C unit, boundary, non-default stream & NPU Graph tests for qwen4_ple."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.utils import is_npu

pytestmark = pytest.mark.skipif(not is_npu(), reason="Ascend 910B NPU required")


def _ref_grouped_gemma_rmsnorm(x: torch.Tensor, w: torch.Tensor, group_size: int, eps: float):
    xf = x.cpu().double()
    wf = w.cpu().double()
    m, h = xf.shape
    g = h // group_size
    xg = xf.reshape(m, g, group_size)
    var = (xg * xg).mean(dim=-1, keepdim=True)
    y = xg * torch.rsqrt(var + eps)
    return (y.reshape(m, h) * (1.0 + wf)).to(torch.bfloat16)


def _ref_short_conv(conv_input: torch.Tensor, weight: torch.Tensor, dilation: int):
    x = conv_input.cpu().double()
    w = weight.cpu().to(torch.bfloat16).double()
    y = F.conv1d(x, w, dilation=dilation, groups=x.shape[1])
    return y.transpose(1, 2).contiguous().to(torch.bfloat16)


@pytest.mark.parametrize("dim", [128, 7, 13, 257])
@pytest.mark.parametrize("id_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("rows", [0, 1, 2, 3, 31, 32, 33, 65, 257])
def test_qwen4_ple_gather_hostbuffer_uva(dim, id_dtype, rows):
    from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.engram import HostBuffer
    from sglang.srt.hardware_backend.npu.qwen4.ple import gather_ple_bf16

    torch.manual_seed(42 + dim + rows)
    vocab = 512
    dev = torch.npu.current_device()
    hb = HostBuffer((vocab, dim * 2), device=dev)
    try:
        table = hb.tensor.view(torch.bfloat16).view(vocab, dim)
        ref_table = torch.randn((vocab, dim), dtype=torch.bfloat16)
        table.copy_(ref_table)

        # Include in-range and out-of-range IDs (negative and >= vocab_end)
        vocab_start, vocab_end = 100, 100 + vocab
        if rows == 0:
            ids_cpu = torch.empty((0,), dtype=id_dtype)
        else:
            ids_cpu = torch.randint(
                vocab_start - 16, vocab_end + 16, (rows,), dtype=id_dtype
            )
            ids_cpu[0] = vocab_start
            if rows > 1:
                ids_cpu[1] = vocab_end - 1
            if rows > 2:
                ids_cpu[2] = -5
        ids = ids_cpu.to("npu")

        # Canary-filled output buffer to verify every row is written
        out = torch.full((rows, dim), float("nan"), dtype=torch.bfloat16, device="npu")
        actual = gather_ple_bf16(
            table, ids, out=out, vocab_start=vocab_start, vocab_end=vocab_end
        )
        torch.npu.synchronize()

        expected = torch.zeros((rows, dim), dtype=torch.bfloat16)
        for i, gid in enumerate(ids_cpu.tolist()):
            if vocab_start <= gid < vocab_end:
                expected[i] = ref_table[gid - vocab_start]

        torch.testing.assert_close(actual.cpu(), expected, atol=0.0, rtol=0.0)
    finally:
        hb.close()


def test_qwen4_ple_gather_nondefault_stream_and_graph_replay():
    from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.engram import HostBuffer
    from sglang.srt.hardware_backend.npu.qwen4.ple import gather_ple_bf16

    torch.manual_seed(99)
    vocab, dim = 4096, 128
    dev = torch.npu.current_device()
    hb = HostBuffer((vocab, dim * 2), device=dev)
    try:
        table = hb.tensor.view(torch.bfloat16).view(vocab, dim)
        ref_table = torch.randn((vocab, dim), dtype=torch.bfloat16)
        table.copy_(ref_table)

        # Non-default stream (simulating PLE Layer 0-1 prefetch stream)
        s = torch.npu.Stream()
        ids = torch.randint(0, vocab, (4, 16), dtype=torch.int64, device="npu")
        out = torch.empty((4, 16, dim), dtype=torch.bfloat16, device="npu")
        with torch.npu.stream(s):
            gather_ple_bf16(table, ids, out=out, vocab_start=0, vocab_end=vocab)
        torch.npu.current_stream().wait_stream(s)
        torch.npu.synchronize()
        torch.testing.assert_close(
            out.cpu(), ref_table[ids.cpu()], atol=0.0, rtol=0.0
        )

        # NPU Graph capture + changed-input replay
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            gather_ple_bf16(table, ids, out=out, vocab_start=0, vocab_end=vocab)

        for step in range(3):
            new_ids = torch.randint(
                -8, vocab + 8, (4, 16), dtype=torch.int64, device="npu"
            )
            ids.copy_(new_ids)
            out.fill_(float("nan"))
            graph.replay()
            torch.npu.synchronize()
            ids_c = new_ids.cpu()
            in_range = (ids_c >= 0) & (ids_c < vocab)
            exp = torch.where(
                in_range.unsqueeze(-1),
                ref_table[ids_c.clamp(0, vocab - 1)],
                torch.zeros((4, 16, dim), dtype=torch.bfloat16),
            )
            torch.testing.assert_close(out.cpu(), exp, atol=0.0, rtol=0.0)
    finally:
        hb.close()


@pytest.mark.parametrize(
    "rows,hidden,group_size",
    [
        (0, 8192, 2048),
        (1, 8192, 2048),
        (2, 8192, 2048),
        (3, 8192, 2048),
        (4, 8192, 2048),
        (41, 8192, 2048),
        (7, 10240, 2560),
        (5, 2048, 2048),
        (3, 750, 250),  # non-64-multiple general tiled path
    ],
)
def test_qwen4_grouped_gemma_rmsnorm(rows, hidden, group_size):
    from sglang.srt.hardware_backend.npu.qwen4.ple import grouped_gemma_rmsnorm

    torch.manual_seed(17 + rows + hidden)
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, device="npu")
    w = torch.randn((hidden,), dtype=torch.bfloat16, device="npu") * 0.2
    eps = 1e-6

    actual = grouped_gemma_rmsnorm(x, w, group_size, eps)
    torch.npu.synchronize()
    expected = _ref_grouped_gemma_rmsnorm(x, w, group_size, eps)
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-2, rtol=2e-2)


def test_qwen4_grouped_gemma_rmsnorm_graph_replay():
    from sglang.srt.hardware_backend.npu.qwen4.ple import grouped_gemma_rmsnorm

    torch.manual_seed(2026)
    x = torch.randn((16, 8192), dtype=torch.bfloat16, device="npu")
    w = torch.randn((8192,), dtype=torch.bfloat16, device="npu") * 0.1
    # Warmup JIT before capture
    _ = grouped_gemma_rmsnorm(x, w, 2048, 1e-6)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = grouped_gemma_rmsnorm(x, w, 2048, 1e-6)

    for _ in range(3):
        x.normal_()
        graph.replay()
        torch.npu.synchronize()
        exp = _ref_grouped_gemma_rmsnorm(x, w, 2048, 1e-6)
        torch.testing.assert_close(out.cpu(), exp, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "B,C,W,single",
    [
        (1, 8192, 1, True),
        (4, 8192, 1, True),
        (2, 8192, 4, False),
        (2, 8192, 65, False),  # multi w-tile prefill
        (1, 130, 5, False),  # non-64-multiple channel tail
    ],
)
def test_qwen4_ple_short_conv_native(B, C, W, single):
    from sglang.srt.hardware_backend.npu.qwen4.ple import ple_short_conv

    torch.manual_seed(77 + B + C + W)
    K, d = 4, 3
    L_in = (K - 1) * d + W
    x = torch.randn((B, C, L_in), dtype=torch.bfloat16, device="npu")
    w = torch.randn((C, 1, K), dtype=torch.float32, device="npu")

    actual = ple_short_conv(x, w, d, single_token=single)
    torch.npu.synchronize()
    expected = _ref_short_conv(x, w, d)
    if single:
        expected = expected.squeeze(1)
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-2, rtol=2e-2)
