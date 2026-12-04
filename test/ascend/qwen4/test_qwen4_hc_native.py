"""Bare Ascend C unit, boundary, GatedResidual integration & NPU Graph tests for qwen4_hc."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.utils import is_npu

pytestmark = pytest.mark.skipif(not is_npu(), reason="Ascend 910B NPU required")


def _ref_grouped_gemma_rmsnorm(
    x: torch.Tensor, w: torch.Tensor, group_size: int, eps: float
) -> torch.Tensor:
    xf = x.cpu().double()
    wf = w.cpu().double()
    m, h = xf.shape
    g = h // group_size
    xg = xf.reshape(m, g, group_size)
    var = (xg * xg).mean(dim=-1, keepdim=True)
    y = xg * torch.rsqrt(var + eps)
    return (y.reshape(m, h) * (1.0 + wf)).to(torch.bfloat16)


def _ref_hc_combine(
    block_output: torch.Tensor,
    hyper_input: torch.Tensor,
    hyper_input_normed: torch.Tensor,
    inject_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    bo = block_output.cpu().double()
    hi = hyper_input.cpu().double().reshape(-1, hc_count, hidden_size)
    hn = hyper_input_normed.cpu().double()
    iw = inject_weight.cpu().double()
    logits = torch.matmul(hn, iw.t())
    gate = 2.0 * torch.sigmoid(logits / float(hc_count))
    out = hi + bo.unsqueeze(-2) * gate.unsqueeze(-1)
    return out.reshape(-1, hc_count * hidden_size).to(torch.bfloat16)


def _ref_hc_combine_and_norm(
    block_output: torch.Tensor,
    hyper_input: torch.Tensor,
    hyper_input_normed: torch.Tensor,
    inject_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_res = _ref_hc_combine(
        block_output, hyper_input, hyper_input_normed, inject_weight, hc_count, hidden_size
    )
    # Must normalize the BF16-rounded residual to match standalone combine -> hc_norm.
    out_norm = _ref_grouped_gemma_rmsnorm(out_res, norm_weight, hidden_size, eps)
    return out_res, out_norm


def _ref_hc_mix(
    hyper_input_normed: torch.Tensor,
    weight_down: torch.Tensor,
    weight_up: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    hn = hyper_input_normed.cpu().double()
    wd = weight_down.cpu().double()
    wu = weight_up.cpu().double()
    z = F.silu(torch.matmul(hn, wd.t()) / float(hc_count)).to(torch.bfloat16).double()
    up = torch.matmul(z, wu.t())
    gate = torch.sigmoid(up).reshape(-1, hc_count, hidden_size)
    out = (gate * hn.reshape(-1, hc_count, hidden_size)).mean(dim=-2)
    return out.to(torch.bfloat16)


@pytest.mark.parametrize("M", [0, 1, 4, 16, 64, 256, 1024])
@pytest.mark.parametrize("HC,D", [(4, 2048), (5, 2048), (4, 2560), (5, 2560)])
def test_qwen4_hc_combine_and_norm(M, HC, D):
    from sglang.srt.hardware_backend.npu.qwen4.hc import (
        hc_combine,
        hc_combine_and_norm,
    )

    torch.manual_seed(101 + M + HC * 13 + D)
    hc_dim = HC * D
    bo = torch.randn((M, D), dtype=torch.bfloat16, device="npu") * 0.5
    hi = torch.randn((M, hc_dim), dtype=torch.bfloat16, device="npu") * 0.5
    hn = torch.randn((M, hc_dim), dtype=torch.bfloat16, device="npu") * 0.5
    iw = torch.randn((HC, hc_dim), dtype=torch.bfloat16, device="npu") * (hc_dim**-0.5)
    nw = torch.randn((hc_dim,), dtype=torch.bfloat16, device="npu") * 0.2
    eps = 1e-6

    res_only = hc_combine(bo, hi, hn, iw, HC, D)
    res_fused, norm_fused = hc_combine_and_norm(bo, hi, hn, iw, nw, HC, D, eps)
    torch.npu.synchronize()

    ref_res, ref_norm = _ref_hc_combine_and_norm(bo, hi, hn, iw, nw, HC, D, eps)
    torch.testing.assert_close(res_only.cpu(), ref_res, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res_fused.cpu(), ref_res, atol=2e-2, rtol=2e-2)
    # Combined residual from combine vs combine_and_norm must be bit-identical.
    torch.testing.assert_close(res_only.cpu(), res_fused.cpu(), atol=0.0, rtol=0.0)
    torch.testing.assert_close(norm_fused.cpu(), ref_norm, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("M", [0, 1, 4, 16, 17, 64, 256, 1024])
@pytest.mark.parametrize("HC,D,R", [(4, 2048, 256), (5, 2048, 256), (4, 2560, 256), (5, 2560, 256)])
def test_qwen4_hc_mix(M, HC, D, R):
    from sglang.srt.hardware_backend.npu.qwen4.hc import hc_mix

    torch.manual_seed(202 + M + HC * 17 + D)
    hc_dim = HC * D
    hn = torch.randn((M, hc_dim), dtype=torch.bfloat16, device="npu") * 0.5
    wd = torch.randn((R, hc_dim), dtype=torch.bfloat16, device="npu") * (hc_dim**-0.5)
    wu = torch.randn((hc_dim, R), dtype=torch.bfloat16, device="npu") * (R**-0.5)

    actual = hc_mix(hn, wd, wu, HC, D)
    torch.npu.synchronize()
    expected = _ref_hc_mix(hn, wd, wu, HC, D)
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "M,HC,D,R",
    [
        (1, 1, 64, 16),  # minimal geometry + kDTile=64, kSubD=32, single branch
        (3, 4, 192, 48),  # non-128-multiple D, non-64-multiple R
        (33, 4, 2560, 320),  # 20-core full-chip N-tiles & D-tiles, m_pad=48
        (65, 4, 192, 48),  # large-M fallback path with non-power-of-2 D and R
    ],
)
def test_qwen4_hc_edge_shapes(M, HC, D, R):
    from sglang.srt.hardware_backend.npu.qwen4.hc import (
        hc_combine_and_norm,
        hc_mix,
        hc_mix_epilogue,
        hc_mix_silu_div,
    )

    torch.manual_seed(303 + M + D + R)
    hc_dim = HC * D
    bo = torch.randn((M, D), dtype=torch.bfloat16, device="npu") * 0.5
    hi = torch.randn((M, hc_dim), dtype=torch.bfloat16, device="npu") * 0.5
    hn = torch.randn((M, hc_dim), dtype=torch.bfloat16, device="npu") * 0.5
    iw = torch.randn((HC, hc_dim), dtype=torch.bfloat16, device="npu") * (hc_dim**-0.5)
    nw = torch.randn((hc_dim,), dtype=torch.bfloat16, device="npu") * 0.2
    wd = torch.randn((R, hc_dim), dtype=torch.bfloat16, device="npu") * (hc_dim**-0.5)
    wu = torch.randn((hc_dim, R), dtype=torch.bfloat16, device="npu") * (R**-0.5)

    res, normed = hc_combine_and_norm(bo, hi, hn, iw, nw, HC, D, 1e-6)
    mixed = hc_mix(hn, wd, wu, HC, D)

    # Also test AIV silu_div + epilogue directly even at small M.
    down = F.linear(hn, wd)
    z = hc_mix_silu_div(down, HC)
    up = F.linear(z, wu)
    mixed_aiv = hc_mix_epilogue(up, hn, HC, D)
    torch.npu.synchronize()

    ref_res, ref_norm = _ref_hc_combine_and_norm(bo, hi, hn, iw, nw, HC, D, 1e-6)
    ref_mix = _ref_hc_mix(hn, wd, wu, HC, D)
    torch.testing.assert_close(res.cpu(), ref_res, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(normed.cpu(), ref_norm, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(mixed.cpu(), ref_mix, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(mixed_aiv.cpu(), ref_mix, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("M", [1, 4, 16, 128])
def test_qwen4_hc_npu_graph_capture_and_replay(M):
    from sglang.srt.hardware_backend.npu.qwen4.hc import (
        hc_combine,
        hc_combine_and_norm,
        hc_mix,
    )

    torch.manual_seed(404 + M)
    HC, D, R = 4, 2048, 256
    hc_dim = HC * D
    bo = torch.randn((M, D), dtype=torch.bfloat16, device="npu") * 0.5
    hi = torch.randn((M, hc_dim), dtype=torch.bfloat16, device="npu") * 0.5
    hn = torch.randn((M, hc_dim), dtype=torch.bfloat16, device="npu") * 0.5
    iw = torch.randn((HC, hc_dim), dtype=torch.bfloat16, device="npu") * (hc_dim**-0.5)
    nw = torch.randn((hc_dim,), dtype=torch.bfloat16, device="npu") * 0.2
    wd = torch.randn((R, hc_dim), dtype=torch.bfloat16, device="npu") * (hc_dim**-0.5)
    wu = torch.randn((hc_dim, R), dtype=torch.bfloat16, device="npu") * (R**-0.5)

    # Warmup JIT & workspace allocation before NPU Graph capture.
    _ = hc_mix(hn, wd, wu, HC, D)
    _ = hc_combine(bo, hi, hn, iw, HC, D)
    _ = hc_combine_and_norm(bo, hi, hn, iw, nw, HC, D, 1e-6)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        g_mix = hc_mix(hn, wd, wu, HC, D)
        g_comb = hc_combine(bo, hi, hn, iw, HC, D)
        g_res, g_norm = hc_combine_and_norm(bo, hi, hn, iw, nw, HC, D, 1e-6)

    for _ in range(3):
        bo.normal_(std=0.5)
        hi.normal_(std=0.5)
        hn.normal_(std=0.5)
        graph.replay()
        torch.npu.synchronize()

        ref_mix = _ref_hc_mix(hn, wd, wu, HC, D)
        ref_res, ref_norm = _ref_hc_combine_and_norm(bo, hi, hn, iw, nw, HC, D, 1e-6)
        torch.testing.assert_close(g_mix.cpu(), ref_mix, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(g_comb.cpu(), ref_res, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(g_res.cpu(), ref_res, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(g_norm.cpu(), ref_norm, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("M", [1, 4, 64, 128])
@pytest.mark.parametrize("HC", [4, 5])
def test_gated_residual_layer_end_to_end(M, HC):
    from sglang.srt.layers.hyperconnection import (
        GatedResidual,
        GroupedGemmaRMSNorm,
        HyperConnectionConfig,
    )

    torch.manual_seed(505 + M + HC)
    D, R = 2048, 256
    cfg = HyperConnectionConfig(
        hc_count=HC,
        hidden_size=D,
        params_dtype=torch.bfloat16,
        hc_lowrank=R,
        rms_norm_eps=1e-6,
        hc_per_branch_norm=True,
    )
    layer = GatedResidual(cfg, use_mix=True, use_combine=True).to(
        device="npu", dtype=torch.bfloat16
    )
    next_norm = GroupedGemmaRMSNorm(HC * D, eps=1e-6, group_size=D).to(
        device="npu", dtype=torch.bfloat16
    )
    with torch.no_grad():
        layer.hc_norm.weight.normal_(std=0.2)
        next_norm.weight.normal_(std=0.2)

    x = torch.randn((M, HC * D), dtype=torch.bfloat16, device="npu") * 0.5
    bo = torch.randn((M, D), dtype=torch.bfloat16, device="npu") * 0.5

    mixed, residuals = layer.mix(x)
    out_comb = layer.combine(bo, residuals)
    out_res, out_normed = layer.combine_and_normalize(bo, residuals, next_norm)
    torch.npu.synchronize()

    ref_hn = _ref_grouped_gemma_rmsnorm(x, layer.hc_norm.weight, D, 1e-6)
    ref_mix = _ref_hc_mix(
        ref_hn,
        layer.input_mix_weight_down.weight,
        layer.input_mix_weight_up.weight,
        HC,
        D,
    )
    ref_res, ref_norm = _ref_hc_combine_and_norm(
        bo, x, ref_hn, layer.block_inject_weight.weight, next_norm.weight, HC, D, 1e-6
    )
    torch.testing.assert_close(mixed.cpu(), ref_mix, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_comb.cpu(), ref_res, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_res.cpu(), ref_res, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_normed.cpu(), ref_norm, atol=2e-2, rtol=2e-2)
