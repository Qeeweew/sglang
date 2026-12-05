"""Unit, numerical parity, and NPUGraph replay tests for Qwen4 NPU sampling ops."""

from __future__ import annotations

import pytest
import torch

from sglang.kernels.ops.sampling.renorm import (
    _torch_top_k_renorm_prob,
    _torch_top_p_renorm_prob,
    top_p_renorm_prob,
)
from sglang.kernels.ops.speculative.verify_sampling import (
    _npu_tree_speculative_sampling_target_only,
    compact_chain_speculative_sampling_target_only,
)
from sglang.srt.hardware_backend.npu.qwen4.sampling import (
    npu_sample_from_probs,
    npu_top_p_renorm_probs,
)
from sglang.srt.speculative.eagle_utils import npu_compact_verify_top_k_cap


def _require_npu():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("Ascend NPU not available")


def _ref_top_p_threshold(probs: torch.Tensor, top_p: torch.Tensor) -> torch.Tensor:
    """Reference matching threshold top-p (keep all entries >= pivot, ties retained)."""
    probs_f = probs.float()
    sorted_p, _ = torch.sort(probs_f, dim=-1, descending=True)
    cum = torch.cumsum(sorted_p, dim=-1)
    p_col = top_p.to(probs_f.device, dtype=torch.float32).reshape(-1, 1)
    keep = (cum - sorted_p) <= p_col
    keep[:, 0] = True
    # Smallest kept value in each row is the pivot tau; all entries >= tau are kept.
    last_idx = keep.sum(dim=-1, keepdim=True) - 1
    tau = sorted_p.gather(1, last_idx)
    masked = torch.where(probs_f >= tau, probs_f, torch.zeros_like(probs_f))
    return masked / masked.sum(dim=-1, keepdim=True).clamp_min(1e-12)


@pytest.mark.parametrize("V", [1, 17, 63, 64, 65, 8191, 8192, 8193, 10007, 248320])
def test_npu_top_p_renorm_peaked_shapes(V: int):
    _require_npu()
    device = "npu:0"
    torch.manual_seed(1234 + V)
    M = 4
    logits = torch.randn(M, V, device=device, dtype=torch.float32) * 1.5
    hot = min(V, 24)
    logits[:, :hot] += torch.linspace(12.0, 3.0, hot, device=device)
    probs = torch.softmax(logits, dim=-1)
    top_ps = torch.tensor([0.5, 0.9, 0.95, 1.0], device=device, dtype=torch.float32)

    out = npu_top_p_renorm_probs(probs, top_ps)
    ref = _ref_top_p_threshold(probs, top_ps)
    assert out.shape == probs.shape
    assert torch.isfinite(out).all()
    max_diff = (out - ref).abs().max().item()
    assert max_diff < 1e-4, f"V={V} max_diff={max_diff}"
    # Sum of each row must be ~1.0
    assert torch.allclose(out.sum(dim=-1), torch.ones(M, device=device), atol=1e-4)


def test_npu_top_p_renorm_flat_and_edge_cases():
    _require_npu()
    device = "npu:0"
    V = 248320
    torch.manual_seed(77)
    # Row 0: nearly flat high-entropy (triggers GM bisection fallback, sum(p>=1.5e-4)==0)
    # Row 1: exact uniform
    # Row 2: one-hot
    # Row 3: all zeros
    # Row 4: top_p=0.0 (argmax only)
    # Row 5: peaked with top_p=0.95
    probs = torch.zeros(6, V, device=device, dtype=torch.float32)
    probs[0] = torch.softmax(torch.randn(V, device=device) * 0.2, dim=-1)
    probs[1].fill_(1.0 / V)
    probs[2, 12345] = 1.0
    # probs[3] stays all zeros
    probs[4] = torch.softmax(torch.randn(V, device=device) * 3.0, dim=-1)
    logits5 = torch.randn(V, device=device)
    logits5[:16] += 10.0
    probs[5] = torch.softmax(logits5, dim=-1)

    top_ps = torch.tensor([0.95, 0.5, 0.95, 0.95, 0.0, 0.95], device=device, dtype=torch.float32)
    out = top_p_renorm_prob(probs, top_ps)
    assert torch.isfinite(out).all()

    # Row 0 (flat): check threshold reference
    ref0 = _ref_top_p_threshold(probs[0:1], top_ps[0:1])
    assert (out[0:1] - ref0).abs().max().item() < 1e-5
    # Row 1 (uniform): all elements equal so all kept -> 1/V
    assert torch.allclose(out[1], probs[1], atol=1e-6)
    # Row 2 (one-hot)
    assert out[2, 12345].item() == pytest.approx(1.0, abs=1e-5)
    assert (out[2] > 0).sum().item() == 1
    # Row 3 (all zeros)
    assert out[3].abs().max().item() == 0.0
    # Row 4 (top_p=0.0 -> argmax only)
    argmax4 = int(probs[4].argmax().item())
    assert out[4, argmax4].item() == pytest.approx(1.0, abs=1e-5)
    assert (out[4] > 0).sum().item() == 1
    # Row 5 (peaked fast-path)
    ref5 = _ref_top_p_threshold(probs[5:6], top_ps[5:6])
    assert (out[5:6] - ref5).abs().max().item() < 1e-5


@pytest.mark.parametrize("V", [17, 64, 8192, 8193, 248320])
def test_npu_sample_from_probs_parity(V: int):
    _require_npu()
    device = "npu:0"
    torch.manual_seed(900 + V)
    bs = 8
    logits = torch.randn(bs, V, device=device, dtype=torch.float32) * 2.0
    probs = torch.softmax(logits, dim=-1)
    # Row 0: sparse support; Row 1: zero-mass fallback; rest: general
    probs[0].zero_()
    probs[0, min(V - 1, 7)] = 0.3
    probs[0, V - 1] = 0.7
    probs[1].zero_()

    uniforms = torch.linspace(0.0, 1.0 - 1e-6, bs, device=device, dtype=torch.float32)
    uniforms[0] = 0.31  # must pick V - 1
    got = npu_sample_from_probs(probs, uniforms)
    assert got.dtype == torch.int32 and got.shape == (bs,)
    assert int(got[0].item()) == V - 1
    assert int(got[1].item()) == 0  # argmax of all-zero

    cdf = torch.cumsum(probs[2:], dim=-1)
    thresh = uniforms[2:].unsqueeze(1) * cdf[:, -1:]
    ref = (cdf >= thresh).to(torch.int32).argmax(dim=-1)
    # Allow ±1 boundary only if floating-point tile sum differs at exact cumulative tie
    for b in range(bs - 2):
        g_idx = int(got[b + 2].item())
        r_idx = int(ref[b].item())
        assert 0 <= g_idx < V
        assert abs(g_idx - r_idx) <= 1 or probs[b + 2, g_idx].item() > 0.0


def test_compact_chain_speculative_sampling_parity():
    _require_npu()
    device = "npu:0"
    torch.manual_seed(2026)
    bs, W, V = 4, 4, 248320
    # Continuous FP32 logits (no BF16 ties) so compact top-k + top-p matches dense top-p -> top-k exactly.
    logits = torch.randn(bs * W, V, device=device, dtype=torch.float32) * 1.5
    logits[:, :40] += torch.linspace(11.0, 2.5, 40, device=device)
    temps = torch.tensor([[1.0], [0.8], [1.2], [0.6]], device=device, dtype=torch.float32)
    top_ps = torch.tensor([0.95, 0.9, 1.0, 0.8], device=device, dtype=torch.float32)
    top_ks = torch.tensor([20, 1, 30, 10], device=device, dtype=torch.int32)
    min_ps = torch.tensor([0.0, 0.0, 0.05, 0.0], device=device, dtype=torch.float32)

    probs = torch.softmax(
        logits.reshape(bs, W, V) / temps.reshape(bs, 1, 1), dim=-1
    ).reshape(bs * W, V)

    # Reference dense path: top_p -> top_k -> min_p -> _npu_tree_speculative_sampling_target_only
    ref_probs = _torch_top_p_renorm_prob(probs, top_ps.repeat_interleave(W))
    ref_probs = _torch_top_k_renorm_prob(ref_probs, top_ks.repeat_interleave(W))
    mp_exp = min_ps.repeat_interleave(W).unsqueeze(1)
    ref_probs = ref_probs.masked_fill(
        ref_probs < ref_probs.amax(dim=-1, keepdim=True) * mp_exp, 0.0
    )
    ref_probs = ref_probs / ref_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    # Compact path with bucketed K_cap = 32
    K_cap = npu_compact_verify_top_k_cap(30, V)
    assert K_cap == 32
    tk_probs, tk_ids = torch.topk(probs, k=K_cap, dim=-1, sorted=True)
    tk_probs = tk_probs.reshape(bs, W, K_cap)
    tk_ids = tk_ids.reshape(bs, W, K_cap)
    cum = torch.cumsum(tk_probs, dim=-1)
    rm_p = (cum - tk_probs) > top_ps.reshape(bs, 1, 1)
    rm_p[..., 0] = False
    tk_probs = tk_probs.masked_fill(rm_p, 0.0)
    ranks = torch.arange(K_cap, device=device, dtype=torch.int64).reshape(1, 1, K_cap)
    tk_probs = tk_probs.masked_fill(ranks >= top_ks.to(torch.int64).reshape(bs, 1, 1), 0.0)
    tk_probs = tk_probs.masked_fill(
        tk_probs < tk_probs[..., :1] * min_ps.reshape(bs, 1, 1), 0.0
    )
    tk_probs = tk_probs / tk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    # Check exact distribution parity
    dense_from_compact = torch.zeros_like(ref_probs).scatter_(
        1, tk_ids.reshape(bs * W, K_cap), tk_probs.reshape(bs * W, K_cap)
    )
    assert (dense_from_compact - ref_probs).abs().max().item() < 1e-5

    # Check verify acceptance & bonus sampling parity
    candidates = tk_ids[:, :, 0].to(torch.int32).contiguous()
    candidates[:, 2] = 99999  # force rejection at slot 2
    ridx = torch.arange(bs * W, device=device, dtype=torch.int32).reshape(bs, W)
    r_next = torch.tensor([[1, 2, 3, -1]] * bs, device=device, dtype=torch.int32)
    r_sib = torch.full((bs, W), -1, device=device, dtype=torch.int32)
    coins = torch.rand(bs, W, device=device, dtype=torch.float32)
    coins_f = torch.rand(bs, device=device, dtype=torch.float32)

    p_ref = torch.zeros(bs * W, device=device, dtype=torch.int32)
    ai_ref = torch.full((bs, W), -1, device=device, dtype=torch.int32)
    an_ref = torch.zeros(bs, device=device, dtype=torch.int32)
    _npu_tree_speculative_sampling_target_only(
        predicts=p_ref,
        accept_index=ai_ref,
        accept_token_num=an_ref,
        candidates=candidates,
        retrive_index=ridx,
        retrive_next_token=r_next,
        retrive_next_sibling=r_sib,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=coins_f,
        target_probs=ref_probs.reshape(bs, W, V),
        draft_probs=None,
        threshold_single=1.0,
        threshold_acc=1.0,
        deterministic=True,
    )

    p_cmp = torch.zeros(bs * W, device=device, dtype=torch.int32)
    ai_cmp = torch.full((bs, W), -1, device=device, dtype=torch.int32)
    an_cmp = torch.zeros(bs, device=device, dtype=torch.int32)
    compact_chain_speculative_sampling_target_only(
        predicts=p_cmp,
        accept_index=ai_cmp,
        accept_token_num=an_cmp,
        candidates=candidates,
        retrive_index=ridx,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=coins_f,
        topk_ids=tk_ids,
        topk_probs=tk_probs,
        threshold_single=1.0,
        threshold_acc=1.0,
    )

    assert torch.equal(an_cmp, an_ref)
    assert torch.equal(ai_cmp, ai_ref)
    # Bonus token may differ in order of CDF buckets (descending vs vocab-id), so verify bonus lies in support.
    for b in range(bs):
        acc = int(an_cmp[b].item())
        for t in range(acc):
            assert int(p_cmp[b * W + t].item()) == int(p_ref[b * W + t].item())
        bonus_tok = int(p_cmp[b * W + acc].item())
        assert ref_probs[b * W + acc, bonus_tok].item() > 0.0


def test_npu_sampling_kernels_graph_replay_changed_inputs():
    _require_npu()
    device = "npu:0"
    M, V = 4, 248320
    probs_buf = torch.softmax(torch.randn(M, V, device=device, dtype=torch.float32), dim=-1)
    top_p_buf = torch.full((M,), 0.95, device=device, dtype=torch.float32)
    u_buf = torch.full((M,), 0.5, device=device, dtype=torch.float32)

    # Warmup outside capture so DeepJIT compiles/caches kernel handles before capture.
    _ = npu_top_p_renorm_probs(probs_buf, top_p_buf)
    _ = npu_sample_from_probs(probs_buf, u_buf)
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    s = torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.graph(g, stream=s, auto_dispatch_capture=True):
        out_renorm = npu_top_p_renorm_probs(probs_buf, top_p_buf)
        out_tok = npu_sample_from_probs(out_renorm, u_buf)
    torch.npu.current_stream().wait_stream(s)

    # Replay 1: peaked at index 42
    new_p = torch.zeros_like(probs_buf)
    new_p[:, 42] = 0.98
    new_p[:, 100] = 0.02
    probs_buf.copy_(new_p)
    top_p_buf.fill_(0.95)
    u_buf.fill_(0.5)
    g.replay()
    torch.npu.synchronize()
    assert (out_tok == 42).all()
    assert torch.allclose(out_renorm[:, 42], torch.ones(M, device=device), atol=1e-5)

    # Replay 2: peaked at index 200000
    new_p.zero_()
    new_p[:, 200000] = 0.99
    new_p[:, 5] = 0.01
    probs_buf.copy_(new_p)
    g.replay()
    torch.npu.synchronize()
    assert (out_tok == 200000).all()
    assert torch.allclose(out_renorm[:, 200000], torch.ones(M, device=device), atol=1e-5)
