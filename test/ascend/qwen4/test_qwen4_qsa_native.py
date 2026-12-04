"""Bare Ascend C 1C2V unit, boundary & NPU Graph tests for qwen4_qsa."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.utils import is_npu

pytestmark = pytest.mark.skipif(not is_npu(), reason="Ascend 910B NPU required")


def _ref_mqa_packed(q, k, rs, re):
    qf = q.cpu().double()
    kf = k.cpu().double()
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(qf, kf.t()) * scale
    logits = F.relu(scores).sum(dim=1).float()
    cols = torch.arange(k.shape[0]).unsqueeze(0)
    valid = (cols >= rs.cpu().unsqueeze(1)) & (cols < re.cpu().unsqueeze(1))
    return torch.where(valid, logits, torch.full_like(logits, float("-inf")))


def _ref_mqa_paged(q, k_cache, pt, ctx, max_model_len):
    m, h_q, d = q.shape
    num_pages, page_size = k_cache.shape[0], k_cache.shape[1]
    k_flat = k_cache.cpu().reshape(num_pages * page_size, d).double()
    qf = q.cpu().double()
    scale = 1.0 / math.sqrt(d)
    out = torch.full((m, max_model_len), float("-inf"), dtype=torch.float32)
    pt_c = pt.cpu()
    ctx_c = ctx.cpu()
    max_cov = pt_c.shape[1] * page_size
    for i in range(m):
        c = min(int(ctx_c[i]), max_model_len, max_cov)
        if c <= 0:
            continue
        slots = [int(pt_c[i, p // page_size]) * page_size + (p % page_size) for p in range(c)]
        ks = k_flat[slots]  # [c, D]
        s = torch.matmul(qf[i], ks.t()) * scale  # [Hq, c]
        out[i, :c] = F.relu(s).sum(dim=0).float()
    return out


def _ref_sparse_attn(q, kc, vc, slots, scale):
    m, h_q, d = q.shape
    h_kv = kc.shape[1]
    g = h_q // h_kv
    qf = q.cpu().double().view(m, h_kv, g, d)
    kf = kc.cpu().double()
    vf = vc.cpu().double()
    sl = slots.cpu()
    out = torch.zeros((m, h_kv, g, d), dtype=torch.float64)
    for i in range(m):
        valid = sl[i] >= 0
        if not valid.any():
            continue
        idx = sl[i][valid].long()
        k_sel = kf[idx]  # [V, H_kv, D]
        v_sel = vf[idx]
        for h in range(h_kv):
            sc = torch.matmul(qf[i, h], k_sel[:, h].t()) * scale  # [G, V]
            probs = torch.softmax(sc, dim=-1)
            out[i, h] = torch.matmul(probs, v_sel[:, h])
    return out.view(m, h_q, d).to(torch.bfloat16)


@pytest.mark.parametrize("rows", [0, 1, 4, 17])
def test_qsa_expand_blocks_native(rows):
    from sglang.srt.hardware_backend.npu.qwen4.qsa import qsa_expand_blocks
    from sglang.srt.layers.attention.qsa.kernel import torch_expand_qsa_block_indices

    torch.manual_seed(11 + rows)
    ratio, token_topk, block_topk = 4, 2048, 512
    blk = torch.randint(-2, 700, (rows, block_topk), dtype=torch.int32, device="npu")
    seqlens = torch.randint(1, 3000, (rows,), dtype=torch.int32, device="npu")
    qpos = (seqlens - 1).clamp(min=0)
    if rows >= 2:
        blk[0, 10:] = -1
        seqlens[1] = 17
        qpos[1] = 16

    act = qsa_expand_blocks(blk, qpos, seqlens, ratio, token_topk)
    torch.npu.synchronize()
    ref = torch_expand_qsa_block_indices(blk, qpos, seqlens, ratio, token_topk)
    torch.testing.assert_close(act.cpu(), ref.cpu(), atol=0, rtol=0)


@pytest.mark.parametrize(
    "M,N,Hq,D",
    [
        (1, 17, 4, 128),
        (4, 128, 4, 128),
        (9, 260, 4, 128),
        (33, 513, 4, 128),
    ],
)
def test_qsa_mqa_packed_native(M, N, Hq, D):
    from sglang.srt.hardware_backend.npu.qwen4.qsa import qsa_mqa_packed

    torch.manual_seed(21 + M + N)
    q = torch.randn((M, Hq, D), dtype=torch.bfloat16, device="npu") * 0.5
    k = torch.randn((N, D), dtype=torch.bfloat16, device="npu") * 0.5
    # Mix of causal, empty, and windowed spans
    rs = torch.zeros((M,), dtype=torch.int32, device="npu")
    re = torch.linspace(1, N, M, device="npu").to(torch.int32)
    if M >= 4:
        rs[1] = 3
        re[1] = 3  # empty span -> all -inf
        rs[2] = min(10, N)
        re[2] = min(135, N)

    act = qsa_mqa_packed(q, k, rs, re)
    torch.npu.synchronize()
    ref = _ref_mqa_packed(q, k, rs, re)

    act_c = act.cpu()
    assert torch.equal(torch.isinf(act_c), torch.isinf(ref))
    finite = torch.isfinite(ref)
    if finite.any():
        torch.testing.assert_close(act_c[finite], ref[finite], atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("M,max_len", [(1, 256), (4, 300), (8, 520)])
def test_qsa_mqa_paged_native_and_graph(M, max_len):
    from sglang.srt.hardware_backend.npu.qwen4.qsa import qsa_mqa_paged

    torch.manual_seed(33 + M + max_len)
    Hq, D, page_size = 4, 128, 16
    num_pages = 64
    max_pages = (max_len + page_size - 1) // page_size
    q = torch.randn((M, Hq, D), dtype=torch.bfloat16, device="npu") * 0.5
    k_cache = torch.randn((num_pages, page_size, 1, D), dtype=torch.bfloat16, device="npu") * 0.5
    pt = torch.randint(0, num_pages, (M, max_pages), dtype=torch.int32, device="npu")
    ctx = torch.randint(0, max_len + 1, (M,), dtype=torch.int32, device="npu")
    ctx[0] = 0  # empty context edge case
    if M > 1:
        ctx[1] = min(17, max_len)

    # Warmup + eager check
    act = qsa_mqa_paged(q, k_cache, pt, ctx, max_len)
    torch.npu.synchronize()
    ref = _ref_mqa_paged(q, k_cache, pt, ctx, max_len)
    act_c = act.cpu()
    assert torch.equal(torch.isinf(act_c), torch.isinf(ref))
    finite = torch.isfinite(ref)
    if finite.any():
        torch.testing.assert_close(act_c[finite], ref[finite], atol=2e-2, rtol=2e-2)

    # Changed-input NPU Graph replay
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        g_out = qsa_mqa_paged(q, k_cache, pt, ctx, max_len)
    for _ in range(2):
        q.normal_(std=0.5)
        ctx.copy_(torch.randint(1, max_len + 1, (M,), dtype=torch.int32, device="npu"))
        graph.replay()
        torch.npu.synchronize()
        ref2 = _ref_mqa_paged(q, k_cache, pt, ctx, max_len)
        gc = g_out.cpu()
        assert torch.equal(torch.isinf(gc), torch.isinf(ref2))
        fin2 = torch.isfinite(ref2)
        torch.testing.assert_close(gc[fin2], ref2[fin2], atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "M,Hq,Hkv,D,S",
    [
        (1, 8, 1, 256, 32),
        (4, 8, 1, 256, 131),  # multi-tile with tail
        (8, 8, 1, 256, 2051),  # exact Qwen4-35B-A3B TP=2 geometry!
        (3, 8, 2, 128, 70),
    ],
)
def test_qsa_sparse_attention_native_and_graph(M, Hq, Hkv, D, S):
    from sglang.srt.hardware_backend.npu.qwen4.qsa import qsa_sparse_attention

    torch.manual_seed(55 + M + S)
    num_slots = 4096
    q = torch.randn((M, Hq, D), dtype=torch.bfloat16, device="npu") * 0.5
    kc = torch.randn((num_slots, Hkv, D), dtype=torch.bfloat16, device="npu") * 0.5
    vc = torch.randn((num_slots, Hkv, D), dtype=torch.bfloat16, device="npu") * 0.5

    # Realistic 4-contiguous-block sparse pattern + masked -1 tails + all-masked row
    slots = torch.full((M, S), -1, dtype=torch.int32)
    for i in range(M):
        if i == M - 1 and M > 1:
            # Leave 1 row completely masked (-1) to verify zero output & no NaN
            continue
        valid_len = min(S, 20 + i * 37) if S < 500 else min(S, 1500 + i * 70)
        pos = 0
        while pos < valid_len:
            base = int(torch.randint(0, num_slots - 4, (1,)))
            run = min(4, valid_len - pos)
            for r in range(run):
                slots[i, pos + r] = base + r
            pos += run
    slots = slots.to("npu")
    scale = 1.0 / math.sqrt(D)

    act = qsa_sparse_attention(q, kc, vc, slots, softmax_scale=scale)
    torch.npu.synchronize()
    ref = _ref_sparse_attn(q, kc, vc, slots, scale)
    torch.testing.assert_close(act.cpu(), ref, atol=2e-2, rtol=2e-2)

    if M == 4 and S == 131:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            g_out = qsa_sparse_attention(q, kc, vc, slots, softmax_scale=scale)
        for _ in range(2):
            q.normal_(std=0.5)
            graph.replay()
            torch.npu.synchronize()
            ref2 = _ref_sparse_attn(q, kc, vc, slots, scale)
            torch.testing.assert_close(g_out.cpu(), ref2, atol=2e-2, rtol=2e-2)
