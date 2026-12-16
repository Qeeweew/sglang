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
    scores = torch.matmul(qf, kf.t())
    logits = F.relu(scores).sum(dim=1).float()
    cols = torch.arange(k.shape[0]).unsqueeze(0)
    valid = (cols >= rs.cpu().unsqueeze(1)) & (cols < re.cpu().unsqueeze(1))
    return torch.where(valid, logits, torch.full_like(logits, float("-inf")))


def _ref_mqa_paged(q, k_cache, pt, ctx, max_model_len):
    m, h_q, d = q.shape
    num_pages, page_size = k_cache.shape[0], k_cache.shape[1]
    k_flat = k_cache.cpu().reshape(num_pages * page_size, d).double()
    qf = q.cpu().double()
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
        s = torch.matmul(qf[i], ks.t())  # [Hq, c]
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
    from sglang.kernels.ops.attention.qsa_ascend.metadata import qsa_expand_blocks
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
    from sglang.kernels.ops.attention.qsa_ascend.indexer import qsa_mqa_packed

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
    from sglang.kernels.ops.attention.qsa_ascend.indexer import qsa_mqa_paged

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
    from sglang.kernels.ops.attention.qsa_ascend.sparse import qsa_sparse_attention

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


def _ref_fp4_fake_quant_kv(x: torch.Tensor) -> torch.Tensor:
    from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv

    return fake_quant_compressed_kv(x.cpu())


def _ref_logical_to_physical(
    logical_indices: torch.Tensor,
    sequence_ids: torch.Tensor,
    sequence_lengths: torch.Tensor,
    table: torch.Tensor,
    row_map=None,
) -> torch.Tensor:
    li = logical_indices.cpu().to(torch.int32)
    sids = sequence_ids.cpu().to(torch.int32)
    slens = sequence_lengths.cpu().to(torch.int32)
    rmap = row_map.cpu().to(torch.int32) if row_map is not None else None
    tbl = table.cpu().to(torch.int32)
    m, s = li.shape
    b = slens.shape[0]
    r, w = tbl.shape
    out = torch.full((m, s), -1, dtype=torch.int32)
    for i in range(m):
        sid = int(sids[i])
        if sid < 0 or sid >= b:
            continue
        slen = int(slens[sid])
        rid = int(rmap[sid]) if rmap is not None else sid
        if rid < 0 or rid >= r or slen <= 0 or w <= 0:
            continue
        lim = min(slen, w)
        for j in range(s):
            idx = int(li[i, j])
            if 0 <= idx < lim:
                out[i, j] = tbl[rid, idx]
    return out


def test_qsa_fp4_fake_quant_kv_boundaries():
    from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv
    from sglang.kernels.ops.quantization.ascend_fp4 import qsa_fp4_fake_quant_kv

    blocks = []
    # 1. All zeros (+0.0 and -0.0)
    z = torch.zeros(16, dtype=torch.float32)
    z[1::2] = -0.0
    blocks.append(z)
    # 2. Subnormal E4M3FN range [2^-9, 2^-6) and subnormal->normal tie boundary (7.5 * 2^-9)
    for mult in [1e-7, 2.0**-9, 1.5 * 2.0**-9, 2.5 * 2.0**-9, 7.5 * 2.0**-9, 2.0**-6]:
        b = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32) * (6.0 * mult)
        blocks.append(b)
    # 3. E2M1 tie-to-even boundaries at scale = 1.0 (amax = 6.0)
    ties_pos = torch.tensor(
        [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 5.5, 6.0],
        dtype=torch.float32,
    )
    blocks.append(ties_pos)
    blocks.append(-ties_pos)
    # 4. E2M1 tie boundaries under non-power-of-two E4M3FN scales (0.375 and 3.5)
    blocks.append(ties_pos * 0.375)
    blocks.append(-ties_pos * 3.5)
    # 5. Normal E4M3FN tie boundaries & overflow clamp (> 448 * 6 = 2688)
    for amax_val in [6.0 * 1.9375, 6.0 * 400.0, 6.0 * 432.0, 6.0 * 448.0, 10000.0, 1e20]:
        b = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32) * amax_val
        blocks.append(b)

    x = torch.stack(blocks, dim=0).to(torch.bfloat16).to("npu")  # [17, 16]
    act_direct = qsa_fp4_fake_quant_kv(x)
    act_dispatch = fake_quant_compressed_kv(x)
    torch.npu.synchronize()
    ref = _ref_fp4_fake_quant_kv(x)
    assert torch.equal(act_direct.cpu(), ref)
    assert torch.equal(act_dispatch.cpu(), ref)


@pytest.mark.parametrize(
    "shape",
    [
        (0, 256),
        (1, 16),
        (1, 48),
        (1, 256),
        (4, 256),
        (17, 512),
        (7, 2, 256),
        (13, 4096),
        (513, 256),
    ],
)
def test_qsa_fp4_fake_quant_kv_shapes_and_graph(shape):
    from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv
    from sglang.kernels.ops.quantization.ascend_fp4 import qsa_fp4_fake_quant_kv

    torch.manual_seed(77 + len(shape) + sum(shape))
    d = shape[-1]
    x = torch.randn(shape, dtype=torch.bfloat16, device="npu")
    if x.numel() > 0:
        scales = torch.logspace(-5, 3, d, device="npu").to(torch.bfloat16)
        x = x * scales
        x.view(-1, 16)[0].zero_()

    act = qsa_fp4_fake_quant_kv(x)
    act_disp = fake_quant_compressed_kv(x)
    torch.npu.synchronize()
    ref = _ref_fp4_fake_quant_kv(x)
    assert torch.equal(act.cpu(), ref)
    assert torch.equal(act_disp.cpu(), ref)

    if shape in ((4, 256), (513, 256)):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            g_out = qsa_fp4_fake_quant_kv(x)
        for seed in (101, 202):
            torch.manual_seed(seed)
            x.normal_(std=2.0)
            graph.replay()
            torch.npu.synchronize()
            assert torch.equal(g_out.cpu(), _ref_fp4_fake_quant_kv(x))


@pytest.mark.parametrize(
    "M,S,use_row_map",
    [
        (0, 2051, False),
        (1, 2051, True),
        (4, 2051, True),
        (17, 2051, False),
        (64, 2051, True),
        (5, 7, False),
        (3, 512, True),
    ],
)
def test_qsa_logical_to_physical_native_and_graph(M, S, use_row_map):
    from sglang.kernels.ops.attention.qsa_ascend.metadata import qsa_logical_to_physical

    torch.manual_seed(91 + M + S + int(use_row_map))
    B = max(M, 8)
    R = 64
    W = 4096
    table = torch.randint(0, 100000, (R, W), dtype=torch.int32, device="npu")
    slens = torch.randint(0, W + 200, (B,), dtype=torch.int32, device="npu")
    slens[0] = 0  # zero-length request
    slens[1] = W + 50  # exceeds W to verify idx < W guard

    if use_row_map:
        row_map = torch.randperm(R, dtype=torch.int32, device="npu")[:B]
        row_map[min(2, B - 1)] = -1  # invalid row_map entry
        row_map[min(3, B - 1)] = R + 5  # out-of-range row_map entry
        sids = torch.arange(M, dtype=torch.int32, device="npu") % B
    else:
        row_map = None
        # Multi-request prefill mapping with repeated sequence IDs
        sids = (torch.arange(M, dtype=torch.int32, device="npu") // 2) % B

    li = torch.randint(-5, W + 100, (M, S), dtype=torch.int32, device="npu")
    if M > 0 and S >= 16:
        # Inject realistic 4-token contiguous runs and -1 padding tails
        li[0, :8] = torch.tensor([0, 1, 2, 3, 12, 13, 14, 15], dtype=torch.int32, device="npu")
        li[0, -4:] = -1

    act = qsa_logical_to_physical(li, sids, slens, table, row_map=row_map)
    torch.npu.synchronize()
    ref = _ref_logical_to_physical(li, sids, slens, table, row_map=row_map)
    assert torch.equal(act.cpu(), ref)

    if M in (4, 17) and S == 2051:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            g_out = qsa_logical_to_physical(li, sids, slens, table, row_map=row_map)
        for seed in (301, 402):
            torch.manual_seed(seed)
            li.copy_(torch.randint(-3, W + 50, (M, S), dtype=torch.int32, device="npu"))
            slens.copy_(torch.randint(0, W + 50, (B,), dtype=torch.int32, device="npu"))
            table.copy_(torch.randint(0, 100000, (R, W), dtype=torch.int32, device="npu"))
            if row_map is not None:
                row_map.copy_(torch.randperm(R, dtype=torch.int32, device="npu")[:B])
            graph.replay()
            torch.npu.synchronize()
            ref2 = _ref_logical_to_physical(li, sids, slens, table, row_map=row_map)
            assert torch.equal(g_out.cpu(), ref2)


def test_qsa_capture_last_row_npu_matches_scatter_reduce():
    # Verify the zero-CPU-fallback scatter_add_ + cumsum formula used in
    # QwenSparseAttnBackend.capture_mtp_sparse_indices matches scatter_reduce_("amax").
    cases = [
        (5, [3, 0, 2, 0, 1], 6),
        (4, [0, 0, 2, 1], 3),
        (5, [2, 0, 3, 1, 0], 4),  # truncated num_rows
        (1, [4], 4),
    ]
    for bs, lens, num_rows in cases:
        row_to_req_cpu = torch.repeat_interleave(
            torch.arange(bs, dtype=torch.long), torch.tensor(lens, dtype=torch.long)
        )[:num_rows]
        ref = torch.full((bs,), -1, dtype=torch.long)
        rows = torch.arange(row_to_req_cpu.numel(), dtype=torch.long)
        ref.scatter_reduce_(0, row_to_req_cpu, rows, "amax")

        row_to_req = row_to_req_cpu.to("npu")
        last_row = torch.full((bs,), -1, dtype=torch.long, device="npu")
        counts = torch.zeros_like(last_row)
        counts.scatter_add_(0, row_to_req, torch.ones_like(row_to_req))
        ends = counts.cumsum(0) - 1
        act = torch.where(counts > 0, ends, last_row)
        torch.npu.synchronize()
        assert torch.equal(act.cpu(), ref)


def _ref_sparse_attn_gated(q, kc, vc, slots, scale, gate):
    out = _ref_sparse_attn(q, kc, vc, slots, scale).float()
    g = gate.cpu().float().reshape(out.shape)
    return (out * torch.sigmoid(g)).to(torch.bfloat16)


@pytest.mark.parametrize(
    "M,S,strided_3d",
    [
        (1, 2051, True),   # Split-S path + strided 3D gate
        (1, 2051, False),  # Split-S path + 2D contiguous gate
        (17, 515, True),   # Multi-tile partial + empty row
        (128, 2051, True), # Non-Split-S production decode B=128 geometry
    ],
)
def test_qsa_sparse_attention_fused_gate_and_graph(M, S, strided_3d):
    from sglang.srt.hardware_backend.npu.qwen4.qsa_dispatch import qsa_sparse_attention

    torch.manual_seed(141 + M + S + int(strided_3d))
    Hq, Hkv, D = 8, 1, 256
    num_slots = 4096
    q = torch.randn((M, Hq, D), dtype=torch.bfloat16, device="npu") * 0.4
    kc = torch.randn((num_slots, Hkv, D), dtype=torch.bfloat16, device="npu") * 0.4
    vc = torch.randn((num_slots, Hkv, D), dtype=torch.bfloat16, device="npu") * 0.4

    blks = torch.randint(0, (num_slots - 4) // 4, (M, (S + 3) // 4), dtype=torch.int32, device="npu")
    slots = (blks.unsqueeze(-1) * 4 + torch.arange(4, dtype=torch.int32, device="npu")).reshape(M, -1)[:, :S].contiguous()
    if M > 1:
        slots[-1, :] = -1
    slots[:, -1] = -1

    if strided_3d:
        # Mirror qwen3_5 qkv_proj view stride: stride_row = 2*Hq*D + 2*Hkv*D, stride_head = 2*D.
        qkv = torch.randn((M, 2 * Hq * D + 2 * Hkv * D), dtype=torch.bfloat16, device="npu")
        gate = qkv[:, : 2 * Hq * D].view(M, Hq, 2, D)[:, :, 1, :]
    else:
        gate = torch.randn((M, Hq * D), dtype=torch.bfloat16, device="npu")

    scale = 1.0 / math.sqrt(D)
    act = qsa_sparse_attention(q, kc, vc, slots, softmax_scale=scale, output_gate=gate)
    torch.npu.synchronize()
    ref = _ref_sparse_attn_gated(q, kc, vc, slots, scale, gate)
    torch.testing.assert_close(act.cpu(), ref, atol=2.5e-2, rtol=2.5e-2)

    if M in (1, 17) and strided_3d:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            g_out = qsa_sparse_attention(q, kc, vc, slots, softmax_scale=scale, output_gate=gate)
        for seed in (501, 502):
            torch.manual_seed(seed)
            q.normal_(std=0.4)
            qkv.normal_(std=0.8)
            graph.replay()
            torch.npu.synchronize()
            ref2 = _ref_sparse_attn_gated(q, kc, vc, slots, scale, gate)
            torch.testing.assert_close(g_out.cpu(), ref2, atol=2.5e-2, rtol=2.5e-2)


@pytest.mark.parametrize(
    "M,page_size,use_sids,use_row_map",
    [
        (0, 64, False, True),
        (1, 64, False, True),
        (17, 64, True, False),
        (128, 64, False, True),
        (512, 64, True, True),
        (17, 1, True, False),
    ],
)
def test_qsa_expand_blocks_to_physical_and_paged_l2p(M, page_size, use_sids, use_row_map):
    from sglang.kernels.ops.attention.qsa_ascend.metadata import (
        qsa_expand_blocks_to_physical,
        qsa_logical_to_physical,
    )
    from sglang.srt.layers.attention.qsa.kernel import torch_expand_qsa_block_indices

    torch.manual_seed(211 + M + page_size + int(use_sids) * 7 + int(use_row_map) * 13)
    ratio, token_topk, block_topk = 4, 2048, 512
    B = max(M, 8)
    R = 32
    W = 4096
    if page_size > 1:
        num_p = W // page_size
        pbase = torch.randint(1, 5000, (R, num_p), dtype=torch.int32, device="npu") * page_size
        table = (pbase.unsqueeze(-1) + torch.arange(page_size, dtype=torch.int32, device="npu")).reshape(R, W).contiguous()
    else:
        table = torch.randint(0, 100000, (R, W), dtype=torch.int32, device="npu")

    slens = torch.randint(0, W + 100, (B,), dtype=torch.int32, device="npu")
    slens[0] = 0
    slens[1] = 17
    slens[2] = W + 32

    sids = (torch.arange(M, dtype=torch.int32, device="npu") % B) if use_sids else None
    row_map = None
    if use_row_map:
        row_map = torch.randint(0, R, (B,), dtype=torch.int32, device="npu")
        row_map[min(3, B - 1)] = -1
        row_map[min(4, B - 1)] = R + 2

    eff_sids = sids if sids is not None else torch.arange(M, dtype=torch.int32, device="npu")
    row_slens = slens.index_select(0, eff_sids.long()) if M > 0 else torch.empty(0, dtype=torch.int32, device="npu")
    qpos = (row_slens - 1).clamp(min=0)
    blk = torch.randint(-2, W // ratio + 5, (M, block_topk), dtype=torch.int32, device="npu")
    if M >= 2:
        blk[0, 12:] = -1

    act = qsa_expand_blocks_to_physical(
        blk, qpos, slens, table, ratio, token_topk,
        sequence_ids=sids, row_map=row_map, page_size=page_size,
    )
    torch.npu.synchronize()

    exp_log = torch_expand_qsa_block_indices(blk, qpos, row_slens, ratio, token_topk)
    ref = _ref_logical_to_physical(exp_log, eff_sids, slens, table, row_map=row_map)
    assert torch.equal(act.cpu(), ref)

    if M > 0 and page_size == 64:
        act_l2p = qsa_logical_to_physical(
            exp_log, eff_sids, slens, table, row_map=row_map, page_size=page_size
        )
        torch.npu.synchronize()
        assert torch.equal(act_l2p.cpu(), ref)

    if M == 128 and page_size == 64:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            g_out = qsa_expand_blocks_to_physical(
                blk, qpos, slens, table, ratio, token_topk,
                sequence_ids=sids, row_map=row_map, page_size=page_size,
            )
        blk.copy_(torch.randint(-1, W // ratio, (M, block_topk), dtype=torch.int32, device="npu"))
        graph.replay()
        torch.npu.synchronize()
        exp2 = torch_expand_qsa_block_indices(blk, qpos, row_slens, ratio, token_topk)
        ref2 = _ref_logical_to_physical(exp2, eff_sids, slens, table, row_map=row_map)
        assert torch.equal(g_out.cpu(), ref2)


def test_qsa_topk_premasked_packed_and_paged():
    from sglang.srt.hardware_backend.npu.qwen4.qsa_dispatch import (
        qsa_mqa_packed,
        qsa_mqa_paged,
        qsa_topk,
    )
    from sglang.srt.layers.attention.qsa.kernel import qsa_fast_topk

    torch.manual_seed(311)
    # Packed prefill premasked topk (incl. len=0, len<topk, starts>0)
    q = torch.randn((32, 4, 128), dtype=torch.bfloat16, device="npu") * 0.3
    k = torch.randn((1024, 1, 128), dtype=torch.bfloat16, device="npu") * 0.3
    rs = torch.tensor([0, 0, 100, 100, 500, 900, 1000] + [0] * 25, dtype=torch.int32, device="npu")
    re = torch.tensor([0, 17, 100, 115, 1024, 1024, 1024] + [700] * 25, dtype=torch.int32, device="npu")
    logits = qsa_mqa_packed(q, k, rs, re)
    ref = qsa_fast_topk(logits, rs, re, topk=512, premasked=False)
    act = qsa_fast_topk(logits, rs, re, topk=512, premasked=True)
    torch.npu.synchronize()
    for r in range(32):
        rv = ref[r][ref[r] >= 0].tolist()
        av = act[r][act[r] >= 0].tolist()
        assert len(rv) == len(av) and set(rv) == set(av)
        assert (act[r, : len(av)] >= 0).all() and (act[r, len(av) :] == -1).all()

    # Paged decode premasked topk (starts=None + ctx > max_pages*page_size)
    kc = torch.randn((64, 16, 1, 128), dtype=torch.bfloat16, device="npu") * 0.3
    pt = torch.randint(0, 64, (16, 32), dtype=torch.int32, device="npu")
    ctx = torch.tensor([0, 1, 17, 511, 512, 600, 1000] + [300] * 9, dtype=torch.int32, device="npu")
    logits_p = qsa_mqa_paged(q[:16], kc, pt, ctx, max_model_len=1024)
    eff_ctx = ctx.clamp(max=32 * 16)
    ref_p = qsa_topk(logits_p, eff_ctx, 512, torch.zeros_like(eff_ctx), premasked=False)
    act_p = qsa_fast_topk(logits_p, None, ctx, topk=512, premasked=True)
    torch.npu.synchronize()
    for r in range(16):
        rv = ref_p[r][ref_p[r] >= 0].tolist()
        av = act_p[r][act_p[r] >= 0].tolist()
        assert len(rv) == len(av) and set(rv) == set(av)
        assert (act_p[r, : len(av)] >= 0).all() and (act_p[r, len(av) :] == -1).all()

    # Empty M=0 / cols=0 guards
    empty_l = torch.empty((0, 128), dtype=torch.float32, device="npu")
    assert qsa_topk(empty_l, torch.empty((0,), dtype=torch.int32, device="npu"), 512, None, premasked=True).shape == (0, 512)


@pytest.mark.parametrize(
    "blks_per_seq,ratio,stride",
    [
        ([0], 4, 64),
        ([1024], 4, 4096),
        ([0, 17, 513, 1, 0, 256, 63], 4, 2112),
        ([13, 129, 7], 2, 301),
    ],
)
def test_qsa_gather_compressed_keys_native(blks_per_seq, ratio, stride):
    from sglang.srt.layers.attention.qsa.kernel import gather_qsa_compressed_keys

    torch.manual_seed(401 + sum(blks_per_seq) + ratio)
    cap = 4096
    bs = len(blks_per_seq)
    total_b = sum(blks_per_seq)
    comp = torch.randn((cap, 1, 128), dtype=torch.bfloat16, device="npu")
    cu = torch.tensor([0] + list(torch.tensor(blks_per_seq).cumsum(0).tolist()), dtype=torch.int32, device="npu")
    num_p = (stride + 63) // 64
    pbase = torch.randint(0, (cap * ratio - 64) // 64, (bs, num_p), dtype=torch.int32, device="npu") * 64
    tbl = (pbase.unsqueeze(-1) + torch.arange(64, dtype=torch.int32, device="npu")).reshape(bs, -1)[:, :stride].contiguous()

    got = gather_qsa_compressed_keys(comp, tbl, cu, total_b, max(blks_per_seq, default=0), ratio)
    torch.npu.synchronize()
    if total_b == 0:
        assert got.shape == (0, 1, 128)
        return
    counts = (cu[1:] - cu[:-1]).long()
    seq_ids = torch.repeat_interleave(torch.arange(bs, device="npu", dtype=torch.long), counts)
    local_blk = torch.arange(total_b, device="npu", dtype=torch.long) - cu[seq_ids].long()
    cols = (local_blk * ratio).clamp(0, stride - 1)
    first_slots = tbl.reshape(-1).index_select(0, seq_ids * stride + cols).long()
    comp_slots = (first_slots // ratio).clamp(0, cap - 1)
    ref = comp.index_select(0, comp_slots)
    assert torch.equal(got.cpu(), ref.cpu())


@pytest.mark.parametrize(
    "M,Hq,D,page_size,rpr,max_len",
    [
        (16, 4, 128, 16, 4, 1024),
        (15, 4, 128, 16, 3, 613),
        (16, 8, 256, 16, 4, 512),
        (128, 4, 128, 16, 4, 1024),
    ],
)
def test_qsa_mqa_paged_grouped_and_graph(M, Hq, D, page_size, rpr, max_len):
    from sglang.srt.hardware_backend.npu.qwen4.qsa_dispatch import qsa_mqa_paged

    torch.manual_seed(511 + M + rpr + max_len)
    num_pages = 128
    max_pages = (max_len + page_size - 1) // page_size
    kc = torch.randn((num_pages, page_size, 1, D), dtype=torch.bfloat16, device="npu") * 0.3
    q = torch.randn((M, Hq, D), dtype=torch.bfloat16, device="npu") * 0.3
    reqs = M // rpr
    pt = torch.randint(0, num_pages, (reqs, max_pages), dtype=torch.int32, device="npu").repeat_interleave(rpr, dim=0).contiguous()
    ctx = torch.randint(0, max_len + 1, (M,), dtype=torch.int32, device="npu")
    ctx[:rpr] = 0  # completely empty verify group

    act = qsa_mqa_paged(q, kc, pt, ctx, max_len, rows_per_request=rpr)
    torch.npu.synchronize()
    ref = _ref_mqa_paged(q, kc, pt, ctx, max_len)
    act_c = act.cpu()
    assert torch.equal(torch.isneginf(act_c), torch.isneginf(ref))
    fin = torch.isfinite(ref)
    if fin.any():
        torch.testing.assert_close(act_c[fin], ref[fin], atol=2.5e-2, rtol=2.5e-2)

    if M == 16 and Hq == 4 and rpr == 4:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            g_out = qsa_mqa_paged(q, kc, pt, ctx, max_len, rows_per_request=rpr)
        q.normal_(std=0.3)
        ctx.copy_(torch.randint(1, max_len + 1, (M,), dtype=torch.int32, device="npu"))
        graph.replay()
        torch.npu.synchronize()
        ref2 = _ref_mqa_paged(q, kc, pt, ctx, max_len)
        gc = g_out.cpu()
        assert torch.equal(torch.isneginf(gc), torch.isneginf(ref2))
        fin2 = torch.isfinite(ref2)
        torch.testing.assert_close(gc[fin2], ref2[fin2], atol=2.5e-2, rtol=2.5e-2)


@pytest.mark.parametrize(
    "mode,bs,num_rows,ext_len,max_pages,num_pad",
    [
        (0, 16, 16, 1, 1024, 3),
        (1, 16, 64, 4, 1024, 2),
        (2, 16, 64, 4, 1024, 3),
        (1, 8, 32, 4, 513, 1),
    ],
)
def test_qsa_graph_metadata_modes(mode, bs, num_rows, ext_len, max_pages, num_pad):
    from types import SimpleNamespace
    from sglang.kernels.ops.attention.qsa_ascend.metadata import qsa_graph_metadata

    torch.manual_seed(611 + mode * 17 + max_pages)
    R, W, full_page, ratio, ring = 64, 65536, 64, 4, 16
    pbase = torch.randint(1, 4000, (R, W // full_page), dtype=torch.int32, device="npu") * full_page
    rtt = (pbase.unsqueeze(-1) + torch.arange(full_page, dtype=torch.int32, device="npu")).reshape(R, W).contiguous()
    rtt[0, :full_page] = -1
    sl = torch.randint(8, 4000, (bs,), dtype=torch.int32, device="npu")
    rp = torch.randint(0, R, (bs,), dtype=torch.int32, device="npu")
    el = torch.randint(0, 5, (bs,), dtype=torch.int32, device="npu") if mode == 2 else None

    idx_meta = SimpleNamespace(
        compress_ratio=ratio,
        graph_prefix_lengths=torch.empty(num_rows, dtype=torch.int32, device="npu"),
        graph_compressed_lengths=torch.empty(num_rows, dtype=torch.int32, device="npu"),
        graph_write_locs=torch.empty(num_rows, dtype=torch.int32, device="npu"),
        graph_compressed_page_table=torch.full((num_rows, max_pages), -99, dtype=torch.int32, device="npu"),
        decode_logical_positions=torch.empty(num_rows, dtype=torch.int32, device="npu"),
        pending_ring_slots=torch.empty(num_rows, dtype=torch.int64, device="npu"),
        graph_ring_group_locs=torch.empty((num_rows, ratio), dtype=torch.int32, device="npu"),
    )
    meta = SimpleNamespace(
        sequence_lengths=torch.empty(num_rows, dtype=torch.int32, device="npu"),
        row_req_pool_indices=torch.empty(num_rows, dtype=torch.int32, device="npu"),
        indexer_metadata=idx_meta,
    )
    pool = SimpleNamespace(qsa_ring_size=ring, qsa_compressed_page_size=full_page // ratio)
    qsa_graph_metadata(
        mode=mode, bs=bs, num_rows=num_rows, seq_lens=sl, req_pool_indices=rp,
        extend_lens=el, extend_len=ext_len, num_padding=num_pad, metadata=meta,
        req_to_token=rtt, pool=pool, seq_offset=0,
    )
    torch.npu.synchronize()

    real_reqs = max(0, min(bs, bs - num_pad))
    sl_c, rp_c = sl.cpu().tolist(), rp.cpu().tolist()
    el_c = el.cpu().tolist() if el is not None else None
    rtt_c = rtt.cpu()
    valid_p = min(max_pages, W // full_page)
    ref_pt = torch.zeros((num_rows, max_pages), dtype=torch.int32)
    ref_seq = torch.zeros(num_rows, dtype=torch.int32)
    ref_req = torch.zeros(num_rows, dtype=torch.int32)
    for row in range(num_rows):
        if mode == 0:
            s_v, r_v = (sl_c[row], rp_c[row]) if row < real_reqs else (1, 0)
        elif mode == 1:
            rr, loc = row // ext_len, row % ext_len
            s_v, r_v = (sl_c[rr] + loc + 1, rp_c[rr]) if rr < real_reqs else (1, 0)
        else:
            off, s_v, r_v = 0, 1, 0
            for j in range(real_reqs):
                eff = max(0, el_c[j])
                if row < off + eff:
                    pre = max(0, sl_c[j] - eff)
                    s_v, r_v = min(sl_c[j], pre + 1 + (row - off)), rp_c[j]
                    break
                off += eff
        ref_seq[row] = s_v
        ref_req[row] = r_v
        if 0 <= r_v < R:
            vals = rtt_c[r_v, : valid_p * full_page : full_page]
            ref_pt[row, :valid_p] = torch.where(vals > 0, vals // full_page, torch.zeros_like(vals))
    assert torch.equal(meta.sequence_lengths.cpu(), ref_seq)
    assert torch.equal(meta.row_req_pool_indices.cpu(), ref_req)
    assert torch.equal(idx_meta.graph_compressed_page_table.cpu(), ref_pt)


def _ref_indexer_gemma_norm(x, w, eps):
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rms * (1.0 + w.float())).to(torch.bfloat16)


def _ref_indexer_mrope(x, pos, cs_cache, axis_map, rotary_dim, is_neox):
    if rotary_dim == 0:
        return x
    half = rotary_dim // 2
    pos2 = pos.unsqueeze(0) if pos.ndim == 1 else pos
    pos3 = torch.stack([pos2[a if a < pos2.shape[0] else 0] for a in range(3)], dim=0)
    ax_pos = pos3[axis_map.long()].t()
    pair_idx = torch.arange(half, device=x.device).unsqueeze(0).expand(pos3.shape[1], half)
    cos = cs_cache[ax_pos, pair_idx].to(torch.bfloat16).float()
    sin = cs_cache[ax_pos, half + pair_idx].to(torch.bfloat16).float()
    if x.ndim == 3:
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    xr = x[..., :rotary_dim].float()
    xt = x[..., rotary_dim:]
    if is_neox:
        x1, x2 = xr[..., :half], xr[..., half:]
        t1 = (x1 * cos).to(torch.bfloat16).float()
        t2 = (x2 * sin).to(torch.bfloat16).float()
        t3 = (x2 * cos).to(torch.bfloat16).float()
        t4 = (x1 * sin).to(torch.bfloat16).float()
        rot = torch.cat([(t1 - t2).to(torch.bfloat16), (t3 + t4).to(torch.bfloat16)], dim=-1)
    else:
        x1, x2 = xr[..., 0::2], xr[..., 1::2]
        t1 = (x1 * cos).to(torch.bfloat16).float()
        t2 = (x2 * sin).to(torch.bfloat16).float()
        t3 = (x2 * cos).to(torch.bfloat16).float()
        t4 = (x1 * sin).to(torch.bfloat16).float()
        rot = torch.stack([(t1 - t2).to(torch.bfloat16), (t3 + t4).to(torch.bfloat16)], dim=-1).flatten(-2)
    return torch.cat([rot, xt], dim=-1)


@pytest.mark.parametrize(
    "M,Hq,Hq_pad,D,rdim,is_neox,use_3d",
    [
        (0, 4, None, 128, 64, True, False),
        (1, 4, None, 128, 64, True, False),
        (128, 4, None, 128, 64, True, False),
        (512, 4, 8, 128, 64, True, True),
        (33, 4, None, 128, 64, False, True),
        (17, 4, None, 256, 128, True, False),
        (17, 4, 8, 64, 64, True, True),
    ],
)
def test_qsa_indexer_prep_fused_and_graph(M, Hq, Hq_pad, D, rdim, is_neox, use_3d):
    from sglang.kernels.ops.attention.qsa_ascend.metadata import (
        qsa_index_k_compress_store,
        qsa_index_q_norm_rope_store,
    )

    torch.manual_seed(711 + M + D + int(is_neox) * 3 + int(use_3d) * 5)
    cap_pos, eps, ratio = 4096, 1e-6, 4
    qk = torch.randn((M, (Hq + 1) * D), dtype=torch.bfloat16, device="npu") * 0.5
    w_q = torch.randn((D,), dtype=torch.bfloat16, device="npu") * 0.2
    w_k = torch.randn((D,), dtype=torch.bfloat16, device="npu") * 0.2
    cs = torch.randn((cap_pos, rdim), dtype=torch.float32, device="npu") * 0.5
    half = rdim // 2
    am = (torch.arange(half, dtype=torch.int32, device="npu") % 3) if use_3d else torch.zeros(half, dtype=torch.int32, device="npu")
    pos = torch.randint(0, cap_pos, (3, M + 5), dtype=torch.int64, device="npu")[:, :M] if use_3d else torch.randint(0, cap_pos, (M,), dtype=torch.int64, device="npu")
    num_slots = max(M + 32, 32)
    cache_loc = torch.arange(M, dtype=torch.int64, device="npu")
    ks_buf = torch.zeros((num_slots, D), dtype=torch.bfloat16, device="npu")
    rp_buf = torch.full((num_slots, 3), -555, dtype=torch.int64, device="npu")

    q_act = qsa_index_q_norm_rope_store(
        qk, pos, cs, am, w_q, cache_loc, ks_buf, rp_buf,
        Hq, rdim, eps, is_neox, q_heads_padded=Hq_pad, out_dtype=torch.bfloat16,
    )
    torch.npu.synchronize()
    eff_pad = Hq if Hq_pad is None else Hq_pad
    assert q_act.shape == (M, eff_pad, D)
    if M == 0:
        return

    q_ref = _ref_indexer_mrope(_ref_indexer_gemma_norm(qk[:, : Hq * D].view(M, Hq, D), w_q, eps), pos, cs, am, rdim, is_neox)
    if eff_pad > Hq:
        q_ref = torch.cat([q_ref, torch.zeros((M, eff_pad - Hq, D), dtype=torch.bfloat16, device="npu")], dim=1)
    torch.testing.assert_close(q_act.cpu(), q_ref.cpu(), atol=2e-2, rtol=2e-2)
    assert torch.equal(ks_buf[:M].cpu(), qk[:, Hq * D :].cpu())
    pos_exp = pos.t() if use_3d else pos.unsqueeze(1).expand(M, 3)
    assert torch.equal(rp_buf[:M].cpu(), pos_exp.cpu())
    assert (rp_buf[M:].cpu() == -555).all()

    G = max(1, M // ratio)
    glocs = (torch.arange(G * ratio, dtype=torch.int32, device="npu") % M).view(G, ratio)
    wlocs = torch.arange(1, G + 1, dtype=torch.int32, device="npu")
    if G >= 4:
        wlocs[1] = 0  # dummy slot-0 write
    comp_buf = torch.zeros((G + 8, D), dtype=torch.bfloat16, device="npu")
    qsa_index_k_compress_store(ks_buf, glocs, rp_buf, cs, am, w_k, wlocs, comp_buf, ratio, rdim, eps, is_neox)
    torch.npu.synchronize()

    pooled = ks_buf[glocs.long()].float().mean(dim=1).to(torch.bfloat16)
    k_ref = _ref_indexer_mrope(_ref_indexer_gemma_norm(pooled, w_k, eps), rp_buf[glocs[:, 0].long()].t(), cs, am, rdim, is_neox)
    for g in range(G):
        wl = int(wlocs[g])
        if wl > 0:
            torch.testing.assert_close(comp_buf[wl].cpu(), k_ref[g].cpu(), atol=2e-2, rtol=2e-2)

    if M == 128 and D == 128 and is_neox and not use_3d:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            gq = qsa_index_q_norm_rope_store(qk, pos, cs, am, w_q, cache_loc, ks_buf, rp_buf, Hq, rdim, eps, is_neox)
            qsa_index_k_compress_store(ks_buf, glocs, rp_buf, cs, am, w_k, wlocs, comp_buf, ratio, rdim, eps, is_neox)
        qk.normal_(std=0.5)
        pos.copy_(torch.randint(0, cap_pos, (M,), dtype=torch.int64, device="npu"))
        graph.replay()
        torch.npu.synchronize()
        q_ref2 = _ref_indexer_mrope(_ref_indexer_gemma_norm(qk[:, : Hq * D].view(M, Hq, D), w_q, eps), pos, cs, am, rdim, is_neox)
        torch.testing.assert_close(gq.cpu(), q_ref2.cpu(), atol=2e-2, rtol=2e-2)
        pooled2 = ks_buf[glocs.long()].float().mean(dim=1).to(torch.bfloat16)
        k_ref2 = _ref_indexer_mrope(_ref_indexer_gemma_norm(pooled2, w_k, eps), rp_buf[glocs[:, 0].long()].t(), cs, am, rdim, is_neox)
        for g in range(G):
            wl = int(wlocs[g])
            if wl > 0:
                torch.testing.assert_close(comp_buf[wl].cpu(), k_ref2[g].cpu(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("use_3d", [False, True])
def test_qsa_indexer_prep_bf16_cos_sin_cache(use_3d):
    from sglang.kernels.ops.attention.qsa_ascend.metadata import (
        qsa_index_k_compress_store,
        qsa_index_q_norm_rope_store,
    )

    torch.manual_seed(909 + int(use_3d))
    M, Hq, D, rdim, cap_pos, eps, ratio = 64, 4, 128, 64, 4096, 1e-6, 4
    qk = torch.randn((M, (Hq + 1) * D), dtype=torch.bfloat16, device="npu") * 0.5
    w_q = torch.randn((D,), dtype=torch.bfloat16, device="npu") * 0.2
    w_k = torch.randn((D,), dtype=torch.bfloat16, device="npu") * 0.2
    cs_f32 = torch.randn((cap_pos, rdim), dtype=torch.float32, device="npu") * 0.5
    cs_bf16 = cs_f32.to(torch.bfloat16).contiguous()
    half = rdim // 2
    am = (
        (torch.arange(half, dtype=torch.int32, device="npu") % 3)
        if use_3d
        else torch.zeros(half, dtype=torch.int32, device="npu")
    )
    pos = (
        torch.randint(0, cap_pos, (3, M), dtype=torch.int64, device="npu")
        if use_3d
        else torch.randint(0, cap_pos, (M,), dtype=torch.int64, device="npu")
    )
    cache_loc = torch.arange(M, dtype=torch.int64, device="npu")
    ks_f32 = torch.zeros((M + 8, D), dtype=torch.bfloat16, device="npu")
    ks_bf16 = torch.zeros_like(ks_f32)
    rp_f32 = torch.zeros((M + 8, 3), dtype=torch.int64, device="npu")
    rp_bf16 = torch.zeros_like(rp_f32)

    q_f32 = qsa_index_q_norm_rope_store(
        qk, pos, cs_f32, am, w_q, cache_loc, ks_f32, rp_f32, Hq, rdim, eps, True
    )
    q_bf16 = qsa_index_q_norm_rope_store(
        qk, pos, cs_bf16, am, w_q, cache_loc, ks_bf16, rp_bf16, Hq, rdim, eps, True
    )
    G = M // ratio
    glocs = torch.arange(M, dtype=torch.int32, device="npu").view(G, ratio)
    wlocs = torch.arange(1, G + 1, dtype=torch.int32, device="npu")
    comp_f32 = torch.zeros((G + 4, D), dtype=torch.bfloat16, device="npu")
    comp_bf16 = torch.zeros_like(comp_f32)
    qsa_index_k_compress_store(
        ks_f32, glocs, rp_f32, cs_f32, am, w_k, wlocs, comp_f32, ratio, rdim, eps, True
    )
    qsa_index_k_compress_store(
        ks_bf16, glocs, rp_bf16, cs_bf16, am, w_k, wlocs, comp_bf16, ratio, rdim, eps, True
    )
    torch.npu.synchronize()
    assert torch.equal(q_bf16.cpu(), q_f32.cpu())
    assert torch.equal(comp_bf16.cpu(), comp_f32.cpu())


@pytest.mark.parametrize(
    "M,Hq,D,page_size,rpr,max_len,topk",
    [
        (1, 4, 128, 16, 1, 2048, 512),
        (4, 4, 128, 16, 4, 4096, 512),
        (8, 4, 128, 16, 4, 8192, 512),
        (24, 4, 128, 16, 1, 2048, 512),
        (96, 4, 128, 16, 4, 4096, 512),
        (4, 4, 256, 16, 4, 2048, 512),
        (4, 8, 128, 16, 4, 2048, 512),
        (4, 4, 128, 1, 4, 1024, 512),
    ],
)
def test_qsa_mqa_paged_topk_parity_and_graph(M, Hq, D, page_size, rpr, max_len, topk):
    from sglang.srt.hardware_backend.npu.qwen4.qsa_dispatch import (
        qsa_mqa_paged,
        qsa_mqa_paged_topk,
    )

    torch.manual_seed(1234 + M + D + page_size)
    max_pages = (max_len + page_size - 1) // page_size
    num_pages = max_pages + 32
    q = torch.randn((M, Hq, D), dtype=torch.bfloat16, device="npu") * 0.5
    kc = torch.randn((num_pages, page_size, 1, D), dtype=torch.bfloat16, device="npu") * 0.5
    num_reqs = M // rpr
    req_pt = torch.randint(0, num_pages, (num_reqs, max_pages), dtype=torch.int32, device="npu")
    pt = req_pt.repeat_interleave(rpr, dim=0).contiguous()

    # Cover boundary lengths: 0, <topk, ==topk, ==topk+1, partial tile, full max_len.
    base_lens = [0, 1, 63, 64, topk - 1, topk, topk + 1, topk + 88, max_len - 7, max_len]
    ctx_list = [min(base_lens[i % len(base_lens)], max_len) for i in range(M)]
    ctx = torch.tensor(ctx_list, dtype=torch.int32, device="npu")

    idx = qsa_mqa_paged_topk(q, kc, pt, ctx, max_len, topk=topk, rows_per_request=rpr)
    logits = qsa_mqa_paged(q, kc, pt, ctx, max_len, rows_per_request=rpr)
    torch.npu.synchronize()

    idx_cpu = idx.cpu()
    logits_cpu = logits.cpu()
    for r in range(M):
        ec = ctx_list[r]
        row_idx = idx_cpu[r]
        if ec <= topk:
            assert torch.equal(row_idx[:ec], torch.arange(ec, dtype=torch.int32))
            assert (row_idx[ec:] == -1).all()
        else:
            assert (row_idx >= 0).all() and (row_idx < ec).all()
            assert torch.unique(row_idx).numel() == topk
            got_scores = logits_cpu[r, row_idx.long()]
            ref_scores = torch.topk(logits_cpu[r, :ec], topk).values
            torch.testing.assert_close(
                torch.sort(got_scores, descending=True).values, ref_scores, atol=0.0, rtol=0.0
            )

    # Verify NPU Graph capture & replay with mutated lengths (covering trivial <-> scored flip).
    if M == 4 and Hq == 4 and D == 128 and page_size == 16:
        stream = torch.npu.Stream()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=stream, auto_dispatch_capture=True):
            g_out = qsa_mqa_paged_topk(q, kc, pt, ctx, max_len, topk=topk, rows_per_request=rpr)
        for new_lens in ([10, 11, 12, 13], [511, 512, 513, 514], [max_len - 3, max_len - 2, max_len - 1, max_len]):
            ctx.copy_(torch.tensor(new_lens, dtype=torch.int32, device="npu"))
            g.replay()
            ref_logits = qsa_mqa_paged(q, kc, pt, ctx, max_len, rows_per_request=rpr)
            torch.npu.synchronize()
            out_cpu = g_out.cpu()
            rl_cpu = ref_logits.cpu()
            for r, ec in enumerate(new_lens):
                if ec <= topk:
                    assert torch.equal(out_cpu[r, :ec], torch.arange(ec, dtype=torch.int32))
                    assert (out_cpu[r, ec:] == -1).all()
                else:
                    assert torch.unique(out_cpu[r]).numel() == topk
                    got_s = torch.sort(rl_cpu[r, out_cpu[r].long()], descending=True).values
                    ref_s = torch.topk(rl_cpu[r, :ec], topk).values
                    torch.testing.assert_close(got_s, ref_s, atol=0.0, rtol=0.0)


def test_qsa_mqa_paged_topk_1m_context():
    """Verify fused MQA+TopK at full 1M context (262,144 compressed blocks, 16,384 pages)."""
    from sglang.srt.hardware_backend.npu.qwen4.qsa_dispatch import qsa_mqa_paged_topk

    torch.manual_seed(2026)
    M, Hq, D, page_size, topk = 4, 4, 128, 16, 512
    max_pages = 16384  # 16384 * 16 = 262,144 compressed blocks = 1,048,576 tokens
    max_len = max_pages * page_size
    num_phys_pages = 256  # Reuse 256 physical pages via page_table for fast memory footprint
    q = torch.randn((M, Hq, D), dtype=torch.bfloat16, device="npu") * 0.5
    kc = torch.randn((num_phys_pages, page_size, 1, D), dtype=torch.bfloat16, device="npu") * 0.5
    # Inject a high-scoring physical page for row 3 at logical pages spanning [0..16383]
    hot_phys = num_phys_pages - 1
    kc[hot_phys].copy_(q[3, 0].view(1, 1, D).expand(page_size, 1, D) * 4.0)

    pt_req = torch.randint(0, num_phys_pages - 1, (1, max_pages), dtype=torch.int32, device="npu")
    hot_logical_pages = [0, 17, 8191, 8192, 16383]
    for lp in hot_logical_pages:
        pt_req[0, lp] = hot_phys
    pt = pt_req.expand(M, max_pages).contiguous()
    ctx = torch.tensor([0, 256, 512, max_len], dtype=torch.int32, device="npu")

    out = qsa_mqa_paged_topk(q, kc, pt, ctx, max_len, topk=topk, rows_per_request=4)
    torch.npu.synchronize()
    out_cpu = out.cpu()
    assert (out_cpu[0] == -1).all()
    assert torch.equal(out_cpu[1, :256], torch.arange(256, dtype=torch.int32))
    assert (out_cpu[1, 256:] == -1).all()
    assert torch.equal(out_cpu[2], torch.arange(512, dtype=torch.int32))
    row3 = out_cpu[3]
    assert (row3 >= 0).all() and (row3 < max_len).all()
    assert torch.unique(row3).numel() == topk
    # All 5 * 16 = 80 blocks from the 5 hot logical pages (including page 16383 at 1M!) must win.
    row3_set = set(row3.tolist())
    for lp in hot_logical_pages:
        for off in range(page_size):
            assert (lp * page_size + off) in row3_set


def test_qsa_1m_dual_bank_physical_lookup():
    """Verify dual-bank UB-cached lookup at full 1M context (W=1,048,576, 16,384 pages)."""
    from sglang.kernels.ops.attention.qsa_ascend.metadata import (
        qsa_expand_blocks_to_physical,
        qsa_logical_to_physical,
    )

    torch.manual_seed(1048576)
    page_size = 64
    num_pages = 16384
    W = num_pages * page_size  # exact 1,048,576
    R = 2
    # Page-aligned physical slot table: row 1 maps logical page p -> physical page ((p*7 + 3) % 16384)
    p_ids = (torch.arange(num_pages, dtype=torch.int32) * 7 + 3) % num_pages
    row1 = (p_ids.unsqueeze(1) * page_size + torch.arange(page_size, dtype=torch.int32)).reshape(-1)
    table = torch.zeros((R, W), dtype=torch.int32, device="npu")
    table[1].copy_(row1.to("npu"))

    # Test logical_to_physical across low bank (<512K), exact split (512K-1, 512K), and 1M tail.
    M, S = 4, 2051
    li_cpu = torch.randint(0, W, (M, S), dtype=torch.int32)
    boundary = [0, 63, 64, 8191 * 64 + 63, 8192 * 64, 8192 * 64 + 17, W - 2, W - 1, -1, W]
    for i, v in enumerate(boundary):
        li_cpu[:, i] = v
    sids = torch.arange(M, dtype=torch.int32, device="npu")
    slens = torch.tensor([512 * 1024, 512 * 1024 + 64, W - 1, W], dtype=torch.int32, device="npu")
    rmap = torch.ones((M,), dtype=torch.int32, device="npu")
    got = qsa_logical_to_physical(li_cpu.to("npu"), sids, slens, table, row_map=rmap, page_size=page_size)
    torch.npu.synchronize()

    got_cpu = got.cpu()
    slens_cpu = slens.cpu()
    for r in range(M):
        lim = int(slens_cpu[r])
        li_r = li_cpu[r]
        valid = (li_r >= 0) & (li_r < lim)
        ref = torch.where(valid, row1[li_r.clamp(0, W - 1).long()], torch.tensor(-1, dtype=torch.int32))
        assert torch.equal(got_cpu[r], ref)

    # Test expand_blocks_to_physical across low/high banks up to token 1,048,575.
    blk_cpu = torch.randint(0, W // 4, (M, 512), dtype=torch.int32)
    blk_cpu[:, 0] = 0
    blk_cpu[:, 1] = 8191 * 16 + 15
    blk_cpu[:, 2] = 8192 * 16
    blk_cpu[:, 3] = (W // 4) - 1
    blk_cpu[:, 511] = -1
    qpos = (slens - 1).to(torch.int32)
    got_exp = qsa_expand_blocks_to_physical(
        blk_cpu.to("npu"), qpos, slens, table, compress_ratio=4, token_topk=2048,
        sequence_ids=sids, row_map=rmap, page_size=page_size,
    )
    torch.npu.synchronize()
    exp_cpu = got_exp.cpu()
    for r in range(M):
        lim = int(slens_cpu[r])
        expected = []
        for b in blk_cpu[r].tolist():
            if b >= 0:
                for o in range(4):
                    t = b * 4 + o
                    if 0 <= t < lim:
                        expected.append(int(row1[t]))
        vis = int(qpos[r].item()) + 1
        tstart = (vis // 4) * 4
        for t in range(tstart, vis):
            if 0 <= t < lim:
                expected.append(int(row1[t]))
        expected = expected[:2051] + [-1] * max(0, 2051 - len(expected))
        assert exp_cpu[r].tolist() == expected


def test_qsa_graph_metadata_1m_active_and_skip():
    """Verify active_pages_only and skip_page_table at 1M max_pages=16,384."""
    from types import SimpleNamespace
    from sglang.kernels.ops.attention.qsa_ascend.metadata import qsa_graph_metadata

    max_pages = 16384
    full_page = 64
    ratio, cpage, ring = 4, 16, 8
    W = max_pages * full_page
    bs, extend_len = 4, 4
    num_rows = bs * extend_len
    rtt = torch.zeros((4, W), dtype=torch.int32, device="npu")
    p_ids = (torch.arange(max_pages, dtype=torch.int32) * 3 + 1) % max_pages
    rtt[1].copy_((p_ids.unsqueeze(1) * full_page + torch.arange(full_page)).reshape(-1).to("npu"))
    rtt[2].copy_(((p_ids + 5) % max_pages).unsqueeze(1).mul(full_page).add(torch.arange(full_page)).reshape(-1).to("npu"))

    pt = torch.full((num_rows, max_pages), -99, dtype=torch.int32, device="npu")
    indexer = SimpleNamespace(
        compress_ratio=ratio,
        graph_prefix_lengths=torch.zeros(num_rows, dtype=torch.int32, device="npu"),
        graph_compressed_lengths=torch.zeros(num_rows, dtype=torch.int32, device="npu"),
        graph_write_locs=torch.zeros(num_rows, dtype=torch.int32, device="npu"),
        graph_compressed_page_table=pt,
        decode_logical_positions=torch.zeros(num_rows, dtype=torch.int32, device="npu"),
        pending_ring_slots=torch.zeros(num_rows, dtype=torch.int64, device="npu"),
        graph_ring_group_locs=torch.zeros((num_rows, ratio), dtype=torch.int32, device="npu"),
    )
    meta = SimpleNamespace(
        sequence_lengths=torch.zeros(num_rows, dtype=torch.int32, device="npu"),
        row_req_pool_indices=torch.zeros(num_rows, dtype=torch.int32, device="npu"),
        indexer_metadata=indexer,
    )
    pool = SimpleNamespace(qsa_ring_size=ring, qsa_compressed_page_size=cpage)
    # Req 0: short (seq_len=256 -> 5 pages), Req 1: full 1M (1,048,572 + 4 -> 16384 pages), Reqs 2-3: padding
    seq_lens = torch.tensor([256, W - 4, 1, 1], dtype=torch.int32, device="npu")
    req_pool = torch.tensor([1, 2, 0, 0], dtype=torch.int32, device="npu")

    qsa_graph_metadata(
        mode=1, bs=bs, num_rows=num_rows, seq_lens=seq_lens, req_pool_indices=req_pool,
        extend_lens=None, extend_len=extend_len, num_padding=2, metadata=meta,
        req_to_token=rtt, pool=pool, active_pages_only=True, skip_page_table=False,
    )
    torch.npu.synchronize()
    pt_cpu = pt.cpu()
    # Req 0 rows 0..3: first 5 pages filled accurately, tail past page 8 untouched (-99)
    assert torch.equal(pt_cpu[0, :5], p_ids[:5])
    assert torch.equal(pt_cpu[3, :5], p_ids[:5])
    assert (pt_cpu[0, 512:] == -99).all()
    # Req 1 rows 4..7: all 16,384 pages filled accurately
    expected_r2 = (p_ids + 5) % max_pages
    assert torch.equal(pt_cpu[4], expected_r2)
    assert torch.equal(pt_cpu[7], expected_r2)
    # Padding rows 8..15: completely untouched (-99)
    assert (pt_cpu[8:] == -99).all()

    # Verify skip_page_table leaves page_table untouched while still updating row metadata
    pt.fill_(-77)
    qsa_graph_metadata(
        mode=0, bs=bs, num_rows=bs, seq_lens=seq_lens, req_pool_indices=req_pool,
        extend_lens=None, extend_len=0, num_padding=2,
        metadata=SimpleNamespace(
            sequence_lengths=meta.sequence_lengths[:bs],
            row_req_pool_indices=meta.row_req_pool_indices[:bs],
            indexer_metadata=SimpleNamespace(
                compress_ratio=ratio,
                graph_prefix_lengths=indexer.graph_prefix_lengths[:bs],
                graph_compressed_lengths=indexer.graph_compressed_lengths[:bs],
                graph_write_locs=indexer.graph_write_locs[:bs],
                graph_compressed_page_table=pt[:bs],
                decode_logical_positions=indexer.decode_logical_positions[:bs],
                pending_ring_slots=indexer.pending_ring_slots[:bs],
                graph_ring_group_locs=indexer.graph_ring_group_locs[:bs],
            ),
        ),
        req_to_token=rtt, pool=pool, seq_offset=1, active_pages_only=True, skip_page_table=True,
    )
    torch.npu.synchronize()
    assert (pt.cpu() == -77).all()
    assert meta.sequence_lengths[:2].cpu().tolist() == [257, W - 3]


def _select_packed(q, k, starts, ends, *, defer=True):
    from types import SimpleNamespace

    from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

    indexer = SimpleNamespace(block_topk=512, token_topk=2048, compress_ratio=4)
    lengths = (ends - starts) * 4 + 1
    return QSAIndexer.select_prefill_tokens(
        indexer, q, k, starts, ends, lengths - 1, lengths, defer_expansion=defer
    )


def _select_packed_fallback(q, k, starts, ends, *, defer=True):
    from unittest.mock import patch

    from sglang.srt.hardware_backend.npu.qwen4 import workspaces as qsa

    # An unavailable packed kernel returns None and must use materialized logits.
    with patch.object(qsa, "qsa_mqa_packed_topk", return_value=None):
        return _select_packed(q, k, starts, ends, defer=defer)


@pytest.mark.parametrize(
    "rows,keys",
    [(0, 17), (1, 0), (1, 1), (3, 17), (16, 511), (17, 512), (33, 513), (35, 2053)],
)
def test_qsa_mqa_packed_topk_order_and_expansion(rows, keys, monkeypatch):
    from sglang.srt.layers.attention.qsa import qsa_indexer

    # One nonzero channel gives a stable, exact CPU ordering, including ties.
    q = torch.zeros((rows, 4, 256), dtype=torch.bfloat16)
    k = torch.zeros((keys, 1, 256), dtype=torch.bfloat16)
    q[:, :, 0] = ((torch.arange(rows) % 3) - 1).unsqueeze(1)
    k[:, 0, 0] = torch.arange(keys) % 71 - 35
    starts = (torch.arange(rows, dtype=torch.int64) * 11) % max(keys // 3, 1)
    sizes = torch.tensor([keys, 0, 1, 7, 255, 256, 511, 512, 513, 777])
    ends = (starts + sizes[torch.arange(rows) % len(sizes)]).clamp_max(keys)
    if rows >= 33:
        ends[16:32] = starts[16:32]  # A whole group with no active tiles.
    ref = torch.full((rows, 512), -1, dtype=torch.int32)
    for row in range(rows):
        values = k[starts[row] : ends[row], 0, 0].float() * q[row, 0, 0].float()
        ids = values.relu().argsort(descending=True, stable=True)[:512]
        ref[row, : len(ids)] = ids.to(torch.int32)

    q, k = q.npu()[..., ::2], k.npu()[..., ::2]
    starts = starts.repeat_interleave(2).npu()[::2]
    ends = ends.repeat_interleave(2).npu()[::2]
    args = q, k, starts, ends
    expected = _select_packed_fallback(*args)
    expanded = _select_packed_fallback(*args, defer=False)
    assert torch.equal(expected.cpu(), ref)

    def no_fallback(*args, **kwargs):
        pytest.fail("eligible packed selection fell back to materialized logits")

    monkeypatch.setattr(qsa_indexer, "qsa_mqa_prefill", no_fallback)
    assert torch.equal(_select_packed(*args).cpu(), ref)
    actual = _select_packed(*args, defer=False)
    assert torch.equal(actual.cpu(), expanded.cpu())


def test_qsa_mqa_packed_topk_nonfinite():
    from sglang.kernels.ops.attention.qsa_ascend.indexer import qsa_mqa_packed_topk

    rows, keys = 6, 1031
    q = torch.ones((rows, 4, 128), dtype=torch.bfloat16)
    k = torch.ones((keys, 128), dtype=torch.bfloat16)
    k[:, 1] = torch.arange(keys) % 203
    q[1, 0, 0] = float("inf")
    q[2, 0, 0] = float("-inf")
    q[3, 0, 0] = float("nan")
    q[4, 0, 0] = 1.0e30
    k[13, 0] = float("inf")
    k[239, 0] = float("-inf")
    k[601, 0] = float("nan")
    k[1029, 0] = 1.0e30  # Finite BF16 inputs whose FP32 product overflows.
    starts = torch.zeros(rows, dtype=torch.int32)
    starts[-1] = 17
    args = q.npu(), k.npu(), starts.npu(), torch.full_like(starts, keys).npu()
    expected = _select_packed_fallback(*args).cpu()
    actual = qsa_mqa_packed_topk(*args, 512)
    assert actual is not None
    assert expected[0, 0] == -1 and (expected[4, :2] == -1).all()
    assert torch.equal(actual.cpu(), expected)


def test_qsa_mqa_packed_topk_graph_change_inputs():
    from sglang.kernels.ops.attention.qsa_ascend.indexer import qsa_mqa_packed_topk

    torch.manual_seed(2143)
    rows, keys = 39, 1539
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        q = torch.randn((rows, 4, 128), dtype=torch.bfloat16, device="npu")
        k = torch.randn((keys, 1, 128), dtype=torch.bfloat16, device="npu")
        starts = torch.zeros(rows, dtype=torch.int32, device="npu")
        ends = torch.full_like(starts, keys)
        args = q, k, starts, ends
        assert qsa_mqa_packed_topk(*args, 2048) is None
        eager = qsa_mqa_packed_topk(*args, 512)
        assert eager is not None
        assert torch.equal(eager.cpu(), _select_packed_fallback(*args).cpu())

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
        captured = qsa_mqa_packed_topk(*args, 512)
    assert captured is not None
    with torch.npu.stream(stream):
        for size in (0, 1, 511, 512, 513, 1441):
            q.normal_()
            k.normal_()
            starts.copy_(torch.arange(rows, dtype=torch.int32, device="npu"))
            ends.copy_(starts + size)
            graph.replay()
            expected = _select_packed_fallback(*args)
            assert torch.equal(captured.cpu(), expected.cpu())


def test_qsa_mqa_packed_topk_scan_boundaries():
    """Cover every merging fan-in and reuse UB across differently sized row groups."""
    from sglang.kernels.ops.attention.qsa_ascend.indexer import qsa_mqa_packed_topk

    # The first 1024 scores are zero. Every subsequent positive score beats
    # the initial threshold, so the first update sees exactly this many hits.
    hits = [
        0, 1, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 255, 256,
        257, 383, 384, 385, 511, 512, 513, 1023, 1024,
    ]
    rows, keys = 337, 5123
    q = torch.zeros((rows, 4, 128), dtype=torch.bfloat16)
    q[:, 0, 0] = 1
    k = torch.zeros((keys, 128), dtype=torch.bfloat16)
    k[1024:3072, 0] = 1
    k[3072:4096, 0] = 2
    k[4096:, 0] = torch.arange(keys - 4096) % 7
    starts = torch.zeros(rows, dtype=torch.int32)
    ends = torch.tensor([1024 + hits[i % len(hits)] for i in range(rows)], dtype=torch.int32)
    tails = torch.tensor([0, 1, 255, 256, 257, 511, 512, 513, 767, 768, 769, 1023, 1024, 1025])
    offsets = torch.arange(rows - 32)
    starts[32:] = (offsets * 67) % 1811
    ends[32:] = (starts[32:] + 2048 + tails[offsets % len(tails)]).clamp_max(keys)
    ends[48:64] = starts[48:64]
    ends[-17:] = keys
    ref = torch.full((rows, 512), -1, dtype=torch.int32)
    for row, (start, end) in enumerate(zip(starts.tolist(), ends.tolist())):
        ids = k[start:end, 0].float().argsort(descending=True, stable=True)[:512]
        ref[row, : len(ids)] = ids.to(torch.int32)
    args = q.npu(), k.npu(), starts.npu(), ends.npu()
    for _ in range(3):
        actual = qsa_mqa_packed_topk(*args, 512)
        assert actual is not None
        assert torch.equal(actual.cpu(), ref)


def test_qsa_mqa_packed_topk_score_ring():
    """Wrap the GM and L0C rings independently across groups on the same core."""
    from sglang.kernels.ops.attention.qsa_ascend.metadata import (
        qsa_expand_blocks_to_physical,
    )
    from sglang.kernels.ops.attention.qsa_ascend.indexer import (
        qsa_mqa_packed_topk,
        qsa_mqa_packed_topk_physical,
    )

    stride = 16 * torch.npu.get_device_properties(torch.npu.current_device()).cube_core_num
    rows, keys = 2 * stride + 5, 1793
    # Core zero sees eight tiles, an empty group, then five rows on one AIV.
    # Both halves of the dot product contribute exact, tile-dependent scores.
    gen = torch.Generator().manual_seed(1729)
    q = torch.zeros(rows, 4, 128, dtype=torch.bfloat16)
    k = torch.zeros(keys, 128, dtype=torch.bfloat16)
    q[:, :, ::64] = torch.randint(-4, 5, (rows, 4, 2), generator=gen)
    k[:, ::64] = torch.randint(-37, 38, (keys, 2), generator=gen)
    starts = torch.zeros(rows, dtype=torch.int32)
    ends = torch.full_like(starts, keys)
    ends[stride : stride + 16] = 0
    ends[stride + 16 : 2 * stride] = 257
    ends[-5:] = torch.tensor([0, 1, 511, 513, 1537])
    scores = (q[:, :, ::64].float() @ k[:, ::64].float().T).relu().sum(1)
    scores.masked_fill_(torch.arange(keys) >= ends[:, None], -torch.inf)
    ref = scores.argsort(descending=True, stable=True)[:, :512].int()
    ref.masked_fill_(torch.arange(512) >= ends[:, None], -1)

    args = tuple(t.npu() for t in (q, k, starts, ends))
    pos = (4 * ends + torch.arange(rows, dtype=torch.int32) % 4 - 1).npu()
    seq = torch.zeros_like(pos)
    length = torch.tensor([keys * 4 + 3], dtype=torch.int32, device="npu")
    table = (torch.arange(keys * 4 + 3, dtype=torch.int32) + 64).view(1, -1).npu()
    expected = qsa_expand_blocks_to_physical(
        ref.npu(), pos, length, table, 4, 2048, sequence_ids=seq, page_size=64
    )
    for _ in range(2):
        ids = qsa_mqa_packed_topk(*args, 512)
        slots = qsa_mqa_packed_topk_physical(*args, pos, seq, length, table, page_size=64)
        assert ids is not None and torch.equal(ids.cpu(), ref)
        assert slots is not None and torch.equal(slots.cpu(), expected.cpu())


def test_qsa_mqa_packed_topk_late_nonfinite():
    from sglang.kernels.ops.attention.qsa_ascend.indexer import qsa_mqa_packed_topk

    rows, keys = 19, 4099
    q = torch.ones((rows, 4, 128), dtype=torch.bfloat16)
    k = torch.ones((keys, 128), dtype=torch.bfloat16)
    k[:, 1] = torch.arange(keys) % 41
    k[1024, 0] = float("nan")
    k[2047, 0] = float("inf")
    k[3073, 1] = float("nan")
    k[-1, 1] = float("inf")
    starts = torch.arange(rows, dtype=torch.int32)
    ends = torch.full_like(starts, keys)
    args = q.npu(), k.npu(), starts.npu(), ends.npu()
    expected = _select_packed_fallback(*args).cpu()
    assert (expected[:, :4] == -1).all() and (expected[:, 4] >= 0).all()
    actual = qsa_mqa_packed_topk(*args, 512)
    assert actual is not None
    assert torch.equal(actual.cpu(), expected)


def test_qsa_mqa_unscaled_tie_and_physical_order():
    from sglang.kernels.ops.attention.qsa_ascend.indexer import (
        qsa_mqa_packed,
        qsa_mqa_packed_topk,
        qsa_mqa_packed_topk_physical,
        qsa_mqa_paged,
        qsa_mqa_paged_topk,
    )
    from sglang.srt.layers.attention.qsa.mqa import (
        torch_qsa_mqa_decode,
        torch_qsa_mqa_prefill,
    )

    # The former per-head FP32 multiply made 2*s + 5*s greater
    # than 3*s + 4*s. With unscaled sums the earlier key wins the tie.
    q = torch.zeros((1, 4, 128), dtype=torch.bfloat16)
    q[0, 0, 0] = q[0, 1, 1] = q[0, 2, 2] = 1
    k = torch.zeros((1024, 1, 128), dtype=torch.bfloat16)
    k[0, 0, :3] = torch.tensor([3, 4, -8])
    k[1, 0, :3] = torch.tensor([2, 5, -1])
    starts = torch.tensor([0], dtype=torch.int32)
    ends = torch.tensor([1024], dtype=torch.int32)
    pt = torch.arange(64, dtype=torch.int32).view(1, 64)
    for ref in (
        torch_qsa_mqa_prefill(q, k, starts, ends),
        torch_qsa_mqa_decode(q, k.view(64, 16, 1, 128), pt, ends, 1024),
    ):
        assert ref[0, :2].tolist() == [7.0, 7.0]
    q, k, starts, ends, pt = [x.npu() for x in (q, k, starts, ends, pt)]
    kc = k.view(64, 16, 1, 128)
    packed = qsa_mqa_packed(q, k, starts, ends)
    paged = qsa_mqa_paged(q, kc, pt, ends, 1024)
    assert packed.cpu()[0, :2].tolist() == paged.cpu()[0, :2].tolist() == [7.0, 7.0]
    for idx in (
        qsa_mqa_packed_topk(q, k, starts, ends, 512),
        qsa_mqa_paged_topk(q, kc, pt, ends, 1024, topk=512),
    ):
        assert idx is not None and idx.cpu()[0, :2].tolist() == [0, 1]
    table = torch.arange(4096, dtype=torch.int32, device="npu").view(1, -1)
    slots = qsa_mqa_packed_topk_physical(
        q, k, starts, ends, ends * 4 - 1, starts, ends * 4, table, page_size=64
    )
    assert slots is not None and slots.cpu()[0, :8].tolist() == list(range(8))

    # With 511 higher scores, the same tie determines membership at rank 512.
    k[2:513, 0, 0] = 8
    selected = qsa_mqa_packed_topk(q, k, starts, ends, 512).cpu()
    assert selected[0].tolist() == list(range(2, 513)) + [0]
    slots = qsa_mqa_packed_topk_physical(
        q, k, starts, ends, ends * 4 - 1, starts, ends * 4, table, page_size=64
    )
    assert slots.cpu()[0, 2044:].tolist() == [0, 1, 2, 3, -1, -1, -1]


@pytest.mark.parametrize("page_size,width", [(4, 83), (64, 4099), (64, 262144)])
def test_qsa_mqa_packed_topk_physical_and_graph(page_size, width):
    from sglang.kernels.ops.attention.qsa_ascend.metadata import (
        qsa_expand_blocks_to_physical,
    )
    from sglang.kernels.ops.attention.qsa_ascend.indexer import (
        qsa_mqa_packed_topk,
        qsa_mqa_packed_topk_physical,
    )

    torch.manual_seed(115)
    rows, keys = 337, 3077
    q = torch.randn(rows, 4, 128, dtype=torch.bfloat16)
    k = torch.randn(keys, 1, 128, dtype=torch.bfloat16)
    k[1301, 0, 0] = float("nan")
    k[-1, 0, 1] = float("inf")
    rs = torch.arange(rows, dtype=torch.int32) % 13
    re = torch.full_like(rs, keys)
    re[:5] = rs[:5] + torch.tensor([0, 1, 511, 512, 513])
    re[16:32] = rs[16:32]
    sid = torch.arange(rows, dtype=torch.int32) % 5
    sid[6:8] = torch.tensor([-1, 5])
    lengths = torch.tensor([width, width + 12, min(width, 64), 0, width], dtype=torch.int32)
    row_map = torch.tensor([2, 0, 1, 2, -1], dtype=torch.int32)
    pos = torch.minimum((re - rs) * 4 + (sid % 4) - 1, torch.full_like(rs, width + 10))
    pos[:4] = torch.tensor([2, 5, 6, 7])
    tokens = torch.arange(width, dtype=torch.int32)
    pages = (width + page_size - 1) // page_size
    table = torch.stack([
        ((tokens // page_size * 3 + i) % pages) * page_size + tokens % page_size
        for i in range(3)
    ])
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        q, k, rs, re, sid, lengths, row_map, pos, table = [
            t.npu() for t in (q, k, rs, re, sid, lengths, row_map, pos, table)
        ]

        def fused():
            return qsa_mqa_packed_topk_physical(
                q, k, rs, re, pos, sid, lengths, table, page_size=page_size, row_map=row_map
            )

        def reference():
            ids = qsa_mqa_packed_topk(q, k, rs, re, 512)
            assert ids is not None
            return qsa_expand_blocks_to_physical(
                ids, pos, lengths, table, 4, 2048, sequence_ids=sid,
                row_map=row_map, page_size=page_size,
            )

        actual = fused()
        assert actual is not None and actual.shape == (rows, 2051)
        assert torch.equal(actual.cpu(), reference().cpu())
        assert qsa_mqa_packed_topk_physical(
            q, k, rs, re, pos, sid, lengths, table, page_size=3, row_map=row_map
        ) is None

    if width == 4099:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
            replayed = fused()
        assert replayed is not None
        with torch.npu.stream(stream):
            for size in (0, 513, 2701):
                q.normal_()
                k.normal_()
                re.copy_(rs + size)
                pos.fill_(4 * size + 2)
                row_map.copy_(row_map.roll(1))
                table.add_(page_size)
                graph.replay()
                assert torch.equal(replayed.cpu(), reference().cpu())


@pytest.mark.parametrize("keys", [3840, 3841, 4096, 4097, 4353, 4609])
@pytest.mark.parametrize("rows", [16, 29])
def test_qsa_mqa_packed_topk_staggered_scans(rows, keys):
    """Every pair has a different first scan and may end with a partial one."""
    from sglang.kernels.ops.attention.qsa_ascend.metadata import (
        qsa_expand_blocks_to_physical,
    )
    from sglang.kernels.ops.attention.qsa_ascend.indexer import (
        qsa_mqa_packed_topk,
        qsa_mqa_packed_topk_physical,
    )

    # Exact scores with many ties. Starts straddle the first four scan
    # boundaries and a later scan. Row zero forces the full tile count.
    q = torch.zeros((rows, 4, 128), dtype=torch.bfloat16)
    q[:, 0, 0] = torch.arange(rows) % 3 - 1
    k = torch.zeros((keys, 128), dtype=torch.bfloat16)
    k[:, 0] = (torch.arange(keys) * 7) % 47 - 23
    offsets = [0, 255, 256, 257, 511, 512, 513, 767, 768, 769, 1023, 1024,
               1025, 2047, 2048, 2049]
    starts = torch.tensor((offsets * 2)[:rows], dtype=torch.int32)
    ends = keys - torch.arange(rows, dtype=torch.int32) % 11
    ends[5] = starts[5]
    ends[7] = starts[7] + 1
    ends[12:15] = starts[12:15] + torch.tensor([511, 512, 513])
    ref = torch.full((rows, 512), -1, dtype=torch.int32)
    for i, (lo, hi) in enumerate(zip(starts.tolist(), ends.tolist())):
        scores = (q[i, 0, 0].float() * k[lo:hi, 0].float()).relu()
        ids = scores.argsort(descending=True, stable=True)[:512]
        ref[i, : len(ids)] = ids.to(torch.int32)

    pos = (ends - starts) * 4 + torch.arange(rows, dtype=torch.int32) % 4 - 1
    seq = torch.zeros_like(pos)
    length = torch.tensor([keys * 4 + 3], dtype=torch.int32)
    table = torch.arange(int(length[0]), dtype=torch.int32).view(1, -1)
    q, k, starts, ends, pos, seq, length, table = [
        x.npu() for x in (q, k, starts, ends, pos, seq, length, table)
    ]
    args = q, k, starts, ends
    assert torch.equal(_select_packed_fallback(*args).cpu(), ref)
    expected = qsa_expand_blocks_to_physical(
        ref.npu(), pos, length, table, 4, 2048, sequence_ids=seq, page_size=64
    )
    for _ in range(2):
        actual = qsa_mqa_packed_topk(*args, 512)
        assert actual is not None and torch.equal(actual.cpu(), ref)
        slots = qsa_mqa_packed_topk_physical(
            *args, pos, seq, length, table, page_size=64
        )
        assert slots is not None and torch.equal(slots.cpu(), expected.cpu())


@pytest.mark.parametrize("rows,page_size", [(1, 4), (4, 64), (83, 64)])
def test_qsa_physical_blocks_attention_and_replay(rows, page_size):
    """Check AIV gathers and AIC ND2NZ against independent token addressing."""
    from sglang.kernels.ops.attention.qsa_ascend.indexer import (
        qsa_mqa_packed_topk,
        qsa_mqa_packed_topk_physical_blocks,
    )
    from sglang.kernels.ops.attention.qsa_ascend.sparse import (
        qsa_sparse_attention,
        qsa_sparse_attention_blocks,
    )

    torch.manual_seed(712)
    n = 4160
    visible = torch.tensor(
        [2051, 2048, 1, 0, 2, 3, 4, 5, 7, 8, 15, 16, 17, 60, 63, 64, 65, 67,
         68, 127, 128, 129, 255, 256, 257, 258, 259, 260, 511, 512, 513, 2046,
         2047, 2049, 2050, 2052, 4095, 4096, 4097, 4098, 4099, 4160],
        dtype=torch.int32,
    ).repeat(2)[:rows]
    sid = torch.arange(rows, dtype=torch.int32) % 2
    starts = sid * (n // 4)
    pages = torch.stack([torch.randperm(n // page_size) + 1 for _ in range(2)])
    table = (pages[:, :, None] * page_size + torch.arange(page_size)).reshape(2, n).int()
    row_map = torch.tensor([1, 0], dtype=torch.int32)
    lens = torch.tensor([n, n], dtype=torch.int32)
    q0 = torch.randn(rows, 4, 128, dtype=torch.bfloat16)
    k0 = torch.randn(2 * (n // 4), 1, 128, dtype=torch.bfloat16)
    k0[32].fill_(float("nan"))
    q = torch.randn(rows, 16, 256, dtype=torch.bfloat16)
    k, v = torch.randn(2, n + page_size, 2, 256, dtype=torch.bfloat16).unbind()
    k[:page_size].fill_(float("nan"))
    v[:page_size].fill_(float("nan"))
    packed = torch.randn(rows, 9216, dtype=torch.bfloat16)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        q0, k0, starts, visible, sid, lens, table, row_map, q, k, v, packed = [
            x.npu() for x in (q0, k0, starts, visible, sid, lens, table, row_map, q, k, v, packed)
        ]
        gate = packed[:, :8192].view(rows, 16, 2, 256)[:, :, 1] if rows != 4 else None

        def call():
            blocks = qsa_mqa_packed_topk_physical_blocks(
                q0, k0, starts, starts + visible // 4, visible - 1, sid, lens,
                table, page_size=page_size, row_map=row_map,
            )
            assert blocks is not None
            return blocks, qsa_sparse_attention_blocks(q, k, v, blocks, 1 / 16, gate)

        def check(blocks, result):
            ids = qsa_mqa_packed_topk(q0, k0, starts, starts + visible // 4, 512)
            assert ids is not None
            physical = table.cpu()[row_map.cpu()[sid.cpu().long()].long()]
            positions = visible.cpu()
            expected = torch.full((rows, 520), -1, dtype=torch.int32)
            slots = torch.full((rows, 2051), -1, dtype=torch.int32)
            for r, selected in enumerate(ids.cpu()):
                bases = selected[selected >= 0] * 4
                indices = (bases[:, None] + torch.arange(4)).flatten()
                end = int(positions[r])
                indices = torch.cat((indices, torch.arange(end // 4 * 4, end)))
                tokens = physical[r, indices]
                slots[r, :len(tokens)] = tokens
                expected[r, :len(tokens[::4])] = tokens[::4]
                expected[r, -1] = len(tokens)
            assert torch.equal(blocks.cpu(), expected)
            ref = qsa_sparse_attention(q, k, v, slots.npu(), 1 / 16, gate)
            assert torch.isfinite(result.cpu()).all()
            assert torch.equal(result.cpu(), ref.cpu())

        check(*call())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
        captured = call()
    with torch.npu.stream(stream):
        for length in (0, 259, 4097):
            visible.fill_(length)
            q0.neg_()
            q.neg_()
            row_map.copy_(row_map.flip(0))
            graph.replay()
            check(*captured)


@pytest.mark.parametrize("h_kv,gated", [(2, True), (3, False)])
def test_qsa_physical_blocks_query_pipeline(h_kv, gated):
    """A worker may cross a narrow tail, change KV head or drain before a short row."""
    from sglang.kernels.ops.attention.qsa_ascend.sparse import (
        qsa_sparse_attention,
        qsa_sparse_attention_blocks,
    )

    torch.manual_seed(914)
    rows, heads, dim = 137, 8 * h_kv, 256
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        q = torch.randn(rows, heads, dim, dtype=torch.bfloat16).npu()
        k, v = torch.randn(2, 4160, h_kv, dim, dtype=torch.bfloat16).npu().unbind()
        k[:64].fill_(float("nan"))
        v[:64].fill_(float("nan"))
        gate = None
        if gated:
            gate = torch.randn(rows, heads, 2, dim, dtype=torch.bfloat16).npu()[:, :, 1]
        blocks = torch.empty(rows, 520, dtype=torch.int32, device="npu")

        def prepare(pattern):
            lengths = torch.tensor(pattern, dtype=torch.int32)[torch.arange(rows) % len(pattern)]
            bases = torch.randint(16, 1040, (rows, 513), dtype=torch.int32) * 4
            indices = (bases[:, :, None] + torch.arange(4)).reshape(rows, -1)[:, :2051]
            indices[torch.arange(2051) >= lengths[:, None]] = -1
            bases[torch.arange(513) * 4 >= lengths[:, None]] = -1
            packed = torch.full((rows, 520), -1, dtype=torch.int32)
            packed[:, :513] = bases
            packed[:, -1] = lengths
            blocks.copy_(packed)
            q.neg_()
            if gate is not None:
                gate.neg_()
            return qsa_sparse_attention(q, k, v, indices.int().npu(), 1 / 16, gate).cpu()

        def run():
            return qsa_sparse_attention_blocks(q, k, v, blocks, 1 / 16, gate)

        expected = prepare([2049, 2050, 2051, 2048])
        assert torch.equal(run().cpu(), expected)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
        result = run()
    with torch.npu.stream(stream):
        for pattern in (
            [2051],
            [0, 257, 513, 2048, 320, 1025, 1, 2050, 511, 256, 2049, 321, 1500],
            [257, 512, 768, 1024, 1280, 1536, 1792, 2048, 2049],
            [2048],
        ):
            expected = prepare(pattern)
            graph.replay()
            actual = result.cpu()
            assert torch.isfinite(actual).all()
            assert torch.equal(actual, expected)
