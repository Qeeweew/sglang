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
    from sglang.srt.hardware_backend.npu.qwen4.qsa import qsa_fp4_fake_quant_kv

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
    from sglang.srt.hardware_backend.npu.qwen4.qsa import qsa_fp4_fake_quant_kv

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
    from sglang.srt.hardware_backend.npu.qwen4.qsa import qsa_logical_to_physical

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
