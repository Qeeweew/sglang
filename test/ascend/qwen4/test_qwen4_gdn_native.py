"""Unit & numerical verification tests for refactored bare Ascend C qwen4_gdn operators on 910B.

Covers:
- gdn_gated_rmsnorm (sigmoid & swish, norm_before_gate True/False)
- gdn_causal_conv1d (decode, verify, varlen prefill with L-split, has_initial_state, zero-copy strided input)
- gdn_recurrent (unified decode W=1 + MTP verify W=4, packed & unpacked QKV, FP32/BF16 states, pad_slot=-1)
- gdn_chunk_prefill (prepare + scan/output, fused gating & precomputed g/beta,
  in-place pool update & dense state, varlen multi-seq, chunk_state snapshots, FP64 reference)
- gdn_move_intermediate_cache & gdn_conv_state_rollback (MTP commit/rollback)
- AscendGDNKernel & AscendGDNAttnBackend contract checks
- NPU Graph capture & replay with changed inputs
- Partial MRoPE (rotary_dim=64, head_dim=256, interleaved)
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F


def _sync():
    torch.npu.synchronize()


def _ref_causal_conv1d_decode_verify(x, weight_t, bias, conv_states, cache_indices, act_mode, pad_slot_id):
    bs = cache_indices.shape[0]
    w_len = x.shape[0] // bs
    k_sz, c = weight_t.shape
    state_w = conv_states.shape[1]
    out = torch.empty((bs, w_len, c), dtype=torch.float32, device=x.device)
    st = conv_states.clone()
    x3 = x.reshape(bs, w_len, c)
    wf = weight_t.float()
    bf = bias.float() if bias is not None else None
    for b in range(bs):
        slot = int(cache_indices[b].item())
        if slot == pad_slot_id or slot < 0:
            out[b].zero_()
            continue
        hist = st[slot, state_w - (k_sz - 1) :, :].float() if k_sz > 1 else x3.new_zeros((0, c), dtype=torch.float32)
        seq = torch.cat([hist, x3[b].float()], dim=0)
        for t in range(w_len):
            acc = (seq[t : t + k_sz] * wf).sum(dim=0)
            if bf is not None:
                acc = acc + bf
            if act_mode == 1:
                acc = F.silu(acc)
            out[b, t] = acc
        full = torch.cat([st[slot], x3[b]], dim=0)
        st[slot] = full[-state_w:]
    return out.reshape(bs * w_len, c).to(x.dtype), st


def _ref_causal_conv1d_prefill(x, weight_t, bias, conv_states, qsl, cache_indices, has_init, act_mode, pad_slot_id):
    k_sz, c = weight_t.shape
    state_w = conv_states.shape[1]
    out = torch.zeros_like(x, dtype=torch.float32)
    st = conv_states.clone()
    wf = weight_t.float()
    bf = bias.float() if bias is not None else None
    bs = cache_indices.shape[0]
    for b in range(bs):
        s0, s1 = int(qsl[b].item()), int(qsl[b + 1].item())
        sl = s1 - s0
        if sl <= 0:
            continue
        slot = int(cache_indices[b].item())
        use_init = (has_init is not None and bool(has_init[b].item()) and slot != pad_slot_id and slot >= 0)
        hist = (
            st[slot, state_w - (k_sz - 1) :, :].float()
            if (use_init and k_sz > 1)
            else torch.zeros((k_sz - 1, c), dtype=torch.float32, device=x.device)
        )
        seq = torch.cat([hist, x[s0:s1].float()], dim=0)
        for t in range(sl):
            acc = (seq[t : t + k_sz] * wf).sum(dim=0)
            if bf is not None:
                acc = acc + bf
            if act_mode == 1:
                acc = F.silu(acc)
            out[s0 + t] = acc
        if slot != pad_slot_id and slot >= 0 and k_sz > 1:
            tail = seq[-(k_sz - 1) :].to(st.dtype)
            st[slot, state_w - (k_sz - 1) :, :] = tail
    return out.to(x.dtype), st


def _ref_delta_rule_fp64(q, k, v, g, beta, init_s, scale, do_l2norm):
    """Exact sequential FP64 delta rule on CPU: q,k [L,hk,D], v [L,hv,D], g,beta [L,hv], init_s [hv,D,D]."""
    q64, k64, v64 = q.cpu().double(), k.cpu().double(), v.cpu().double()
    g64, b64 = g.cpu().double(), beta.cpu().double()
    L, hk, D = q64.shape
    hv = v64.shape[1]
    rep = hv // hk
    if do_l2norm:
        q64 = q64 / torch.sqrt((q64 * q64).sum(dim=-1, keepdim=True) + 1e-6)
        k64 = k64 / torch.sqrt((k64 * k64).sum(dim=-1, keepdim=True) + 1e-6)
    q64 = q64 * scale
    S = init_s.cpu().double().clone()
    outs = []
    chunk_snaps = []
    for t in range(L):
        if t % 64 == 0:
            chunk_snaps.append(S.clone())
        qt = q64[t].repeat_interleave(rep, dim=0)  # [hv, D]
        kt = k64[t].repeat_interleave(rep, dim=0)
        vt = v64[t]
        decay = torch.exp(g64[t]).view(hv, 1, 1)
        bt = b64[t].view(hv, 1)
        S = S * decay
        kv = torch.einsum("hvd,hd->hv", S, kt)
        delta = bt * (vt - kv)
        S = S + torch.einsum("hv,hd->hvd", delta, kt)
        ot = torch.einsum("hvd,hd->hv", S, qt)
        outs.append(ot)
    return torch.stack(outs, dim=0), S, torch.stack(chunk_snaps, dim=0) if chunk_snaps else None


@pytest.mark.parametrize("activation", ["sigmoid", "swish"])
@pytest.mark.parametrize("norm_before_gate", [True, False])
@pytest.mark.parametrize("M,H,G", [(1, 2048, 128), (17, 2048, 128), (256, 2048, 128)])
def test_gdn_gated_rmsnorm(activation, norm_before_gate, M, H, G):
    from sglang.kernels.ops.layernorm.ascend_gated import gdn_gated_rmsnorm

    torch.manual_seed(11)
    x = torch.randn((M, H), dtype=torch.bfloat16, device="npu")
    z = torch.randn((M, H), dtype=torch.bfloat16, device="npu")
    w = torch.randn((G,), dtype=torch.bfloat16, device="npu")
    out = gdn_gated_rmsnorm(
        x, w, z, eps=1e-6, group_size=G, norm_before_gate=norm_before_gate, activation=activation
    )
    _sync()

    xf, zf, wf = x.float(), z.float(), w.float()
    gate = torch.sigmoid(zf) if activation == "sigmoid" else F.silu(zf)
    if not norm_before_gate:
        xf = xf * gate
    xg = xf.view(M, H // G, G)
    yf = (xg * torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * wf.view(1, 1, G)).view(M, H)
    if norm_before_gate:
        yf = yf * gate
    diff = (out.float() - yf.to(torch.bfloat16).float()).abs().max().item()
    assert diff < 0.05, f"max_diff={diff}"


@pytest.mark.parametrize("bs,w_len,strided", [(1, 1, False), (4, 1, True), (4, 4, True), (16, 4, False)])
def test_gdn_causal_conv1d_decode_verify(bs, w_len, strided):
    from sglang.kernels.ops.mamba.ascend_conv import gdn_causal_conv1d

    torch.manual_seed(21)
    C, K, state_w = 4096, 4, 6
    if strided:
        full = torch.randn((bs * w_len, C + 2048), dtype=torch.bfloat16, device="npu")
        x = full[:, :C]  # Zero-copy strided view!
        assert not x.is_contiguous()
    else:
        x = torch.randn((bs * w_len, C), dtype=torch.bfloat16, device="npu")
    w_t = torch.randn((K, C), dtype=torch.bfloat16, device="npu") * 0.2
    conv_st = torch.randn((bs + 3, state_w, C), dtype=torch.bfloat16, device="npu")
    idx = torch.arange(bs, dtype=torch.int32, device="npu")
    if bs >= 4:
        idx[-1] = -1  # pad slot test

    ref_out, ref_st = _ref_causal_conv1d_decode_verify(x, w_t, None, conv_st, idx, 1, -1)
    out = gdn_causal_conv1d(x, w_t, conv_states=conv_st, cache_indices=idx, activation_mode=1, pad_slot_id=-1, run_mode=1)
    _sync()

    assert (out.float() - ref_out.float()).abs().max().item() < 0.05
    assert torch.equal(conv_st, ref_st)


@pytest.mark.parametrize("seq_lens,use_init,strided", [([512], False, True), ([13, 257, 70], True, False), ([2048], False, True)])
def test_gdn_causal_conv1d_prefill(seq_lens, use_init, strided):
    from sglang.kernels.ops.mamba.ascend_conv import gdn_causal_conv1d

    torch.manual_seed(22)
    C, K, state_w = 4096, 4, 6
    T = sum(seq_lens)
    bs = len(seq_lens)
    if strided:
        full = torch.randn((T, C + 2048), dtype=torch.bfloat16, device="npu")
        x = full[:, :C]
    else:
        x = torch.randn((T, C), dtype=torch.bfloat16, device="npu")
    w_t = torch.randn((K, C), dtype=torch.bfloat16, device="npu") * 0.2
    conv_st = torch.randn((bs + 2, state_w, C), dtype=torch.bfloat16, device="npu")
    qsl = torch.tensor([0] + [sum(seq_lens[: i + 1]) for i in range(bs)], dtype=torch.int32, device="npu")
    idx = torch.arange(bs, dtype=torch.int32, device="npu")
    has_init = torch.ones((bs,), dtype=torch.bool, device="npu") if use_init else None

    ref_out, ref_st = _ref_causal_conv1d_prefill(x, w_t, None, conv_st, qsl, idx, has_init, 1, -1)
    out = gdn_causal_conv1d(
        x, w_t, conv_states=conv_st, query_start_loc=qsl, cache_indices=idx,
        has_initial_state=has_init, activation_mode=1, pad_slot_id=-1, run_mode=0,
    )
    _sync()

    assert (out.float() - ref_out.float()).abs().max().item() < 0.05
    assert torch.equal(conv_st, ref_st)


@pytest.mark.parametrize("bs,seq_w,packed,state_dtype,hk", [
    (1, 1, True, torch.float32, 8),
    (4, 1, False, torch.float32, 8),
    (16, 1, True, torch.bfloat16, 8),
    (4, 4, True, torch.float32, 8),
    (2, 4, False, torch.bfloat16, 8),
    (1, 1, True, torch.float32, 16),
    (7, 4, True, torch.float32, 16),
    (3, 4, False, torch.float32, 16),
])
def test_gdn_recurrent_unified(bs, seq_w, packed, state_dtype, hk):
    from sglang.kernels.ops.attention.linear.gdn_ascend.prefill import gdn_fused_gating
    from sglang.kernels.ops.attention.linear.gdn_ascend.recurrent import gdn_recurrent

    torch.manual_seed(31)
    hv, dk, dv = 2 * hk, 128, 128
    T = bs * seq_w
    q = torch.randn((T, hk, dk), dtype=torch.bfloat16, device="npu") * 0.5
    k = torch.randn((T, hk, dk), dtype=torch.bfloat16, device="npu") * 0.5
    v = torch.randn((T, hv, dv), dtype=torch.bfloat16, device="npu") * 0.5
    a = torch.randn((T, hv), dtype=torch.bfloat16, device="npu") * 0.5
    b = torch.randn((T, hv), dtype=torch.bfloat16, device="npu") * 0.5
    A_log = torch.randn((hv,), dtype=torch.float32, device="npu") * 0.3
    dt_bias = torch.randn((hv,), dtype=torch.bfloat16, device="npu") * 0.3

    pool = torch.randn((bs + 3, hv, dv, dk), dtype=state_dtype, device="npu") * 0.2
    idx = torch.arange(bs, dtype=torch.int32, device="npu")
    if bs >= 4:
        idx[-1] = -1  # padded slot
    inter = (
        torch.zeros((bs, seq_w, hv, dv, dk), dtype=state_dtype, device="npu")
        if seq_w > 1
        else None
    )

    # Reference via FP64 CPU delta rule
    g_ref, beta_ref = gdn_fused_gating(A_log, a, b, dt_bias, apply_sigmoid=True)
    ref_outs = []
    ref_pool = pool.clone()
    ref_inter = inter.clone() if inter is not None else None
    scale = dk**-0.5
    for bi in range(bs):
        slot = int(idx[bi].item())
        s0, s1 = bi * seq_w, (bi + 1) * seq_w
        if slot < 0:
            ref_outs.append(torch.zeros((seq_w, hv, dv), dtype=torch.float64))
            continue
        cur_s = pool[slot].cpu().double().clone()
        seq_outs = []
        for t in range(seq_w):
            o_t, cur_s, _ = _ref_delta_rule_fp64(
                q[s0 + t : s0 + t + 1], k[s0 + t : s0 + t + 1], v[s0 + t : s0 + t + 1],
                g_ref[s0 + t : s0 + t + 1], beta_ref[s0 + t : s0 + t + 1], cur_s, scale, True,
            )
            seq_outs.append(o_t[0])
            if ref_inter is not None:
                ref_inter[bi, t] = cur_s.to(state_dtype).to("npu")
        ref_outs.append(torch.stack(seq_outs, dim=0))
        if ref_inter is None:
            ref_pool[slot] = cur_s.to(state_dtype).to("npu")
    ref_out = torch.cat(ref_outs, dim=0).float()

    if packed:
        mix = torch.cat([q.reshape(T, -1), k.reshape(T, -1), v.reshape(T, -1)], dim=-1)
        out = gdn_recurrent(
            mix, a, b, A_log, dt_bias, pool, idx,
            hk=hk, hv=hv, dk=dk, dv=dv, scale=scale, use_qk_l2norm=True,
            intermediate_state=inter,
        )
    else:
        out = gdn_recurrent(
            q, a, b, A_log, dt_bias, pool, idx, k=k, v=v,
            hk=hk, hv=hv, dk=dk, dv=dv, scale=scale, use_qk_l2norm=True,
            intermediate_state=inter,
        )
    _sync()

    tol = 0.03 if state_dtype == torch.float32 else 0.06
    assert (out.cpu().float() - ref_out).abs().max().item() < tol
    assert (pool.float() - ref_pool.float()).abs().max().item() < tol
    if inter is not None:
        valid_mask = idx >= 0
        assert (inter[valid_mask].float() - ref_inter[valid_mask].float()).abs().max().item() < tol


@pytest.mark.parametrize("seq_lens,fused_gate,inplace_pool,track_h", [
    ([64], True, True, False),
    ([195], True, False, True),
    ([17, 130, 64, 7], True, True, True),
    ([256, 128], False, False, False),
])
def test_gdn_chunk_prefill(seq_lens, fused_gate, inplace_pool, track_h):
    from sglang.kernels.ops.attention.linear.gdn_ascend.prefill import (
        gdn_chunk_prefill,
        gdn_fused_gating,
        gdn_prepare_chunk_indices,
    )

    torch.manual_seed(41)
    hk, hv, dk, dv = 8, 16, 128, 128
    T = sum(seq_lens)
    bs = len(seq_lens)
    scale = dk**-0.5

    q = torch.randn((T, hk, dk), dtype=torch.bfloat16, device="npu") * 0.5
    k = torch.randn((T, hk, dk), dtype=torch.bfloat16, device="npu") * 0.5
    v = torch.randn((T, hv, dv), dtype=torch.bfloat16, device="npu") * 0.5
    a = torch.randn((T, hv), dtype=torch.bfloat16, device="npu") * 0.4
    b = torch.randn((T, hv), dtype=torch.bfloat16, device="npu") * 0.4
    A_log = torch.randn((hv,), dtype=torch.float32, device="npu") * 0.3
    dt_bias = torch.randn((hv,), dtype=torch.bfloat16, device="npu") * 0.3
    g_ref, beta_ref = gdn_fused_gating(A_log, a, b, dt_bias, apply_sigmoid=True)

    qsl = torch.tensor([0] + [sum(seq_lens[: i + 1]) for i in range(bs)], dtype=torch.int32, device="npu")
    cidx = gdn_prepare_chunk_indices(qsl, 64)

    if inplace_pool:
        pool = torch.randn((bs + 4, hv, dv, dk), dtype=torch.float32, device="npu") * 0.2
        sidx = torch.tensor([i + 2 for i in range(bs)], dtype=torch.int32, device="npu")
        init_for_ref = pool[sidx.long()].clone()
        init_arg, final_arg = pool, pool
    else:
        init_for_ref = torch.randn((bs, hv, dv, dk), dtype=torch.float32, device="npu") * 0.2
        sidx = None
        init_arg, final_arg = init_for_ref, None

    chunk_state = (
        torch.empty((cidx.shape[0], hv, dv, dk), dtype=torch.bfloat16, device="npu")
        if track_h
        else None
    )

    out, final_s, h = gdn_chunk_prefill(
        q, k, v,
        a if fused_gate else g_ref,
        b if fused_gate else beta_ref,
        qsl,
        A_log=A_log if fused_gate else None,
        dt_bias=dt_bias if fused_gate else None,
        initial_state=init_arg,
        final_state=final_arg,
        state_indices=sidx,
        chunk_state=chunk_state,
        chunk_indices=cidx,
        scale=scale,
        use_qk_l2norm=True,
    )
    _sync()

    # Exact FP64 reference per sequence
    chunk_cursor = 0
    for bi, sl in enumerate(seq_lens):
        s0, s1 = int(qsl[bi].item()), int(qsl[bi + 1].item())
        o_ref, s_ref, h_ref = _ref_delta_rule_fp64(
            q[s0:s1], k[s0:s1], v[s0:s1], g_ref[s0:s1], beta_ref[s0:s1],
            init_for_ref[bi], scale, True,
        )
        o_got = out[s0:s1].cpu().float()
        s_got = (final_s[int(sidx[bi].item())] if inplace_pool else final_s[bi]).cpu().float()
        o_err = (o_got - o_ref.float()).abs().max().item()
        s_err = (s_got - s_ref.float()).abs().max().item()
        assert o_err < 0.05, f"seq {bi} len={sl} output max_err={o_err}"
        assert s_err < 0.05, f"seq {bi} len={sl} state max_err={s_err}"
        nt = (sl + 63) // 64
        if track_h:
            h_got = h[chunk_cursor : chunk_cursor + nt].cpu().float()
            h_err = (h_got - h_ref.float()).abs().max().item()
            assert h_err < 0.05, f"seq {bi} chunk_state max_err={h_err}"
        chunk_cursor += nt


@pytest.mark.parametrize(
    "hk,hv,fused,normalize,padding",
    [(1, 1, False, False, 0), (3, 9, True, True, 0), (4, 16, True, False, 3)],
)
def test_gdn_prefill_snapshots_without_initial_state(hk, hv, fused, normalize, padding):
    """Check both sharing modes and a non-DMA-compatible row pitch against FP64."""
    from sglang.kernels.ops.attention.linear.gdn_ascend.prefill import gdn_chunk_prefill

    torch.manual_seed(119)
    t = 65
    x = torch.randn(t, (2 * hk + hv) * 128 + padding, device="npu", dtype=torch.bfloat16) * 0.1
    q, k, v = (
        part.view(t, -1, 128)
        for part in x[:, : (2 * hk + hv) * 128].split([hk * 128, hk * 128, hv * 128], dim=1)
    )
    ab = torch.randn(t, 2 * hv + 3, device="npu", dtype=torch.float32) * 0.25
    a, b = ab[:, :hv], ab[:, hv : 2 * hv]
    kwargs = {}
    if fused:
        log_a = torch.randn(hv, device="npu", dtype=torch.float32) * 0.1
        dt = torch.randn(hv, device="npu", dtype=torch.float32) * 0.1
        kwargs.update(A_log=log_a, dt_bias=dt)
        g = -log_a.cpu().double().exp() * F.softplus(a.cpu().double() + dt.cpu().double())
        beta = b.cpu().double().sigmoid()
    else:
        a, b = -a.abs(), b.sigmoid()
        g, beta = a, b

    state = torch.empty(1, hv, 128, 128, device="npu", dtype=torch.bfloat16)
    snapshots = torch.empty(2, hv, 128, 128, device="npu", dtype=torch.bfloat16)
    y, _, _ = gdn_chunk_prefill(
        q, k, v, a, b, torch.tensor([0, t], device="npu", dtype=torch.int32),
        final_state=state, chunk_state=snapshots, use_qk_l2norm=normalize, **kwargs,
    )
    ref = _ref_delta_rule_fp64(
        q, k, v, g, beta, torch.zeros(hv, 128, 128), 128**-0.5, normalize
    )
    for actual, expected in zip((y, state[0], snapshots), ref):
        torch.testing.assert_close(actual.cpu().double(), expected, atol=0.05, rtol=0)
    assert torch.count_nonzero(snapshots[0]).item() == 0


@pytest.mark.parametrize("hk,hv", [(16, 32), (3, 9)])
@pytest.mark.parametrize("period", [8, 3, 1])
def test_gdn_prefill_exact_residual(hk, hv, period):
    """Each one-hot key replaces its state column with V.

    Use disjoint keys across 8-row blocks so the Schur powers vanish.
    Within each block the strict lower triangle is empty, sparse or dense.
    """
    from sglang.kernels.ops.attention.linear.gdn_ascend.prefill import gdn_chunk_prefill

    t = 64 * 3 + 23
    rng = torch.Generator().manual_seed(132)
    pos = torch.arange(t) % 64
    cols = (pos // 8) * 8 + (pos % 8) % period
    keys = torch.eye(128, dtype=torch.bfloat16)[cols]
    k = keys[:, None].expand(-1, hk, -1).contiguous().npu()
    q = k.clone()
    v = torch.randint(-32, 33, (t, hv, 128), generator=rng).bfloat16()
    init = torch.randint(-32, 33, (1, hv, 128, 128), generator=rng).float()
    g = torch.zeros((t, hv), dtype=torch.float32, device="npu")
    seq = torch.tensor([0, t], dtype=torch.int32, device="npu")
    h = torch.empty((4, hv, 128, 128), dtype=torch.bfloat16, device="npu")
    y, state, _ = gdn_chunk_prefill(
        q,
        k,
        v.npu(),
        g,
        torch.ones_like(g),
        seq,
        initial_state=init.npu(),
        chunk_state=h,
        use_qk_l2norm=False,
        scale=1.0,
    )
    assert torch.equal(y.cpu(), v)
    expected = init[0].clone()
    for snapshot, block in zip(h.cpu(), v.split(64), strict=True):
        assert torch.equal(snapshot, expected.bfloat16())
        for row, col in zip(block, cols[: block.size(0)], strict=True):
            expected[:, :, col] = row
    assert torch.equal(state.cpu()[0], expected)


@pytest.mark.parametrize("hv", [32, 48, 64])
def test_gdn_paired_prefill_replay(hv):
    """Compare the rolling handoffs with a full H table, including changed graph inputs."""
    from itertools import accumulate

    from sglang.kernels.ops.attention.linear.gdn_ascend.prefill import gdn_chunk_prefill

    torch.manual_seed(378)
    device = torch.device("npu:0")
    stream = torch.npu.Stream()

    def random(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, dtype=dtype, device=device) * 0.25

    def int_tensor(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    def metadata(lengths):
        starts = int_tensor([0, *accumulate(lengths)])
        chunks = int_tensor(
            [(i, t // 64) for i, n in enumerate(lengths) for t in range(0, n, 64)]
        )
        return starts, chunks

    with torch.npu.stream(stream):
        # Both partitions have 257 tokens and five chunks. Empty requests
        # move, and the number of full blocks per sequence changes on replay.
        starts, chunks = metadata([129, 0, 128])
        slots = int_tensor([3, 0, 1])
        packed = random(257, 2 * hv, 128)
        q, k, v = packed.split([hv // 2, hv // 2, hv], dim=1)
        assert q.stride(0) == k.stride(0) == v.stride(0) == 2 * hv * 128
        ba = random(257, 2 * hv)
        log_a = random(hv, dtype=torch.float32)
        dt = random(hv)
        # Pitched slots include guard heads, also compared after the update.
        initial = random(5, hv + 1, 128, 128, dtype=torch.float32)
        pool = initial.clone()
        state = pool[:, :hv]
        snapshots = torch.empty(
            (len(chunks), hv, 128, 128), dtype=torch.bfloat16, device=device
        )

        def run(track=None):
            inputs = (q, k, v)
            if track is not None:
                inputs = tuple(x.contiguous() for x in inputs)
            return gdn_chunk_prefill(
                *inputs, ba[:, hv:], ba[:, :hv], starts,
                A_log=log_a, dt_bias=dt, initial_state=state, final_state=state,
                state_indices=slots, chunk_indices=chunks, chunk_state=track,
            )[0]

        def check(output):
            got_state = pool.clone()
            pool.copy_(initial)
            ref = run(snapshots)
            assert torch.equal(output.view(torch.int16), ref.view(torch.int16))
            assert torch.equal(got_state.view(torch.int32), pool.view(torch.int32))
            assert torch.equal(pool[:, hv], initial[:, hv])

        check(run())
        pool.copy_(initial)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            out = run()
        for lengths, indices in [
            ([0, 64, 193], [1, 2, 3]),
            ([128, 1, 128], [2, -1, 0]),
            ([257, 0, 0], [1, 0, 2]),
        ]:
            qs, pairs = metadata(lengths)
            starts.copy_(qs)
            chunks.copy_(pairs)
            slots.copy_(int_tensor(indices))
            ba.neg_()
            q.neg_()
            v.neg_()
            initial.neg_()
            pool.copy_(initial)
            graph.replay()
            check(out)
        stream.synchronize()


def test_gdn_move_inter_and_conv_rollback():
    from sglang.kernels.ops.mamba.ascend_state import (
        gdn_conv_state_rollback,
        gdn_copy_slots,
        gdn_move_intermediate_cache,
    )

    torch.manual_seed(51)
    L, pool, N, W, H, V, K = 4, 8, 3, 4, 16, 128, 128
    ssm = torch.randn((L, pool, H, V, K), dtype=torch.float32, device="npu")
    inter = torch.randn((L, N + 1, W, H, V, K), dtype=torch.float32, device="npu")
    dst = torch.tensor([1, 5, 2], dtype=torch.int64, device="npu")
    src = torch.tensor([0, 2, 1], dtype=torch.int64, device="npu")
    steps = torch.tensor([2, 0, 3], dtype=torch.int64, device="npu")

    ssm_ref = ssm.clone()
    for i in range(N):
        ssm_ref[:, dst[i]] = inter[:, src[i], steps[i]]
    gdn_move_intermediate_cache(ssm, inter, dst, src, steps)
    _sync()
    assert torch.equal(ssm, ssm_ref)

    # Also test int32 indices + src_indices=None (identity 0..N-1) + negative step skip
    dst32 = torch.tensor([0, 4, 6], dtype=torch.int32, device="npu")
    steps32 = torch.tensor([1, -1, 2], dtype=torch.int32, device="npu")
    ssm_ref2 = ssm.clone()
    ssm_ref2[:, 0] = inter[:, 0, 1]
    ssm_ref2[:, 6] = inter[:, 2, 2]
    gdn_move_intermediate_cache(ssm, inter, dst32, None, steps32)
    _sync()
    assert torch.equal(ssm, ssm_ref2)

    # Also test gdn_copy_slots (int32 indices + masked skip + self-copy skip)
    C = 4096
    w_ext = 6
    w_state = w_ext - (W - 1)
    conv = torch.randn((L, pool, w_ext, C), dtype=torch.bfloat16, device="npu")
    conv_copy_ref = conv.clone()
    conv_copy_ref[:, 7] = conv_copy_ref[:, 1]
    gdn_copy_slots(
        conv,
        torch.tensor([7, 3, 2], dtype=torch.int32, device="npu"),
        torch.tensor([1, 4, 2], dtype=torch.int32, device="npu"),
        torch.tensor([0, -1, 1], dtype=torch.int32, device="npu"),
    )
    _sync()
    assert torch.equal(conv, conv_copy_ref)

    conv_ref = conv.clone()
    for i in range(N):
        st = int(steps[i].item())
        conv_ref[:, dst[i], -w_state:, :] = conv_ref[:, dst[i], st : st + w_state, :].clone()
    gdn_conv_state_rollback(conv, dst, steps, W)
    _sync()
    assert torch.equal(conv, conv_ref)


def test_gdn_npu_graph_replay_changed_inputs():
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        track_mamba_states_all_layers,
    )
    from sglang.kernels.ops.mamba.ascend_conv import gdn_causal_conv1d
    from sglang.kernels.ops.layernorm.ascend_gated import gdn_gated_rmsnorm
    from sglang.kernels.ops.attention.linear.gdn_ascend.recurrent import gdn_recurrent
    from sglang.srt.models.qwen3_5 import (
        fused_qkvzba_split_reshape_cat_contiguous,
    )

    bs, nk, nv, dk, dv = 4, 8, 16, 128, 128
    qkv_dim, z_dim = nk * dk * 2 + nv * dv, nv * dv
    fused_proj = torch.randn((bs, qkv_dim + z_dim + 2 * nv), dtype=torch.bfloat16, device="npu")
    qkvz = fused_proj[:, : qkv_dim + z_dim]
    ba = fused_proj[:, qkv_dim + z_dim :]
    w_conv = torch.randn((4, qkv_dim), dtype=torch.bfloat16, device="npu") * 0.2
    conv_pool = torch.randn((2, 12, 6, qkv_dim), dtype=torch.bfloat16, device="npu")
    ssm_pool = torch.randn((2, 12, nv, dv, dk), dtype=torch.float32, device="npu") * 0.2
    A_log = torch.randn((nv,), dtype=torch.float32, device="npu") * 0.5
    dt_bias = torch.randn((nv,), dtype=torch.bfloat16, device="npu")
    norm_w = torch.randn((dv,), dtype=torch.bfloat16, device="npu")
    idx = torch.tensor([1, 2, 3, -1], dtype=torch.int32, device="npu")
    track_mask = torch.tensor([True, False, True, True], dtype=torch.bool, device="npu")
    track_idx = torch.tensor([6, 7, 8, 9], dtype=torch.int32, device="npu")

    def step_fn():
        qkv, z, b, a = fused_qkvzba_split_reshape_cat_contiguous(qkvz, ba, nk, nv, dk, dv)
        # Verify zero-copy strided views (no Slice copies!).
        assert qkv.data_ptr() == qkvz.data_ptr()
        assert not qkv.is_contiguous()
        assert not z.is_contiguous()
        assert not a.is_contiguous()
        assert not b.is_contiguous()
        qkv_c = gdn_causal_conv1d(
            qkv, w_conv, conv_states=conv_pool[0], cache_indices=idx, run_mode=1
        )
        o = gdn_recurrent(
            qkv_c, a, b, A_log, dt_bias, ssm_pool[0], idx,
            hk=nk, hv=nv, dk=dk, dv=dv, scale=dk**-0.5, use_qk_l2norm=True,
        )
        y = gdn_gated_rmsnorm(
            o.reshape(-1, dv), norm_w, z,
            eps=1e-6, group_size=dv, norm_before_gate=True, activation="sigmoid",
        )
        track_mamba_states_all_layers(
            conv_pool, ssm_pool, idx, track_mask, track_idx, bs, check_freed_slots=True
        )
        return y

    conv_backup, ssm_backup = conv_pool.clone(), ssm_pool.clone()
    _ = step_fn()
    _sync()

    conv_pool.copy_(conv_backup)
    ssm_pool.copy_(ssm_backup)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out_graph = step_fn()
    _sync()

    fused_proj.copy_(torch.randn_like(fused_proj))
    track_mask.copy_(torch.tensor([False, True, False, True], dtype=torch.bool, device="npu"))
    conv_init = torch.randn_like(conv_pool)
    ssm_init = torch.randn_like(ssm_pool) * 0.2
    conv_pool.copy_(conv_init)
    ssm_pool.copy_(ssm_init)
    g.replay()
    _sync()
    graph_y, graph_conv, graph_ssm = out_graph.clone(), conv_pool.clone(), ssm_pool.clone()

    conv_pool.copy_(conv_init)
    ssm_pool.copy_(ssm_init)
    eager_y = step_fn()
    _sync()

    assert torch.equal(graph_y, eager_y)
    assert torch.equal(graph_conv, conv_pool)
    assert torch.equal(graph_ssm, ssm_pool)


@pytest.mark.parametrize("bs,seq_w,state_dtype,write_inter", [
    (128, 1, torch.float32, False),
    (128, 4, torch.bfloat16, True),
    (1, 4, torch.bfloat16, True),
])
def test_gdn_recurrent_high_bs_strided_and_pad(bs, seq_w, state_dtype, write_inter):
    from sglang.kernels.ops.attention.linear.gdn_ascend.prefill import gdn_fused_gating
    from sglang.kernels.ops.attention.linear.gdn_ascend.recurrent import gdn_recurrent

    torch.manual_seed(77)
    hk, hv, dk, dv = 8, 16, 128, 128
    T = bs * seq_w
    qkv_w = 2 * hk * dk + hv * dv
    fused = torch.randn((T, qkv_w + hv * dv + 2 * hv), dtype=torch.bfloat16, device="npu") * 0.4
    mix = fused[:, :qkv_w]
    b = fused[:, qkv_w + hv * dv : qkv_w + hv * dv + hv]
    a = fused[:, qkv_w + hv * dv + hv :]
    assert not mix.is_contiguous() and not a.is_contiguous() and not b.is_contiguous()

    A_log = torch.randn((hv,), dtype=torch.float32, device="npu") * 0.3
    dt_bias = torch.randn((hv,), dtype=torch.bfloat16, device="npu") * 0.3
    pool = torch.randn((bs + 4, hv, dv, dk), dtype=state_dtype, device="npu") * 0.2
    idx = torch.arange(bs, dtype=torch.int32, device="npu")
    if bs >= 4:
        idx[-2:] = -1
    inter = (
        torch.zeros((bs, seq_w, hv, dv, dk), dtype=state_dtype, device="npu")
        if write_inter
        else None
    )
    scale = dk**-0.5
    pool_init = pool.clone()

    out = gdn_recurrent(
        mix, a, b, A_log, dt_bias, pool, idx,
        hk=hk, hv=hv, dk=dk, dv=dv, scale=scale, use_qk_l2norm=True,
        intermediate_state=inter,
    )
    _sync()

    # Check a representative subset (first, middle, last valid, and pad rows) against FP64 CPU ref
    q_all = mix[:, : hk * dk].contiguous().view(T, hk, dk)
    k_all = mix[:, hk * dk : 2 * hk * dk].contiguous().view(T, hk, dk)
    v_all = mix[:, 2 * hk * dk :].contiguous().view(T, hv, dv)
    g_ref, beta_ref = gdn_fused_gating(A_log, a.contiguous(), b.contiguous(), dt_bias, True)

    check_rows = sorted(set([0, bs // 2, max(0, bs - 3), bs - 1]))
    tol = 0.03 if state_dtype == torch.float32 else 0.06
    for bi in check_rows:
        slot = int(idx[bi].item())
        s0, s1 = bi * seq_w, (bi + 1) * seq_w
        if slot < 0:
            assert torch.all(out[s0:s1] == 0)
            continue
        cur_s = pool_init[slot].cpu().double().clone()
        for t in range(seq_w):
            o_t, cur_s, _ = _ref_delta_rule_fp64(
                q_all[s0 + t : s0 + t + 1], k_all[s0 + t : s0 + t + 1], v_all[s0 + t : s0 + t + 1],
                g_ref[s0 + t : s0 + t + 1], beta_ref[s0 + t : s0 + t + 1], cur_s, scale, True,
            )
            assert (out[s0 + t].cpu().float() - o_t[0].float()).abs().max().item() < tol
            if inter is not None:
                assert (inter[bi, t].cpu().float() - cur_s.to(state_dtype).float()).abs().max().item() < tol
        if inter is None:
            assert (pool[slot].cpu().float() - cur_s.to(state_dtype).float()).abs().max().item() < tol
        else:
            assert torch.equal(pool[slot], pool_init[slot])


@pytest.mark.parametrize("activation", ["sigmoid", "swish"])
@pytest.mark.parametrize("norm_before_gate", [True, False])
@pytest.mark.parametrize("T,z_stride", [(1, 6176), (17, 6144), (128, 6176)])
def test_gdn_gated_rmsnorm_strided_3d_and_2d(activation, norm_before_gate, T, z_stride):
    from sglang.kernels.ops.layernorm.ascend_gated import gdn_gated_rmsnorm

    torch.manual_seed(81)
    nv, dv = 16, 128
    H = nv * dv
    x = torch.randn((T * nv, dv), dtype=torch.bfloat16, device="npu")
    w = torch.randn((dv,), dtype=torch.bfloat16, device="npu")
    buf = torch.randn((T, z_stride), dtype=torch.bfloat16, device="npu")
    z_3d = buf[:, z_stride - H :].view(T, nv, dv)
    if T > 1:
        assert not z_3d.is_contiguous()
        assert z_3d.stride() == (z_stride, dv, 1)
    else:
        assert z_3d.stride(1) == dv and z_3d.stride(2) == 1

    out_strided = gdn_gated_rmsnorm(
        x, w, z_3d, eps=1e-6, group_size=dv, norm_before_gate=norm_before_gate, activation=activation
    )
    out_contig = gdn_gated_rmsnorm(
        x, w, z_3d.contiguous().reshape(-1, dv), eps=1e-6, group_size=dv,
        norm_before_gate=norm_before_gate, activation=activation,
    )
    _sync()
    assert torch.equal(out_strided, out_contig)

    # Also test 2D strided z directly
    z_2d_strided = buf[:, z_stride - H :]
    out_2d_strided = gdn_gated_rmsnorm(
        x.view(T, H), w, z_2d_strided, eps=1e-6, group_size=dv,
        norm_before_gate=norm_before_gate, activation=activation,
    )
    _sync()
    assert torch.equal(out_2d_strided.reshape(-1, dv), out_contig)


def test_gdn_chunk_prefill_strided_ab():
    from sglang.kernels.ops.attention.linear.gdn_ascend.prefill import (
        gdn_chunk_prefill,
        gdn_prepare_chunk_indices,
    )

    torch.manual_seed(82)
    hk, hv, dk, dv = 8, 16, 128, 128
    seq_lens = [35, 130]
    T = sum(seq_lens)
    q = torch.randn((T, hk, dk), dtype=torch.bfloat16, device="npu") * 0.4
    k = torch.randn((T, hk, dk), dtype=torch.bfloat16, device="npu") * 0.4
    v = torch.randn((T, hv, dv), dtype=torch.bfloat16, device="npu") * 0.4
    fused = torch.randn((T, 6176), dtype=torch.bfloat16, device="npu") * 0.4
    b_strided = fused[:, 6144 : 6144 + hv]
    a_strided = fused[:, 6144 + hv :]
    assert not a_strided.is_contiguous() and not b_strided.is_contiguous()
    A_log = torch.randn((hv,), dtype=torch.float32, device="npu") * 0.3
    dt_bias = torch.randn((hv,), dtype=torch.bfloat16, device="npu") * 0.3
    qsl = torch.tensor([0, 35, T], dtype=torch.int32, device="npu")
    cidx = gdn_prepare_chunk_indices(qsl, 64)
    init = torch.randn((2, hv, dv, dk), dtype=torch.float32, device="npu") * 0.2

    o_s, s_s, _ = gdn_chunk_prefill(
        q, k, v, a_strided, b_strided, qsl,
        A_log=A_log, dt_bias=dt_bias, initial_state=init.clone(), chunk_indices=cidx,
    )
    o_c, s_c, _ = gdn_chunk_prefill(
        q, k, v, a_strided.contiguous(), b_strided.contiguous(), qsl,
        A_log=A_log, dt_bias=dt_bias, initial_state=init.clone(), chunk_indices=cidx,
    )
    _sync()
    assert torch.equal(o_s, o_c)
    assert torch.equal(s_s, s_c)


@pytest.mark.parametrize("all_layers", [False, True])
@pytest.mark.parametrize("ssm_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mask_mode", ["empty", "sparse", "full"])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("strided_pool", [False, True])
def test_gdn_track_mamba_state_and_zero_triton(
    monkeypatch, all_layers, ssm_dtype, mask_mode, idx_dtype, strided_pool
):
    from sglang.kernels.ops.mamba import mamba_state_scatter_triton as msst

    def _forbid_triton(*args, **kwargs):
        raise AssertionError("Triton kernel must NEVER run on NPU!")

    monkeypatch.setattr(msst, "track_mamba_state_if_needed_kernel", _forbid_triton)

    torch.manual_seed(91)
    L, pool, bs = (4 if all_layers else 1), 16, 10
    C, W, hv, dv, dk = 512, 3, 4, 64, 64
    if all_layers:
        if strided_pool:
            conv_raw = torch.randn((L, pool, 2, W, C), dtype=torch.bfloat16, device="npu")
            ssm_raw = torch.randn((L, pool, 2, hv, dv, dk), dtype=ssm_dtype, device="npu")
            conv_pool = conv_raw[:, :, 0]
            ssm_pool = ssm_raw[:, :, 0]
            assert not conv_pool.is_contiguous() and not ssm_pool.is_contiguous()
        else:
            conv_pool = torch.randn((L, pool, W, C), dtype=torch.bfloat16, device="npu")
            ssm_pool = torch.randn((L, pool, hv, dv, dk), dtype=ssm_dtype, device="npu")
    else:
        if strided_pool:
            conv_raw = torch.randn((pool, 2, W, C), dtype=torch.bfloat16, device="npu")
            ssm_raw = torch.randn((pool, 2, hv, dv, dk), dtype=ssm_dtype, device="npu")
            conv_pool = conv_raw[:, 0]
            ssm_pool = ssm_raw[:, 0]
        else:
            conv_pool = torch.randn((pool, W, C), dtype=torch.bfloat16, device="npu")
            ssm_pool = torch.randn((pool, hv, dv, dk), dtype=ssm_dtype, device="npu")

    src_idx = torch.tensor([0, 1, 2, 3, -1, 4, 5, 6, 7, 1], dtype=idx_dtype, device="npu")
    dst_idx = torch.tensor([8, 9, 10, -1, 11, 12, 13, 6, 14, 15], dtype=idx_dtype, device="npu")
    if mask_mode == "empty":
        mask = torch.zeros((bs,), dtype=torch.bool, device="npu")
    elif mask_mode == "sparse":
        mask = torch.tensor(
            [True, False, True, True, True, False, True, True, False, True],
            dtype=torch.bool,
            device="npu",
        )
    else:
        mask = torch.ones((bs,), dtype=torch.bool, device="npu")

    conv_ref = conv_pool.clone()
    ssm_ref = ssm_pool.clone()
    for i in range(bs):
        if not bool(mask[i].item()):
            continue
        s, d = int(src_idx[i].item()), int(dst_idx[i].item())
        if s < 0 or d < 0 or s == d:
            continue
        if all_layers:
            conv_ref[:, d] = conv_ref[:, s]
            ssm_ref[:, d] = ssm_ref[:, s]
        else:
            conv_ref[d] = conv_ref[s]
            ssm_ref[d] = ssm_ref[s]

    if all_layers:
        msst.track_mamba_states_all_layers(
            conv_pool, ssm_pool, src_idx, mask, dst_idx, bs, check_freed_slots=True
        )
    else:
        msst.track_mamba_states_if_needed(
            conv_pool, ssm_pool, src_idx, mask, dst_idx, bs, check_freed_slots=True
        )
    _sync()
    assert torch.equal(conv_pool, conv_ref)
    assert torch.equal(ssm_pool, ssm_ref)


def test_mamba_scatter_and_commit_indices_zero_triton(monkeypatch):
    from sglang.kernels.ops.mamba import mamba_state_scatter_triton as msst

    def _forbid_triton(*args, **kwargs):
        raise AssertionError("Triton kernel must NEVER run on NPU!")

    monkeypatch.setattr(msst, "_fused_mamba_state_scatter_with_mask_kernel", _forbid_triton)
    monkeypatch.setattr(msst, "_fused_commit_track_indices_kernel", _forbid_triton)

    torch.manual_seed(92)
    # 1. fused_mamba_state_scatter_with_mask (strided dst, int32 indices, src_indices=None + explicit)
    L, pool, N, W, hv, dv, dk = 3, 12, 6, 4, 4, 32, 32
    dst_raw = torch.randn((L, pool, 2, hv, dv, dk), dtype=torch.bfloat16, device="npu")
    dst = dst_raw[:, :, 0]
    src = torch.randn((L, N, W, hv, dv, dk), dtype=torch.bfloat16, device="npu")
    dst_idx = torch.tensor([1, 3, -1, 5, 7, 9], dtype=torch.int32, device="npu")
    steps = torch.tensor([2, -1, 1, 0, 3, -1], dtype=torch.int32, device="npu")
    dst_ref = dst.clone()
    for i in range(N):
        st, d = int(steps[i].item()), int(dst_idx[i].item())
        if st >= 0 and d >= 0:
            dst_ref[:, d] = src[:, i, st]
    msst.fused_mamba_state_scatter_with_mask(dst, src, dst_idx, steps, None)
    _sync()
    assert torch.equal(dst, dst_ref)

    # 2. fused_commit_track_indices (with and without accept_index / seq_lens)
    bs, dtn, tree_depth, interval = 8, 4, 4, 16
    accept_lens = torch.tensor([1, 2, 3, 4, 1, 4, 2, 3], dtype=torch.int32, device="npu")
    seq_lens = torch.tensor([14, 15, 13, 12, 0, 30, 14, 15], dtype=torch.int32, device="npu")
    accept_index = torch.stack(
        [torch.arange(dtn, dtype=torch.int32, device="npu") + b * dtn for b in range(bs)], dim=0
    )
    # Permute one row to verify accept_index lookup
    accept_index[2] = torch.tensor([2 * dtn + 3, 2 * dtn + 1, 2 * dtn + 0, 2 * dtn + 2], dtype=torch.int32, device="npu")

    for use_ai in (True, False):
        for use_seq in (True, False):
            last_out, track_out = msst.fused_commit_track_indices(
                accept_index if use_ai else None,
                accept_lens,
                seq_lens if use_seq else None,
                dtn,
                interval,
            )
            _sync()
            ref_last = []
            ref_track = []
            for b in range(bs):
                al = int(accept_lens[b].item())
                base = b * dtn
                ref_last.append(int(accept_index[b, al - 1].item()) - base if use_ai else (al - 1))
                if use_seq:
                    pre = int(seq_lens[b].item())
                    post = pre + al
                    if (pre // interval) != (post // interval):
                        tp = (post // interval) * interval
                        ti = max(0, tp - pre - 1)
                        cand = int(accept_index[b, ti].item()) - base if use_ai else ti
                        ref_track.append(cand)
                    else:
                        ref_track.append(-1)
            assert last_out.cpu().tolist() == ref_last
            if use_seq:
                assert track_out is not None and track_out.cpu().tolist() == ref_track
            else:
                assert track_out is None


def test_ascend_backend_collapses_decode_track_30_to_1(monkeypatch):
    from types import SimpleNamespace
    from sglang.srt.hardware_backend.npu.attention import (
        ascend_hybrid_linear_attn_backend as ahlab,
    )

    L, pool, bs = 30, 8, 4
    conv_pool = torch.randn((L, pool, 3, 256), dtype=torch.bfloat16, device="npu")
    ssm_pool = torch.randn((L, pool, 4, 32, 32), dtype=torch.bfloat16, device="npu")
    conv_ref = conv_pool.clone()
    ssm_ref = ssm_pool.clone()

    calls = []
    orig_fn = ahlab.track_mamba_state_npu

    def _spy(*args, **kwargs):
        calls.append(kwargs.get("all_layers", False))
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(ahlab, "track_mamba_state_npu", _spy)

    backend = object.__new__(ahlab.AscendMambaAttnBackendBase)
    backend.state_pool = SimpleNamespace(
        mamba_cache=SimpleNamespace(conv=[conv_pool], temporal=ssm_pool)
    )
    backend.state_layer_indices = {i: i for i in range(L)}
    backend.enable_unified_memory = False
    track_idx = torch.tensor([4, 5, 6, 7], dtype=torch.int32, device="npu")
    backend.forward_metadata = SimpleNamespace(mamba_track_indices=track_idx)

    cache_idx = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="npu")
    mask = torch.tensor([True, False, True, False], dtype=torch.bool, device="npu")
    fb = SimpleNamespace(mamba_track_mask=mask, batch_size=bs)

    # Simulate AscendGDNAttnBackend.forward_decode calling without layer_id across all 30 layers
    for i in range(L):
        backend._track_mamba_state_decode(fb, conv_pool[i], ssm_pool[i], cache_idx)
    _sync()

    assert calls == [True], f"expected 1 all_layers launch, got {calls}"
    conv_ref[:, 4] = conv_ref[:, 0]
    conv_ref[:, 6] = conv_ref[:, 2]
    ssm_ref[:, 4] = ssm_ref[:, 0]
    ssm_ref[:, 6] = ssm_ref[:, 2]
    assert torch.equal(conv_pool, conv_ref)
    assert torch.equal(ssm_pool, ssm_ref)


def test_qwen35_fused_in_proj_npu(monkeypatch):
    from types import SimpleNamespace
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.models import qwen3_5
    from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet

    monkeypatch.setattr(
        qwen3_5, "get_lora", lambda: SimpleNamespace(enable_lora=False, lora_paths=None)
    )

    torch.manual_seed(93)
    hidden, qkvz_w, ba_w = 2048, 6144, 32

    class _FakeLinear(torch.nn.Module):
        def __init__(self, out_f, in_f):
            super().__init__()
            self.quant_method = UnquantizedLinearMethod()
            self.weight = torch.nn.Parameter(
                torch.randn((out_f, in_f), dtype=torch.bfloat16, device="npu") * 0.02,
                requires_grad=False,
            )
            self.bias = None

        def forward(self, x):
            return F.linear(x, self.weight, self.bias), None

    mod = object.__new__(Qwen3_5GatedDeltaNet)
    torch.nn.Module.__init__(mod)
    mod.config = SimpleNamespace(model_type="qwen4_exp_text")
    mod.in_proj_qkvz = _FakeLinear(qkvz_w, hidden)
    mod.in_proj_ba = _FakeLinear(ba_w, hidden)
    mod._fused_in_proj_weight = None
    mod._fused_in_proj_qkvz_width = 0
    mod.alt_stream = None
    mod._fused_input_proj_cpu_enabled = SimpleNamespace(value=False)

    w_qkvz_orig = mod.in_proj_qkvz.weight.clone()
    w_ba_orig = mod.in_proj_ba.weight.clone()
    mod.finalize_fused_in_proj()
    assert mod._fused_in_proj_weight is not None
    assert mod._fused_in_proj_weight.shape == (qkvz_w + ba_w, hidden)

    for M in (1, 128, 512, 1024):
        x = torch.randn((M, hidden), dtype=torch.bfloat16, device="npu")
        got_qkvz, got_ba = mod._forward_input_proj(x)
        ref_qkvz = F.linear(x, w_qkvz_orig)
        ref_ba = F.linear(x, w_ba_orig)
        _sync()
        if 1 < M <= 512:
            assert not got_qkvz.is_contiguous() and not got_ba.is_contiguous()
        assert (got_qkvz.float() - ref_qkvz.float()).abs().max().item() < 0.05
        assert (got_ba.float() - ref_ba.float()).abs().max().item() < 0.05


@pytest.mark.parametrize("lengths", [[], [0, 0], [0, 1, 63, 64, 0, 65, 128], [8192]])
def test_gdn_chunk_indices(lengths):
    from itertools import accumulate

    from sglang.kernels.ops.attention.linear.gdn_ascend.prefill import (
        gdn_prepare_chunk_indices,
    )

    starts = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device="npu")
    for size in (32, 64):
        indices = gdn_prepare_chunk_indices(starts, size)
        expected = [
            (seq, pos // size)
            for seq, length in enumerate(lengths)
            for pos in range(0, length, size)
        ]
        assert indices.device == starts.device and indices.is_contiguous()
        assert indices.dtype == torch.int32
        ref = torch.tensor(expected, dtype=torch.int32).view(-1, 2)
        assert torch.equal(indices.cpu(), ref)


def test_ascend_gdn_prefill_indices_per_forward(monkeypatch):
    from types import SimpleNamespace

    from sglang.srt.hardware_backend.npu.attention import ascend_gdn_backend as backend
    from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
    from sglang.srt.model_executor.forward_mode import ForwardMode

    be = object.__new__(backend.AscendGDNAttnBackend)
    be.device = torch.device("npu:0")
    starts = torch.tensor([0, 65, 65, 128], dtype=torch.int32, device=be.device)
    slots = torch.arange(3, dtype=torch.int32, device=be.device)
    batch = SimpleNamespace(
        batch_size=3,
        forward_mode=ForwardMode.EXTEND,
        logical_forward_mode=ForwardMode.EXTEND,
        extend_seq_lens_cpu=[65, 0, 63],
        tbo_parent_token_range=None,
    )
    monkeypatch.setattr(
        be,
        "_forward_metadata",
        lambda _: ForwardMetadata(query_start_loc=starts, mamba_cache_indices=slots),
    )

    # A valid CPU mirror must not consult device lengths. Even the same total
    # token count can require a different table on the next forward.
    with monkeypatch.context() as m:
        m.setattr(
            backend, "gdn_prepare_chunk_indices", lambda *_: pytest.fail("unexpected fallback")
        )
        be.init_forward_metadata(batch)
        first = be.forward_metadata.gdn_chunk_indices
        assert torch.equal(first.cpu(), torch.tensor([[0, 0], [0, 1], [2, 0]]))
        batch.forward_mode = batch.logical_forward_mode = ForwardMode.MIXED
        batch.extend_seq_lens_cpu[:] = [64, 64, 0]
        starts.copy_(torch.tensor([0, 64, 128, 128], dtype=torch.int32))
        be.init_forward_metadata(batch)
        second = be.forward_metadata.gdn_chunk_indices
        assert torch.equal(second.cpu(), torch.tensor([[0, 0], [1, 0]]))

    # A child slice may retain its parent's lengths even with a matching batch size.
    for lengths, parent in (([1, 1, 1], (0, 128)), (None, None), ([128], None)):
        batch.extend_seq_lens_cpu = lengths
        batch.tbo_parent_token_range = parent
        be.init_forward_metadata(batch)
        assert torch.equal(be.forward_metadata.gdn_chunk_indices, second)

    for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY, ForwardMode.IDLE):
        batch.forward_mode = batch.logical_forward_mode = mode
        be.init_forward_metadata(batch)
        assert be.forward_metadata.gdn_chunk_indices is None


def test_ascend_gdn_backend_contract():
    from sglang.srt.hardware_backend.npu.attention.ascend_gdn_backend import (
        AscendGDNAttnBackend,
        AscendGDNKernel,
    )
    from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
        LinearAttnKernelBase,
    )

    k = AscendGDNKernel()
    assert isinstance(k, LinearAttnKernelBase)
    assert k.supports_packed_decode is True
    assert k.defers_prefill_gates is True
    assert k.extend_honors_slot_pitch is True
    assert AscendGDNAttnBackend.needs_cpu_seq_lens is False


def test_qwen4_partial_mrope_npu():
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding

    torch.manual_seed(109)
    head_dim, rotary_dim = 256, 64
    rope = MRotaryEmbedding(
        head_size=head_dim,
        rotary_dim=rotary_dim,
        max_position_embeddings=4096,
        base=10000000,
        is_neox_style=True,
        dtype=torch.bfloat16,
        mrope_section=[11, 11, 10],
        mrope_interleaved=True,
    ).to("npu")

    pos_1d = torch.arange(16, dtype=torch.int64, device="npu")
    q = torch.randn((16, 8 * head_dim), dtype=torch.bfloat16, device="npu")
    k = torch.randn((16, 1 * head_dim), dtype=torch.bfloat16, device="npu")
    q_npu, k_npu = rope.forward_npu(pos_1d, q.clone(), k.clone())
    q_nat, k_nat = rope.forward_native(pos_1d, q.clone(), k.clone())
    _sync()
    assert torch.equal(q_npu, q_nat)
    assert torch.equal(k_npu, k_nat)

    pos_3d = torch.stack(
        [
            torch.arange(16, dtype=torch.int64, device="npu"),
            torch.arange(16, dtype=torch.int64, device="npu") * 2,
            torch.arange(16, dtype=torch.int64, device="npu") * 3,
        ],
        dim=0,
    )
    q_npu2, k_npu2 = rope.forward_npu(pos_3d, q.clone(), k.clone())
    q_nat2, k_nat2 = rope.forward_native(pos_3d, q.clone(), k.clone())
    _sync()
    assert torch.equal(q_npu2, q_nat2)
    assert torch.equal(k_npu2, k_nat2)
