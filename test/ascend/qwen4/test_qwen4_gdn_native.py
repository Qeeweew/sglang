"""Unit & numerical verification tests for refactored bare Ascend C qwen4_gdn operators on 910B.

Covers:
- gdn_gated_rmsnorm (sigmoid & swish, norm_before_gate True/False)
- gdn_causal_conv1d (decode, verify, varlen prefill with L-split, has_initial_state, zero-copy strided input)
- gdn_recurrent (unified decode W=1 + MTP verify W=4, packed & unpacked QKV, FP32/BF16 states, pad_slot=-1)
- gdn_chunk_prefill (Option-2 3-stage chunk_intra -> chunk_h -> chunk_o, fused gating & precomputed g/beta,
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
    from sglang.srt.hardware_backend.npu.qwen4 import gdn_gated_rmsnorm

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
    from sglang.srt.hardware_backend.npu.qwen4 import gdn_causal_conv1d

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
    from sglang.srt.hardware_backend.npu.qwen4 import gdn_causal_conv1d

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


@pytest.mark.parametrize("bs,seq_w,packed,state_dtype", [
    (1, 1, True, torch.float32),
    (4, 1, False, torch.float32),
    (16, 1, True, torch.bfloat16),
    (4, 4, True, torch.float32),
    (2, 4, False, torch.bfloat16),
])
def test_gdn_recurrent_unified(bs, seq_w, packed, state_dtype):
    from sglang.srt.hardware_backend.npu.qwen4 import gdn_fused_gating, gdn_recurrent

    torch.manual_seed(31)
    hk, hv, dk, dv = 8, 16, 128, 128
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
def test_gdn_chunk_prefill_option2(seq_lens, fused_gate, inplace_pool, track_h):
    from sglang.srt.hardware_backend.npu.qwen4 import (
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


def test_gdn_move_inter_and_conv_rollback():
    from sglang.srt.hardware_backend.npu.qwen4 import (
        gdn_conv_state_rollback,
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

    C = 4096
    w_ext = 6
    w_state = w_ext - (W - 1)
    conv = torch.randn((L, pool, w_ext, C), dtype=torch.bfloat16, device="npu")
    conv_ref = conv.clone()
    for i in range(N):
        st = int(steps[i].item())
        conv_ref[:, dst[i], -w_state:, :] = conv_ref[:, dst[i], st : st + w_state, :].clone()
    gdn_conv_state_rollback(conv, dst, steps, W)
    _sync()
    assert torch.equal(conv, conv_ref)


def test_gdn_npu_graph_replay_changed_inputs():
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        fused_qkvzba_split_reshape_cat_contiguous,
    )
    from sglang.srt.hardware_backend.npu.qwen4 import (
        gdn_causal_conv1d,
        gdn_gated_rmsnorm,
        gdn_recurrent,
    )

    bs, nk, nv, dk, dv = 4, 8, 16, 128, 128
    qkv_dim, z_dim = nk * dk * 2 + nv * dv, nv * dv
    qkvz = torch.randn((bs, qkv_dim + z_dim), dtype=torch.bfloat16, device="npu")
    ba = torch.randn((bs, 2 * nv), dtype=torch.bfloat16, device="npu")
    w_conv = torch.randn((4, qkv_dim), dtype=torch.bfloat16, device="npu") * 0.2
    conv_st = torch.randn((8, 6, qkv_dim), dtype=torch.bfloat16, device="npu")
    ssm_st = torch.randn((8, nv, dv, dk), dtype=torch.float32, device="npu") * 0.2
    A_log = torch.randn((nv,), dtype=torch.float32, device="npu") * 0.5
    dt_bias = torch.randn((nv,), dtype=torch.bfloat16, device="npu")
    norm_w = torch.randn((dv,), dtype=torch.bfloat16, device="npu")
    idx = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device="npu")

    def step_fn():
        qkv, z, b, a = fused_qkvzba_split_reshape_cat_contiguous(qkvz, ba, nk, nv, dk, dv)
        qkv_c = gdn_causal_conv1d(
            qkv, w_conv, conv_states=conv_st, cache_indices=idx, run_mode=1
        )
        o = gdn_recurrent(
            qkv_c, a, b, A_log, dt_bias, ssm_st, idx,
            hk=nk, hv=nv, dk=dk, dv=dv, scale=dk**-0.5, use_qk_l2norm=True,
        )
        return gdn_gated_rmsnorm(
            o.reshape(-1, dv), norm_w, z.reshape(-1, dv),
            eps=1e-6, group_size=dv, norm_before_gate=True, activation="sigmoid",
        )

    conv_backup, ssm_backup = conv_st.clone(), ssm_st.clone()
    _ = step_fn()
    _sync()

    conv_st.copy_(conv_backup)
    ssm_st.copy_(ssm_backup)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out_graph = step_fn()
    _sync()

    qkvz.copy_(torch.randn_like(qkvz))
    ba.copy_(torch.randn_like(ba))
    conv_init = torch.randn_like(conv_st)
    ssm_init = torch.randn_like(ssm_st) * 0.2
    conv_st.copy_(conv_init)
    ssm_st.copy_(ssm_init)
    g.replay()
    _sync()
    graph_y, graph_conv, graph_ssm = out_graph.clone(), conv_st.clone(), ssm_st.clone()

    conv_st.copy_(conv_init)
    ssm_st.copy_(ssm_init)
    eager_y = step_fn()
    _sync()

    assert torch.equal(graph_y, eager_y)
    assert torch.equal(graph_conv, conv_st)
    assert torch.equal(graph_ssm, ssm_st)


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
