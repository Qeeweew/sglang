"""Tests for Ascend 910B bare Ascend C Qwen4 GDN operators and partial MRoPE."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(),
    reason="Ascend NPU required",
)


def _sync():
    torch.npu.synchronize()


def _ref_gated_rmsnorm(x, w, z, group_size, activation, norm_before_gate, eps):
    xf = x.double()
    wf = w.double()
    if z is not None:
        zf = z.double().reshape_as(xf)
        if activation in ("swish", "silu"):
            gate = zf * torch.sigmoid(zf)
        elif activation == "sigmoid":
            gate = torch.sigmoid(zf)
        else:
            raise ValueError(activation)
    else:
        gate = None
    if gate is not None and not norm_before_gate:
        xf = xf * gate
    h = xf.shape[-1]
    g = h if (group_size is None or group_size <= 0) else group_size
    xg = xf.reshape(-1, h // g, g)
    rstd = torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (xg * rstd).reshape_as(xf)
    if wf.numel() == g and g != h:
        y = (y.reshape(-1, h // g, g) * wf.view(1, 1, g)).reshape_as(xf)
    else:
        y = y * wf
    if gate is not None and norm_before_gate:
        y = y * gate
    return y.to(torch.bfloat16)


def _ref_seq_gdn(q, k, v, g, beta, init_state, cu_seqlens, scale, do_l2norm=False):
    """Exact FP64 sequential delta-rule ground truth (computed on CPU)."""
    q_c, k_c, v_c = q.cpu(), k.cpu(), v.cpu()
    g_c, beta_c = g.cpu(), beta.cpu()
    init_c = init_state.cpu() if init_state is not None else None
    T, hk, dk = q_c.shape
    hv, dv = v_c.shape[1], v_c.shape[2]
    rep = hv // hk
    qsl = cu_seqlens.cpu().tolist()
    bs = len(qsl) - 1
    out = torch.empty((T, hv, dv), dtype=torch.float64)
    final_s = torch.empty((bs, hv, dv, dk), dtype=torch.float64)
    chunk_states = []
    for b in range(bs):
        s0, s1 = qsl[b], qsl[b + 1]
        state = (
            init_c[b].double().clone()
            if init_c is not None
            else torch.zeros((hv, dv, dk), dtype=torch.float64)
        )
        for idx, t in enumerate(range(s0, s1)):
            if idx % 64 == 0:
                chunk_states.append(state.clone())
            qt = q_c[t].double()
            kt = k_c[t].double()
            if do_l2norm:
                qt = qt * torch.rsqrt((qt * qt).sum(dim=-1, keepdim=True) + 1e-6)
                kt = kt * torch.rsqrt((kt * kt).sum(dim=-1, keepdim=True) + 1e-6)
            qt = qt.repeat_interleave(rep, dim=0) * scale
            kt = kt.repeat_interleave(rep, dim=0)
            vt = v_c[t].double()
            gt = torch.exp(g_c[t].double()).view(hv, 1, 1)
            bt = beta_c[t].double().view(hv, 1)
            state = state * gt
            kv_mem = torch.matmul(state, kt.unsqueeze(-1)).squeeze(-1)
            delta = (vt - kv_mem) * bt
            state = state + delta.unsqueeze(-1) * kt.unsqueeze(-2)
            out[t] = torch.matmul(state, qt.unsqueeze(-1)).squeeze(-1)
        final_s[b] = state
    cs_tensor = torch.stack(chunk_states, dim=0).to(q.device) if chunk_states else None
    return out.to(torch.bfloat16).to(q.device), final_s.to(q.device), cs_tensor


@pytest.mark.parametrize("rows", [1, 4, 17, 256])
def test_gdn_split_qkvzba(rows):
    from sglang.srt.hardware_backend.npu.qwen4.gdn import gdn_split_qkvzba

    torch.manual_seed(11 + rows)
    nk, nv, dk, dv = 8, 16, 128, 128
    qkv_dim = nk * dk * 2 + nv * dv
    z_dim = nv * dv
    qkvz = torch.randn((rows, qkv_dim + z_dim), dtype=torch.bfloat16, device="npu")
    ba = torch.randn((rows, 2 * nv), dtype=torch.bfloat16, device="npu")

    qkv, z, b, a = gdn_split_qkvzba(qkvz, ba, nk, nv, dk, dv)
    _sync()
    assert torch.equal(qkv, qkvz[:, :qkv_dim])
    assert torch.equal(z, qkvz[:, qkv_dim:].reshape(rows, nv, dv))
    assert torch.equal(b, ba[:, :nv])
    assert torch.equal(a, ba[:, nv:])


@pytest.mark.parametrize("rows", [1, 16, 64, 512])
@pytest.mark.parametrize("activation", ["sigmoid", "swish", None])
@pytest.mark.parametrize("norm_before_gate", [True, False])
def test_gdn_gated_rmsnorm(rows, activation, norm_before_gate):
    from sglang.srt.hardware_backend.npu.native_ops import norm as npu_norm

    torch.manual_seed(23 + rows)
    x = torch.randn((rows, 128), dtype=torch.bfloat16, device="npu")
    w = torch.randn((128,), dtype=torch.bfloat16, device="npu")
    z = (
        torch.randn((rows, 128), dtype=torch.bfloat16, device="npu")
        if activation is not None
        else None
    )
    if z is not None and rows >= 16:
        z[0, :4] = 100.0
        z[1, :4] = -100.0

    y, _, _ = npu_norm.layer_norm_fwd(
        x,
        w,
        None,
        1e-6,
        z=z,
        group_size=None,
        norm_before_gate=norm_before_gate,
        is_rms_norm=True,
        activation=activation or "swish",
    )
    _sync()
    ref = _ref_gated_rmsnorm(x, w, z, None, activation, norm_before_gate, 1e-6)
    assert not torch.isnan(y).any() and not torch.isinf(y).any()
    torch.testing.assert_close(y, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("apply_sigmoid", [True, False])
@pytest.mark.parametrize("dt_dtype", [torch.bfloat16, torch.float32])
def test_gdn_fused_gating(apply_sigmoid, dt_dtype):
    from sglang.srt.hardware_backend.npu.qwen4 import gdn_fused_gating

    torch.manual_seed(31)
    T, hv = 131, 16
    A_log = torch.randn((hv,), dtype=torch.float32, device="npu") * 0.5
    dt_bias = torch.randn((hv,), dtype=dt_dtype, device="npu")
    a = torch.randn((T, hv), dtype=torch.bfloat16, device="npu") * 3.0
    b = torch.randn((T, hv), dtype=torch.bfloat16, device="npu") * 3.0
    a[0, 0] = 35.0
    a[1, 0] = -40.0
    b[0, 1] = -90.0
    b[1, 1] = 90.0

    g, beta = gdn_fused_gating(A_log, a, b, dt_bias, apply_sigmoid=apply_sigmoid)
    _sync()
    ref_g = -torch.exp(A_log.double()) * F.softplus(a.double() + dt_bias.double())
    ref_beta = torch.sigmoid(b.double()) if apply_sigmoid else b.double()
    torch.testing.assert_close(g, ref_g.float(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(beta, ref_beta.float(), atol=1e-5, rtol=1e-5)


def test_gdn_l2norm():
    from sglang.srt.hardware_backend.npu.qwen4 import gdn_l2norm_fwd

    torch.manual_seed(37)
    x = torch.randn((133, 8, 128), dtype=torch.bfloat16, device="npu")
    y = gdn_l2norm_fwd(x)
    _sync()
    xf = x.double()
    ref = (xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + 1e-6)).to(
        torch.bfloat16
    )
    torch.testing.assert_close(y, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("state_w,tokens_per_seq", [(3, 1), (6, 1), (6, 4)])
@pytest.mark.parametrize("has_bias", [False, True])
def test_gdn_causal_conv1d_decode_verify(state_w, tokens_per_seq, has_bias):
    from sglang.srt.hardware_backend.npu.qwen4 import gdn_causal_conv1d

    torch.manual_seed(41 + state_w * 10 + tokens_per_seq)
    bs, C, K = 5, 4096, 4
    pool = 12
    x = torch.randn((bs * tokens_per_seq, C), dtype=torch.bfloat16, device="npu")
    w_t = torch.randn((K, C), dtype=torch.bfloat16, device="npu") * 0.25
    bias = (
        torch.randn((C,), dtype=torch.bfloat16, device="npu") * 0.1
        if has_bias
        else None
    )
    conv_states = torch.randn((pool, state_w, C), dtype=torch.bfloat16, device="npu")
    cache_indices = torch.tensor([2, 7, -1, 0, 11], dtype=torch.int32, device="npu")

    # CPU reference
    st_ref = conv_states.clone()
    out_ref = torch.empty_like(x)
    for b in range(bs):
        slot = int(cache_indices[b].item())
        xb = x[b * tokens_per_seq : (b + 1) * tokens_per_seq]
        prev = (
            st_ref[slot, -(K - 1) :, :]
            if slot >= 0
            else torch.zeros((K - 1, C), dtype=torch.bfloat16, device="npu")
        )
        full = torch.cat([prev, xb], dim=0).double()
        acc = sum(
            full[tap : tap + tokens_per_seq] * w_t[tap].double() for tap in range(K)
        )
        if bias is not None:
            acc = acc + bias.double()
        out_ref[b * tokens_per_seq : (b + 1) * tokens_per_seq] = F.silu(acc).to(
            torch.bfloat16
        )
        if slot >= 0:
            shifted = torch.cat([st_ref[slot], xb], dim=0)[-state_w:]
            st_ref[slot].copy_(shifted)

    st_nat = conv_states.clone()
    out_nat = gdn_causal_conv1d(
        x,
        w_t,
        conv_states=st_nat,
        bias=bias,
        cache_indices=cache_indices,
        activation_mode=1,
        pad_slot_id=-1,
        run_mode=1,
    )
    _sync()
    torch.testing.assert_close(out_nat, out_ref, atol=2e-2, rtol=2e-2)
    assert torch.equal(st_nat, st_ref)


def test_gdn_causal_conv1d_varlen_prefill():
    from sglang.srt.hardware_backend.npu.qwen4 import gdn_causal_conv1d

    torch.manual_seed(53)
    lens = [1, 17, 64, 130]
    T = sum(lens)
    C, K, state_w, pool = 4096, 4, 6, 10
    x = torch.randn((T, C), dtype=torch.bfloat16, device="npu")
    w_t = torch.randn((K, C), dtype=torch.bfloat16, device="npu") * 0.25
    conv_states = torch.randn((pool, state_w, C), dtype=torch.bfloat16, device="npu")
    qsl = torch.tensor([0, 1, 18, 82, 212], dtype=torch.int32, device="npu")
    cache_indices = torch.tensor([1, 4, -1, 8], dtype=torch.int32, device="npu")
    has_init = torch.tensor([False, True, True, True], dtype=torch.bool, device="npu")

    st_ref = conv_states.clone()
    out_ref = torch.empty_like(x)
    for b, L in enumerate(lens):
        s, e = int(qsl[b].item()), int(qsl[b + 1].item())
        slot = int(cache_indices[b].item())
        xb = x[s:e]
        if slot >= 0 and bool(has_init[b].item()):
            init = st_ref[slot, -(K - 1) :, :]
        else:
            init = torch.zeros((K - 1, C), dtype=torch.bfloat16, device="npu")
        full = torch.cat([init, xb], dim=0).double()
        acc = sum(full[tap : tap + L] * w_t[tap].double() for tap in range(K))
        out_ref[s:e] = F.silu(acc).to(torch.bfloat16)
        if slot >= 0:
            st_ref[slot, -(K - 1) :, :].copy_(full[-(K - 1) :].to(torch.bfloat16))

    st_nat = conv_states.clone()
    out_nat = gdn_causal_conv1d(
        x,
        w_t,
        conv_states=st_nat,
        query_start_loc=qsl,
        cache_indices=cache_indices,
        has_initial_state=has_init,
        activation_mode=1,
        pad_slot_id=-1,
        run_mode=0,
    )
    _sync()
    torch.testing.assert_close(out_nat, out_ref, atol=2e-2, rtol=2e-2)
    assert torch.equal(st_nat, st_ref)


@pytest.mark.parametrize("bs", [1, 4, 16])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_gdn_recurrent_decode(bs, state_dtype):
    from sglang.srt.hardware_backend.npu.qwen4 import gdn_fused_decode

    torch.manual_seed(61 + bs)
    nk, nv, dk, dv = 8, 16, 128, 128
    pool = bs + 4
    q = torch.randn((1, bs, nk, dk), dtype=torch.bfloat16, device="npu")
    k = torch.randn((1, bs, nk, dk), dtype=torch.bfloat16, device="npu")
    v = torch.randn((1, bs, nv, dv), dtype=torch.bfloat16, device="npu")
    a = torch.randn((bs, nv), dtype=torch.bfloat16, device="npu")
    b = torch.randn((bs, nv), dtype=torch.bfloat16, device="npu")
    A_log = torch.randn((nv,), dtype=torch.float32, device="npu") * 0.5
    dt_bias = torch.randn((nv,), dtype=torch.bfloat16, device="npu")
    ssm = torch.randn((pool, nv, dv, dk), dtype=state_dtype, device="npu") * 0.2
    idx = torch.arange(1, bs + 1, dtype=torch.int32, device="npu")
    if bs >= 4:
        idx[-1] = -1

    # FP64 reference on CPU
    ssm_ref = ssm.cpu().clone()
    g_ref = -torch.exp(A_log.cpu().double()) * F.softplus(
        a.cpu().double() + dt_bias.cpu().double()
    )
    beta_ref = torch.sigmoid(b.cpu().double())
    q_c, k_c, v_c = q.cpu(), k.cpu(), v.cpu()
    out_ref = torch.empty((1, bs, nv, dv), dtype=torch.bfloat16)
    scale = dk**-0.5
    for i in range(bs):
        slot = int(idx[i].item())
        st = (
            ssm_ref[slot].double().clone()
            if slot >= 0
            else torch.zeros((nv, dv, dk), dtype=torch.float64)
        )
        qi = q_c[0, i].double()
        ki = k_c[0, i].double()
        qi = (
            qi * torch.rsqrt((qi * qi).sum(dim=-1, keepdim=True) + 1e-6)
        ).repeat_interleave(2, dim=0) * scale
        ki = (
            ki * torch.rsqrt((ki * ki).sum(dim=-1, keepdim=True) + 1e-6)
        ).repeat_interleave(2, dim=0)
        vi = v_c[0, i].double()
        st = st * torch.exp(g_ref[i]).view(nv, 1, 1)
        kv_mem = torch.matmul(st, ki.unsqueeze(-1)).squeeze(-1)
        delta = (vi - kv_mem) * beta_ref[i].view(nv, 1)
        st = st + delta.unsqueeze(-1) * ki.unsqueeze(-2)
        out_ref[0, i] = torch.matmul(st, qi.unsqueeze(-1)).squeeze(-1).to(
            torch.bfloat16
        )
        if slot >= 0:
            ssm_ref[slot].copy_(st.to(state_dtype))
    out_ref = out_ref.to("npu")
    ssm_ref = ssm_ref.to("npu")

    ssm_nat = ssm.clone()
    out_nat = gdn_fused_decode(
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state_source=ssm_nat,
        initial_state_indices=idx,
        use_qk_l2norm_in_kernel=True,
    )
    _sync()
    assert out_nat.shape == (1, bs, nv, dv)
    tol = 2e-2 if state_dtype == torch.bfloat16 else 1.5e-2
    torch.testing.assert_close(out_nat, out_ref, atol=tol, rtol=tol)
    st_tol = 2e-2 if state_dtype == torch.bfloat16 else 2e-4
    torch.testing.assert_close(ssm_nat, ssm_ref, atol=st_tol, rtol=st_tol)


@pytest.mark.parametrize("bs,seq_w", [(1, 4), (4, 4)])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_gdn_recurrent_mtp_verify(bs, seq_w, state_dtype):
    from sglang.srt.hardware_backend.npu.qwen4 import gdn_recurrent_gated_delta_rule

    torch.manual_seed(73 + bs * 10 + seq_w)
    nk, nv, dk, dv = 8, 16, 128, 128
    q_dim, v_dim = nk * dk, nv * dv
    pool = bs + 3
    mix_qkv = torch.randn(
        (bs, seq_w, 2 * q_dim + v_dim), dtype=torch.bfloat16, device="npu"
    )
    g = -F.softplus(torch.randn((bs, seq_w, nv), dtype=torch.float32, device="npu")) * 0.2
    beta_raw = torch.randn((bs, seq_w, nv), dtype=torch.bfloat16, device="npu")
    ssm = torch.randn((pool, nv, dv, dk), dtype=state_dtype, device="npu") * 0.2
    cache_idx = torch.arange(1, bs + 1, dtype=torch.int32, device="npu")
    ssm_state_idx = torch.arange(bs * seq_w, dtype=torch.int32, device="npu").view(
        bs, seq_w
    )
    inter = torch.empty((bs * seq_w, nv, dv, dk), dtype=state_dtype, device="npu")
    scale = dk**-0.5

    # Exact sequential reference on CPU
    ssm_orig = ssm.clone()
    ssm_cpu = ssm.cpu()
    g_cpu, beta_cpu = g.cpu(), beta_raw.cpu()
    out_ref = torch.empty((bs, seq_w, nv, dv), dtype=torch.bfloat16)
    inter_ref = torch.empty_like(inter.cpu())
    q_all, k_all, v_all = torch.split(mix_qkv.cpu(), [q_dim, q_dim, v_dim], dim=-1)
    q_all = q_all.view(bs, seq_w, nk, dk)
    k_all = k_all.view(bs, seq_w, nk, dk)
    v_all = v_all.view(bs, seq_w, nv, dv)
    for b_i in range(bs):
        st = ssm_cpu[int(cache_idx[b_i].item())].double().clone()
        for step in range(seq_w):
            qt = q_all[b_i, step].double()
            kt = k_all[b_i, step].double()
            qt = (
                qt * torch.rsqrt((qt * qt).sum(dim=-1, keepdim=True) + 1e-6)
            ).repeat_interleave(2, dim=0) * scale
            kt = (
                kt * torch.rsqrt((kt * kt).sum(dim=-1, keepdim=True) + 1e-6)
            ).repeat_interleave(2, dim=0)
            vt = v_all[b_i, step].double()
            gt = torch.exp(g_cpu[b_i, step].double()).view(nv, 1, 1)
            bt = torch.sigmoid(beta_cpu[b_i, step].double()).view(nv, 1)
            st = st * gt
            kv_mem = torch.matmul(st, kt.unsqueeze(-1)).squeeze(-1)
            delta = (vt - kv_mem) * bt
            st = st + delta.unsqueeze(-1) * kt.unsqueeze(-2)
            out_ref[b_i, step] = torch.matmul(st, qt.unsqueeze(-1)).squeeze(-1).to(
                torch.bfloat16
            )
            inter_ref[int(ssm_state_idx[b_i, step].item())].copy_(st.to(state_dtype))
    out_ref = out_ref.to("npu")
    inter_ref = inter_ref.to("npu")

    out_nat = gdn_recurrent_gated_delta_rule(
        mix_qkv,
        ssm,
        beta=beta_raw,
        scale=scale,
        actual_seq_lengths=torch.full((bs,), seq_w, dtype=torch.int32, device="npu"),
        ssm_state_indices=ssm_state_idx,
        nk=nk,
        nv=nv,
        intermediate_state=inter,
        cache_indices=cache_idx,
        g=g,
    )
    _sync()
    # ssm_states must NOT be mutated in verify mode!
    assert torch.equal(ssm, ssm_orig)
    tol = 2e-2 if state_dtype == torch.bfloat16 else 1.5e-2
    torch.testing.assert_close(out_nat, out_ref, atol=tol, rtol=tol)
    st_tol = 2e-2 if state_dtype == torch.bfloat16 else 3e-4
    torch.testing.assert_close(inter, inter_ref, atol=st_tol, rtol=st_tol)


@pytest.mark.parametrize("lens", [[1, 37, 64, 130], [256]])
@pytest.mark.parametrize("do_l2norm", [True, False])
@pytest.mark.parametrize("with_chunk_state", [True, False])
def test_gdn_chunk_prefill_1c2v(lens, do_l2norm, with_chunk_state):
    from sglang.srt.hardware_backend.npu.qwen4 import gdn_chunk_gated_delta_rule

    torch.manual_seed(89 + sum(lens) + int(do_l2norm))
    T = sum(lens)
    bs = len(lens)
    nk, nv, dk, dv = 8, 16, 128, 128
    q = torch.randn((T, nk, dk), dtype=torch.bfloat16, device="npu") * 0.5
    k = torch.randn((T, nk, dk), dtype=torch.bfloat16, device="npu") * 0.5
    if not do_l2norm:
        q = (q.float() * torch.rsqrt((q.float() ** 2).sum(-1, keepdim=True) + 1e-6)).to(
            torch.bfloat16
        )
        k = (k.float() * torch.rsqrt((k.float() ** 2).sum(-1, keepdim=True) + 1e-6)).to(
            torch.bfloat16
        )
    v = torch.randn((T, nv, dv), dtype=torch.bfloat16, device="npu") * 0.5
    g = -F.softplus(torch.randn((T, nv), dtype=torch.float32, device="npu")) * 0.15
    beta = torch.sigmoid(torch.randn((T, nv), dtype=torch.float32, device="npu")) * 0.5
    init_state = torch.randn((bs, nv, dv, dk), dtype=torch.float32, device="npu") * 0.1
    actual_lens = torch.tensor(lens, dtype=torch.int32, device="npu")
    cu_seqlens = torch.zeros(bs + 1, dtype=torch.int32, device="npu")
    cu_seqlens[1:] = torch.cumsum(actual_lens, dim=0)
    nt = sum((L + 63) // 64 for L in lens)
    chunk_state = (
        torch.empty((nt, nv, dv, dk), dtype=torch.bfloat16, device="npu")
        if with_chunk_state
        else None
    )
    scale = dk**-0.5

    out_nat, final_nat = gdn_chunk_gated_delta_rule(
        q,
        k,
        v,
        beta=beta,
        initial_state=init_state,
        actual_seq_lengths=actual_lens,
        cu_seqlens=cu_seqlens,
        scale=scale,
        chunk_state=chunk_state,
        g=g,
        use_qk_l2norm_in_kernel=do_l2norm,
    )
    _sync()
    out_ref, final_ref, cs_ref = _ref_seq_gdn(
        q, k, v, g, beta, init_state, cu_seqlens, scale, do_l2norm=do_l2norm
    )
    # BF16 Cube WY-chunked math matches exact FP64 recurrence closely.
    torch.testing.assert_close(out_nat, out_ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(final_nat, final_ref.float(), atol=3e-2, rtol=3e-2)
    if with_chunk_state:
        torch.testing.assert_close(
            chunk_state, cs_ref.to(torch.bfloat16), atol=3e-2, rtol=3e-2
        )


def test_gdn_mtp_commit_and_conv_rollback():
    from sglang.srt.hardware_backend.npu.qwen4 import (
        gdn_conv_state_rollback,
        gdn_move_intermediate_cache,
    )

    torch.manual_seed(97)
    L, pool, N, W, H, dv, dk = 4, 10, 5, 4, 16, 128, 128
    ssm = torch.randn((L, pool, H, dv, dk), dtype=torch.float32, device="npu")
    inter = torch.randn((L, N, W, H, dv, dk), dtype=torch.float32, device="npu")
    dst = torch.tensor([2, 5, -1, 0, 9], dtype=torch.int64, device="npu")
    src = torch.arange(N, dtype=torch.int64, device="npu")
    steps = torch.tensor([0, 3, 1, -1, 2], dtype=torch.int64, device="npu")

    ssm_ref = ssm.clone()
    for i in range(N):
        d, st = int(dst[i].item()), int(steps[i].item())
        if d >= 0 and st >= 0:
            ssm_ref[:, d].copy_(inter[:, i, st])

    gdn_move_intermediate_cache(ssm, inter, dst, src, steps)
    _sync()
    assert torch.equal(ssm, ssm_ref)

    # Conv rollback: W_ext = (K-1) + (W-1) = 3 + 3 = 6
    C = 4096
    conv = torch.randn((L, pool, 6, C), dtype=torch.bfloat16, device="npu")
    conv_ref = conv.clone()
    for i in range(N):
        d, st = int(dst[i].item()), int(steps[i].item())
        if d >= 0 and st >= 0:
            st_c = min(st, W - 1)
            conv_ref[:, d, -3:, :].copy_(conv[:, d, st_c : st_c + 3, :])

    gdn_conv_state_rollback(conv, dst, steps, W)
    _sync()
    assert torch.equal(conv, conv_ref)


def test_gdn_npu_graph_replay_changed_inputs():
    from sglang.srt.hardware_backend.npu.native_ops import norm as npu_norm
    from sglang.srt.hardware_backend.npu.qwen4 import (
        gdn_causal_conv1d,
        gdn_fused_decode,
        gdn_recurrent_gated_delta_rule,
    )
    from sglang.srt.hardware_backend.npu.qwen4.gdn import gdn_split_qkvzba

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

    # Warmup JIT before graph capture
    def step_fn():
        qkv, z, b, a = gdn_split_qkvzba(qkvz, ba, nk, nv, dk, dv)
        qkv_c = gdn_causal_conv1d(
            qkv, w_conv, conv_states=conv_st, cache_indices=idx, run_mode=1
        )
        q, k, v = torch.split(qkv_c, [nk * dk, nk * dk, nv * dv], dim=-1)
        o = gdn_fused_decode(
            q=q.view(1, bs, nk, dk),
            k=k.view(1, bs, nk, dk),
            v=v.view(1, bs, nv, dv),
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state_source=ssm_st,
            initial_state_indices=idx,
            use_qk_l2norm_in_kernel=True,
        )
        y, _, _ = npu_norm.layer_norm_fwd(
            o.reshape(-1, dv),
            norm_w,
            None,
            1e-6,
            z=z.reshape(-1, dv),
            is_rms_norm=True,
            activation="sigmoid",
        )
        return y

    conv_backup = conv_st.clone()
    ssm_backup = ssm_st.clone()
    _ = step_fn()
    _sync()

    # Capture graph on non-default stream
    conv_st.copy_(conv_backup)
    ssm_st.copy_(ssm_backup)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out_graph = step_fn()
    _sync()

    # Replay with completely new inputs!
    qkvz.copy_(torch.randn_like(qkvz))
    ba.copy_(torch.randn_like(ba))
    conv_init = torch.randn_like(conv_st)
    ssm_init = torch.randn_like(ssm_st) * 0.2
    conv_st.copy_(conv_init)
    ssm_st.copy_(ssm_init)
    g.replay()
    _sync()
    graph_y = out_graph.clone()
    graph_conv = conv_st.clone()
    graph_ssm = ssm_st.clone()

    # Compare against eager execution on identical inputs
    conv_st.copy_(conv_init)
    ssm_st.copy_(ssm_init)
    eager_y = step_fn()
    _sync()

    assert torch.equal(graph_y, eager_y)
    assert torch.equal(graph_conv, conv_st)
    assert torch.equal(graph_ssm, ssm_st)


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

    # 1D text positions
    pos_1d = torch.arange(16, dtype=torch.int64, device="npu")
    q = torch.randn((16, 8 * head_dim), dtype=torch.bfloat16, device="npu")
    k = torch.randn((16, 1 * head_dim), dtype=torch.bfloat16, device="npu")
    q_npu, k_npu = rope.forward_npu(pos_1d, q.clone(), k.clone())
    q_nat, k_nat = rope.forward_native(pos_1d, q.clone(), k.clone())
    _sync()
    assert torch.equal(q_npu, q_nat)
    assert torch.equal(k_npu, k_nat)

    # 2D multimodal positions [3, T]
    pos_2d = torch.stack(
        [
            torch.arange(16, dtype=torch.int64, device="npu"),
            torch.arange(16, dtype=torch.int64, device="npu") * 2,
            torch.arange(16, dtype=torch.int64, device="npu") + 5,
        ],
        dim=0,
    )
    q_npu2, k_npu2 = rope.forward_npu(pos_2d, q.clone(), k.clone())
    q_nat2, k_nat2 = rope.forward_native(pos_2d, q.clone(), k.clone())
    _sync()
    assert torch.equal(q_npu2, q_nat2)
    assert torch.equal(k_npu2, k_nat2)
