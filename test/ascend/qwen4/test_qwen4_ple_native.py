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


def _ref_decode_fused(
    x, w, state, state_indices, d, residual=None, track_indices=None, apply_silu=True
):
    x_c = x.cpu().double()
    w_c = w.cpu().to(torch.bfloat16).reshape(x.shape[1], 1, -1).double()
    st = state.cpu().clone()
    st_f = st.double()
    idx = state_indices.cpu().long()
    B, C = x.shape
    L = st.shape[2]
    sel = st_f.index_select(0, idx)
    ci = torch.cat([sel, x_c.unsqueeze(-1)], dim=-1)
    co = F.conv1d(ci, w_c, dilation=d, groups=C).squeeze(-1)
    if apply_silu:
        co = F.silu(co)
    if residual is not None:
        co = co + residual.cpu().double()
    out = co.to(torch.bfloat16)

    new_st = torch.cat([st.index_select(0, idx)[:, :, 1:], x.cpu().to(st.dtype).unsqueeze(-1)], dim=-1) if L > 0 else st.index_select(0, idx)
    for b in range(B):
        s = int(idx[b])
        if s > 0:
            st[s] = new_st[b]
    if track_indices is not None:
        tr = track_indices.cpu().long()
        for b in range(B):
            t = int(tr[b])
            if t > 0:
                st[t] = new_st[b]
    return out, st


@pytest.mark.parametrize(
    "B,C,has_res,has_track,state_dtype,idx_dtype",
    [
        (0, 10240, True, False, torch.bfloat16, torch.int64),
        (1, 10240, True, True, torch.bfloat16, torch.int64),
        (128, 10240, True, False, torch.bfloat16, torch.int64),
        (16, 10240, True, True, torch.bfloat16, torch.int32),
        (7, 130, True, True, torch.bfloat16, torch.int64),
        (5, 130, False, False, torch.float32, torch.int64),
    ],
)
def test_qwen4_ple_short_conv_decode_fused(
    B, C, has_res, has_track, state_dtype, idx_dtype
):
    from sglang.srt.hardware_backend.npu.qwen4.ple import ple_short_conv_decode_fused

    torch.manual_seed(101 + B + C)
    K, d, L = 4, 3, 9
    pool = max(2 * B + 4, 8)
    state = torch.randn((pool, C, L), dtype=state_dtype, device="npu")
    # Put non-zero sentinel in slot 0 to verify slot 0 is NEVER overwritten.
    state[0].fill_(3.25)
    slot0_before = state[0].cpu().clone()

    x = torch.randn((B, C), dtype=torch.bfloat16, device="npu")
    res = torch.randn((B, C), dtype=torch.bfloat16, device="npu") if has_res else None
    w = torch.randn((C, 1, K), dtype=torch.bfloat16, device="npu") * 0.2

    idx_list = [0 if (i % 5 == 0 and B > 1) else (i + 1) for i in range(B)]
    state_idx = torch.tensor(idx_list, dtype=idx_dtype, device="npu")
    if has_track:
        tr_list = [0 if (i % 3 == 0) else (B + 2 + i) for i in range(B)]
        track_idx = torch.tensor(tr_list, dtype=idx_dtype, device="npu")
    else:
        track_idx = None

    exp_out, exp_state = _ref_decode_fused(
        x, w, state, state_idx, d, residual=res, track_indices=track_idx, apply_silu=True
    )
    actual = ple_short_conv_decode_fused(
        x,
        w,
        state,
        state_idx,
        d,
        residual=res,
        track_indices=track_idx,
        apply_silu=True,
    )
    torch.npu.synchronize()

    torch.testing.assert_close(actual.cpu(), exp_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state[0].cpu(), slot0_before, atol=0.0, rtol=0.0)
    torch.testing.assert_close(state.cpu(), exp_state, atol=1e-2, rtol=1e-2)


def _ref_verify_fused(
    x, res, w, state, state_indices, valid, W, d, inter=None, inter_idx=None
):
    B = state_indices.numel()
    C = x.shape[1]
    L = state.shape[2]
    x_c = x.cpu().double().reshape(B, W, C)
    res_c = res.cpu().double().reshape(B, W, C)
    w_c = w.cpu().to(torch.bfloat16).reshape(C, 1, -1).double()
    idx = state_indices.cpu().long()
    st_f = state.cpu().index_select(0, idx).double()
    ci = torch.cat([st_f, x_c.transpose(1, 2)], dim=-1)  # [B, C, L + W]
    co = F.conv1d(ci, w_c, dilation=d, groups=C).transpose(1, 2)  # [B, W, C]
    out_full = (F.silu(co) + res_c).reshape(B * W, C)
    v_c = valid.cpu()
    out_exp = torch.where(v_c.unsqueeze(-1), out_full, torch.zeros_like(out_full)).to(
        torch.bfloat16
    )

    inter_exp = None
    if inter is not None:
        inter_exp = inter.cpu().clone()
        ci_st = torch.cat(
            [state.cpu().index_select(0, idx).to(inter.dtype), x.cpu().to(inter.dtype).reshape(B, W, C).transpose(1, 2)],
            dim=-1,
        )
        if L > 0:
            wins = ci_st.unfold(2, L, 1)[:, :, 1 : W + 1].permute(0, 2, 1, 3).contiguous()
        else:
            wins = torch.empty((B, W, C, 0), dtype=inter.dtype)
        vs = v_c.reshape(B, W, 1, 1)
        wins = torch.where(vs, wins, torch.zeros_like(wins))
        if inter_idx is None:
            inter_exp[:B, :W] = wins
        else:
            iidx = inter_idx.cpu().long()
            for b in range(B):
                inter_exp[int(iidx[b]), :W] = wins[b]
    return out_exp, inter_exp


@pytest.mark.parametrize(
    "B,W,C,has_inter,has_inter_idx,state_dtype,inter_dtype",
    [
        (0, 4, 10240, True, False, torch.bfloat16, torch.bfloat16),
        (1, 4, 10240, True, False, torch.bfloat16, torch.bfloat16),
        (128, 4, 10240, True, True, torch.bfloat16, torch.bfloat16),
        (4, 4, 10240, False, False, torch.bfloat16, torch.bfloat16),
        (3, 10, 130, True, True, torch.bfloat16, torch.bfloat16),  # W > 8 multi-chunk + tail C
        (3, 4, 130, True, False, torch.float32, torch.bfloat16),
        (3, 4, 130, True, True, torch.bfloat16, torch.float32),
    ],
)
def test_qwen4_ple_short_conv_verify_fused(
    B, W, C, has_inter, has_inter_idx, state_dtype, inter_dtype
):
    from sglang.kernels.ops.mamba.qwen4_short_conv import fused_qwen4_verify_conv

    torch.manual_seed(202 + B + W + C)
    K, d, L = 4, 3, 9
    pool = max(B + 4, 8)
    state = torch.randn((pool, C, L), dtype=state_dtype, device="npu")
    x = torch.randn((B * W, C), dtype=torch.bfloat16, device="npu")
    res = torch.randn((B * W, C), dtype=torch.bfloat16, device="npu")
    w = torch.randn((C, 1, K), dtype=torch.bfloat16, device="npu") * 0.2
    state_idx = torch.arange(1, B + 1, dtype=torch.int64, device="npu")
    valid = (torch.rand((B * W,), device="npu") > 0.25) if B > 0 else torch.empty((0,), dtype=torch.bool, device="npu")
    if B > 0:
        valid[0] = True
        if B * W > 1:
            valid[-1] = False

    inter = None
    inter_idx = None
    if has_inter:
        max_w = W + 2  # test strided MaxW > W
        inter = torch.full((pool, max_w, C, L), 1.5, dtype=inter_dtype, device="npu")
        if has_inter_idx:
            inter_idx = torch.arange(1, B + 1, dtype=torch.int32, device="npu")

    exp_out, exp_inter = _ref_verify_fused(
        x, res, w, state, state_idx, valid, W, d, inter=inter, inter_idx=inter_idx
    )
    actual = fused_qwen4_verify_conv(
        x,
        res,
        w,
        state,
        state_idx,
        valid,
        W,
        d,
        inter,
        intermediate_state_indices=inter_idx,
    )
    torch.npu.synchronize()

    torch.testing.assert_close(actual.cpu(), exp_out, atol=2e-2, rtol=2e-2)
    if inter is not None:
        torch.testing.assert_close(inter.cpu(), exp_inter, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("B,C,dtype", [(1, 10240, torch.bfloat16), (32, 10240, torch.bfloat16), (5, 130, torch.float16)])
def test_qwen4_ple_short_conv_state_native(B, C, dtype):
    from sglang.kernels.ops.mamba.qwen4_short_conv import fused_qwen4_short_conv_state

    torch.manual_seed(303 + B + C)
    L = 9
    state = torch.randn((B + 4, C, L), dtype=dtype, device="npu")
    state[0].fill_(2.5)
    slot0_before = state[0].cpu().clone()
    x = torch.randn((B, C), dtype=dtype, device="npu")
    idx = torch.tensor([0 if i % 4 == 0 and B > 1 else (i + 1) for i in range(B)], dtype=torch.int64, device="npu")

    exp_ci = torch.cat([state.cpu().index_select(0, idx.cpu()), x.cpu().unsqueeze(-1)], dim=-1)
    exp_st = state.cpu().clone()
    for b in range(B):
        s = int(idx[b])
        if s > 0:
            exp_st[s] = exp_ci[b, :, 1:]

    ci = fused_qwen4_short_conv_state(state, idx, x)
    torch.npu.synchronize()

    torch.testing.assert_close(ci.cpu(), exp_ci, atol=0.0, rtol=0.0)
    torch.testing.assert_close(state[0].cpu(), slot0_before, atol=0.0, rtol=0.0)
    torch.testing.assert_close(state.cpu(), exp_st, atol=0.0, rtol=0.0)


@pytest.mark.parametrize(
    "lens,C,has_track,has_res,apply_silu,state_dtype",
    [
        ([0, 1, 5, 9, 25], 10240, True, False, False, torch.bfloat16),
        ([12, 3, 19], 10240, True, True, True, torch.bfloat16),
        ([1, 17, 8], 130, True, True, True, torch.float32),
        ([64], 10240, False, False, False, torch.bfloat16),
    ],
)
def test_qwen4_ple_short_conv_varlen_fused(
    lens, C, has_track, has_res, apply_silu, state_dtype
):
    from sglang.kernels.ops.mamba.qwen4_short_conv import fused_qwen4_varlen_conv
    from sglang.srt.hardware_backend.npu.qwen4.ple import ple_short_conv_varlen_fused

    torch.manual_seed(404 + sum(lens) + C)
    K, d, L = 4, 3, 9
    R = len(lens)
    M = sum(lens)
    qsl_list = [0]
    for ln in lens:
        qsl_list.append(qsl_list[-1] + ln)
    qsl = torch.tensor(qsl_list, dtype=torch.int64, device="npu")
    req_idx = torch.cat([torch.full((ln,), r, dtype=torch.int64) for r, ln in enumerate(lens)]).to("npu")
    tok_off = torch.cat([torch.arange(ln, dtype=torch.int64) for ln in lens]).to("npu")

    pool = 2 * R + 4
    state = torch.randn((pool, C, L), dtype=state_dtype, device="npu")
    state[0].fill_(4.5)
    slot0_before = state[0].cpu().clone()
    x = torch.randn((M, C), dtype=torch.bfloat16, device="npu")
    res = torch.randn((M, C), dtype=torch.bfloat16, device="npu") if has_res else None
    valid = (torch.rand((M,), device="npu") > 0.2) if has_res else None
    w = torch.randn((C, 1, K), dtype=torch.bfloat16, device="npu") * 0.2

    st_idx_list = [0 if (r == 0 and R > 1) else (r + 1) for r in range(R)]
    state_idx = torch.tensor(st_idx_list, dtype=torch.int64, device="npu")
    track_idx = None
    track_off = None
    if has_track:
        tr_idx_list = [0 if (r == 1 and R > 2) else (R + 2 + r) for r in range(R)]
        tr_off_list = [0 if ln == 0 else (ln // 2 if r % 2 == 0 else ln) for r, ln in enumerate(lens)]
        track_idx = torch.tensor(tr_idx_list, dtype=torch.int64, device="npu")
        track_off = torch.tensor(tr_off_list, dtype=torch.int64, device="npu")

    # CPU reference
    exp_out = torch.zeros((M, C), dtype=torch.bfloat16)
    exp_state = state.cpu().clone()
    w_c = w.cpu().to(torch.bfloat16).reshape(C, 1, K).double()
    for r, ln in enumerate(lens):
        if ln == 0:
            continue
        s0, s1 = qsl_list[r], qsl_list[r + 1]
        slot = st_idx_list[r]
        st_r = state.cpu()[slot].double()  # [C, L]
        xr = x.cpu()[s0:s1].double()  # [ln, C]
        ci = torch.cat([st_r, xr.transpose(0, 1)], dim=-1).unsqueeze(0)  # [1, C, L + ln]
        co = F.conv1d(ci, w_c, dilation=d, groups=C).squeeze(0).transpose(0, 1)  # [ln, C]
        if apply_silu:
            co = F.silu(co)
        if res is not None:
            co = co + res.cpu()[s0:s1].double()
        if valid is not None:
            co = torch.where(valid.cpu()[s0:s1].unsqueeze(-1), co, torch.zeros_like(co))
        exp_out[s0:s1] = co.to(torch.bfloat16)
        ci_st = torch.cat([state.cpu()[slot], x.cpu()[s0:s1].to(state_dtype).transpose(0, 1)], dim=-1)
        if slot > 0:
            exp_state[slot] = ci_st[:, ln : ln + L]
        if has_track:
            tslot = int(track_idx[r])
            toff = int(track_off[r])
            if tslot > 0:
                exp_state[tslot] = ci_st[:, toff : toff + L]

    if not has_res and not apply_silu:
        actual = fused_qwen4_varlen_conv(
            x, w, state, state_idx, qsl, req_idx, tok_off, d,
            track_indices=track_idx, track_offsets=track_off,
        )
    else:
        actual = ple_short_conv_varlen_fused(
            x, w, state, state_idx, qsl, d,
            residual=res, valid_tokens=valid, track_indices=track_idx,
            track_offsets=track_off, apply_silu=apply_silu,
        )
    torch.npu.synchronize()

    torch.testing.assert_close(actual.cpu(), exp_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state[0].cpu(), slot0_before, atol=0.0, rtol=0.0)
    torch.testing.assert_close(state.cpu(), exp_state, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("M,HC,D", [(0, 4, 2560), (1, 4, 2560), (128, 4, 2560), (5, 4, 250)])
def test_qwen4_ple_gate_reduce_and_value(M, HC, D):
    from sglang.kernels.ops.elementwise.qwen4_gate import (
        fused_qwen4_gate_reduce,
        fused_qwen4_gate_value,
    )

    torch.manual_seed(505 + M + D)
    k = torch.randn((M, HC, D), dtype=torch.bfloat16, device="npu")
    q = torch.randn((M, HC, D), dtype=torch.bfloat16, device="npu")
    v = torch.randn((M, D), dtype=torch.bfloat16, device="npu")
    if M > 0:
        # Exercise exact zero gate edge case
        k[0, 0].zero_()

    # Reference gate_reduce
    kf, qf, vf = k.cpu().double(), q.cpu().double(), v.cpu().double()
    g_ref = (kf * qf).sum(dim=-1, keepdim=True) / (D**0.5)
    act_ref = torch.sigmoid(g_ref.abs().clamp_min(1e-6).sqrt() * g_ref.sign())
    exp_reduce = (act_ref * vf.unsqueeze(-2)).to(torch.bfloat16)

    actual_reduce = fused_qwen4_gate_reduce(k, q, v)
    torch.npu.synchronize()
    torch.testing.assert_close(actual_reduce.cpu(), exp_reduce, atol=2e-2, rtol=2e-2)

    # Test gate_value
    gate_in = g_ref.to(torch.bfloat16).to("npu")
    gf = gate_in.cpu().double()
    act_v = torch.sigmoid(gf.abs().clamp_min(1e-6).sqrt() * gf.sign())
    exp_val = (act_v * vf.unsqueeze(-2)).to(torch.bfloat16)

    actual_val = fused_qwen4_gate_value(gate_in, v)
    torch.npu.synchronize()
    torch.testing.assert_close(actual_val.cpu(), exp_val, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("round_sigmoid", [False, True])
@pytest.mark.parametrize(
    "mode",
    ["flat", "2d_strided", "3d_uniform", "3d_nonuniform", "3d_unaligned"],
)
def test_qwen4_fused_sigmoid_mul(dtype, inplace, round_sigmoid, mode):
    from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul

    torch.manual_seed(606 + hash(mode) % 97)
    if mode == "flat":
        M, H = 65, 2048
        attn = torch.randn((M, H), dtype=dtype, device="npu")
        gate = torch.randn((M, H), dtype=dtype, device="npu")
    elif mode == "2d_strided":
        M, H = 37, 2048
        attn = torch.randn((M, H), dtype=dtype, device="npu")
        big = torch.randn((M, H * 2), dtype=dtype, device="npu")
        gate = big[:, H:]
    elif mode == "3d_uniform":
        M, NH, HD = 128, 16, 128
        attn = torch.randn((M, NH * HD), dtype=dtype, device="npu")
        qg = torch.randn((M, NH, HD * 2), dtype=dtype, device="npu")
        gate = qg[:, :, HD:]
    elif mode == "3d_nonuniform":
        M, NH, HD = 19, 16, 128
        attn = torch.randn((M, NH * HD), dtype=dtype, device="npu")
        qg = torch.randn((M, NH + 4, HD * 2), dtype=dtype, device="npu")
        gate = qg[:, :NH, HD:]
    else:
        M, NH, HD = 11, 6, 13
        attn = torch.randn((M, NH * HD), dtype=dtype, device="npu")
        qg = torch.randn((M, NH, HD * 2), dtype=dtype, device="npu")
        gate = qg[:, :, HD:]

    g_ref = gate.cpu().reshape(attn.shape).float()
    sig = torch.sigmoid(g_ref)
    if round_sigmoid:
        sig = sig.to(dtype).float()
    expected = (attn.cpu().float() * sig).to(dtype)

    out = fused_sigmoid_mul(attn, gate, inplace=inplace, round_sigmoid=round_sigmoid)
    torch.npu.synchronize()
    if inplace:
        assert out.data_ptr() == attn.data_ptr()
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out.cpu(), expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("g_dtype", [torch.bfloat16, torch.float32])
def test_qwen4_sigmoid_gate_mul_broadcast(x_dtype, g_dtype):
    from sglang.kernels.ops.elementwise.elementwise import sigmoid_gate_mul_broadcast

    torch.manual_seed(707)
    x = torch.randn((67, 2560), dtype=x_dtype, device="npu")
    g = torch.randn((67, 1), dtype=g_dtype, device="npu")
    expected = (x.cpu().float() * torch.sigmoid(g.cpu().float())).to(x_dtype)

    actual = sigmoid_gate_mul_broadcast(x, g)
    torch.npu.synchronize()
    tol = 2e-2 if x_dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(actual.cpu(), expected, atol=tol, rtol=tol)


def test_qwen4_ple_fused_ops_npu_graph_and_zero_triton(monkeypatch):
    import triton.runtime.jit as triton_jit
    from sglang.kernels.ops.elementwise.elementwise import (
        fused_sigmoid_mul,
        sigmoid_gate_mul_broadcast,
    )
    from sglang.kernels.ops.elementwise.qwen4_gate import (
        fused_qwen4_gate_reduce,
        fused_qwen4_gate_value,
    )
    from sglang.kernels.ops.mamba.qwen4_short_conv import (
        fused_qwen4_short_conv_state,
        fused_qwen4_varlen_conv,
        fused_qwen4_verify_conv,
    )
    from sglang.srt.hardware_backend.npu.qwen4.ple import ple_short_conv_decode_fused

    def _forbid_triton(*args, **kwargs):
        raise AssertionError("Triton kernel must NEVER launch on NPU!")

    monkeypatch.setattr(triton_jit.JITFunction, "__getitem__", _forbid_triton)

    torch.manual_seed(808)
    B, W, C, K, d, L = 8, 4, 10240, 4, 3, 9
    HC, D = 4, 2560
    pool = 32

    # Prepare tensors
    x_dec = torch.randn((B, C), dtype=torch.bfloat16, device="npu")
    res_dec = torch.randn((B, C), dtype=torch.bfloat16, device="npu")
    w = torch.randn((C, 1, K), dtype=torch.bfloat16, device="npu") * 0.2
    st_dec = torch.randn((pool, C, L), dtype=torch.bfloat16, device="npu")
    st_dec[0].fill_(7.0)
    idx_dec = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int64, device="npu")
    tr_dec = torch.tensor([0, 9, 0, 10, 11, 0, 12, 13], dtype=torch.int64, device="npu")

    x_ver = torch.randn((B * W, C), dtype=torch.bfloat16, device="npu")
    res_ver = torch.randn((B * W, C), dtype=torch.bfloat16, device="npu")
    st_ver = torch.randn((pool, C, L), dtype=torch.bfloat16, device="npu")
    idx_ver = torch.arange(1, B + 1, dtype=torch.int64, device="npu")
    valid_ver = torch.ones((B * W,), dtype=torch.bool, device="npu")
    inter_ver = torch.zeros((pool, W, C, L), dtype=torch.bfloat16, device="npu")
    inter_idx = torch.arange(1, B + 1, dtype=torch.int32, device="npu")

    k_g = torch.randn((B, HC, D), dtype=torch.bfloat16, device="npu")
    q_g = torch.randn((B, HC, D), dtype=torch.bfloat16, device="npu")
    v_g = torch.randn((B, D), dtype=torch.bfloat16, device="npu")
    g_s = torch.randn((B, HC, 1), dtype=torch.bfloat16, device="npu")

    attn_sm = torch.randn((B * W, 2048), dtype=torch.bfloat16, device="npu")
    qg_sm = torch.randn((B * W, 16, 256), dtype=torch.bfloat16, device="npu")
    gate_sm = qg_sm[:, :, 128:]
    x_bc = torch.randn((B, D), dtype=torch.bfloat16, device="npu")
    g_bc = torch.randn((B, 1), dtype=torch.bfloat16, device="npu")

    # Also verify standalone state + varlen dispatch never touch Triton
    _ = fused_qwen4_short_conv_state(st_ver.clone(), idx_ver, x_dec)
    qsl = torch.tensor([0, 2, 4, 6, 8, 12, 16, 24, 32], dtype=torch.int64, device="npu")
    pos = torch.arange(32, dtype=torch.int64, device="npu")
    r_i = torch.searchsorted(qsl, pos, right=True) - 1
    t_o = pos - qsl.index_select(0, r_i)
    _ = fused_qwen4_varlen_conv(x_ver, w, st_ver.clone(), idx_ver, qsl, r_i, t_o, d)

    # Warmup JIT before graph capture
    _ = ple_short_conv_decode_fused(x_dec, w, st_dec.clone(), idx_dec, d, residual=res_dec, track_indices=tr_dec)
    _ = fused_qwen4_verify_conv(x_ver, res_ver, w, st_ver, idx_ver, valid_ver, W, d, inter_ver, intermediate_state_indices=inter_idx)
    _ = fused_qwen4_gate_reduce(k_g, q_g, v_g)
    _ = fused_qwen4_gate_value(g_s, v_g)
    _ = fused_sigmoid_mul(attn_sm.clone(), gate_sm, inplace=True)
    _ = sigmoid_gate_mul_broadcast(x_bc, g_bc)
    torch.npu.synchronize()

    # Capture all ops in ONE NPU Graph and replay with mutated inputs/masks/indices
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_dec = ple_short_conv_decode_fused(
            x_dec, w, st_dec, idx_dec, d, residual=res_dec, track_indices=tr_dec
        )
        out_ver = fused_qwen4_verify_conv(
            x_ver, res_ver, w, st_ver, idx_ver, valid_ver, W, d, inter_ver,
            intermediate_state_indices=inter_idx,
        )
        out_gr = fused_qwen4_gate_reduce(k_g, q_g, v_g)
        out_gv = fused_qwen4_gate_value(g_s, v_g)
        out_sm = fused_sigmoid_mul(attn_sm, gate_sm, inplace=False)
        out_bc = sigmoid_gate_mul_broadcast(x_bc, g_bc)

    for step in range(3):
        x_dec.normal_()
        res_dec.normal_()
        st_dec_snap = st_dec.clone()
        x_ver.normal_()
        res_ver.normal_()
        valid_ver.copy_(torch.rand((B * W,), device="npu") > 0.3)
        k_g.normal_()
        q_g.normal_()
        v_g.normal_()
        g_s.normal_()
        attn_sm.normal_()
        qg_sm.normal_()
        x_bc.normal_()
        g_bc.normal_()

        exp_dec, exp_st = _ref_decode_fused(
            x_dec, w, st_dec_snap, idx_dec, d, residual=res_dec, track_indices=tr_dec
        )
        exp_ver, exp_inter = _ref_verify_fused(
            x_ver, res_ver, w, st_ver, idx_ver, valid_ver, W, d,
            inter=inter_ver, inter_idx=inter_idx,
        )
        exp_sm = (attn_sm.cpu().float() * torch.sigmoid(gate_sm.cpu().reshape(attn_sm.shape).float())).to(torch.bfloat16)
        exp_bc = (x_bc.cpu().float() * torch.sigmoid(g_bc.cpu().float())).to(torch.bfloat16)

        graph.replay()
        torch.npu.synchronize()

        torch.testing.assert_close(out_dec.cpu(), exp_dec, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(st_dec.cpu(), exp_st, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(st_dec[0].cpu(), torch.full((C, L), 7.0, dtype=torch.bfloat16), atol=0.0, rtol=0.0)
        torch.testing.assert_close(out_ver.cpu(), exp_ver, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(inter_ver.cpu(), exp_inter, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(out_sm.cpu(), exp_sm, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(out_bc.cpu(), exp_bc, atol=2e-2, rtol=2e-2)
        # Also verify gate_reduce & gate_value outputs changed and match reference
        g_ref = (k_g.cpu().double() * q_g.cpu().double()).sum(dim=-1, keepdim=True) / (D**0.5)
        exp_gr = (torch.sigmoid(g_ref.abs().clamp_min(1e-6).sqrt() * g_ref.sign()) * v_g.cpu().double().unsqueeze(-2)).to(torch.bfloat16)
        gf = g_s.cpu().double()
        exp_gv = (torch.sigmoid(gf.abs().clamp_min(1e-6).sqrt() * gf.sign()) * v_g.cpu().double().unsqueeze(-2)).to(torch.bfloat16)
        torch.testing.assert_close(out_gr.cpu(), exp_gr, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(out_gv.cpu(), exp_gv, atol=2e-2, rtol=2e-2)

