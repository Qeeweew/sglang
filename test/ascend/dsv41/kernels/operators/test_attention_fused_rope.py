"""Verify fused Q-RoPE, O-RoPE, weightless Q-Norm, and Small-M Split-KV=2 attention."""

from __future__ import annotations

import argparse
import os
import sys


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--physical",
        type=int,
        default=None,
        help="Optional physical NPU id to bind via ASCEND_RT_VISIBLE_DEVICES.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.physical is not None:
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.physical)
        os.environ["ASCEND_DEVICE_ID"] = "0"
    os.environ.setdefault("TASK_QUEUE_ENABLE", "0")

    import torch
    import torch_npu  # noqa: F401
    from sglang.srt.hardware_backend.npu.dsv41.attention.projections import (
        position_operator,
    )
    from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.attention import (
        DraftAttention,
        SparseAttention,
        WindowAttention,
    )

    torch.manual_seed(42)
    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    pos_op = position_operator(dev)

    def ref_rope_tail(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        y = x.clone()
        tail = y[..., 448:].contiguous()
        y[..., 448:] = pos_op.rope(tail, cos, -sin if inverse else sin)
        return y

    def ref_q_norm(q: torch.Tensor, eps: float) -> torch.Tensor:
        qf = q.float()
        rstd = torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (qf * rstd).to(q.dtype)

    def run_eager_case(
        mode: str,
        tokens: int,
        heads: int,
        apply_q_rope: bool,
        apply_o_rope: bool,
        apply_q_norm: bool,
        pattern: str = "valid",
        selected_rows: int = 512,
        batch_split: list[int] | None = None,
    ) -> None:
        width = 512
        page_rows = 64
        num_pages = 32
        kv = torch.randn(num_pages, page_rows, 1, width, device=dev, dtype=torch.bfloat16) * 0.5
        q = torch.randn(tokens, heads, width, device=dev, dtype=torch.bfloat16) * 0.5
        sinks = torch.randn(heads, device=dev, dtype=torch.float32) * 0.5
        angles = torch.randn(tokens, 32, device=dev, dtype=torch.float32)
        cos = torch.cos(angles).contiguous()
        sin = torch.sin(angles).contiguous()
        q_norm_eps = 1e-6 if apply_q_norm else 0.0

        splits = [tokens] if batch_split is None else batch_split
        batch = len(splits)
        cu = torch.tensor([0] + list(torch.tensor(splits).cumsum(0).tolist()), device=dev, dtype=torch.int32)
        pages_per_req = num_pages // batch
        table = torch.zeros(batch, pages_per_req, device=dev, dtype=torch.int32)
        for b in range(batch):
            table[b] = torch.arange(b * pages_per_req, (b + 1) * pages_per_req, device=dev, dtype=torch.int32)
        lengths = torch.tensor([min(pages_per_req * page_rows, 512 + ql) for ql in splits], device=dev, dtype=torch.int32)
        window_lengths = torch.full((tokens, 1), 128, device=dev, dtype=torch.int32)

        if mode == "window":
            op = WindowAttention(heads=heads, window_rows=128)
            def invoke(qin: torch.Tensor, fused: bool) -> torch.Tensor:
                return op(
                    qin, kv, table, cu, lengths, sinks, window_lengths,
                    rope_cos=cos if (fused and (apply_q_rope or apply_o_rope)) else None,
                    rope_sin=sin if (fused and (apply_q_rope or apply_o_rope)) else None,
                    apply_q_rope=fused and apply_q_rope,
                    apply_o_rope=fused and apply_o_rope,
                    q_norm_eps=q_norm_eps if fused else 0.0,
                )
        elif mode in ("c1", "c2"):
            ratio = 1 if mode == "c1" else 2
            op = SparseAttention(ratio=ratio, window_reuse=False, heads=heads, window_rows=128)
            ckv = torch.randn(num_pages, page_rows // ratio, 1, width, device=dev, dtype=torch.bfloat16) * 0.5
            clengths = (lengths // ratio).to(torch.int32)
            residual = (lengths - clengths * ratio).to(torch.int32)
            max_sel = max(1, int(clengths.min().item()) - 128 // ratio)
            if pattern == "valid":
                indices = torch.randint(0, max_sel, (tokens, 1, selected_rows), device=dev, dtype=torch.int32)
            elif pattern == "second_half_masked":
                indices = torch.randint(0, max_sel, (tokens, 1, selected_rows), device=dev, dtype=torch.int32)
                indices[:, :, selected_rows // 2 :] = -1
            elif pattern == "first_half_masked":
                indices = torch.randint(0, max_sel, (tokens, 1, selected_rows), device=dev, dtype=torch.int32)
                indices[:, :, : selected_rows // 2] = -1
            elif pattern == "all_masked":
                indices = torch.full((tokens, 1, selected_rows), -1, device=dev, dtype=torch.int32)
                window_lengths = torch.zeros_like(window_lengths)
            elif pattern == "scattered_invalid":
                indices = torch.randint(0, max_sel, (tokens, 1, selected_rows), device=dev, dtype=torch.int32)
                indices[:, :, ::17] = -1
                indices[:, :, 3::29] = max_sel + 1000
            else:
                raise ValueError(pattern)

            def invoke(qin: torch.Tensor, fused: bool) -> torch.Tensor:
                return op(
                    qin, kv, ckv, indices, table, table, cu, lengths, clengths, residual, window_lengths, sinks,
                    rope_cos=cos if (fused and (apply_q_rope or apply_o_rope)) else None,
                    rope_sin=sin if (fused and (apply_q_rope or apply_o_rope)) else None,
                    apply_q_rope=fused and apply_q_rope,
                    apply_o_rope=fused and apply_o_rope,
                    q_norm_eps=q_norm_eps if fused else 0.0,
                )
        elif mode == "draft":
            op = DraftAttention(capacity=256, heads=heads, window_rows=128)
            dlengths = torch.full((batch,), 200, device=dev, dtype=torch.int32)
            def invoke(qin: torch.Tensor, fused: bool) -> torch.Tensor:
                return op(
                    qin, kv, table, cu, dlengths, sinks,
                    rope_cos=cos if (fused and (apply_q_rope or apply_o_rope)) else None,
                    rope_sin=sin if (fused and (apply_q_rope or apply_o_rope)) else None,
                    apply_q_rope=fused and apply_q_rope,
                    apply_o_rope=fused and apply_o_rope,
                    q_norm_eps=q_norm_eps if fused else 0.0,
                )
        else:
            raise ValueError(mode)

        q_ref = ref_q_norm(q, q_norm_eps) if apply_q_norm else q
        if apply_q_rope:
            q_ref = ref_rope_tail(q_ref, cos, sin, inverse=False)
        out_ref = invoke(q_ref, fused=False)
        if apply_o_rope:
            out_ref = ref_rope_tail(out_ref, cos, sin, inverse=True)

        out_fused = invoke(q, fused=True)
        torch.npu.synchronize()

        assert torch.isfinite(out_fused).all(), f"Non-finite output for {mode} T={tokens} H={heads} {pattern}"
        max_diff = (out_fused.float() - out_ref.float()).abs().max().item()
        tol = 1e-4 if (not apply_o_rope and not apply_q_norm) else (0.01 if not apply_q_norm else 0.02)
        assert max_diff <= tol, (
            f"Mismatch for {mode} T={tokens} H={heads} qR={apply_q_rope} oR={apply_o_rope} "
            f"qN={apply_q_norm} pat={pattern}: max_diff={max_diff:.6f} > {tol}"
        )

        # Verify split_kv=2 against split_kv=1 (window_reuse=True disables split_kv=2)
        if mode in ("c1", "c2") and tokens <= 10 and not (apply_q_rope or apply_o_rope or apply_q_norm) and batch == 1:
            op_split1 = SparseAttention(ratio=(1 if mode == "c1" else 2), window_reuse=True, heads=heads, window_rows=128)
            out_s1 = op_split1(q, kv, ckv, indices, table, table, cu, lengths, clengths, residual, window_lengths, sinks)
            torch.npu.synchronize()
            sdiff = (out_fused.float() - out_s1.float()).abs().max().item()
            assert sdiff <= 0.01, f"Split-KV=2 vs Split-KV=1 mismatch {mode} T={tokens} H={heads} {pattern}: {sdiff:.6f}"

    eager_cases = [
        ("c1", 1, 64, False, False, False, "valid", 512, None),
        ("c1", 1, 64, True, True, False, "valid", 512, None),
        ("c1", 6, 64, False, False, False, "valid", 512, None),
        ("c1", 6, 64, True, False, False, "valid", 512, None),
        ("c1", 6, 64, True, True, False, "valid", 512, None),
        ("c1", 6, 64, True, True, True, "valid", 512, None),
        ("c1", 6, 64, False, True, False, "valid", 512, None),
        ("c1", 10, 64, True, True, False, "valid", 512, None),
        ("c1", 6, 32, True, True, False, "valid", 512, None),
        ("c1", 6, 16, True, True, True, "valid", 512, None),
        ("c2", 6, 64, False, False, False, "valid", 512, None),
        ("c2", 6, 64, True, True, False, "valid", 512, None),
        ("c2", 10, 32, True, True, True, "valid", 512, None),
        ("c2", 6, 64, True, True, False, "valid", 256, None),
        ("c1", 6, 64, False, False, False, "second_half_masked", 512, None),
        ("c1", 6, 64, True, True, False, "second_half_masked", 512, None),
        ("c1", 6, 64, False, False, False, "first_half_masked", 512, None),
        ("c1", 6, 64, True, True, False, "all_masked", 512, None),
        ("c1", 6, 64, True, True, False, "scattered_invalid", 512, None),
        ("c1", 6, 16, True, True, False, "second_half_masked", 512, None),
        ("c1", 6, 64, True, True, False, "valid", 512, [3, 3]),
        ("c1", 12, 64, True, True, False, "valid", 512, None),
        ("c1", 48, 64, True, True, False, "valid", 512, [24, 24]),
        ("c1", 48, 64, True, True, True, "scattered_invalid", 512, [24, 24]),
        ("c1", 96, 32, True, True, False, "valid", 512, None),
        ("window", 1, 64, True, True, False, "valid", 0, None),
        ("window", 6, 64, True, True, False, "valid", 0, None),
        ("window", 6, 32, True, True, True, "valid", 0, None),
        ("window", 48, 64, True, True, False, "valid", 0, [24, 24]),
        ("draft", 1, 64, True, True, True, "valid", 0, None),
        ("draft", 6, 64, True, True, True, "valid", 0, None),
        ("draft", 48, 32, True, True, True, "valid", 0, [24, 24]),
    ]
    for case in eager_cases:
        run_eager_case(*case)

    graph_cases = [
        ("window", 6, 64, True, True, False, 0),
        ("c1", 6, 64, True, True, False, 512),
        ("c1", 10, 32, True, True, True, 512),
        ("c1", 48, 64, True, True, False, 512),
        ("c2", 6, 64, True, True, False, 512),
        ("draft", 6, 64, True, True, True, 0),
    ]
    for mode, tokens, heads, apply_q_rope, apply_o_rope, apply_q_norm, sel in graph_cases:
        width, ps, npages = 512, 64, 32
        kv = torch.randn(npages, ps, 1, width, device=dev, dtype=torch.bfloat16) * 0.5
        q = torch.randn(tokens, heads, width, device=dev, dtype=torch.bfloat16) * 0.5
        sinks = torch.randn(heads, device=dev, dtype=torch.float32) * 0.5
        ang = torch.randn(tokens, 32, device=dev, dtype=torch.float32)
        cos = torch.cos(ang).contiguous()
        sin = torch.sin(ang).contiguous()
        table = torch.arange(npages, device=dev, dtype=torch.int32).unsqueeze(0)
        cu = torch.tensor([0, tokens], device=dev, dtype=torch.int32)
        lengths = torch.tensor([1024 + tokens], device=dev, dtype=torch.int32)
        wlen = torch.full((tokens, 1), 128, device=dev, dtype=torch.int32)
        out = torch.empty(tokens, heads, width, device=dev, dtype=torch.bfloat16)
        eps = 1e-6 if apply_q_norm else 0.0
        indices = None

        if mode == "window":
            op = WindowAttention(heads=heads, window_rows=128)
            run = op.bind(q, kv, table, cu, lengths, sinks, wlen, out=out, rope_cos=cos, rope_sin=sin,
                          apply_q_rope=apply_q_rope, apply_o_rope=apply_o_rope, q_norm_eps=eps)
            eager_fn = lambda: op(q, kv, table, cu, lengths, sinks, wlen, rope_cos=cos, rope_sin=sin,
                                  apply_q_rope=apply_q_rope, apply_o_rope=apply_o_rope, q_norm_eps=eps)
        elif mode in ("c1", "c2"):
            r = 1 if mode == "c1" else 2
            op = SparseAttention(ratio=r, window_reuse=False, heads=heads, window_rows=128)
            ckv = torch.randn(npages, ps // r, 1, width, device=dev, dtype=torch.bfloat16) * 0.5
            clen = (lengths // r).to(torch.int32)
            res = (lengths - clen * r).to(torch.int32)
            indices = torch.randint(0, (1024 - 128) // r, (tokens, 1, sel), device=dev, dtype=torch.int32)
            run = op.bind(q, kv, ckv, indices, table, table, cu, lengths, clen, res, wlen, sinks, out=out,
                          rope_cos=cos, rope_sin=sin, apply_q_rope=apply_q_rope, apply_o_rope=apply_o_rope,
                          q_norm_eps=eps)
            eager_fn = lambda: op(q, kv, ckv, indices, table, table, cu, lengths, clen, res, wlen, sinks,
                                  rope_cos=cos, rope_sin=sin, apply_q_rope=apply_q_rope, apply_o_rope=apply_o_rope,
                                  q_norm_eps=eps)
        else:
            op = DraftAttention(capacity=256, heads=heads, window_rows=128)
            dlen = torch.tensor([200], device=dev, dtype=torch.int32)
            run = op.bind(q, kv, table, cu, dlen, sinks, out=out, rope_cos=cos, rope_sin=sin,
                          apply_q_rope=apply_q_rope, apply_o_rope=apply_o_rope, q_norm_eps=eps)
            eager_fn = lambda: op(q, kv, table, cu, dlen, sinks, rope_cos=cos, rope_sin=sin,
                                  apply_q_rope=apply_q_rope, apply_o_rope=apply_o_rope, q_norm_eps=eps)

        run()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            run()
        torch.npu.synchronize()

        for rep in range(2):
            q.normal_(0, 0.5)
            kv.normal_(0, 0.5)
            ang.normal_()
            cos.copy_(torch.cos(ang))
            sin.copy_(torch.sin(ang))
            if indices is not None:
                indices.random_(0, 400)
            graph.replay()
            torch.npu.synchronize()
            eager = eager_fn()
            torch.npu.synchronize()
            diff = (out.float() - eager.float()).abs().max().item()
            assert diff == 0.0, f"NPUGraph mismatch {mode} T={tokens} rep={rep}: {diff}"

    print(f"PASS {len(eager_cases)} fused RoPE/Split-KV eager checks and {len(graph_cases)} NPUGraph replays")


if __name__ == "__main__":
    main(sys.argv[1:])
