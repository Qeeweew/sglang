"""Correctness, edge-case, and NPU Graph replay verification for 1C2V MegaGate."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from dsv41.kernels.references.router import reference
from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.router import Router
from sglang.srt.hardware_backend.npu.dsv41.kernels.paths import native_library_path


def _reference_plan(
    x_cpu: torch.Tensor,
    w_cpu: torch.Tensor,
    bias_cpu: torch.Tensor | None,
    *,
    factor: float,
    first: int,
    local_experts: int,
    topk: int,
    valid_mask: torch.Tensor | None = None,
    alt_bias_cpu: torch.Tensor | None = None,
    image_mask_cpu: torch.Tensor | None = None,
):
    m = x_cpu.shape[0]
    e = w_cpu.shape[0]
    if m == 0:
        counts = torch.zeros(local_experts, dtype=torch.int32)
        offsets = torch.zeros(local_experts + 1, dtype=torch.int32)
        order = torch.empty(0, dtype=torch.int32)
        meta = torch.zeros(4 * (local_experts + 1), dtype=torch.int32)
        meta[3] = 1
        return (
            torch.empty((0, topk), dtype=torch.int32),
            torch.empty((0, topk), dtype=torch.float32),
            counts,
            offsets,
            order,
            meta,
        )

    logits = (x_cpu.float() @ w_cpu.float().t()).float()
    exponential = torch.exp(logits.double()).float()
    softplus = torch.log1p(exponential.double()).float()
    softplus = torch.where(logits > 20, logits, softplus)
    score = torch.sqrt(softplus.double()).float()

    if bias_cpu is None:
        rank = score.clone()
    elif alt_bias_cpu is None:
        rank = score + bias_cpu
    else:
        b = torch.where(image_mask_cpu[:, None] != 0, alt_bias_cpu[None, :], bias_cpu[None, :])
        rank = score + b
    rank = torch.where(rank.isnan(), torch.inf, rank)
    global_ids = rank.argsort(dim=-1, descending=True, stable=True)[:, :topk].int()
    weights = score.gather(1, global_ids.long())
    weights = (weights / (weights.sum(-1, keepdim=True) + 1e-20) * factor).float()
    if valid_mask is not None:
        global_ids = torch.where(valid_mask[:, None], global_ids, torch.full_like(global_ids, -1))
        weights = torch.where(valid_mask[:, None], weights, torch.zeros_like(weights))

    in_range = (global_ids >= first) & (global_ids < first + local_experts)
    local_ids = torch.where(in_range, global_ids - first, torch.full_like(global_ids, -1))

    flat = local_ids.reshape(-1)
    counts = torch.zeros(local_experts, dtype=torch.int32)
    order_chunks = []
    for eid in range(local_experts):
        pos = torch.nonzero(flat == eid, as_tuple=False).reshape(-1).int()
        counts[eid] = pos.numel()
        if pos.numel():
            order_chunks.append(pos)
    offsets = torch.zeros(local_experts + 1, dtype=torch.int32)
    offsets[1:] = torch.cumsum(counts, dim=0)
    order = torch.cat(order_chunks) if order_chunks else torch.empty(0, dtype=torch.int32)

    active = int((counts > 0).sum().item())
    total = int(counts.sum().item())
    meta = torch.zeros(4 * (local_experts + 1), dtype=torch.int32)
    meta[0] = active
    meta[1] = total
    meta[2] = 0
    meta[3] = 1
    idx = 1
    for eid in range(local_experts):
        c = int(counts[eid].item())
        if c > 0:
            meta[4 * idx] = eid
            meta[4 * idx + 1] = int(offsets[eid].item())
            meta[4 * idx + 2] = c
            meta[4 * idx + 3] = 0
            idx += 1
    return local_ids, weights, counts, offsets, order, meta


def _check_plan(plan, expected, *, label: str):
    exp_ids, exp_w, exp_counts, exp_offsets, exp_order, exp_meta = expected
    got_ids = plan.ids.cpu()
    got_w = plan.weights.cpu()
    got_counts = plan.counts.cpu()
    got_offsets = plan.offsets.cpu()
    got_order = plan.order.cpu()
    got_meta = plan.metadata.cpu()

    assert torch.equal(got_ids, exp_ids), f"[{label}] local_ids mismatch:\n{got_ids[:4]}\nvs\n{exp_ids[:4]}"
    torch.testing.assert_close(got_w, exp_w, rtol=2e-4, atol=2e-4, msg=f"[{label}] weights mismatch")
    assert torch.equal(got_counts, exp_counts), f"[{label}] counts mismatch: {got_counts} vs {exp_counts}"
    assert torch.equal(got_offsets, exp_offsets), f"[{label}] offsets mismatch: {got_offsets} vs {exp_offsets}"
    total = int(exp_counts.sum().item())
    assert torch.equal(got_order[:total], exp_order), f"[{label}] order mismatch (total={total})"
    active = int(exp_meta[0].item())
    assert torch.equal(got_meta[: 4 * (active + 1)], exp_meta[: 4 * (active + 1)]), (
        f"[{label}] metadata mismatch:\n{got_meta[:4*(active+1)]}\nvs\n{exp_meta[:4*(active+1)]}"
    )


def _make_well_separated(m: int, h: int, e: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    # Scale to realistic BF16 gate magnitudes so top-K order is insensitive to 1e-6 FP32 K-split rounding.
    x = (torch.randn((m, h), generator=g, dtype=torch.float32) * (1.0 / (h ** 0.5))).to(torch.bfloat16)
    w = (torch.randn((e, h), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    bias = torch.randn((e,), generator=g, dtype=torch.float32) * 0.15
    return x, w, bias


def run_eager(op: Router) -> int:
    cases = 0
    geometries = [
        # (m, h, e, topk, first, local_e)
        (0, 5120, 384, 6, 0, 48),
        (1, 5120, 384, 6, 0, 48),
        (6, 5120, 384, 6, 48, 48),
        (17, 5120, 384, 6, 336, 48),
        (48, 5120, 384, 6, 0, 48),
        (48, 5120, 384, 6, 0, 384),
        (64, 5120, 384, 6, 144, 48),
        (65, 5120, 384, 6, 0, 48),
        (192, 5120, 384, 6, 48, 48),
        (384, 5120, 384, 6, 96, 48),
        (768, 5120, 384, 6, 0, 48),
        (768, 5120, 384, 6, 0, 384),
        (1600, 5120, 384, 6, 192, 48),
        (2048, 5120, 384, 6, 0, 48),
        # Draft geometries
        (40, 5120, 128, 3, 0, 16),
        (40, 5120, 128, 3, 112, 16),
        (40, 5120, 128, 3, 0, 128),
        (640, 5120, 128, 3, 32, 16),
        (1600, 5120, 128, 3, 0, 16),
        # Non-256-aligned hidden tail
        (50, 320, 128, 3, 16, 16),
        (200, 320, 384, 6, 48, 48),
    ]
    for idx, (m, h, e, topk, first, le) in enumerate(geometries):
        x_cpu, w_cpu, bias_cpu = _make_well_separated(m, h, e, 1000 + idx)
        x = x_cpu.npu()
        w = w_cpu.npu()
        bias = None if idx % 5 == 0 else bias_cpu.npu()
        factor = 1.5 if e == 384 else 1.0
        plan = op.mega_gate(
            x,
            w,
            bias,
            factor=factor,
            first=first,
            experts=le,
            topk=topk,
        )
        torch.npu.synchronize()
        exp = _reference_plan(
            x_cpu,
            w_cpu,
            None if bias is None else bias_cpu,
            factor=factor,
            first=first,
            local_experts=le,
            topk=topk,
        )
        _check_plan(plan, exp, label=f"eager M={m} H={h} E={e} first={first} le={le}")
        cases += 1

    # Valid rows & alternate_bias + image_mask
    for m, e, topk, le in ((48, 384, 6, 48), (300, 384, 6, 48), (640, 128, 3, 16)):
        x_cpu, w_cpu, bias_cpu = _make_well_separated(m, 5120, e, 2000 + m)
        alt_cpu = torch.randn((e,), generator=torch.Generator().manual_seed(3000 + m)) * 0.2
        img_cpu = (torch.arange(m) % 3 == 0).int()
        for live_n in (0, m // 3, m):
            live = torch.tensor([live_n], dtype=torch.int32, device="npu")
            plan = op.mega_gate(
                x_cpu.npu(),
                w_cpu.npu(),
                bias_cpu.npu(),
                factor=1.5,
                valid_rows=live,
                alternate_bias=alt_cpu.npu(),
                image_mask=img_cpu.npu(),
                first=le,
                experts=le,
                topk=topk,
            )
            torch.npu.synchronize()
            vmask = torch.arange(m) < live_n
            exp = _reference_plan(
                x_cpu,
                w_cpu,
                bias_cpu,
                factor=1.5,
                first=le,
                local_experts=le,
                topk=topk,
                valid_mask=vmask,
                alt_bias_cpu=alt_cpu,
                image_mask_cpu=img_cpu,
            )
            _check_plan(plan, exp, label=f"live={live_n} alt M={m} E={e}")
            cases += 1

    print(f"PASS {cases} eager MegaGate checks", flush=True)
    return cases


def run_dp_graph(op: Router) -> int:
    cases = 0
    configs = [
        # (rows, stride, e, topk, first, le, dp_dtype)
        (48, 6, 384, 6, 0, 48, torch.int32),
        (48, 6, 384, 6, 48, 48, torch.int64),
        (40, 5, 128, 3, 16, 16, torch.int32),
        (768, 96, 384, 6, 0, 48, torch.int32),
        (768, 96, 384, 6, 96, 48, torch.int64),
        (640, 80, 128, 3, 32, 16, torch.int32),
    ]
    for ci, (m, stride, e, topk, first, le, dp_dtype) in enumerate(configs):
        ranks = m // stride
        x_cpu, w_cpu, bias_cpu = _make_well_separated(m, 5120, e, 4000 + ci)
        x = x_cpu.npu()
        w = w_cpu.npu()
        bias = bias_cpu.npu()
        dp_counts = torch.full((ranks,), stride, dtype=dp_dtype, device="npu")
        invoke = op.bind_mega_gate(
            x,
            w,
            bias,
            factor=1.5,
            dp_counts=dp_counts,
            dp_stride=stride,
            first=first,
            experts=le,
            topk=topk,
        )
        plan = invoke()
        torch.npu.synchronize()
        ptrs = [t.data_ptr() for t in (x, w, bias, dp_counts, *plan)]

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            invoke()

        dp_patterns = [
            [stride] * ranks,
            [0] * ranks,
            [i % (stride + 1) for i in range(ranks)],
            [stride if i % 2 == 0 else max(0, stride - 3) for i in range(ranks)],
        ]
        for rep, pat in enumerate(dp_patterns):
            x_new, _, _ = _make_well_separated(m, 5120, e, 5000 + ci * 10 + rep)
            x.copy_(x_new)
            dp_counts.copy_(torch.tensor(pat, dtype=dp_dtype))
            graph.replay()
            torch.npu.synchronize()
            assert ptrs == [t.data_ptr() for t in (x, w, bias, dp_counts, *plan)]
            vmask = torch.cat([torch.arange(stride) < c for c in pat])
            exp = _reference_plan(
                x_new,
                w_cpu,
                bias_cpu,
                factor=1.5,
                first=first,
                local_experts=le,
                topk=topk,
                valid_mask=vmask,
            )
            _check_plan(plan, exp, label=f"graph M={m} E={e} dtype={dp_dtype} rep={rep}")
            cases += 1
        del graph
    print(f"PASS {cases} NPU Graph DP-replay MegaGate checks", flush=True)
    return cases


def run_poisoned_stress(op: Router) -> int:
    # Multi-iteration stress with NaN/0x7f-poisoned workspaces covering K-split
    # reduction (M=1..256), multi-wave/multi-pos (M=257..2048), and E=128/384.
    regimes = [
        (1, 5120, 384, 0, 48, 6),
        (2, 5120, 384, 48, 48, 6),
        (4, 5120, 384, 0, 48, 6),
        (6, 5120, 384, 0, 48, 6),
        (8, 5120, 384, 96, 48, 6),
        (16, 5120, 384, 0, 48, 6),
        (32, 5120, 384, 0, 48, 6),
        (64, 5120, 384, 0, 48, 6),
        (128, 5120, 384, 0, 48, 6),
        (256, 5120, 384, 0, 48, 6),
        (512, 5120, 384, 0, 48, 6),
        (2048, 5120, 384, 0, 48, 6),
        (1, 5120, 128, 0, 32, 4),
        (6, 2048, 384, 0, 48, 6),
    ]
    cases = 0
    for ri, (m, k, e, first, le, topk) in enumerate(regimes):
        x, w, bias = _make_well_separated(m, k, e, 9000 + ri)
        exp = _reference_plan(x, w, bias, factor=1.5, first=first, local_experts=le, topk=topk)
        x_npu, w_npu, bias_npu = x.npu(), w.npu(), bias.npu()
        ws = torch.empty(16 * 1024 * 1024, device="npu", dtype=torch.uint8)
        for rep in range(10):
            ws.fill_(0x7F)
            plan = op.mega_gate(
                x_npu,
                w_npu,
                bias_npu,
                factor=1.5,
                first=first,
                experts=le,
                topk=topk,
                workspace=ws,
            )
            torch.npu.synchronize()
            _check_plan(plan, exp, label=f"stress M={m} K={k} E={e} rep={rep}")
            cases += 1
    print(f"PASS {cases} poisoned-workspace stress MegaGate checks", flush=True)
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library-dir", type=Path, default=None)
    p.add_argument("--physical", type=int, default=None)
    a = p.parse_args()
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if a.physical is not None:
        assert visible == str(a.physical), f"expected NPU {a.physical}, got {visible!r}"
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    op = Router(library_dir=a.library_dir)
    eager = run_eager(op)
    graph = run_dp_graph(op)
    stress = run_poisoned_stress(op)
    print(
        json.dumps(
            {
                "status": "passed",
                "eager": eager,
                "graph": graph,
                "stress": stress,
                "physical": visible,
                "library": str(native_library_path(directory=a.library_dir)),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
