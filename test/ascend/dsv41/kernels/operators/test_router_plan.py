"""Router grouped plan, metadata, runtime geometry, and extreme-logit checks."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from dsv41.kernels.references.router import compare, reference
from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.router import (
    Router,
    RoutingWorkspace,
)
from sglang.srt.hardware_backend.npu.dsv41.kernels.paths import native_library_path


def _guarded(shape, dtype):
    count = 1
    for n in shape:
        count *= n
    storage = torch.full((count + 64,), -1234, dtype=dtype, device="npu")
    return storage[:count].view(shape), storage[count:]


def _buffers(op, m, e):
    k = 6 if e == 384 else 3
    shapes = [
        (m, k),
        (m, k),
        (e,),
        (e + 1,),
        (m * k,),
        (4 * (e + 1),),
        (m, k),
        (min(op.cores, e), (e + 15) // 16 * 16),
    ]
    dtypes = [torch.int32, torch.float32] + [torch.int32] * 6
    pairs = [_guarded(s, d) for s, d in zip(shapes, dtypes)]
    values = [v[0] for v in pairs]
    return {
        "ids_out": values[0],
        "weights_out": values[1],
        "counts_out": values[2],
        "offsets_out": values[3],
        "order_out": values[4],
        "metadata_out": values[5],
        "workspace": RoutingWorkspace(*values[6:]),
    }, [v[1] for v in pairs]


def _check_buckets(result, ids, valid, experts, topk):
    flat = ids.flatten()
    counts = torch.bincount(flat[flat >= 0].long(), minlength=experts).int()
    torch.testing.assert_close(result.counts.cpu(), counts, rtol=0, atol=0)
    offsets = torch.cat(
        (torch.zeros(1, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32))
    )
    torch.testing.assert_close(result.offsets.cpu(), offsets, rtol=0, atol=0)
    perm = torch.argsort(flat, stable=True)
    perm = perm[flat[perm] >= 0].int()
    order = result.order.cpu()
    at = 0
    for expert, n in enumerate(counts.tolist()):
        begin = int(offsets[expert])
        actual = order[begin : begin + n]
        assert torch.equal(actual, perm[at : at + n]), (
            "bucket",
            expert,
            actual,
            perm[at : at + n],
        )
        at += n
    assert at == valid * topk
    active = torch.nonzero(counts, as_tuple=True)[0].int()
    table = result.metadata.cpu().view(-1, 4)
    torch.testing.assert_close(
        table[0],
        torch.tensor([active.numel(), valid * topk, 0, 1], dtype=torch.int32),
        rtol=0,
        atol=0,
    )
    if active.numel():
        expected = torch.stack(
            [active, offsets[active], counts[active], torch.zeros_like(active)],
            dim=1,
        )
        torch.testing.assert_close(
            table[1 : active.numel() + 1], expected, rtol=0, atol=0
        )


def _check_plan(plan, logits, bias, valid, guards, alternate=None, mask=None):
    m, e = logits.shape
    k = 6 if e == 384 else 3
    if alternate is None:
        expected = reference(
            logits.cpu(), None if bias is None else bias.cpu(), live=valid
        )
    else:
        expected_rows = [
            reference(logits[r : r + 1].cpu(), (alternate if mask[r] else bias).cpu())
            for r in range(m)
        ]
        expected = (
            torch.cat([v[0] for v in expected_rows]),
            torch.cat([v[1] for v in expected_rows]),
        )
        expected[0][valid:] = -1
        expected[1][valid:] = 0
    compare(plan.ids, plan.weights, expected)
    _check_buckets(plan, plan.ids.cpu(), valid, e, k)
    assert all(bool((g.cpu() == -1234).all()) for g in guards)


def run_plan(op):
    torch.manual_seed(12571)
    cases = 0
    for e in (384, 128):
        for m in (
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            33,
            127,
            128,
            129,
            255,
            256,
            257,
            8192,
            32768,
        ):
            x = torch.randn(m, e, device="npu") * 3
            b = torch.randn(e, device="npu") * 0.2
            outputs, guards = _buffers(op, m, e)
            for live in sorted({0, m, max(0, m - 1)}):
                valid = torch.tensor([live], dtype=torch.int32, device="npu")
                # Unlaunched per-worker histogram slots are deliberately dirty.
                # Consumers must not include them, including zero-row plans.
                outputs["workspace"].histogram.fill_(12345)
                result = op.route(x, b, valid_rows=valid, **outputs)
                _check_plan(result, x, b, live, guards)
                cases += 1
            print(
                json.dumps(
                    {"phase": "plan", "E": e, "M": m, "cases": cases, "status": "passed"}
                ),
                flush=True,
            )
        for m in (6, 33):
            x = torch.randn(m, e, device="npu")
            b = torch.randn(e, device="npu") * 0.2
            alt = torch.randn_like(b) * 0.2
            mask = torch.randint(0, 2, (m,), dtype=torch.int32, device="npu")
            valid = torch.tensor([m], dtype=torch.int32, device="npu")
            outputs, guards = _buffers(op, m, e)
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                for _ in range(2):
                    op.route(
                        x,
                        b,
                        alternate_bias=alt,
                        image_mask=mask,
                        valid_rows=valid,
                        **outputs,
                    )
            stream.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g, stream=stream):
                result = op.route(
                    x, b, alternate_bias=alt, image_mask=mask, valid_rows=valid, **outputs
                )
            addresses = [v.data_ptr() for v in result]
            for live in (m, 6, 1, 0, max(0, m - 1), m):
                x.normal_()
                b.normal_(0, 0.2)
                alt.normal_(0, 0.2)
                mask.copy_(1 - mask)
                valid.fill_(live)
                outputs["workspace"].histogram.fill_(12345)
                torch.npu.synchronize()
                g.replay()
                torch.npu.synchronize()
                _check_plan(result, x, b, live, guards, alt, mask.cpu().tolist())
                assert [v.data_ptr() for v in result] == addresses
                cases += 1
            del g
        # Finite negative logits retain the stable softplus underflow behavior.
        for value in (-20.0, -90.0, -100.0, 20.0, 100.0):
            x = torch.full((6, e), value, device="npu")
            b = torch.linspace(-0.2, 0.2, e, device="npu")
            outputs, guards = _buffers(op, 6, e)
            result = op.route(x, b, **outputs)
            _check_plan(result, x, b, 6, guards)
            cases += 1
    return cases


def run_runtime(op):
    torch.manual_seed(61423)
    cases = 0
    for experts, topk in (
        (64, 2),
        (128, 64),
        (192, 5),
        (320, 7),
        (384, 64),
        (512, 9),
        (768, 5),
        (1536, 11),
    ):
        for rows in (0, 1, 6, 33, 257):
            x = torch.randn(rows, experts).npu()
            bias = (torch.randn(experts) * 0.1).npu()
            # K=64 exercises the full 256B output with separated ranks;
            # random near-ties can exchange FP32 order under the API contract.
            rank_gap = torch.arange(experts, device="npu", dtype=torch.float32) * 4
            if topk == 64:
                bias.add_(rank_gap)
            live = torch.tensor([rows], dtype=torch.int32, device="npu")
            workspace = op.workspace(x, topk=topk)
            result = op.route(x, bias, topk=topk, valid_rows=live, workspace=workspace)

            def check(valid):
                score = torch.nn.functional.softplus(x.cpu().double()).sqrt()
                expected_ids = (
                    (score + bias.cpu().double()).topk(topk, dim=1).indices.int()
                )
                expected_weights = score.gather(1, expected_ids.long())
                expected_weights = (
                    expected_weights / expected_weights.sum(1, keepdim=True) * 1.5
                )
                expected_ids[valid:] = -1
                expected_weights[valid:] = 0
                torch.testing.assert_close(
                    result.ids.cpu(), expected_ids, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    result.weights.cpu(), expected_weights.float(), rtol=2e-5, atol=2e-6
                )
                _check_buckets(result, expected_ids, valid, experts, topk)

            check(rows)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                result = op.route(
                    x,
                    bias,
                    topk=topk,
                    valid_rows=live,
                    workspace=workspace,
                    ids_out=result.ids,
                    weights_out=result.weights,
                    counts_out=result.counts,
                    offsets_out=result.offsets,
                    order_out=result.order,
                    metadata_out=result.metadata,
                )
            addresses = [v.data_ptr() for v in result]
            for valid in sorted({0, rows // 2, rows}):
                x.normal_()
                bias.normal_(0, 0.1)
                if topk == 64:
                    bias.add_(rank_gap)
                live.fill_(valid)
                graph.replay()
                check(valid)
                assert addresses == [v.data_ptr() for v in result]
                cases += 1
            del graph
            print(f"PASS router rows={rows} experts={experts} topk={topk}", flush=True)
    return cases


def run_extremes(op):
    largest = torch.finfo(torch.float32).max
    cases = 0

    def check_topk(result, source, valid, experts):
        ids, weights = result[0].cpu(), result[1].cpu()
        assert bool(((ids[:valid] >= 0) & (ids[:valid] < experts)).all())
        assert bool((ids[valid:] == -1).all())
        assert bool((weights[valid:] == 0).all())
        sorted_ids = ids[:valid].sort(dim=1).values
        assert bool((sorted_ids[:, 1:] != sorted_ids[:, :-1]).all()), ids
        score = torch.nn.functional.softplus(source.double()).sqrt()
        selected = score[:valid].gather(1, ids[:valid].long())
        expected = selected / (selected.sum(1, keepdim=True) + 1e-20) * 1.5
        torch.testing.assert_close(
            weights[:valid], expected.float(), rtol=2e-5, atol=2e-6
        )
        assert bool(torch.isfinite(weights).all())
        return ids

    for experts, topk in ((64, 2), (192, 5), (384, 6), (768, 11), (1536, 11)):
        for rows in (1, 6, 33):
            x = torch.zeros(rows, experts, device="npu")
            bias = torch.full((experts,), -largest, device="npu")
            alternate = torch.full_like(bias, -largest)
            images = (torch.arange(rows, dtype=torch.int32) % 2).npu()
            live = torch.tensor([rows], dtype=torch.int32, device="npu")
            common = dict(
                topk=topk, valid_rows=live, alternate_bias=alternate, image_mask=images
            )
            workspace = op.workspace(x, topk=topk)
            grouped = op.route(x, bias, workspace=workspace, **common)
            plain = op(x, bias, **common)
            grouped_outputs = dict(
                ids_out=grouped.ids,
                weights_out=grouped.weights,
                counts_out=grouped.counts,
                offsets_out=grouped.offsets,
                order_out=grouped.order,
                metadata_out=grouped.metadata,
            )
            plain_outputs = dict(ids_out=plain[0], weights_out=plain[1])

            def invoke_grouped():
                return op.route(x, bias, workspace=workspace, **common, **grouped_outputs)

            def invoke_plain():
                return op(x, bias, **common, **plain_outputs)

            torch.npu.synchronize()
            graphs = [torch.npu.NPUGraph(), torch.npu.NPUGraph()]
            with torch.npu.graph(graphs[0]):
                invoke_grouped()
            with torch.npu.graph(graphs[1]):
                invoke_plain()
            pointers = [v.data_ptr() for v in (*grouped, *plain)]
            for generation, valid in enumerate((rows, rows // 2, 0, rows)):
                source = torch.zeros(rows, experts)
                if generation == 1:
                    source[:, ::2], source[:, 1::2] = largest, -largest
                elif generation == 2:
                    source.fill_(-largest)
                elif generation == 3:
                    source[:] = torch.linspace(-20, 20, experts)
                x.copy_(source)
                # All-minimum correction exposes retirement by -FLT_MAX;
                # updates exercise score extremes and the alternate bias path.
                bias.fill_(-largest if generation != 2 else largest)
                alternate.copy_(bias)
                if generation == 3:
                    alternate[::2] = largest
                live.fill_(valid)
                for api, result, eager, graph in (
                    ("grouped", grouped, invoke_grouped, graphs[0]),
                    ("plain", plain, invoke_plain, graphs[1]),
                ):
                    for invoke in (eager, graph.replay):
                        invoke()
                        torch.npu.synchronize()
                        ids = check_topk(result, source, valid, experts)
                        if api == "grouped":
                            _check_buckets(result, ids, valid, experts, topk)
                        assert pointers == [v.data_ptr() for v in (*grouped, *plain)]
                        cases += 1
            del graphs
        print(f"PASS finite extremes E={experts} K={topk}", flush=True)
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library-dir", type=Path, default=None)
    p.add_argument("--physical", type=int, default=None)
    p.add_argument(
        "--phase",
        choices=("all", "plan", "runtime", "extremes"),
        default="all",
    )
    p.add_argument("--report", type=Path, default=None)
    a = p.parse_args()
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if a.physical is not None:
        assert visible == str(a.physical), f"expected NPU {a.physical}, got {visible!r}"
    torch.npu.set_device(0)
    torch.set_num_threads(8)
    op = Router(library_dir=a.library_dir)
    totals = {}
    if a.phase in ("all", "plan"):
        totals["plan"] = run_plan(op)
    if a.phase in ("all", "runtime"):
        totals["runtime"] = run_runtime(op)
    if a.phase in ("all", "extremes"):
        totals["extremes"] = run_extremes(op)
    report = {
        "status": "passed",
        "phase": a.phase,
        "cases": sum(totals.values()),
        "breakdown": totals,
        "physical": visible if a.physical is None else a.physical,
        "library": str(native_library_path(directory=a.library_dir)),
    }
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
