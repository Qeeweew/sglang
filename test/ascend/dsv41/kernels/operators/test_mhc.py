"""Independent FP64/FP32 references, V4.1 lagged pre and 910B Graph replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.mhc import (
    MHC,
    Triplet,
    Workspace,
)
from dsv41.kernels.references.mhc import (
    check_bf16,
    check_coeff,
    check_combine,
    combine_reference,
    data,
    post_reference,
    stats_reference,
)


def guarded(shape, dtype):
    storage = torch.full((shape[0] + 2, *shape[1:]), -127.0, dtype=dtype, device="npu")
    return storage[1:-1], storage


def check_guards(storages):
    for storage in storages:
        assert torch.all(storage[[0, -1]].cpu() == -127)


def run(args):
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(41417)
    count, largest_relative = 0, 0.0
    op = MHC()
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
        16,
        32,
        33,
        128,
        129,
        255,
        256,
        257,
        385,
        513,
        641,
        769,
        1281,
    ):
        print(f"mHC M={m}", flush=True)
        cpu = data(m, generator)
        r, fn, scale, base, previous, weight, x = cpu
        nr, nf, ns, nb, np, nw, nx = [value.npu() for value in cpu]
        bm, rows, splits = op.project_geometry(m)
        computed_rows = (m + bm - 1) // bm * bm
        projection, projection_storage = guarded((splits, rows, 32), torch.float32)
        square_sum, square_storage = guarded((splits, rows), torch.float32)
        projection[:, computed_rows:].fill_(float("nan"))
        square_sum[:, computed_rows:].fill_(float("nan"))
        pre, pre_storage = guarded((m, 4), torch.float32)
        post, post_storage = guarded((m, 4), torch.float32)
        comb, comb_storage = guarded((m, 4, 4), torch.float32)
        out, out_storage = guarded((m, 5120), torch.bfloat16)
        updated, updated_storage = guarded((m, 4, 5120), torch.bfloat16)
        workspace = Workspace(projection, Triplet(pre, post, comb), square_sum)
        result = op.pre(nr, nf, ns, nb, nw, np, workspace=workspace, out=out)
        oracle = stats_reference(r, fn, scale, base)
        check_coeff(result.triplet, oracle)
        oracle32 = stats_reference(r, fn, scale, base, torch.float32)
        check_coeff(result.triplet, oracle32)
        largest_relative = max(
            largest_relative,
            check_combine(result.input, r, previous, weight),
        )
        count += 2
        initial = op.combine(nr, None, nw)
        largest_relative = max(
            largest_relative,
            check_combine(initial, r, None, weight),
        )
        count += 1
        collapsed = op.collapse(nr, np)
        check_bf16(
            collapsed,
            torch.einsum("mi,mih->mh", previous.double(), r.double()).bfloat16(),
        )
        packed = torch.full((m, 3 * 5120), 123.0, dtype=torch.bfloat16, device="npu")
        mean = op.mean_packed(nr, packed, 1)
        check_bf16(mean, r.double().mean(1).bfloat16())
        assert torch.all(packed[:, :5120] == 123)
        assert torch.all(packed[:, 10240:] == 123)
        count += 2
        op.post(nx, nr, post, comb, out=updated)
        largest_relative = max(
            largest_relative,
            check_bf16(
                updated,
                post_reference(x, r, oracle.post, oracle.comb),
                fp32=post_reference(x, r, post.cpu(), comb.cpu(), torch.float32),
            ),
        )
        count += 1
        actual_head = op.head(updated, pre, nw)
        # Feed the actual BF16 post handoff into an independent head oracle.
        largest_relative = max(
            largest_relative,
            check_combine(actual_head, updated.cpu(), pre.cpu(), weight),
        )
        count += 1
        check_guards(
            (
                projection_storage,
                square_storage,
                pre_storage,
                post_storage,
                comb_storage,
                out_storage,
                updated_storage,
            )
        )
        if m:
            torch.testing.assert_close(
                projection.cpu().double().sum(0)[:m, :24],
                r.double().flatten(1) @ fn.double().t(),
                rtol=2e-4,
                atol=5e-5,
            )
            torch.testing.assert_close(
                square_sum.cpu().double().sum(0)[:m],
                r.double().flatten(1).square().sum(-1),
                rtol=2e-6,
                atol=1e-5,
            )
            assert torch.count_nonzero(projection[:, :computed_rows, 24:]) == 0
            assert torch.count_nonzero(projection[:, m:computed_rows]) == 0
            assert torch.count_nonzero(square_sum[:, m:computed_rows]) == 0
            assert torch.isnan(projection[:, computed_rows:]).all()
            assert torch.isnan(square_sum[:, computed_rows:]).all()
            # Check each K split independently; a wrong mapping must not
            # hide behind a matching total or duplicate/missing panels.
            rp = r.double().reshape(m, 10, 2048)
            fp = fn.double().reshape(24, 10, 2048)
            for split in range(splits):
                rx = rp[:, split::splits, :].flatten(1)
                fx = fp[:, split::splits, :].flatten(1)
                torch.testing.assert_close(
                    projection[split, :m, :24].cpu().double(),
                    rx @ fx.t(),
                    rtol=2e-4,
                    atol=5e-5,
                )
                torch.testing.assert_close(
                    square_sum[split, :m].cpu().double(),
                    rx.square().sum(-1),
                    rtol=2e-6,
                    atol=1e-5,
                )
            count += 1
    # Directed zero/tiny/large residuals and saturated sigmoid/softmax.
    for m, amplitude, saturated in (
        (6, 0.0, False),
        (6, 1e-8, False),
        (6, 1e4, False),
        (6, 1.0, True),
        (129, 0.0, False),
        (129, 1e-8, False),
        (129, 1.0, True),
    ):
        r, fn, scale, base, previous, weight, x = data(m, generator, amplitude)
        if saturated:
            base[:8] = torch.tensor(
                [-1000.0, 1000.0, -80.0, 80.0, -1000.0, 1000.0, -80.0, 80.0]
            )
            base[8:] = torch.tensor([1000.0, -1000.0, -1000.0, -1000.0] * 4)
        nr, nf, ns, nb, np, nw, nx = [
            v.npu() for v in (r, fn, scale, base, previous, weight, x)
        ]
        result = op.pre(nr, nf, ns, nb, nw, np)
        oracle = stats_reference(r, fn, scale, base)
        oracle32 = stats_reference(r, fn, scale, base, torch.float32)
        check_coeff(result.triplet, oracle)
        check_combine(result.input, r, previous, weight)
        updated = op.post(nx, nr, result.triplet.post, result.triplet.comb)
        check_bf16(
            updated,
            post_reference(x, r, oracle.post, oracle.comb),
            max(1.0, amplitude),
            fp32=post_reference(
                x,
                r,
                result.triplet.post.cpu(),
                result.triplet.comb.cpu(),
                torch.float32,
            ),
        )
        count += 1
    # V4.1 lag: current pre must not replace the preceding connection's pre.
    r, fn, scale, base, previous, weight, x = data(1, generator)
    previous.zero_()
    previous[:, 0] = 1
    result = op.pre(
        r.npu(),
        torch.zeros_like(fn).npu(),
        torch.zeros_like(scale).npu(),
        torch.zeros_like(base).npu(),
        weight.npu(),
        previous.npu(),
    )
    check_bf16(result.input, combine_reference(r, previous, weight))
    assert not torch.equal(
        result.input.cpu(),
        combine_reference(r, torch.full_like(previous, 0.500001), weight),
    )
    count += 1
    # The small-M selection is a performance policy, not a kernel batch
    # limit. Exercise its row-tile loop beyond BM and poison all outputs.
    for vm in (9, 129, 257):
        r, fn, *_ = data(vm, generator)
        vr, vf = r.npu(), fn.npu()
        padded = op.project_geometry(vm)[1]
        vp, vp_storage = guarded((10, padded, 32), torch.float32)
        vs, vs_storage = guarded((10, padded), torch.float32)
        op.vector_project_kernel(
            Residual=vr.flatten(1), Fn=vf, Projection=vp, SquareSum=vs
        )
        torch.testing.assert_close(
            vp.cpu().double().sum(0)[:vm, :24],
            r.double().flatten(1) @ fn.double().t(),
            rtol=2e-4,
            atol=5e-5,
        )
        torch.testing.assert_close(
            vs.cpu().double().sum(0)[:vm],
            r.double().flatten(1).square().sum(-1),
            rtol=2e-6,
            atol=1e-5,
        )
        assert torch.count_nonzero(vp[:, :, 24:]) == 0
        assert torch.count_nonzero(vp[:, vm:]) == 0
        assert torch.count_nonzero(vs[:, vm:]) == 0
        check_guards((vp_storage, vs_storage))
        count += 1
    # Nondefault stream; Graph updates fn, scale/base, previous_pre, x/R.
    cpu = data(6, generator)
    nr, nf, ns, nb, np, nw, nx = inputs = [value.npu() for value in cpu]
    workspace = op.workspace(nr)
    output = torch.empty((6, 5120), dtype=torch.bfloat16, device="npu")
    updated = torch.empty_like(nr)
    head = torch.empty_like(output)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())

    def chain():
        result = op.pre(nr, nf, ns, nb, nw, np, workspace=workspace, out=output)
        op.post(nx, nr, result.triplet.post, result.triplet.comb, out=updated)
        op.head(updated, result.triplet.pre, nw, out=head)

    with torch.npu.stream(stream):
        for _ in range(3):
            chain()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        chain()
    addresses = [
        v.data_ptr()
        for v in (
            *inputs,
            workspace.projection,
            workspace.square_sum,
            *workspace.triplet,
            output,
            updated,
            head,
        )
    ]
    for _ in range(3):
        cpu = data(6, generator)
        with torch.npu.stream(stream):
            for target, source in zip(inputs, cpu):
                target.copy_(source)
        graph.replay()
        stream.synchronize()
        r, fn, scale, base, previous, weight, x = cpu
        oracle = stats_reference(r, fn, scale, base)
        oracle32 = stats_reference(r, fn, scale, base, torch.float32)
        check_coeff(workspace.triplet, oracle)
        check_combine(output, r, previous, weight)
        check_bf16(
            updated,
            post_reference(x, r, oracle.post, oracle.comb),
            fp32=post_reference(
                x,
                r,
                workspace.triplet.post.cpu(),
                workspace.triplet.comb.cpu(),
                torch.float32,
            ),
        )
        check_combine(head, updated.cpu(), workspace.triplet.pre.cpu(), weight)
        assert addresses == [
            v.data_ptr()
            for v in (
                *inputs,
                workspace.projection,
                workspace.square_sum,
                *workspace.triplet,
                output,
                updated,
                head,
            )
        ]
        count += 1
    del graph

    # Both vector/Cube policies, a partial tile and ring reuse.
    # Update every input after capture; addresses and the internal ring
    # remain stable across replay on a nondefault stream.
    for gm in (1, 6, 8, 9, 33, 257, 641, 2561):
        values = data(gm, generator)
        gr, gf, gs, gb = [v.npu() for v in values[:4]]
        gx = values[-1].npu()
        gu = torch.empty_like(gr)
        gw = op.workspace(gr)
        tensors = (
            gr,
            gf,
            gs,
            gb,
            gx,
            gu,
            gw.projection,
            gw.square_sum,
            *gw.triplet,
        )
        pointers = [v.data_ptr() for v in tensors]
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            op.stats(gr, gf, gs, gb, workspace=gw)
            op.post(gx, gr, gw.triplet.post, gw.triplet.comb, out=gu)
        stream.synchronize()
        mixed_graph = torch.npu.NPUGraph()
        with torch.npu.graph(mixed_graph, stream=stream):
            op.stats(gr, gf, gs, gb, workspace=gw)
            op.post(gx, gr, gw.triplet.post, gw.triplet.comb, out=gu)
        for amplitude in (0.0, 1e-8, 1.0, 1e4):
            values = data(gm, generator, amplitude)
            if amplitude == 1.0:
                values[3][:8] = torch.tensor([-1000.0, 1000.0] * 4)
                values[3][8:] = torch.tensor([1000.0, -1000.0, -1000.0, -1000.0] * 4)
            with torch.npu.stream(stream):
                for target, source in zip(
                    (gr, gf, gs, gb, gx), (*values[:4], values[-1])
                ):
                    target.copy_(source)
            mixed_graph.replay()
            stream.synchronize()
            check_coeff(gw.triplet, stats_reference(*values[:4]))
            check_coeff(gw.triplet, stats_reference(*values[:4], torch.float32))
            oracle = stats_reference(*values[:4])
            check_bf16(
                gu,
                post_reference(values[-1], values[0], oracle.post, oracle.comb),
                max(1.0, amplitude),
                fp32=post_reference(
                    values[-1],
                    values[0],
                    gw.triplet.post.cpu(),
                    gw.triplet.comb.cpu(),
                    torch.float32,
                ),
            )
            assert pointers == [v.data_ptr() for v in tensors]
            count += 1
        del mixed_graph

    # Real prefill sizes: full-output finiteness and an independent sample
    # spanning every group, repeated row tile and the end of the request.
    for lm in (8192, 32768):
        print(f"mHC large prefill M={lm}", flush=True)
        r = torch.randn((lm, 4, 5120), generator=generator).bfloat16()
        _, fn, scale, base, *_ = data(1, generator)
        nr_large, nf_large, ns_large, nb_large = [v.npu() for v in (r, fn, scale, base)]
        large_workspace = op.workspace(nr_large)
        actual = op.stats(
            nr_large, nf_large, ns_large, nb_large, workspace=large_workspace
        )
        indices = torch.linspace(0, lm - 1, 129).long()
        sampled = Triplet(*(v.cpu()[indices] for v in actual))
        check_coeff(sampled, stats_reference(r[indices], fn, scale, base))
        check_coeff(
            sampled, stats_reference(r[indices], fn, scale, base, torch.float32)
        )
        assert all(torch.isfinite(v).all() for v in actual)
        torch.testing.assert_close(
            large_workspace.projection.cpu().double().sum(0)[indices, :24],
            r[indices].double().flatten(1) @ fn.double().t(),
            rtol=2e-4,
            atol=5e-5,
        )
        torch.testing.assert_close(
            large_workspace.square_sum.cpu().double().sum(0)[indices],
            r[indices].double().flatten(1).square().sum(-1),
            rtol=2e-6,
            atol=1e-5,
        )
        count += 1
        del nr_large, nf_large, ns_large, nb_large, large_workspace, actual, r

    if args.model:
        from safetensors import safe_open

        mapping = json.loads((args.model / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        for layer in (0, 20, 39):
            for connection in ("attn", "ffn"):
                prefix = f"layers.{layer}.hc_{connection}_"
                tensors = []
                for suffix in ("fn", "scale", "base"):
                    name = prefix + suffix
                    with safe_open(
                        args.model / mapping[name], framework="pt", device="cpu"
                    ) as handle:
                        tensors.append(handle.get_tensor(name).float())
                fn, scale, base = tensors
                for cm in (1, 6, 8, 33, 257):
                    r = data(cm, generator)[0]
                    result = op.stats(*(v.npu() for v in (r, fn, scale, base)))
                    check_coeff(result, stats_reference(r, fn, scale, base))
                    check_coeff(
                        result, stats_reference(r, fn, scale, base, torch.float32)
                    )
                    count += 1

    # Explicitly reject forbidden output/workspace aliases and dtype errors.
    def rejects(call):
        try:
            call()
        except (ValueError, RuntimeError):
            return
        raise AssertionError("invalid alias/dtype was accepted")

    rejects(
        lambda: op.post(nx, nr, workspace.triplet.post, workspace.triplet.comb, out=nr)
    )
    nr1 = nr[:1].contiguous()
    rejects(lambda: op.combine(nr1, np[:1].contiguous(), nw, out=nr1[:, 0]))
    bad = Workspace(
        workspace.projection,
        Triplet(
            nb[:4].view(1, 4),
            workspace.triplet.post[:1],
            workspace.triplet.comb[:1],
        ),
        workspace.square_sum,
    )
    rejects(lambda: op.stats(nr1, nf, ns, nb, workspace=bad))
    rejects(lambda: op.stats(nr, nf.bfloat16(), ns, nb))
    rejects(lambda: op.head(nr, None, nw))
    count += 5
    count += state_graph()
    count += mega_tests()
    print(f"PASS {count} mHC cases; largest BF16 relative L2={largest_relative:.3g}")


def state_graph():
    """Direct collapse and packed mean: changed inputs, canaries and all columns."""
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    op = MHC()
    rng = torch.Generator().manual_seed(4141709)
    count = 0
    for m in (1, 6, 33, 128, 257, 2048, 8192, 32768):
        print(f"mHC state Graph M={m}", flush=True)
        cpu = data(m, rng)
        residual, pre = cpu[0].npu(), cpu[4].npu()
        indices = torch.arange(m) if m <= 2048 else torch.linspace(0, m - 1, 129).long()
        collapse_storage = torch.full(
            (m * 5120 + 64,), 123, dtype=torch.bfloat16, device="npu"
        )
        packed_storage = torch.full(
            (m * 15360 + 64,), 123, dtype=torch.bfloat16, device="npu"
        )
        collapsed = collapse_storage[32:-32].view(m, 5120)
        packed = packed_storage[32:-32].view(m, 15360)
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        for column in (0, 1, 2):

            def invoke():
                op.collapse(residual, pre, out=collapsed)
                op.mean_packed(residual, packed, column)

            with torch.npu.stream(stream):
                invoke()
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                invoke()
            pointers = [t.data_ptr() for t in (residual, pre, collapsed, packed)]
            for amplitude in (0.0, 1e-8, 1e4):
                if m <= 2048:
                    source = data(m, rng, amplitude)
                    r, p = source[0], source[4]
                else:
                    # The added large cases reuse the seeded residual while
                    # changing its amplitude and the coefficients each replay.
                    r = cpu[0] * amplitude
                    p = torch.rand((m, 4), generator=rng)
                with torch.npu.stream(stream):
                    residual.copy_(r)
                    pre.copy_(p)
                    packed.fill_(123)
                    graph.replay()
                stream.synchronize()
                # Keep full independent references for the original shapes;
                # sample129 rows in the added large cases, with full-output
                # zero/finiteness coverage in addition to pointer/canary checks.
                rr, pp = r[indices], p[indices]
                reference = torch.einsum(
                    "mi,mih->mh", pp.double(), rr.double()
                ).bfloat16()
                serial = rr[:, 0].float() * pp[:, :1]
                for i in range(1, 4):
                    serial = serial + rr[:, i].float() * pp[:, i : i + 1]
                check_bf16(
                    collapsed.cpu()[indices],
                    reference,
                    max(1.0, amplitude),
                    fp32=serial.bfloat16(),
                )
                live = packed[:, column * 5120 : (column + 1) * 5120]
                check_bf16(
                    live.cpu()[indices],
                    rr.double().mean(1).bfloat16(),
                    max(1.0, amplitude),
                )
                assert torch.isfinite(collapsed).all()
                assert torch.isfinite(live).all()
                if amplitude == 0:
                    assert torch.all(collapsed == 0)
                    assert torch.all(live == 0)
                for other in range(3):
                    if other != column:
                        assert torch.all(
                            packed[:, other * 5120 : (other + 1) * 5120] == 123
                        )
                assert torch.all(collapse_storage[:32] == 123)
                assert torch.all(collapse_storage[-32:] == 123)
                assert torch.all(packed_storage[:32] == 123)
                assert torch.all(packed_storage[-32:] == 123)
                assert pointers == [
                    t.data_ptr() for t in (residual, pre, collapsed, packed)
                ]
                count += 2
            del graph
    print(f"PASS {count} direct mHC state Graph cases", flush=True)
    return count



def mega_tests():
    """Fused mega-mHC across all 6 split-K / Mode B2 regimes, extremes, lag chain and Graph replay."""
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    op = MHC()
    rng = torch.Generator().manual_seed(4141799)
    count = 0

    # 1. All boundary shapes covering kSplits=20 (<=16), 10 (17..32), 5 BM=16 (33..64),
    #    5 BM=32 (65..384), Mode B2 BM=32 (385..640, >1280) and BM=64 (641..1280), with canaries.
    for m in (
        0,
        1,
        6,
        8,
        9,
        16,
        17,
        24,
        32,
        33,
        48,
        64,
        65,
        96,
        128,
        192,
        256,
        384,
        385,
        512,
        640,
        641,
        1024,
        1280,
        1281,
        2048,
    ):
        print(f"mHC mega M={m}", flush=True)
        r, fn, scale, base, pre, weight, x = data(m, rng)
        post = torch.rand((m, 4), generator=rng)
        comb = torch.softmax(torch.randn((m, 4, 4), generator=rng), dim=-1)
        nr, nf, ns, nb, npre, nw, nx, npost, ncomb = [
            v.npu() for v in (r, fn, scale, base, pre, weight, x, post, comb)
        ]
        upd, upd_s = guarded((m, 4, 5120), torch.bfloat16)
        out, out_s = guarded((m, 5120), torch.bfloat16)
        n_pre, np_s = guarded((m, 4), torch.float32)
        n_post, nq_s = guarded((m, 4), torch.float32)
        n_comb, nc_s = guarded((m, 4, 4), torch.float32)
        trip = Triplet(n_pre, n_post, n_comb)

        res = op.mega(
            nx, nr, npre, npost, ncomb, nw, nf, ns, nb, updated=upd, out=out, triplet=trip
        )
        assert res.updated.data_ptr() == upd.data_ptr()
        assert res.output.data_ptr() == out.data_ptr()
        check_guards((upd_s, out_s, np_s, nq_s, nc_s))
        if m > 0:
            upd_cpu = upd.cpu()
            check_bf16(
                upd_cpu,
                post_reference(x, r, post, comb),
                fp32=post_reference(x, r, post, comb, torch.float32),
            )
            check_combine(out, upd_cpu, pre, weight)
            check_coeff(trip, stats_reference(upd_cpu, fn, scale, base))
            check_coeff(trip, stats_reference(upd_cpu, fn, scale, base, torch.float32))
        count += 1

    # 2. Directed zero, tiny, large, and saturated inputs across every dispatch regime.
    for m in (6, 24, 65, 512, 641):
        for amplitude, saturated in (
            (0.0, False),
            (1e-8, False),
            (1e4, False),
            (1.0, True),
        ):
            r, fn, scale, base, pre, weight, x = data(m, rng, amplitude)
            post = torch.rand((m, 4), generator=rng)
            comb = torch.softmax(torch.randn((m, 4, 4), generator=rng), dim=-1)
            if saturated:
                base[:8] = torch.tensor(
                    [-1000.0, 1000.0, -80.0, 80.0, -1000.0, 1000.0, -80.0, 80.0]
                )
                base[8:] = torch.tensor([1000.0, -1000.0, -1000.0, -1000.0] * 4)
            res = op.mega(
                *(v.npu() for v in (x, r, pre, post, comb, weight, fn, scale, base))
            )
            upd_cpu = res.updated.cpu()
            check_bf16(
                upd_cpu,
                post_reference(x, r, post, comb),
                max(1.0, amplitude),
                fp32=post_reference(x, r, post, comb, torch.float32),
            )
            check_combine(res.output, upd_cpu, pre, weight)
            check_coeff(res.triplet, stats_reference(upd_cpu, fn, scale, base))
            check_coeff(
                res.triplet, stats_reference(upd_cpu, fn, scale, base, torch.float32)
            )
            count += 1

    # 3. Two-layer V4.1 lagged chain: layer 1 mega feeds updated + next_triplet into layer 2 mega.
    r0, fn1, sc1, b1, pre0, w1, x0 = data(48, rng)
    _, fn2, sc2, b2, _, w2, x1 = data(48, rng)
    post0 = torch.rand((48, 4), generator=rng)
    comb0 = torch.softmax(torch.randn((48, 4, 4), generator=rng), dim=-1)
    r1_res = op.mega(
        *(v.npu() for v in (x0, r0, pre0, post0, comb0, w1, fn1, sc1, b1))
    )
    r2_res = op.mega(
        x1.npu(),
        r1_res.updated,
        r1_res.triplet.pre,
        r1_res.triplet.post,
        r1_res.triplet.comb,
        w2.npu(),
        fn2.npu(),
        sc2.npu(),
        b2.npu(),
    )
    u1_cpu = r1_res.updated.cpu()
    t1_cpu = Triplet(*(v.cpu() for v in r1_res.triplet))
    u2_cpu = r2_res.updated.cpu()
    check_bf16(u2_cpu, post_reference(x1, u1_cpu, t1_cpu.post, t1_cpu.comb))
    check_combine(r2_res.output, u2_cpu, t1_cpu.pre, w2)
    check_coeff(r2_res.triplet, stats_reference(u2_cpu, fn2, sc2, b2))
    count += 1

    # 4. Large prefill (M=8192): full-output finiteness + 129-row independent oracle check.
    lm = 8192
    print(f"mHC mega large prefill M={lm}", flush=True)
    r = torch.randn((lm, 4, 5120), generator=rng).bfloat16()
    x = torch.randn((lm, 5120), generator=rng).bfloat16()
    pre = torch.rand((lm, 4), generator=rng)
    post = torch.rand((lm, 4), generator=rng)
    comb = torch.softmax(torch.randn((lm, 4, 4), generator=rng), dim=-1)
    _, fn, scale, base, _, weight, _ = data(1, rng)
    lres = op.mega(
        *(v.npu() for v in (x, r, pre, post, comb, weight, fn, scale, base))
    )
    assert torch.isfinite(lres.updated).all()
    assert torch.isfinite(lres.output).all()
    assert all(torch.isfinite(v).all() for v in lres.triplet)
    idx = torch.linspace(0, lm - 1, 129).long()
    u_sub = lres.updated.cpu()[idx]
    check_bf16(u_sub, post_reference(x[idx], r[idx], post[idx], comb[idx]))
    check_combine(lres.output.cpu()[idx], u_sub, pre[idx], weight)
    check_coeff(
        Triplet(*(v.cpu()[idx] for v in lres.triplet)),
        stats_reference(u_sub, fn, scale, base),
    )
    del lres, r, x
    count += 1

    # 5. Non-default stream NPU Graph capture & replay with all inputs mutated across all regimes.
    stream = torch.npu.Stream()
    for gm in (6, 24, 48, 128, 512, 1024):
        print(f"mHC mega Graph M={gm}", flush=True)
        r, fn, scale, base, pre, weight, x = data(gm, rng)
        post = torch.rand((gm, 4), generator=rng)
        comb = torch.softmax(torch.randn((gm, 4, 4), generator=rng), dim=-1)
        inputs = [
            v.npu() for v in (x, r, pre, post, comb, weight, fn, scale, base)
        ]
        gx, gr, gpre, gpost, gcomb, gw, gfn, gsc, gb = inputs
        gupd = torch.empty_like(gr)
        gout = torch.empty_like(gx)
        gtrip = Triplet(
            torch.empty_like(gpre), torch.empty_like(gpost), torch.empty_like(gcomb)
        )
        tracked = (*inputs, gupd, gout, *gtrip)
        pointers = [t.data_ptr() for t in tracked]
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            op.mega(
                gx, gr, gpre, gpost, gcomb, gw, gfn, gsc, gb,
                updated=gupd, out=gout, triplet=gtrip,
            )
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            op.mega(
                gx, gr, gpre, gpost, gcomb, gw, gfn, gsc, gb,
                updated=gupd, out=gout, triplet=gtrip,
            )
        for _ in range(2):
            nr, nfn, nsc, nb, npre, nw, nx = data(gm, rng)
            npost = torch.rand((gm, 4), generator=rng)
            ncomb = torch.softmax(torch.randn((gm, 4, 4), generator=rng), dim=-1)
            with torch.npu.stream(stream):
                for dst, src in zip(
                    inputs, (nx, nr, npre, npost, ncomb, nw, nfn, nsc, nb)
                ):
                    dst.copy_(src)
                graph.replay()
            stream.synchronize()
            u_cpu = gupd.cpu()
            check_bf16(
                u_cpu,
                post_reference(nx, nr, npost, ncomb),
                fp32=post_reference(nx, nr, npost, ncomb, torch.float32),
            )
            check_combine(gout, u_cpu, npre, nw)
            check_coeff(gtrip, stats_reference(u_cpu, nfn, nsc, nb))
            assert pointers == [t.data_ptr() for t in tracked]
            count += 1
        del graph

    # 6. Forbidden alias and shape/dtype rejections.
    def rejects(call):
        try:
            call()
        except (ValueError, RuntimeError):
            return
        raise AssertionError("invalid mega call was accepted")

    r, fn, scale, base, pre, weight, x = [v.npu() for v in data(6, rng)]
    post = torch.rand((6, 4), device="npu")
    comb = torch.softmax(torch.randn((6, 4, 4), device="npu"), dim=-1)
    rejects(lambda: op.mega(x, r, pre, post, comb, weight, fn, scale, base, updated=r))
    rejects(lambda: op.mega(x, r, pre, post, comb, weight, fn, scale, base, out=x))
    rejects(
        lambda: op.mega(
            x, r, pre, post, comb, weight, fn, scale, base,
            triplet=Triplet(pre, torch.empty_like(post), torch.empty_like(comb)),
        )
    )
    rejects(
        lambda: op.mega(
            x[:, :2560].contiguous(),
            r[:, :, :2560].contiguous(),
            pre,
            post,
            comb,
            weight[:2560].contiguous(),
            fn[:, :10240].contiguous(),
            scale,
            base,
        )
    )
    count += 4
    print(f"PASS {count} fused mega-mHC cases", flush=True)
    return count

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", type=Path, help="also check real mHC weights at layers 0/20/39"
    )
    run(parser.parse_args())
