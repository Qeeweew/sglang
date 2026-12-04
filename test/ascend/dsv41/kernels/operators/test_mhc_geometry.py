"""Runtime row tiles, caller-owned Triplets and interleaved Graph replay."""

from __future__ import annotations

import os

import torch
import torch_npu  # noqa: F401
from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.mhc import MHC, Triplet
from dsv41.kernels.references.mhc import (
    check_bf16,
    check_coeff,
    data,
    post_reference,
    stats_reference,
)


def _alloc_triplet(m, device="npu"):
    return Triplet(
        torch.empty((m, 4), dtype=torch.float32, device=device),
        torch.empty((m, 4), dtype=torch.float32, device=device),
        torch.empty((m, 4, 4), dtype=torch.float32, device=device),
    )


def run():
    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        raise ValueError("bind one physical NPU with ASCEND_RT_VISIBLE_DEVICES")
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(414180)
    op = MHC()
    # The framework head supplies a flat residual, including on idle DP ranks.
    # Infer width from its physical shape: view(0, branches, -1) is ambiguous.
    for m in (0, 1, 6):
        residual_cpu = torch.randn((m, 4, 5120), generator=rng).bfloat16()
        pre_cpu = torch.rand((m, 4), generator=rng)
        residual = residual_cpu.view(m, 4 * 5120).npu()
        pre = pre_cpu.npu()
        storage = torch.full((m * 5120 + 64,), -127, dtype=torch.bfloat16, device="npu")
        out = storage[32:-32].view(m, 5120)
        result = op.collapse(residual, pre, out=out)
        assert result is out
        expected = torch.einsum(
            "mb,mbh->mh", pre_cpu.double(), residual_cpu.double()
        ).bfloat16()
        torch.testing.assert_close(out.cpu(), expected, rtol=0.015, atol=0.01)
        assert torch.all(storage[:32].cpu() == -127)
        assert torch.all(storage[-32:].cpu() == -127)
    print("PASS mHC flat head M0/M1/M6, caller output and canaries", flush=True)
    cases = {}
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for m in (6, 9, 17, 33, 48, 64, 65, 96, 128, 257, 385, 641):
            cpu = data(m, rng)[:4]
            dev = [v.npu() for v in cpu]
            triplet = _alloc_triplet(m)
            out = op.stats(*dev, triplet=triplet)
            assert out is triplet
            stream.synchronize()
            for dtype in (torch.float64, torch.float32):
                check_coeff(triplet, stats_reference(*cpu, dtype))
            cases[m] = dict(cpu=cpu, dev=dev, triplet=triplet)

        # Caller-owned triplet buffers must match exact (m, 4) / (m, 4, 4) shapes.
        for m, wrong_rows in ((48, 64), (65, 64)):
            c = cases[m]
            t = c["triplet"]
            bad_pre = torch.empty((wrong_rows, 4), dtype=torch.float32, device="npu")
            bad_comb = torch.empty(
                (wrong_rows, 4, 4), dtype=torch.float32, device="npu"
            )
            for bad, name in (
                (Triplet(bad_pre, t.post, t.comb), "pre"),
                (Triplet(t.pre, t.post, bad_comb), "comb"),
            ):
                try:
                    op.stats(*c["dev"], triplet=bad)
                except ValueError as error:
                    assert name in str(error), str(error)
                else:
                    raise AssertionError(f"accepted wrong {name} geometry for M{m}")

        graphs = {}
        for m in (48, 96):
            c = cases[m]
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                op.stats(*c["dev"], triplet=c["triplet"])
            graphs[m] = graph
        stream.synchronize()
        addresses = {
            m: [t.data_ptr() for t in (*c["dev"], *c["triplet"])]
            for m, c in cases.items()
        }

        # Mutate every stats input, interleave eager shapes, then alternate
        # graphs that own different runtime ring geometries on the same stream.
        for _ in range(2):
            for m in (48, 96, 9, 17, 65, 64, 385, 48, 96):
                c = cases[m]
                c["cpu"] = data(m, rng)[:4]
                for target, source in zip(c["dev"], c["cpu"]):
                    target.copy_(source)
                if m in graphs:
                    graphs[m].replay()
                else:
                    op.stats(*c["dev"], triplet=c["triplet"])
                stream.synchronize()
                for dtype in (torch.float64, torch.float32):
                    check_coeff(c["triplet"], stats_reference(*c["cpu"], dtype))
                assert addresses[m] == [
                    t.data_ptr() for t in (*c["dev"], *c["triplet"])
                ]
    stream.synchronize()
    print(
        "PASS mHC compact geometry: 12 eager shapes, caller triplets, "
        "2 mixed Graphs and changed inputs"
    )
    _check_state_tiles(op)


def _guarded_bf16(shape):
    size = 1
    for dimension in shape:
        size *= dimension
    storage = torch.full((size + 64,), 123, dtype=torch.bfloat16, device="npu")
    return storage[32:-32].view(shape), storage


def _check_state_tiles(op):
    rng = torch.Generator().manual_seed(414170817)
    count = 0
    for case, m in enumerate((1, 6, 33, 128, 257, 2048, 8192, 32768)):
        column = case % 3
        base_r = torch.randn((m, 4, 5120), generator=rng).bfloat16()
        base_x = torch.randn((m, 5120), generator=rng).bfloat16()
        posts = torch.rand((m, 4), generator=rng) * 2
        comb = torch.rand((m, 4, 4), generator=rng)
        comb /= comb.sum(-2, keepdim=True)
        residual, x, post, matrix = [v.npu() for v in (base_r, base_x, posts, comb)]
        packed, packed_storage = _guarded_bf16((m, 15360))
        updated, updated_storage = _guarded_bf16((m, 4, 5120))
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())

        def invoke():
            op.mean_packed(residual, packed, column)
            op.post(x, residual, post, matrix, out=updated)

        indices = torch.arange(m) if m <= 257 else torch.linspace(0, m - 1, 129).long()

        def validate(source_r, source_x, amplitude):
            scale = max(1.0, amplitude)
            r, xx = source_r[indices], source_x[indices]
            mean = packed.cpu()[indices, column * 5120 : (column + 1) * 5120]
            reference = r.double().mean(1).bfloat16()
            serial = r[:, 0].float()
            for source in range(1, 4):
                serial = serial + r[:, source].float()
            check_bf16(mean, reference, scale, fp32=(serial * 0.25).bfloat16())
            check_bf16(
                updated.cpu()[indices],
                post_reference(xx, r, posts[indices], comb[indices]),
                scale,
                fp32=post_reference(
                    xx, r, posts[indices], comb[indices], torch.float32
                ),
            )
            assert torch.isfinite(updated).all()
            live = packed[:, column * 5120 : (column + 1) * 5120]
            assert torch.isfinite(live).all()
            if amplitude == 0:
                assert torch.all(updated == 0)
                assert torch.all(live == 0)
            for other in range(3):
                if other != column:
                    assert torch.all(
                        packed[:, other * 5120 : (other + 1) * 5120] == 123
                    )
            for storage in (packed_storage, updated_storage):
                assert torch.all(storage[:32] == 123)
                assert torch.all(storage[-32:] == 123)

        with torch.npu.stream(stream):
            invoke()
        stream.synchronize()
        validate(base_r, base_x, 1.0)
        count += 2
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            invoke()
        tensors = (residual, x, post, matrix, packed, updated)
        pointers = [v.data_ptr() for v in tensors]
        for amplitude in (0.0, 1e-8, 1e4):
            source_r, source_x = base_r * amplitude, base_x * amplitude
            with torch.npu.stream(stream):
                residual.copy_(source_r)
                x.copy_(source_x)
                packed.fill_(123)
                updated.fill_(123)
                graph.replay()
            stream.synchronize()
            validate(source_r, source_x, amplitude)
            assert pointers == [v.data_ptr() for v in tensors]
            count += 2
        del graph
    print(f"PASS {count} mHC mean/post state tile cases", flush=True)


if __name__ == "__main__":
    run()
