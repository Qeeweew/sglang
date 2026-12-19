"""Runtime mHC state dimensions, V4.1 fused stats regimes and Graph replay."""

from __future__ import annotations

import os

import torch
import torch_npu  # noqa: F401
from sglang.kernels.ops.layernorm.ascend_mhc import MHC, Triplet
from dsv41.kernels.references.mhc import (
    check_bf16,
    check_coeff,
    check_combine,
    post_reference,
    stats_reference,
)


def run():
    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        raise ValueError("bind one physical NPU with ASCEND_RT_VISIBLE_DEVICES")
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(44171)
    op = MHC()

    # Fused mhc_stats specializes to V4.1 (B=4, H=5120), matching mhc_mega.
    for bad_b, bad_h in ((3, 5120), (4, 1024), (8, 8192)):
        rejected = torch.empty((9, bad_b, bad_h), dtype=torch.bfloat16, device="npu")
        fn_r = torch.empty(
            (bad_b * (bad_b + 2), bad_b * bad_h), dtype=torch.float32, device="npu"
        )
        scale_r = torch.empty(3, dtype=torch.float32, device="npu")
        base_r = torch.empty(bad_b * (bad_b + 2), dtype=torch.float32, device="npu")
        try:
            op.stats(rejected, fn_r, scale_r, base_r)
        except ValueError as error:
            assert "mhc_stats requires B=4, H=5120" in str(error), str(error)
        else:
            raise AssertionError(f"accepted non-V4.1 stats shape B={bad_b}, H={bad_h}")
        del rejected, fn_r, scale_r, base_r
    print("PASS fused mhc_stats V4.1 shape rejection", flush=True)

    # General B<=8, H<=8192 runtime state kernels (post/combine/mean_packed).
    cases = 0
    for m, b, h in (
        (1, 1, 128),
        (6, 3, 1024),
        (9, 2, 6144),
        (9, 8, 8064),
        (33, 3, 1024),
        (129, 8, 5120),
        (257, 5, 768),
        (513, 2, 1024),
    ):
        print("START state", m, b, h, flush=True)
        cpu_r = torch.randn((m, b, h)).bfloat16()
        cpu_x = torch.randn((m, h)).bfloat16()
        cpu_pre = torch.randn((m, b)).sigmoid()
        cpu_post = torch.rand((m, b)) * 2.0
        cpu_comb = torch.rand((m, b, b))
        cpu_comb /= cpu_comb.sum(-2, keepdim=True)
        cpu_w = torch.randn((h,))
        dev = [v.npu() for v in (cpu_r, cpu_x, cpu_pre, cpu_post, cpu_comb, cpu_w)]
        r, x, pre, post, comb, weight = dev
        out = torch.empty_like(x)
        updated = torch.empty_like(r)
        packed = torch.full((m, 5 * h), 17, dtype=torch.bfloat16, device="npu")
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())

        def invoke():
            op.post(x, r, post, comb, out=updated)
            op.combine(updated, pre, weight, out=out)
            op.mean_packed(r, packed, 3)

        with torch.npu.stream(stream):
            invoke()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            for _ in range(20):
                invoke()
        pointers = [v.data_ptr() for v in (*dev, out, updated, packed)]
        for generation in range(2):
            if generation:
                cpu_r = torch.randn((m, b, h)).bfloat16()
                cpu_x = torch.randn((m, h)).bfloat16()
                cpu_pre = torch.rand((m, b))
                cpu_post = torch.rand((m, b)) * 2.0
                cpu_comb = torch.rand((m, b, b))
                cpu_comb /= cpu_comb.sum(-2, keepdim=True)
                for dst, src in zip(
                    dev, (cpu_r, cpu_x, cpu_pre, cpu_post, cpu_comb, cpu_w)
                ):
                    dst.copy_(src)
            out.fill_(float("nan"))
            updated.fill_(float("nan"))
            packed.fill_(17)
            torch.npu.synchronize()
            for _ in range(20):
                graph.replay()
            stream.synchronize()
            check_bf16(updated, post_reference(cpu_x, cpu_r, cpu_post, cpu_comb))
            check_combine(out, updated.cpu(), cpu_pre, cpu_w)
            check_bf16(packed[:, 3 * h : 4 * h], cpu_r.double().mean(1).bfloat16())
            assert bool((packed[:, : 3 * h].cpu() == 17).all()) and bool(
                (packed[:, 4 * h :].cpu() == 17).all()
            )
            assert pointers == [v.data_ptr() for v in (*dev, out, updated, packed)]
            cases += 1
        print("PASS state", m, b, h, flush=True)

    # Exercise the three resident reduction sizes and a second window with
    # one live row. A nondefault RMS epsilon must survive capture and replay.
    for m in (1, 6, 17, 33, 129, 257, 385, 641, 1281, 2561):
        op = MHC(rms_eps=0.125 if m > 1280 else 1e-20)
        print("START stats", m, flush=True)
        cpu = [
            torch.randn((m, 4, 5120)).bfloat16(),
            torch.randn((24, 20480)) * 0.007,
            torch.randn((3,)),
            torch.randn((24,)),
        ]
        dev = [v.npu() for v in cpu]
        r, fn, scale, base = dev
        triplet = Triplet(
            torch.empty((m, 4), dtype=torch.float32, device="npu"),
            torch.empty((m, 4), dtype=torch.float32, device="npu"),
            torch.empty((m, 4, 4), dtype=torch.float32, device="npu"),
        )
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            op.stats(r, fn, scale, base, triplet=triplet)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            for _ in range(20):
                op.stats(r, fn, scale, base, triplet=triplet)
        pointers = [v.data_ptr() for v in (*dev, *triplet)]
        for generation in range(2):
            if generation:
                cpu[0] = torch.randn((m, 4, 5120)).bfloat16()
                cpu[1].normal_(std=0.007)
                cpu[3].normal_()
                for dst, src in zip(dev, cpu):
                    dst.copy_(src)
            for target in triplet:
                target.fill_(float("nan"))
            torch.npu.synchronize()
            for _ in range(20):
                graph.replay()
            stream.synchronize()
            check_coeff(triplet, stats_reference(*cpu, rms_eps=op.rms_eps))
            assert pointers == [v.data_ptr() for v in (*dev, *triplet)]
            cases += 1
        print("PASS stats", m, flush=True)

    print(
        {
            "status": "passed",
            "changed_graph_cases": cases,
            "dispatches": 20,
            "replays": 20,
        },
        flush=True,
    )


if __name__ == "__main__":
    run()
