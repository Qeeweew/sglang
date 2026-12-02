"""EP8 TP1 PeerMoE and decoupled mega_mhc checks used by bench_npu_peer_all_reduce.py."""

import gc
import time

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.npu_peer_collectives import npu_peer_moe_return
from sglang.srt.hardware_backend.npu.dsv41.peer_collectives import PeerMoE


def validate_ep8(device, rank, stress):
    comm = PeerMoE(dist.group.WORLD, device)
    assert comm.handle is not None
    from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.mhc import MHC, Triplet

    mhc = MHC()

    def exact(out, expected):
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0, equal_nan=True)

    for rows in [1, 3, 5, 6, 10, 12, 20, 24, 40, 48, 63, 64, 96, 127, 128]:
        base = (
            (torch.arange(8 * rows * 5120).reshape(8 * rows, 5120) % 17 - 8) / 32
        ).bfloat16()
        partial = (base.float() + rank / 8).bfloat16()
        summed = (base.float() * 8 + 3.5).bfloat16()
        shared = torch.full((rows, 5120), (rank + 1) / 32, dtype=torch.bfloat16)
        expected_local = (
            summed[rank * rows : (rank + 1) * rows].float() + shared.float()
        ).bfloat16()
        guard = torch.full(
            (rows * 5120 + 32,), 123, dtype=torch.bfloat16, device=device
        )
        out = guard[16:-16].view(rows, 5120)
        npu_peer_moe_return(
            partial.to(device), out, comm.handle, shared=shared.to(device)
        )
        exact(out, expected_local)
        exact(guard[:16], torch.full((16,), 123, dtype=torch.bfloat16))
        exact(guard[-16:], torch.full((16,), 123, dtype=torch.bfloat16))
    print(f"rank {rank}: EP8 TP1 direct owner SUM/shared and canaries passed", flush=True)

    special = (
        torch.tensor(
            [float("nan"), float("inf"), -float("inf"), 0.0, -0.0, 1e-40, 1e38, -1e38]
        )
        .bfloat16()
        .repeat(640)
        .view(1, 5120)
    )
    partial = special.repeat(8, 1).to(device)
    out = torch.empty((1, 5120), dtype=torch.bfloat16, device=device)
    total = torch.zeros_like(special, dtype=torch.float32)
    for _ in range(8):
        total += special.float()
    npu_peer_moe_return(partial, out, comm.handle)
    exact(out, total.bfloat16())
    for phase in range(8):
        if rank == phase:
            time.sleep(0.005)
        npu_peer_moe_return(partial, out, comm.handle)
        exact(out, total.bfloat16())

    bad = torch.empty((8 * 129, 5120), dtype=torch.bfloat16, device=device)
    bad_out = torch.empty((129, 5120), dtype=torch.bfloat16, device=device)
    try:
        npu_peer_moe_return(bad, bad_out, comm.handle)
    except (ValueError, RuntimeError):
        pass
    else:
        raise AssertionError("out-of-capacity EP8 input was accepted")
    alias = torch.empty((8, 5120), dtype=torch.bfloat16, device=device)
    try:
        npu_peer_moe_return(alias, alias[:1], comm.handle)
    except (ValueError, RuntimeError):
        pass
    else:
        raise AssertionError("aliased EP8 tensors were accepted")

    route_fixtures = []
    for rows, values_dtype in [
        (n, torch.float16) for n in (1, 5, 6, 24, 48, 128)
    ] + [(1, torch.bfloat16), (6, torch.bfloat16), (48, torch.bfloat16)]:
        topk, total_rows = 6, 8 * rows
        generator = torch.Generator().manual_seed(500 + rank)
        values = torch.randn((total_rows * topk, 5120), generator=generator).to(
            values_dtype
        )
        inverse = torch.randperm(total_rows * topk, generator=generator).int()
        ids = torch.arange(total_rows * topk).reshape(total_rows, topk).remainder(8)
        ids = torch.where(ids == rank, 0, -1).int()
        weights = (
            torch.arange(total_rows * topk).reshape(total_rows, topk).remainder(7).float()
            / 8
        )
        partial_ref = torch.zeros((total_rows, 5120))
        for k in range(topk):
            active = ids[:, k] >= 0
            partial_ref[active] += (
                values[inverse.reshape(total_rows, topk)[active, k].long()].float()
                * weights[active, k, None]
            )
        partial_ref = partial_ref.bfloat16().float()
        dist.all_reduce(partial_ref)
        partial_ref = partial_ref.bfloat16()
        expected = partial_ref[rank * rows : (rank + 1) * rows]
        fixture = tuple(t.to(device) for t in (values, inverse, ids, weights))
        out = torch.empty_like(expected, device=device)
        npu_peer_moe_return(
            fixture[0],
            out,
            comm.handle,
            inverse=fixture[1],
            ids=fixture[2],
            weights=fixture[3],
        )
        exact(out, expected)
        shared = torch.full((rows, 5120), 0.125, dtype=torch.bfloat16, device=device)
        npu_peer_moe_return(
            fixture[0],
            out,
            comm.handle,
            shared=shared,
            inverse=fixture[1],
            ids=fixture[2],
            weights=fixture[3],
        )
        exact(out, (expected.float() + 0.125).bfloat16())
        route_fixtures.append((fixture, shared, expected))
    print(f"rank {rank}: route finalize + direct return passed", flush=True)

    graphs = []
    stream = torch.npu.Stream()
    for rows in [6, 96]:
        local = torch.zeros((rows, 5120), dtype=torch.bfloat16, device=device)
        partial = torch.zeros((8 * rows, 5120), dtype=torch.bfloat16, device=device)
        returned = torch.empty_like(local)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
            npu_peer_moe_return(partial, returned, comm.handle)
        graphs.append((graph, partial, returned))
    snapshots = []
    for phase in range(max(64, stress // 2)):
        graph, partial, returned = graphs[phase % 2]
        partial.fill_(phase % 8 + rank / 8)
        graph.replay()
        if phase % 17 == 0:
            snapshots.append((phase, returned.clone()))
    torch.npu.synchronize()
    for phase, returned in snapshots:
        rows = returned.shape[0]
        exact(
            returned,
            torch.full((rows, 5120), 8 * (phase % 8) + 3.5, dtype=torch.bfloat16),
        )
    graphs.clear()
    del graph

    # Verify decoupled Graph replay: peer_moe_finalize_return -> mega_mhc.
    fixture, shared, expected = route_fixtures[2]  # rows=6
    rows = expected.shape[0]
    g = torch.Generator().manual_seed(1234 + rank)
    residual = torch.randn((rows, 4, 5120), generator=g).bfloat16().to(device)
    pre = torch.rand((rows, 4), generator=g).to(device)
    post = torch.rand((rows, 4), generator=g).to(device)
    comb = torch.rand((rows, 4, 4), generator=g).to(device)
    weight = torch.rand((5120,), generator=g).to(device)
    fn = (torch.randn((24, 20480), generator=g) * 0.02).to(device)
    scale = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32, device=device)
    base = torch.randn((24,), generator=g).to(device)
    y_buf = torch.empty((rows, 5120), dtype=torch.bfloat16, device=device)
    updated = torch.empty_like(residual)
    norm = torch.empty_like(y_buf)
    next_stats = Triplet(
        torch.empty_like(pre),
        torch.empty_like(post),
        torch.empty_like(comb),
    )
    # Warm up mega_mhc before capture.
    mhc.mega(
        y_buf, residual, pre, post, comb, weight, fn, scale, base,
        updated=updated, out=norm, triplet=next_stats,
    )
    base_values = fixture[0].clone()
    graph = torch.npu.NPUGraph()
    torch.npu.synchronize()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
        npu_peer_moe_return(
            fixture[0],
            y_buf,
            comm.handle,
            shared=shared,
            inverse=fixture[1],
            ids=fixture[2],
            weights=fixture[3],
        )
        mhc.mega(
            y_buf, residual, pre, post, comb, weight, fn, scale, base,
            updated=updated, out=norm, triplet=next_stats,
        )
    for phase in range(32):
        sign = -1 if phase % 2 else 1
        fixture[0].copy_(base_values * sign)
        residual.fill_((phase % 13 - 6) / 16)
        pre.fill_((phase % 4 + 1) / 8)
        post.fill_((phase % 5 + 1) / 8)
        graph.replay()
        expected_y = ((expected * sign).float() + 0.125).bfloat16().to(device)
        eu, en, es = mhc.mega(expected_y, residual, pre, post, comb, weight, fn, scale, base)
        exact(updated, eu.cpu())
        exact(norm, en.cpu())
        for actual_t, expected_t in zip(next_stats, es):
            exact(actual_t, expected_t.cpu())
    del graph
    torch.npu.synchronize()
    gc.collect()
    comm.close()
    print(f"rank {rank}: decoupled peer_moe_finalize_return -> mega_mhc graph replay passed", flush=True)
