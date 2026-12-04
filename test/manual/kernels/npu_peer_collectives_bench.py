"""Matched Graph benchmarks for the 910B EP8 TP1 MoE return + mega_mhc path."""

import gc
import statistics

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.npu_peer_collectives import npu_peer_moe_return
from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.mhc import MHC, Triplet
from sglang.srt.hardware_backend.npu.dsv41.peer_collectives import PeerMoE


def benchmark_ep8(device, rank, iterations):
    world_group = dist.new_group(list(range(8)), backend="hccl")
    comm = PeerMoE(dist.group.WORLD, device)
    mhc = MHC()
    stream = torch.npu.Stream()
    measurements = []

    def time_op(op):
        for _ in range(5):
            op()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
            for _ in range(iterations):
                op()
        samples = []
        for _ in range(7):
            dist.barrier()
            start, end = (
                torch.npu.Event(enable_timing=True),
                torch.npu.Event(enable_timing=True),
            )
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / iterations)
        del graph
        return statistics.median(samples)

    fn = torch.randn((24, 20480), dtype=torch.float32, device=device) * 0.02
    scale = torch.full((3,), 0.5, dtype=torch.float32, device=device)
    base = torch.zeros((24,), dtype=torch.float32, device=device)
    weight = torch.ones((5120,), dtype=torch.float32, device=device)

    for rows in [6, 12, 24, 48, 64, 96]:
        local = torch.zeros((rows, 5120), dtype=torch.bfloat16, device=device)
        gathered = torch.empty((8 * rows, 5120), dtype=torch.bfloat16, device=device)
        partial = torch.zeros_like(gathered)
        output = torch.empty_like(local)
        shared = torch.ones((rows, 5120), dtype=torch.bfloat16, device=device)

        record = {"rows": rows}
        record["gather_hccl_us"] = time_op(
            lambda: dist.all_gather_into_tensor(gathered, local, group=world_group)
        )
        record["return_peer_us"] = time_op(
            lambda: npu_peer_moe_return(partial, output, comm.handle, shared=shared)
        )

        def hccl_return():
            dist.reduce_scatter_tensor(output, partial, group=world_group)
            output.add_(shared)

        record["return_hccl_us"] = time_op(hccl_return)

        total, topk = 8 * rows, 6
        values = torch.zeros((total * topk, 5120), dtype=torch.bfloat16, device=device)
        inverse = torch.arange(total * topk, dtype=torch.int32, device=device)
        ids_cpu = torch.arange(total * topk).reshape(total, topk).remainder(8)
        ids = torch.where(ids_cpu == rank, 0, -1).int().to(device)
        weights = torch.full((total, topk), 1 / 8, dtype=torch.float32, device=device)
        residual = torch.ones((rows, 4, 5120), dtype=torch.bfloat16, device=device)
        pre = torch.full((rows, 4), 0.25, device=device)
        post = torch.full((rows, 4), 0.5, device=device)
        comb = torch.eye(4, device=device).expand(rows, 4, 4).contiguous()
        updated, normalized = torch.empty_like(residual), torch.empty_like(local)
        next_stats = Triplet(
            torch.empty_like(pre),
            torch.empty_like(post),
            torch.empty_like(comb),
        )

        def peer_finalize_only():
            npu_peer_moe_return(
                values,
                output,
                comm.handle,
                shared=shared,
                inverse=inverse,
                ids=ids,
                weights=weights,
            )

        def peer_finalize_plus_mega():
            peer_finalize_only()
            mhc.mega(
                output, residual, pre, post, comb, weight, fn, scale, base,
                updated=updated, out=normalized, triplet=next_stats,
            )

        def hccl_finalize_plus_mega():
            torch.ops.dsv41.route_combine(values, inverse, ids, weights, partial)
            hccl_return()
            mhc.mega(
                output, residual, pre, post, comb, weight, fn, scale, base,
                updated=updated, out=normalized, triplet=next_stats,
            )

        record["finalize_return_peer_us"] = time_op(peer_finalize_only)
        record["finalize_return_plus_mega_peer_us"] = time_op(peer_finalize_plus_mega)
        record["finalize_return_plus_mega_hccl_us"] = time_op(hccl_finalize_plus_mega)
        measurements.append(record)
        if rank == 0:
            print(
                f"rows={rows:3d} peer_ret={record['finalize_return_peer_us']:6.2f}us "
                f"peer+mega={record['finalize_return_plus_mega_peer_us']:6.2f}us "
                f"hccl+mega={record['finalize_return_plus_mega_hccl_us']:6.2f}us",
                flush=True,
            )
    torch.npu.synchronize()
    gc.collect()
    comm.close()
    dist.destroy_process_group(world_group)
    return measurements
