"""Engram table runtime widths, mmap/acl host buffers, and NPU Graph replay."""

import argparse
import os

import torch
import torch_npu  # noqa: F401
from dsv41.kernels.references.engram import check, reference
from sglang.kernels.ops.embeddings.ascend_engram import EngramTable
from sglang.kernels.ops.memory.ascend_host import HostBuffer


def _check_table_edges(library=None, allocation="mmap"):
    generator = torch.Generator().manual_seed(4162)
    count = 0
    with (
        HostBuffer((256, 256), allocation=allocation) as codes,
        HostBuffer((256, 8), allocation=allocation) as scales,
    ):
        codes.tensor.copy_(torch.arange(256, dtype=torch.uint8).repeat(256, 1))
        scales.tensor.copy_(torch.arange(256, dtype=torch.uint8)[:, None].expand(-1, 8))
        host = EngramTable(codes, scales, library=library)
        hbm = EngramTable(codes.tensor.npu(), scales.tensor.npu(), library=library)
        ids = torch.arange(256, dtype=torch.int64)
        oracle = reference(codes.tensor, scales.tensor, ids)
        for table in (host, hbm):
            check(table.gather(ids.npu()), oracle)
            count += 1
        for rows in (0, 1, 2, 6, 24, 39, 40, 41, 144, 256, 3072, 24576):
            ids = torch.randint(-2, 258, (rows,), generator=generator)
            if rows >= 6:
                ids[:6] = torch.tensor([-1, 256, 2**40, -(2**40), 0, 255])
            oracle = reference(codes.tensor, scales.tensor, ids)
            device_ids = ids.npu()
            storage = torch.full(
                (rows + 2, 256), 71.0, dtype=torch.bfloat16, device="npu"
            )
            for table in (host, hbm):
                result = table.gather(device_ids, storage[1:-1])
                assert result.data_ptr() == storage[1:-1].data_ptr()
                check(result, oracle)
                assert torch.equal(
                    storage[[0, -1]].cpu(),
                    torch.full((2, 256), 71.0, dtype=torch.bfloat16),
                )
                count += 1
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            ids = torch.randint(0, 256, (6, 24), generator=generator)
            result = host.gather(ids.npu())
        stream.synchronize()
        check(result, reference(codes.tensor, scales.tensor, ids))
        count += 1
        device_ids = torch.zeros((6, 24), dtype=torch.int64, device="npu")
        out = torch.empty((6, 24, 256), dtype=torch.bfloat16, device="npu")
        for _ in range(3):
            host.gather(device_ids, out)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            host.gather(device_ids, out)
        for iteration in range(3):
            ids = torch.randint(-1, 257, (6, 24), generator=generator)
            ids.reshape(-1)[0] = iteration
            codes.tensor[iteration].fill_(iteration + 60)
            scales.tensor[iteration].fill_(127)
            device_ids.copy_(ids)
            graph.replay()
            check(out, reference(codes.tensor, scales.tensor, ids))
            count += 1
        del graph
    codes = HostBuffer((8, 256))
    scales = HostBuffer((8, 8))
    codes.tensor.fill_(56)
    scales.tensor.fill_(127)
    table = EngramTable(codes, scales, library=library)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        out = table.gather(torch.arange(8, dtype=torch.int64, device="npu"))
    codes.close()
    scales.close()
    assert torch.equal(out.cpu(), torch.ones((8, 256), dtype=torch.bfloat16))
    return count + 1


def _check_runtime_widths(library=None):
    rng = torch.Generator().manual_seed(20409)
    count = 0
    for width in (32, 96, 256, 288, 512, 768):
        codes = torch.randint(0, 127, (19, width), dtype=torch.uint8, generator=rng)
        scales = torch.randint(
            120, 130, (19, width // 32), dtype=torch.uint8, generator=rng
        )
        decoded = codes.view(torch.float8_e4m3fn).float() * torch.pow(
            2.0, scales.float().sub(127).repeat_interleave(32, dim=1)
        )
        for host in (False, True):
            owners = []
            if host:
                owners = [HostBuffer(t.shape, device=0) for t in (codes, scales)]
                for owner, source in zip(owners, (codes, scales)):
                    owner.tensor.copy_(source)
                table = EngramTable(*owners, library=library)
            else:
                table = EngramTable(codes.npu(), scales.npu(), library=library)
            ids_cpu = torch.tensor([0, 18, -1, 19, 7, 7], dtype=torch.int64)
            ids = ids_cpu.npu()
            out = torch.full(
                (6, width), float("nan"), device="npu", dtype=torch.bfloat16
            )
            call = table.bind(ids, out=out)
            call()
            graph = torch.npu.NPUGraph()
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.graph(graph, stream=stream):
                call()
            stream.synchronize()
            pointers = (ids.data_ptr(), out.data_ptr())
            for generation in range(2):
                ids_cpu = ids_cpu.roll(generation + 1)
                ids.copy_(ids_cpu)
                out.fill_(float("nan"))
                torch.npu.synchronize()
                graph.replay()
                torch.npu.synchronize()
                reference_out = torch.zeros((6, width), dtype=torch.bfloat16)
                live = (ids_cpu >= 0) & (ids_cpu < 19)
                reference_out[live] = decoded[ids_cpu[live]].bfloat16()
                torch.testing.assert_close(out.cpu(), reference_out, rtol=0, atol=0)
                assert pointers == (ids.data_ptr(), out.data_ptr())
                count += 1
            for owner in owners:
                owner.close()
    return count


def run(library=None, allocation="mmap"):
    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        raise ValueError("bind one physical NPU with ASCEND_RT_VISIBLE_DEVICES")
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    edge_count = _check_table_edges(library=library, allocation=allocation)
    width_count = _check_runtime_widths(library=library)
    print(
        f"PASS {edge_count} Engram table-edge cases and {width_count} runtime-width Graph cases",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", default=None)
    parser.add_argument("--allocation", choices=["mmap", "acl"], default="mmap")
    args = parser.parse_args()
    run(args.library, args.allocation)
