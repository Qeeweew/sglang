"""910B EP8 TP1 PeerMoE correctness, replay stress and HCCL comparison.

Run with TASK_QUEUE_ENABLE=0 and a freshly built DSV41_NATIVE_DIR:
    torchrun --standalone --nproc-per-node=8 \
        test/manual/kernels/bench_npu_peer_all_reduce.py --output result.json

This is a local hardware test, outside CI because it requires 8x910B and the
CANN 9.1 native build.
"""

import argparse
import datetime
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from sglang.srt.hardware_backend.npu.dsv41.kernels.paths import native_library_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stress", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    assert world == 8, f"EP8 peer benchmark requires 8 ranks, got {world}"
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=120))
    device = torch.device("npu", torch.npu.current_device())

    from npu_peer_collectives_checks import validate_ep8

    validate_ep8(device, rank, args.stress)

    ep8_measurements = None
    if not args.skip_benchmark:
        from npu_peer_collectives_bench import benchmark_ep8

        ep8_measurements = benchmark_ep8(device, rank, args.iterations)

    all_ranks = [None] * world
    dist.all_gather_object(
        all_ranks,
        {
            "rank": rank,
            "checks": "pass",
            "ep8_measurements": ep8_measurements,
        },
    )
    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "library": str(native_library_path()),
                    "torch": torch.__version__,
                    "torch_npu": torch_npu.__version__,
                    "ranks": all_ranks,
                    "stress_calls": args.stress,
                },
                indent=2,
            )
            + "\n"
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
