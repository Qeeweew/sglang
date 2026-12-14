#!/usr/bin/env python3
"""Estimate per-repeat AIV costs from paired CANN PipeUtilization samples."""

import argparse
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
from bench_runtime import build, loaded

OPS = [
    "abs",
    "muls",
    "adds",
    "subrelu",
    "axpy",
    "mul",
    "rsqrt",
    "rec",
    "exp",
    "div",
    "sqrt",
    "madd",
    "mla",
    "cmax",
    "cmin",
    "cadd",
    "add",
    "sub",
    "max",
    "min",
    "abs_barrier",
    "exp_barrier",
    "convert",
    "square",
    "madd_broadcast",
    "mla_broadcast",
]
REPEATS = (32, 33, 48, 63, 64, 95, 96, 126, 127, 128, 160, 191, 192, 224)
SPAN = max(REPEATS) * 256
# src0 starts at phase 0. Bit 0 selects src1, bit 1 selects dst.
PHASES = {
    "mul": range(4),
    "axpy": (0, 2),
    "madd": range(4),
    "mla": range(4),
    "madd_broadcast": range(4),
    "mla_broadcast": range(4),
}


def reference(op, x, y, lanes, loops):
    # Inputs are exact binary fractions. Check the accumulator recurrence too.
    if op.endswith("_broadcast"):
        op = op.removesuffix("_broadcast")
        y = np.tile(y[:lanes], len(x) // lanes)
    if op in ("abs", "abs_barrier"):
        return np.abs(x)
    if op == "axpy":
        return x * (0.5 * loops)
    if op == "mla":
        return x * y * loops
    if op == "madd":
        d = np.zeros_like(x)
        for _ in range(loops):
            d = d * x + y
        return d
    if op.startswith("c") and op != "convert":
        return {"cmax": np.max, "cmin": np.min, "cadd": np.sum}[op](x.reshape(-1, lanes), axis=1)
    return {
        "muls": x * 0.5,
        "adds": x + 0.5,
        "subrelu": np.maximum(x - y, 0),
        "mul": x * y,
        "square": x * x,
        "rsqrt": 1 / np.sqrt(x),
        "rec": 1 / x,
        "exp": np.exp(x),
        "div": x / y,
        "sqrt": np.sqrt(x),
        "add": x + y,
        "sub": x - y,
        "max": np.maximum(x, y),
        "min": np.minimum(x, y),
        "convert": x,
    }[op.removesuffix("_barrier")]


def collect(args, out, kernel):
    import torch

    rng = np.random.default_rng(71)
    data = {}
    for dtype in (np.float16, np.float32):
        n = SPAN // np.dtype(dtype).itemsize
        x, y = (rng.integers(8, 25, size=n).astype(dtype) / dtype(32) for _ in range(2))
        data[dtype] = (
            x,
            y,
            torch.from_numpy(x).npu(),
            torch.from_numpy(y).npu(),
            torch.from_numpy(-x).npu(),
        )
    dst = torch.empty((args.cores, SPAN), dtype=torch.uint8, device="npu")
    torch.npu.synchronize()
    launches = []

    def launch(op, dtype, phase, r, n, step):
        x, y, a, b, neg = data[dtype]
        if op.startswith("abs"):
            a = neg
            if step == -1:
                x = -x
        kernel(
            args.cores,
            a.data_ptr(),
            b.data_ptr(),
            dst.data_ptr(),
            OPS.index(op),
            dtype == np.float16,
            r,
            n,
            phase,
        )
        launches.append((op, np.dtype(dtype).name, phase, r, n, step))
        if step == -1:
            torch.npu.synchronize()
            target = (
                (np.float32 if dtype == np.float16 else np.float16) if op == "convert" else dtype
            )
            lanes = 64 if op == "convert" or dtype == np.float32 else 128
            length = r * lanes
            expected = reference(op, x[:length].astype(float), y[:length].astype(float), lanes, n)
            actual = dst.cpu().numpy().view(target)[:, : len(expected)]
            tol = 0.006 if op in ("rsqrt", "rec") else 0.002 if target == np.float16 else 2e-6
            np.testing.assert_allclose(
                actual,
                np.broadcast_to(expected, actual.shape),
                rtol=tol,
                atol=1e-7,
                err_msg=f"{op} {dtype} {r} {n}",
            )

    configs = [
        (op, dtype, phase)
        for op in args.ops
        for dtype in (np.float32, np.float16)
        for phase in PHASES.get(op, (1,))
    ]
    for op, dtype, phase in configs:
        for r in (63, max(REPEATS)):
            launch(op, dtype, phase, r, 3, -1)
    print("Verified", len(configs), "operation/dtype/layout combinations", flush=True)
    plans = [(*c, r) for c in configs for r in REPEATS]
    order = random.Random(19)
    for step in range(args.rounds):
        order.shuffle(plans)
        for op, dtype, phase, r in plans:
            for n in (256, 2048) if step % 2 == 0 else (2048, 256):
                launch(op, dtype, phase, r, n, step)
    torch.npu.synchronize()
    with (out / "launches.csv").open("w") as f:
        csv.writer(f).writerows(launches)


def analyze(out):
    (path,) = out.rglob("op_summary*.csv")
    with path.open() as f:
        stats = [r for r in csv.DictReader(f) if r["Op Name"] == "vector_rate"]
    with (out / "launches.csv").open() as f:
        launches = list(csv.reader(f))
    if not stats or len(stats) != len(launches):
        raise ValueError(f"PMU task count {len(stats)} vs launches {len(launches)}")
    stats.sort(key=lambda r: float(r["Task Start Time(us)"]))
    meta = json.loads((out / "env.json").read_text())["args"]
    ids = {(r["Device_id"], r["Stream ID"], r["Task ID"]) for r in stats}
    if len(ids) != len(stats) or any(int(r["Block Num"]) != meta["cores"] for r in stats):
        raise ValueError("ambiguous task IDs or unexpected core count")
    pairs = {}
    for (op, dtype, phase, reps, loops, step), row in zip(launches, stats, strict=True):
        if step == "-1":
            continue
        cycles = int(row["aiv_total_cycles"])
        if row["Task Type"] != "AI_VECTOR_CORE" or not 0 < cycles < 2**64 - 1:
            raise ValueError("invalid vector counter")
        key = (op, dtype, int(phase), int(reps), int(step))
        pairs.setdefault(key, {})[int(loops)] = cycles / int(row["Block Num"])
    cost = {}
    for (op, dtype, phase, reps, _), counts in pairs.items():
        # Same panel, two loop lengths. Cancel setup, DMA and drain.
        c = (counts[2048] - counts[256]) / (2048 - 256)
        cost.setdefault((op, dtype, phase), {}).setdefault(reps, []).append(c)
    with (out / "rates.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "op",
                "dtype",
                "phase",
                "lanes",
                "cycles_per_repeat",
                "fixed_cycles",
                "odd_repeat_cycles",
                "elements_per_cycle",
                "cycles_per_64",
                "max_residual_cycles",
            ]
        )
        for (op, dtype, phase), samples in sorted(cost.items()):
            if any(len(samples[r]) != meta["rounds"] for r in REPEATS):
                raise ValueError("missing paired measurement")
            t = np.array([np.median(samples[r]) for r in REPEATS])
            # An odd tail can cost an extra half cycle when a pair of
            # repeats retires together. Fit this effect independently.
            r = np.array(REPEATS)
            design = np.column_stack((r, np.ones_like(r), r % 2))
            fit, *_ = np.linalg.lstsq(design, t, rcond=None)
            slope, intercept, odd = fit
            if slope <= 0:
                raise ValueError(f"invalid throughput for {op} {dtype}")
            resid = max(abs(t - design @ fit))
            lanes = 64 if dtype == "float32" or op == "convert" else 128
            w.writerow(
                [
                    op,
                    dtype,
                    phase,
                    lanes,
                    slope,
                    intercept,
                    odd,
                    lanes / slope,
                    slope * 64 / lanes,
                    resid,
                ]
            )
    print(out / "rates.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, help="new output directory")
    p.add_argument("--cores", type=int, choices=range(1, 41), default=1)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--ops", nargs="+", choices=OPS, default=OPS)
    p.add_argument("--collect", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.rounds < 1 or len(set(args.ops)) != len(args.ops):
        p.error("use positive rounds and distinct operations")
    dest = Path(args.out).resolve()
    if args.collect:
        with loaded(dest, "vector_rate", args) as kernel:
            collect(args, dest, kernel)
    else:
        build(dest, __file__)
        subprocess.run(
            [
                "msprof",
                f"--output={dest}",
                "--task-time=on",
                "--aic-metrics=PipeUtilization",
                sys.executable,
                str(dest / "vector_rate.py"),
                "--collect",
                *sys.argv[1:],
            ],
            check=True,
        )
        analyze(dest)
