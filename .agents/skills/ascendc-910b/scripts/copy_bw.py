#!/usr/bin/env python3
"""910B3 hot-copy and 1C2V handoff probes. Run on one leased, visible NPU."""

import argparse
import csv
import ctypes as C
import hashlib
import json
import os
import random
import subprocess
from pathlib import Path
from typing import NamedTuple

import numpy as np

# Numeric order matches enum Op in copy_bw.asc.
L1 = ("gm_l1", "nd_nz", "nd_batch", "gm_tile")
MTE1 = ("l1_a", "l1_b", "trans_a", "trans_b", "load3_a", "load3_bt")
L0 = ("gm_a", "gm_b") + MTE1
VECTOR = ("v_read", "v_write", "v_copy", "v_rw")
MIXED = ("mix_read", "mix_copy", "mix_nz", "mix_rw", "relay", "relay_nz")
OPS = L1 + L0 + VECTOR + MIXED
K = 1024


class Case(NamedTuple):
    op: str
    kib: int
    cols: int = 256
    stride: int = 1
    slots: int = 2
    ring_kib: int = 256
    pad_kib: int = 0
    offset: int = 0

    def validate(self):
        # The device uses bit masks for ring wrap and 16x16 FP16 fractals.
        def power2(n):
            return n > 0 and n & (n - 1) == 0

        if not all(power2(n) for n in (self.kib, self.ring_kib, self.stride, self.cols)):
            raise ValueError(self)
        if self.kib * self.stride > self.ring_kib or self.cols < 16:
            raise ValueError(self)
        if self.op in L0 or self.op == "gm_tile":
            if self.kib > 64 or self.kib * self.stride > 256:
                raise ValueError(self)
        elif self.op in VECTOR + MIXED:
            if self.kib > (64 if self.op.endswith("_rw") else 128):
                raise ValueError(self)
        elif self.kib > 256:
            raise ValueError(self)
        if self.op.startswith("relay"):
            if not 1 <= self.slots <= 4 or self.kib * self.slots > self.ring_kib:
                raise ValueError(self)
        elif self.slots not in (1, 2):
            raise ValueError(self)
        matrix = self.op in ("nd_nz", "nd_batch", "mix_nz", "relay_nz", "load3_a", "load3_bt")
        if matrix and self.kib * K % (32 * self.cols):
            raise ValueError(self)

    def traffic(self):
        # Multiples of group size. A vector lane moves half the group size.
        if self.op in MTE1:
            return (0, 0, 1)
        if self.op == "v_write":
            return (0, 1, 0)
        if self.op in ("v_copy", "v_rw"):
            return (1, 1, 0)
        if self.op == "mix_read":
            return (2, 0, 0)
        if self.op in MIXED:
            return (2, 1, 0)
        return (1, 0, 0)


def cases(suite):
    if suite == "smoke":
        for op in OPS:
            yield Case(op, 32, 64)
    if suite == "scale":
        for op in OPS:
            yield Case(op, 64)
    if suite in ("all", "cube"):
        for op in L1 + L0:
            for kb in (1, 4, 8, 16, 32, 64, 128, 256):
                if kb > 64 and op in ("gm_tile",) + L0:
                    continue
                yield Case(op, kb, min(256, kb * 32) if op in L1 else min(64, kb * 32))
        for cols in (16, 32, 64, 128, 256, 512, 1024):
            for op in ("nd_nz", "nd_batch"):
                yield Case(op, 128, cols)
        for stride in (2, 4):
            for op in ("gm_l1", "gm_tile", "nd_batch", "l1_a", "l1_b", "gm_a", "gm_b"):
                yield Case(op, 32, 256, stride)
    if suite in ("all", "l2"):
        for kb in (4, 16, 32, 64, 128):
            for op in ("gm_l1", "v_read", "v_write", "v_copy", "mix_read", "mix_copy", "mix_nz"):
                yield Case(op, kb, min(256, kb * 32))
            yield Case("v_copy", kb, min(256, kb * 32), slots=1)
        for op in ("v_rw", "mix_rw"):
            for kb in (4, 16, 32, 64):
                yield Case(op, kb)
        for op in ("gm_l1", "nd_nz", "nd_batch", "v_read", "mix_copy", "mix_nz"):
            for off in (32, 128, 256):
                yield Case(op, 64, offset=off)
            for ring in (256, 512, 1024, 2048, 4096, 8192, 16384):
                yield Case(op, 64, ring_kib=ring)
            for pad in (0, 16):
                yield Case(op, 64, pad_kib=pad)
        for op in ("gm_l1", "v_read", "mix_copy", "mix_nz"):
            for cols in (16, 32, 64, 128, 256, 512):
                yield Case(op, 64, cols, stride=2)
    if suite in ("all", "relay"):
        for op in ("relay", "relay_nz"):
            for kb in (16, 32, 64, 128):
                for slots in range(1, 5):
                    yield Case(op, kb, slots=slots, ring_kib=512)


def compile_kernel(out):
    src = Path(__file__).with_suffix(".asc").resolve()
    # Preserve the source used for this run alongside the compiler output.
    (out / src.name).write_bytes(src.read_bytes())
    src = out / src.name
    (out / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    commands = [
        [
            "bisheng",
            "-O3",
            "-std=c++17",
            "-x",
            "asc",
            "--npu-arch=dav-2201",
            "--cce-aicore-only",
            "--cce-auto-sync=off",
            "-c",
            str(src),
            "-o",
            "transfer.rel.o",
        ],
        [
            "ld.lld",
            "-m",
            "aicorelinux",
            "-Ttext",
            "0",
            "--no-mmap-output-file",
            "transfer.rel.o",
            "-o",
            "transfer.o",
        ],
    ]
    (out / "compiler.txt").write_text(subprocess.check_output(["bisheng", "--version"], text=True))
    for cmd in commands:
        subprocess.run(cmd, check=True, cwd=out)
    return (out / "transfer.o").read_bytes()


def require(code):
    if code != 0:
        raise RuntimeError(f"AscendCL error {code}")


def reference(case, source):
    """Return the expected final panel as bytes, including NZ or L0 layout."""
    b = case.kib * K
    if case.op == "gm_tile":
        return source.reshape(-1, 256)[:: case.stride].copy().view(np.uint8).reshape(b)
    if case.op in L0:
        f = source.reshape(-1, 16, 16)[:: case.stride]
        if case.op.startswith("load3"):
            f = f.reshape(case.cols // 16, -1, 16, 16).transpose(1, 0, 2, 3).reshape(-1, 16, 16)
        if case.op.startswith("trans") or case.op == "load3_bt":
            f = f.transpose(0, 2, 1)
        if case.op.endswith(("b", "bt")):
            f = f.transpose(2, 0, 1)
        return np.ascontiguousarray(f, dtype=np.float32).view(np.uint8).reshape(-1)
    nd = source.reshape(-1, case.cols)[:: case.stride]
    if case.op in ("nd_nz", "nd_batch", "mix_nz", "relay_nz"):
        nd = nd.reshape(-1, case.cols // 16, 16).transpose(1, 0, 2)
    return np.ascontiguousarray(nd).view(np.uint8).reshape(b)


def run(args, out, binary, plans):
    import torch
    import torch_npu

    torch.npu.set_device(0)
    torch.set_num_threads(1)
    stream = C.c_void_p(torch.npu.current_stream().npu_stream)
    acl = C.CDLL("libascendcl.so")
    handle, fn = C.c_void_p(), C.c_void_p()
    require(acl.aclrtBinaryLoadFromData(binary, C.c_size_t(len(binary)), None, C.byref(handle)))
    require(acl.aclrtBinaryGetFunction(handle, b"transfer", C.byref(fn)))
    groups = args.groups

    def pitch(c):
        extra = c.kib if c.op in ("v_rw", "mix_rw") else 0
        return (c.ring_kib + c.pad_kib + extra) * K

    cap = max(pitch(c) * groups + 512 for c in plans)
    rng = np.random.default_rng(23)
    raw = rng.integers(-256, 257, size=cap // 2, dtype=np.int16).astype(np.float16)
    x = torch.from_numpy(raw).npu()
    v = torch.from_numpy(-raw).npu()
    y = torch.empty_like(x)
    check_out = torch.empty(groups * 512 * K, dtype=torch.uint8, device="npu")
    eye = torch.eye(16, dtype=torch.float16).npu()
    for t in (x, v, y):
        if t.data_ptr() % 512:
            raise RuntimeError("Expected a 512 B aligned allocation")
    a, z, elapsed = C.c_void_p(), C.c_void_p(), C.c_float()
    for event in (a, z):
        require(acl.aclrtCreateEvent(C.byref(event)))
    meta = {
        "device": torch.npu.get_device_name(0),
        "torch": torch.__version__,
        "npu": torch_npu.__version__,
        "visible": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "args": vars(args),
        "binary_sha256": hashlib.sha256(binary).hexdigest(),
    }
    (out / "env.json").write_text(json.dumps(meta, indent=2))
    torch.npu.synchronize()

    def launch(c, n, verify=False):
        b = c.kib * K
        mask = c.ring_kib // (c.kib * c.stride) - 1
        params = (C.c_uint64 * 14)(
            x.data_ptr() + c.offset,
            v.data_ptr() + c.offset,
            y.data_ptr(),
            check_out.data_ptr(),
            eye.data_ptr(),
            OPS.index(c.op),
            b,
            n,
            mask,
            c.slots,
            c.cols,
            c.stride,
            pitch(c),
            verify,
        )
        require(
            acl.aclrtLaunchKernelWithHostArgs(
                fn, groups, stream, None, params, C.c_size_t(C.sizeof(params)), None, C.c_size_t(0)
            )
        )

    def verify(c, n):
        b, step = c.kib * K, pitch(c)
        check_out.fill_(255)
        y[: groups * step // 2].fill_(float("nan"))
        torch.npu.synchronize()
        launch(c, n, True)
        torch.npu.synchronize()
        mask = c.ring_kib // (c.kib * c.stride) - 1

        def panel(g, i):
            start = (g * step + c.offset + (i & mask) * b * c.stride) // 2
            return raw[start : start + b * c.stride // 2]

        if c.op not in VECTOR:
            width = b * (2 if c.op in L0 else 1)
            actual = check_out[: groups * 2 * b].cpu().numpy().reshape(groups, 2 * b)
            for g in range(groups):
                src = panel(g, 0 if c.op in L0 else n - 1)
                expected = reference(c, -src if c.op.startswith("relay") else src)
                np.testing.assert_array_equal(actual[g, :width], expected, err_msg=str(c))
        if c.op in VECTOR + MIXED:
            read = c.op in ("v_read", "mix_read")
            loc = {
                0 if read else i % c.slots if c.op.startswith("relay") else i & mask: i
                for i in range(n)
            }
            if c.op in ("v_rw", "mix_rw"):
                loc = dict.fromkeys(loc, 0)
                loc[mask + 1] = n - 1
            result = (
                y[: groups * step // 2].view(groups, -1)[:, : (max(loc) + 1) * b // 2].cpu().numpy()
            )
            for slot, i in loc.items():
                for g in range(groups):
                    p = panel(g, 0 if c.op == "v_write" else i)
                    expected = -p.reshape(-1, c.cols)[:: c.stride].reshape(-1)
                    np.testing.assert_array_equal(
                        result[g, slot * b // 2 : (slot + 1) * b // 2], expected, err_msg=str(c)
                    )

    for c in plans:
        counts = (1, c.slots, c.slots + 1, 7, 8) if c.op.startswith("relay") else (7,)
        for n in counts:
            verify(c, n)
    print(f"Verified {len(plans)} cases on {groups} groups", flush=True)
    samples = {c: [] for c in plans}
    rand = random.Random(71)
    with (out / "times.jsonl").open("w") as log:
        for r in range(-2, args.rounds):
            rand.shuffle(plans)
            for c in plans:
                iters = args.mib * K // c.kib
                # Queue a primer outside the event pair to keep the device fed.
                launch(c, max(1, iters // 4))
                require(acl.aclrtRecordEvent(a, stream))
                launch(c, iters)
                require(acl.aclrtRecordEvent(z, stream))
                require(acl.aclrtSynchronizeStream(stream))
                if r >= 0:
                    require(acl.aclrtEventElapsedTime(C.byref(elapsed), a, z))
                    ms = elapsed.value
                    if not np.isfinite(ms) or ms <= 0:
                        raise ValueError(f"invalid event time {ms} for {c}")
                    samples[c].append(ms)
                    print(json.dumps({"case": c._asdict(), "round": r, "ms": ms}), file=log)
    for event in (a, z):
        require(acl.aclrtDestroyEvent(event))
    require(acl.aclrtBinaryUnLoad(handle))
    with (out / "summary.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                *Case._fields,
                "groups",
                "iters",
                "read",
                "write",
                "mte1",
                "p10_ms",
                "median_ms",
                "p90_ms",
                "TBs",
            ]
        )
        for c, times in samples.items():
            iters = args.mib * K // c.kib
            sizes = [i * iters * groups * c.kib * K for i in c.traffic()]
            lo, mid, hi = np.percentile(times, [10, 50, 90])
            w.writerow([*c, groups, iters, *sizes, lo, mid, hi, sum(sizes) / mid / 1e9])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="new directory for binary and samples")
    parser.add_argument("--groups", type=int, choices=range(1, 21), default=20)
    parser.add_argument(
        "--suite", choices=["smoke", "scale", "cube", "l2", "relay", "all"], default="smoke"
    )
    parser.add_argument("--ops", nargs="+", choices=OPS)
    parser.add_argument("--mib", type=int, default=64, help="MiB per group per leg")
    parser.add_argument("--rounds", type=int, default=9)
    args = parser.parse_args()
    plans = list(dict.fromkeys(c for c in cases(args.suite) if not args.ops or c.op in args.ops))
    if not plans or args.rounds < 1 or not 1 <= args.mib <= 512:
        parser.error("select at least one case, positive rounds and 1..512 MiB")
    for case in plans:
        case.validate()
    dest = Path(args.out).resolve()
    dest.mkdir(parents=True)
    run(args, dest, compile_kernel(dest), plans)
    print(dest / "summary.csv")
