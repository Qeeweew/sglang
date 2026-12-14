#!/usr/bin/env python3
"""Reduce one CANN 9.1 op_summary CSV. Keep role time, task time and traffic separate."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def total(rows, key):
    values = [float(r[key]) for r in rows]
    if any(not math.isfinite(v) or v < 0 or v >= 2**64 - 1 for v in values):
        raise ValueError(f"invalid counter: {key}")
    return sum(values)


def summarize(path, name, skip=0, count=None):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if name in r["Op Name"]]
    if not rows or skip < 0 or skip >= len(rows):
        raise ValueError("no matching tasks after skipping warmup")
    identity = {
        tuple(r[k] for k in ("Device_id", "Stream ID", "Op Name", "Task Type")) for r in rows
    }
    if len(identity) != 1:
        raise ValueError("select one kernel on one stream and device")
    rows.sort(key=lambda r: float(r["Task Start Time(us)"]))
    rows = rows[skip:]
    if count is not None and len(rows) != count:
        raise ValueError(f"expected {count} tasks, got {len(rows)}")
    if len({r["Task ID"] for r in rows}) != len(rows):
        raise ValueError("duplicate task IDs; narrow the capture window")
    us = total(rows, "Task Duration(us)")
    if us <= 0:
        raise ValueError("non-positive task duration sum")
    t = [float(r["Task Duration(us)"]) for r in rows]
    span = float(rows[-1]["Task Start Time(us)"]) + t[-1] - float(rows[0]["Task Start Time(us)"])
    out = {
        "device_stream_kernel_type": next(iter(identity)),
        "count": len(t),
        "sum_us": us,
        "span_us": span,
        "median_us": statistics.median(t),
    }
    for role, base in (("aic", "aicore_time(us)"), ("aiv", "aiv_time(us)")):
        if base not in rows[0] or all(r[base] in ("", "N/A") for r in rows):
            continue
        active = total(rows, base)
        if not active:
            continue
        record = {"mean_active_sum_us": active, "active_pct_of_task": 100 * active / us}
        for pipe in ("mte1", "mte2", "mte3", "mac", "vec", "fixpipe", "scalar"):
            key = f"{role}_{pipe}_time(us)"
            if key in rows[0] and not all(r[key] in ("", "N/A") for r in rows):
                value = total(rows, key)
                record[pipe] = {
                    "us": value,
                    "role_pct": 100 * value / active,
                    "task_pct": 100 * value / us,
                }
        out[role] = record

    # CANN 9.1 arch2201 MemoryAccess exports KiB under a KB label.
    by_role = {}
    for role in ("aic", "aiv"):
        if role not in out:
            continue
        for op in ("read", "write"):
            key = f"{role}_{op}_main_memory_datas(KB)"
            if key in rows[0]:
                by_role[f"{role}_{op}"] = 1024 * total(rows, key)
    if by_role:
        if len(by_role) != 2 * sum(role in out for role in ("aic", "aiv")):
            raise ValueError("partial MemoryAccess counters for an active role")
        out["core_side_bytes"] = by_role
        out["core_side_GBps"] = {
            op: sum(v for k, v in by_role.items() if k.endswith(op)) / (us * 1000)
            for op in ("read", "write")
        }
        endpoints = ("aic_GM_to_L1", "aic_L0C_to_GM", "aiv_GM_to_UB", "aiv_UB_to_GM")
        out["dma_bytes"] = {
            k: 1024 * total(rows, f"{k}_datas(KB)")
            for k in endpoints
            if k[:3] in out and f"{k}_datas(KB)" in rows[0]
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--kernel", required=True, help="unique substring of Op Name")
    p.add_argument("--skip", type=int, default=0, help="matching warmup tasks")
    p.add_argument("--expect", type=int, help="require this many remaining tasks")
    a = p.parse_args()
    print(json.dumps(summarize(a.csv, a.kernel, a.skip, a.expect), indent=2, allow_nan=False))
