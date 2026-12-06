"""Calibration-free BF16 -> QuaRot H32 + signed INT4 G32 exporter for Qwen4 MoE models.

Source checkpoints remain read-only; untouched shards are hard-linked on the same filesystem.
Only routed target experts (model.language_model.layers.{L}.mlp.experts.{gate_up_proj,down_proj})
are quantized. Hyper-connections, router gates, shared experts, attention (GDN/QSA), PLE, vision,
and MTP layers are preserved byte-for-byte.
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import struct
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np

FORMAT = "quarot_h32_int4_g32_v1"
EXPERT_KEY = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$"
)


def read_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as stream:
        (length,) = struct.unpack("<Q", stream.read(8))
        return json.loads(stream.read(length)), length + 8


def prepare_worker(threads: int) -> None:
    cpus = sorted(os.sched_getaffinity(0))
    slot = mp.current_process()._identity[-1] - 1
    start = (slot * threads) % len(cpus)
    os.sched_setaffinity(0, (cpus * 2)[start : start + threads])


@cache
def load_fitter(library: Path):
    fn = ctypes.CDLL(str(library)).export_g32_bf16
    fn.argtypes = [
        ctypes.c_void_p,  # src_bf16
        ctypes.c_void_p,  # packed
        ctypes.c_void_p,  # metadata
        ctypes.c_int,     # experts
        ctypes.c_int,     # rows
        ctypes.c_int,     # depth
        ctypes.c_int,     # threads
        ctypes.c_int,     # is_gate_up
        ctypes.c_int,     # interleaved
        ctypes.c_int,     # input_sign_fold
        ctypes.c_int,     # mid_sign_fold
    ]
    fn.restype = ctypes.c_int
    return fn


def process_shard(args):
    src, dst, lib, threads, interleaved, input_sign_fold, mid_sign_fold = args
    source, start = read_header(src)
    meta = source.pop("__metadata__", None)
    keys = sorted(source, key=lambda name: source[name]["data_offsets"][0])

    if not any(EXPERT_KEY.fullmatch(k) for k in keys):
        if not dst.exists():
            os.link(src, dst)
        if not os.path.samefile(src, dst):
            raise ValueError(f"destination shard is not a hard-link of original: {dst}")
        return src.stat().st_size - start, {}

    plan: dict[str, dict] = {}
    remaps: dict[str, tuple[str, str]] = {}
    cursor = 0
    for key in keys:
        record = source[key]
        dtype, shape = record["dtype"], record["shape"]
        first, last = record["data_offsets"]
        size = last - first
        match = EXPERT_KEY.fullmatch(key)
        if not match:
            plan[key] = dict(dtype=dtype, shape=shape, data_offsets=[cursor, cursor + size])
            cursor += size
            continue

        _, proj = match.groups()
        if dtype != "BF16" or len(shape) != 3:
            raise ValueError(f"expected 3D BF16 expert tensor for {key}, got {dtype} {shape}")
        experts, rows, depth = (int(x) for x in shape)
        if depth % 64 != 0 or rows % 64 != 0 or size != experts * rows * depth * 2:
            raise ValueError(f"unsupported expert tensor geometry for {key}: {shape} ({size}B)")
        if proj == "gate_up_proj":
            inter = rows // 2
            if rows % 2 != 0 or (interleaved and inter % 256 != 0) or inter % 64 != 0:
                raise ValueError(
                    f"invalid gate_up_proj intermediate size {inter} for interleaved={interleaved}"
                )

        w_key = key + ".weight"
        s_key = key + ".scale"
        w_shape = [experts, rows, depth // 2]
        s_shape = [experts, rows, depth // 64 + 4]
        w_size = math.prod(w_shape)
        s_size = math.prod(s_shape)
        plan[w_key] = dict(dtype="U8", shape=w_shape, data_offsets=[cursor, cursor + w_size])
        cursor += w_size
        plan[s_key] = dict(dtype="U8", shape=s_shape, data_offsets=[cursor, cursor + s_size])
        cursor += s_size
        remaps[key] = (w_key, s_key)

    if dst.exists():
        old, base = read_header(dst)
        old.pop("__metadata__", None)
        if old != plan or dst.stat().st_size != base + cursor:
            raise ValueError(f"incompatible completed shard: {dst}")
        return cursor, remaps

    header_obj = dict(plan)
    if meta is not None:
        header_obj["__metadata__"] = meta
    packed_header = json.dumps(header_obj, separators=(",", ":")).encode()
    packed_header += b" " * (-len(packed_header) % 8)

    temp = dst.with_suffix(".partial")
    with temp.open("wb") as stream:
        stream.write(struct.pack("<Q", len(packed_header)))
        stream.write(packed_header)
        stream.truncate(stream.tell() + cursor)

    origin = np.memmap(src, mode="r", offset=start, dtype="u1")
    target = np.memmap(temp, mode="r+", offset=len(packed_header) + 8, dtype="u1")

    def view(blob, spec, name, dtype="u1"):
        first, last = spec[name]["data_offsets"]
        return blob[first:last].view(dtype).reshape(spec[name]["shape"])

    fitter = load_fitter(lib)
    t0 = time.monotonic()
    for key in keys:
        match = EXPERT_KEY.fullmatch(key)
        if not match:
            first, last = source[key]["data_offsets"]
            left, right = plan[key]["data_offsets"]
            target[left:right] = origin[first:last]
            continue

        _, proj = match.groups()
        is_gate_up = 1 if proj == "gate_up_proj" else 0
        w_key, s_key = remaps[key]
        src_arr = view(origin, source, key, "<u2")
        dst_pack = view(target, plan, w_key, "u1")
        dst_meta = view(target, plan, s_key, "u1")
        experts, rows, depth = src_arr.shape

        # For gate_up_proj: input basis is H32 (input_sign_fold=0 unless enabled),
        # and up rows fold mid sign D (mid_sign_fold=1).
        # For down_proj: input basis is mid = D*H32 (when mid_sign_fold=1), no output sign fold.
        rc = fitter(
            src_arr.ctypes.data,
            dst_pack.ctypes.data,
            dst_meta.ctypes.data,
            int(experts),
            int(rows),
            int(depth),
            int(threads),
            int(is_gate_up),
            int(interleaved if is_gate_up else 0),
            int(input_sign_fold if is_gate_up else mid_sign_fold),
            int(mid_sign_fold if is_gate_up else 0),
        )
        if rc != 0:
            raise ValueError(f"export_g32_bf16 failed (rc={rc}) for {key}")

    target.flush()
    del target
    del origin
    os.replace(temp, dst)
    dt = time.monotonic() - t0
    print(
        f"finished {dst.name}: {len(remaps)} expert tensors, {cursor / 2**20:.1f} MiB ({dt:.1f}s)",
        flush=True,
    )
    return cursor, remaps


def export_model(args, src: Path, dst: Path) -> None:
    idx_name = "model.safetensors.index.json"
    index = json.loads((src / idx_name).read_text())
    config = json.loads((src / "config.json").read_text())
    text_cfg = config.get("text_config", config)
    inter_size = int(text_cfg["moe_intermediate_size"])

    if args.interleaved is None:
        interleaved = (inter_size % 256) == 0
    else:
        interleaved = bool(args.interleaved)
    if interleaved and inter_size % 256 != 0:
        raise ValueError(f"--interleaved requires moe_intermediate_size % 256 == 0, got {inter_size}")

    input_sign_fold = False
    mid_sign_fold = not args.no_mid_sign_fold

    files = sorted(set(index["weight_map"].values()))
    if (dst / "config.json").exists():
        raise FileExistsError(f"refusing to overwrite a published checkpoint: {dst}")

    stamp = dst / ".g32-source.json"
    manifest = {
        "format": FORMAT,
        "source": str(src),
        "interleaved": interleaved,
        "input_sign_folded": input_sign_fold,
        "mid_sign_folded": mid_sign_fold,
        "index": hashlib.sha256((src / idx_name).read_bytes()).hexdigest(),
        "exporter": hashlib.sha256(
            Path(__file__).read_bytes() + args.library.read_bytes()
        ).hexdigest(),
        "shards": {name: (src / name).stat().st_mtime_ns for name in files},
    }
    if stamp.exists():
        if json.loads(stamp.read_text()) != manifest:
            raise ValueError("partial export belongs to a different source, config, or fitter")
    elif any(path.name != ".g32-export.lock" for path in dst.iterdir()):
        raise FileExistsError(f"refusing to reuse an unrelated non-empty directory: {dst}")
    else:
        stamp.write_text(json.dumps(manifest, indent=2))

    print(
        f"Exporting {src.name} -> {dst.name}: {len(files)} shards, "
        f"interleaved={interleaved}, input_sign_folded={input_sign_fold}, "
        f"mid_sign_folded={mid_sign_fold}, workers={args.workers}, threads={args.threads}",
        flush=True,
    )
    t_start = time.monotonic()
    shard_args = [
        (
            src / name,
            dst / name,
            args.library.resolve(),
            args.threads,
            interleaved,
            input_sign_fold,
            mid_sign_fold,
        )
        for name in files
    ]
    total_bytes = 0
    all_remaps: dict[str, tuple[str, str]] = {}
    with ProcessPoolExecutor(
        args.workers, initializer=prepare_worker, initargs=(args.threads,)
    ) as pool:
        for size_bytes, remaps in pool.map(process_shard, shard_args):
            total_bytes += size_bytes
            all_remaps.update(remaps)

    # Copy all non-shard files (tokenizer, templates, etc.).
    shard_set = set(files)
    for path in src.iterdir():
        if path.name in shard_set or path.name in (idx_name, "config.json"):
            continue
        dest = dst / path.name
        if path.is_dir():
            shutil.copytree(path, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(path, dest)

    # Rewrite model.safetensors.index.json weight_map for split .weight / .scale keys.
    weight_map = index["weight_map"]
    for old_key, (w_key, s_key) in all_remaps.items():
        shard_name = weight_map.pop(old_key)
        weight_map[w_key] = shard_name
        weight_map[s_key] = shard_name
    index.setdefault("metadata", {})["total_size"] = total_bytes

    # Write explicit QuaRot G32 metadata into text_config.
    text_cfg["quarot_g32_format"] = FORMAT
    text_cfg["quarot_g32_interleaved"] = interleaved
    text_cfg["quarot_g32_input_sign_folded"] = input_sign_fold
    text_cfg["quarot_g32_mid_sign_folded"] = mid_sign_fold

    for name, obj in ((idx_name, index), ("config.json", config)):
        temp = dst / (name + ".partial")
        temp.write_text(json.dumps(obj, indent=2) + "\n")
        temp.replace(dst / name)

    dt = time.monotonic() - t_start
    print(
        f"Published {dst}: {len(files)} shards, {len(all_remaps)} expert tensors quantized, "
        f"{total_bytes / 2**30:.2f} GiB total tensor bytes in {dt:.1f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=20)
    parser.add_argument(
        "--interleaved",
        type=lambda v: v.lower() in ("1", "true", "yes"),
        default=None,
        help="Override 8x32 gate/up row interleaving (default: auto from moe_intermediate_size %% 256 == 0)",
    )
    parser.add_argument(
        "--no-mid-sign-fold",
        action="store_true",
        help="Disable folding random sign D into up_proj / down_proj",
    )
    args = parser.parse_args()
    src, dst = args.source.resolve(), args.destination.resolve()
    if (
        src == dst
        or src in dst.parents
        or dst in src.parents
        or not args.library.is_file()
    ):
        raise ValueError(
            "expected a separate destination directory and a compiled export_g32_bf16 shared library"
        )
    if min(args.threads, args.workers) <= 0:
        raise ValueError("worker and thread counts must be positive")
    dst.mkdir(parents=True, exist_ok=True)
    with (dst / ".g32-export.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        export_model(args, src, dst)


if __name__ == "__main__":
    main()
