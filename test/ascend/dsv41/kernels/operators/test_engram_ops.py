"""Engram hash, history commit, gate math, boundaries, and Graph stress tests."""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path

import numpy as np
import sglang
import torch
import torch_npu  # noqa: F401
from dsv41.kernels.references.engram import (
    check as check_engram_table,
    reference as engram_table_reference,
)
from dsv41.kernels.references.engram_hash import (
    oracle_commit,
    oracle_gate,
    oracle_hash,
)
from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.engram import (
    EngramTable,
    HostBuffer,
)
from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.engram_ops import (
    EngramOps,
    HashParameters,
)
from sglang.srt.hardware_backend.npu.dsv41.kernels.paths import native_library_path


def _case_hash(op, p, params, counts, histories, records):
    total, batch = sum(counts), len(counts)
    cu = torch.tensor([0] + list(np.cumsum(counts)), dtype=torch.int32)
    slots = torch.arange(batch, dtype=torch.int32)
    history = torch.zeros((batch + 1, 3), dtype=torch.int32)
    if batch:
        history[:, :3] = torch.randint(
            0, len(p["token_map"]), (batch + 1, 3), dtype=torch.int32
        )
    ids = torch.randint(0, len(p["token_map"]), (total,), dtype=torch.int32)
    pos = (
        torch.cat(
            [torch.arange(old, old + n) for old, n in zip(histories, counts)]
        ).long()
        if batch
        else torch.empty(0, dtype=torch.int64)
    )
    active = (torch.rand(total) > 0.15).int()
    if total > 6:
        ids[2] = p["image_id"]
        ids[4] = 1_000_003
    accepted = torch.tensor(
        [min(n, (b % 7)) for b, n in enumerate(counts)], dtype=torch.int32
    )
    cpu = [ids, pos, cu, slots, history, active]
    device = [x.npu() for x in cpu]
    storage = torch.full(
        (2 * total * 24 + 16,), -987654321, dtype=torch.int64, device="npu"
    )
    out = storage[: 2 * total * 24].view(2, total, 24)
    op.hash(*device, params, out=out)
    torch.testing.assert_close(out.cpu(), oracle_hash(*cpu, p), rtol=0, atol=0)
    assert torch.equal(device[4].cpu(), history), "hash modified accepted history"
    assert bool((storage[2 * total * 24 :].cpu() == -987654321).all())
    expected_history = oracle_commit(ids, cu, slots, accepted, history)
    op.commit(device[0], device[2], device[3], accepted.npu(), device[4])
    torch.testing.assert_close(device[4].cpu(), expected_history, rtol=0, atol=0)
    records.append({"kind": "hash_commit", "counts": counts, "status": "passed"})


def _graph_hash(op, p, params, records):
    counts, old = [0, 6, 2, 0, 1], [0, 10, 1, 0, 0]
    cu = torch.tensor([0] + list(np.cumsum(counts)), dtype=torch.int32)
    slots = torch.tensor([0, 3, 1, -1, 2], dtype=torch.int32)
    ids = torch.randint(0, len(p["token_map"]), (9,), dtype=torch.int32)
    positions = torch.cat(
        [torch.arange(prefix, prefix + n) for prefix, n in zip(old, counts)]
    ).long()
    history = torch.randint(0, len(p["token_map"]), (4, 3), dtype=torch.int32)
    active = torch.ones(9, dtype=torch.int32)
    cpu = [ids, positions, cu, slots, history, active]
    dev = [x.npu() for x in cpu]
    accepted = torch.tensor([0, 6, 0, 0, 1], dtype=torch.int32).npu()
    out = torch.empty((2, 9, 24), dtype=torch.int64, device="npu")
    hash_bound = op.bind_hash(*dev, params, out=out)
    commit_bound = op.bind_commit(dev[0], dev[2], dev[3], accepted, dev[4])
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        hash_bound()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        hash_bound()
        commit_bound()
    for generation in range(7):
        cpu[0] = torch.randint(0, len(p["token_map"]), (9,), dtype=torch.int32)
        if generation % 2 == 0:
            cpu[0][3] = p["image_id"]
        if generation == 3:
            cpu[2] = torch.tensor([0, 1, 1, 7, 9, 9], dtype=torch.int32)
            cpu[3] = torch.tensor([2, -1, 0, 1, 3], dtype=torch.int32)
            cpu[1] = torch.cat(
                [
                    torch.arange(prefix, prefix + int(end - begin))
                    for prefix, begin, end in zip(
                        (3, 0, 20, 5, 0), cpu[2][:-1], cpu[2][1:]
                    )
                ]
            ).long()
        n = cpu[2][1:] - cpu[2][:-1]
        commit = torch.minimum(n, torch.full_like(n, generation))
        accepted.copy_(commit)
        expected = oracle_hash(*cpu, p)
        history_expected = oracle_commit(cpu[0], cpu[2], cpu[3], commit, cpu[4])
        for dest, src in zip(dev, cpu):
            dest.copy_(src)
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(dev[4].cpu(), history_expected, rtol=0, atol=0)
        cpu[4] = history_expected
    del graph
    records.append(
        {"kind": "hash_graph", "accepted_prefixes": "0..6", "status": "passed"}
    )


def _gates(op, records, hidden=5120):
    for m in (0, 1, 2, 3, 4, 5, 6, 7, 8, 33, 257):
        x = torch.randn(m, 4, hidden).bfloat16()
        kv = torch.randn(m, 5 * hidden).bfloat16()
        qw, kw = [torch.randn(4, hidden).bfloat16() for _ in range(2)]
        active = (torch.arange(m) % 3 != 1).int()
        if m:
            x[0, 0].zero_()
            kv[0, :hidden].zero_()
            x[0, 1].fill_(1e-30)
            kv[0, hidden : 2 * hidden].fill_(1e-10)
        cpu = [x, kv, qw, kw, active]
        dev = [a.npu() for a in cpu]
        canary = torch.full(
            (m * 4 * hidden + 32,), 17.0, dtype=torch.bfloat16, device="npu"
        )
        out = canary[: m * 4 * hidden].view(m, 4, hidden)
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            for _ in range(2):
                op.gate(*dev, out=out)
        stream.synchronize()
        expected = oracle_gate(*cpu)
        torch.testing.assert_close(
            out.cpu().float(), expected.float(), atol=0.001, rtol=0.008
        )
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            op.gate(*dev, out=out)
        for _ in range(2):
            cpu = [
                torch.randn_like(a) if a.dtype != torch.int32 else 1 - a for a in cpu
            ]
            for dest, src in zip(dev, cpu):
                dest.copy_(src)
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
            expected = oracle_gate(*cpu)
            torch.testing.assert_close(
                out.cpu().float(), expected.float(), atol=0.001, rtol=0.008
            )
        del graph
        assert bool((canary[m * 4 * hidden :].cpu() == 17).all())
        records.append(
            {
                "kind": "gate",
                "hidden": hidden,
                "rows": m,
                "status": "passed",
                "max_abs": (out.cpu().float() - expected.float()).abs().max().item()
                if m
                else 0,
            }
        )


def _default_parameters():
    primes = np.arange(97, 145).reshape(2, 3, 8)
    return {
        "token_map": np.arange(257) % 113,
        "multipliers": np.array(
            [[13, 101, 717, 1397], [99, 32769, 65537, 131071]], dtype=np.int64
        ),
        "primes": primes,
        "offsets": np.cumsum(
            np.c_[np.zeros(2, dtype=np.int64), primes.reshape(2, 24)[:, :-1]], axis=1
        ),
        "pad_id": 2,
        "image_id": 256,
    }


def run_ops(op, model_parameters, records):
    torch.manual_seed(903)
    p = _default_parameters()
    if model_parameters:
        p = HashParameters.model_arrays()
        # Extract pure reference functions by AST, without importing its module
        # and hardware dependencies. Their source is read-only.
        source = Path(sglang.__file__).resolve().parent / "srt/layers/engram.py"
        tree = ast.parse(source.read_text())
        nodes = [
            x
            for x in tree.body
            if isinstance(x, ast.FunctionDef)
            and x.name in ("compute_hash_multipliers", "build_compressed_token_map")
        ]
        scope = {"torch": torch, "np": np}
        exec(
            compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), scope
        )
        expected = scope["compute_hash_multipliers"]((1, 14), 4, 99092)
        torch.testing.assert_close(
            torch.from_numpy(p["multipliers"]), expected, atol=0, rtol=0
        )
        from tokenizers import Tokenizer

        class TokenizerView:
            backend_tokenizer = Tokenizer.from_file(
                str(Path(os.environ["DSV41_MODEL_PATH"]) / "tokenizer.json")
            )

            def __len__(self):
                return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)

        expected_map, size = scope["build_compressed_token_map"](TokenizerView())
        assert size == 99092 and p["token_map"] == expected_map
    params = HashParameters(**p)
    before = len(records)
    for counts in (
        [],
        [0],
        [1],
        [2],
        [3],
        [4],
        [5],
        [6],
        [7],
        [8],
        [33],
        [257],
        [0, 3, 6, 2, 0, 1],
    ):
        _case_hash(op, p, params, counts, [i % 4 for i in range(len(counts))], records)
    _graph_hash(op, p, params, records)
    _gates(op, records, hidden=5120)
    _gates(op, records, hidden=256)
    return len(records) - before


def _hash_reference(ids, positions, cu, slots, history, active, arrays):
    """Python integer formula, including all-pad rows beyond the live Cu prefix."""
    result = torch.empty(2, len(ids), 24, dtype=torch.int64)

    def row(t, context):
        for layer in range(2):
            for n in (2, 3, 4):
                value = 0
                for lag in range(n):
                    value ^= context[lag] * int(arrays["multipliers"][layer, lag])
                for h in range(8):
                    column = (n - 2) * 8 + h
                    result[layer, t, column] = value % int(
                        arrays["primes"][layer, n - 2, h]
                    ) + int(arrays["offsets"][layer, column])

    for t in range(len(ids)):
        row(t, [int(arrays["pad_id"])] * 4)
    for b, slot in enumerate(slots.tolist()):
        for t in range(int(cu[b]), int(cu[b + 1])):
            enabled = 0 <= slot < len(history) and bool(active[t])
            context, blocked = [], not enabled
            for lag in range(4):
                if enabled:
                    local = t - int(cu[b])
                    token = (
                        int(ids[t - lag])
                        if lag <= local
                        else int(history[slot, 3 + local - lag])
                    )
                    blocked |= (
                        int(positions[t]) < lag
                        or token < 0
                        or token >= len(arrays["token_map"])
                    )
                    blocked |= token == arrays["image_id"] or token >= 1_000_000
                else:
                    token = 0
                context.append(
                    int(arrays["pad_id"])
                    if blocked
                    else int(arrays["token_map"][token])
                )
            row(t, context)
    return result


def _history_reference(ids, cu, slots, keep, history):
    result = history.clone()
    for b, slot in enumerate(slots.tolist()):
        begin, end, n = int(cu[b]), int(cu[b + 1]), int(keep[b])
        if not 0 <= slot < len(history) or not 0 < n <= end - begin:
            continue
        context = history[slot, :3].tolist() + ids[begin : begin + n].tolist()
        result[slot, :3] = torch.tensor(context[-3:], dtype=torch.int32)
        result[slot, 3:] = 0
    return result


def run_boundaries(op, model_parameters, records):
    before = len(records)
    arrays = (
        HashParameters.model_arrays()
        if (model_parameters or os.environ.get("DSV41_MODEL_PATH"))
        else _default_parameters()
    )
    params = HashParameters(**arrays)
    batch, slots_count = 83, 88
    counts = [i % 9 for i in range(batch)]
    cu = torch.tensor(
        [0] + list(torch.tensor(counts).cumsum(0).tolist()), dtype=torch.int32
    )
    total = int(cu[-1]) + 3  # deliberate graph-padding tail outside the live Cu
    slots = torch.randperm(batch).int()
    slots[2] = -1
    slots[5] = slots_count + 1
    history = torch.zeros(slots_count, 3, dtype=torch.int32)
    history[:, :3] = torch.randint(
        0, len(arrays["token_map"]), (slots_count, 3), dtype=torch.int32
    )
    ids = torch.randint(0, len(arrays["token_map"]), (total,), dtype=torch.int32)
    ids[1] = -3
    ids[7] = arrays["image_id"]
    ids[13] = 1_000_003
    positions = torch.cat(
        [torch.arange(b % 5, b % 5 + n) for b, n in enumerate(counts)]
        + [torch.arange(3)]
    ).long()
    active = torch.ones(total, dtype=torch.int32)
    active[-3:] = 0
    active[::13] = 0
    cpu = (ids, positions, cu, slots, history, active)
    device = [t.npu() for t in cpu]
    out_base = torch.full(
        (2 * total * 24 + 64,), -987654321, dtype=torch.int64, device="npu"
    )
    out = out_base[32:-32].view(2, total, 24)
    op.hash(*device, params, out=out)
    assert torch.equal(out.cpu(), _hash_reference(*cpu, arrays))
    assert torch.equal(device[4].cpu(), history)
    assert (out_base[:32].cpu() == -987654321).all() and (
        out_base[-32:].cpu() == -987654321
    ).all()
    keep = torch.tensor(
        [min(n, b % 7) for b, n in enumerate(counts)], dtype=torch.int32
    )
    keep[1] = -1
    keep[3] = counts[3] + 1
    op.commit(device[0], device[2], device[3], keep.npu(), device[4])
    assert torch.equal(
        device[4].cpu(), _history_reference(ids, cu, slots, keep, history)
    )
    records.append(
        {"kind": "boundaries", "case": "model-parameters/B83/guarded-hash-commit"}
    )

    # Independent original-basis equation: normalize first, then affine q/k,
    # rather than copying the native weighted-dot factorization.
    for m in (1, 2, 3, 4, 5, 6, 7, 8, 33, 257):
        x = torch.randn(m, 4, 5120).bfloat16()
        kv = torch.randn(m, 5 * 5120).bfloat16()
        qw, kw = [torch.randn(4, 5120).bfloat16() for _ in range(2)]
        active = (torch.arange(m) % 3 != 1).int()
        source = [t.npu() for t in (x, kv, qw, kw, active)]
        allocation = torch.full(
            (m * 4 * 5120 + 64,), 17.0, dtype=torch.bfloat16, device="npu"
        )
        output = allocation[32:-32].view(m, 4, 5120)
        op.gate(*source, out=output)
        h, key = x.double(), kv[:, :20480].reshape(m, 4, 5120).double()
        q = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-20) * qw.double()
        k = key * torch.rsqrt(key.square().mean(-1, keepdim=True) + 1e-20) * kw.double()
        dot = (q * k).sum(-1) / (5120**0.5)
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        gate[active == 0] = 0
        expected = (h + gate[:, :, None] * kv[:, 20480:].double()[:, None]).bfloat16()
        torch.testing.assert_close(
            output.cpu().float(), expected.float(), atol=0.001, rtol=0.008
        )
        assert (allocation[:32].cpu() == 17).all() and (
            allocation[-32:].cpu() == 17
        ).all()
        records.append(
            {
                "kind": "boundaries",
                "case": f"original-basis-FP64/M{m}/canaries",
                "max_abs": (output.cpu().float() - expected.float()).abs().max().item(),
            }
        )
    return len(records) - before


def run_hash_arithmetic(op):
    torch.manual_seed(910141)
    cases = 0
    for rows, layers in ((1, 2), (6, 2), (257, 2), (257, 3), (2048, 1)):
        history_tokens, heads, vocab = 5, 9, 63
        prime_edges = torch.tensor(
            [1, 2, 3, 97, 2**31 - 1, 2**32 - 1, 2**32 + 15, 2**62 + 57, 2**63 - 1],
            dtype=torch.int64,
        )
        p = dict(
            token_map=torch.arange(vocab, dtype=torch.int32),
            multipliers=torch.randint(
                1, (2**63 - 1) // (vocab - 1), (layers, history_tokens + 1)
            ),
            primes=prime_edges.repeat(layers, history_tokens, 1),
            offsets=torch.zeros((layers, history_tokens * heads), dtype=torch.int64),
            pad_id=vocab - 1,
            image_id=-1,
        )
        p["multipliers"][0, 0] = (2**63 - 1) // (vocab - 1)
        parameters = HashParameters(**p)
        cpu = [
            torch.randint(0, vocab, (rows,), dtype=torch.int32),
            torch.arange(history_tokens, rows + history_tokens),
            torch.tensor([0, rows], dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.randint(0, vocab, (1, history_tokens), dtype=torch.int32),
            torch.ones(rows, dtype=torch.int32),
        ]
        cpu[0][0] = vocab - 1
        dev = [x.npu() for x in cpu]
        out = torch.empty(
            (layers, rows, history_tokens * heads), dtype=torch.int64, device="npu"
        )
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            op.hash(*dev, parameters, out=out)
        stream.synchronize()
        torch.testing.assert_close(out.cpu(), oracle_hash(*cpu, p), rtol=0, atol=0)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            op.hash(*dev, parameters, out=out)
        pointers = [v.data_ptr() for v in (*dev, out)]
        for generation in range(2):
            cpu[0].random_(0, vocab)
            cpu[4].random_(0, vocab)
            cpu[0][0] = vocab - 1
            cpu[5][generation % rows] = 0
            for dst, src in zip(dev, cpu):
                dst.copy_(src)
            out.fill_(-1)
            torch.npu.synchronize()
            graph.replay()
            stream.synchronize()
            torch.testing.assert_close(out.cpu(), oracle_hash(*cpu, p), rtol=0, atol=0)
            assert pointers == [v.data_ptr() for v in (*dev, out)]
            cases += 1
        del graph
    return cases


def run_runtime_axes(op):
    torch.manual_seed(94113)
    cases = 0
    for layers, history_tokens, heads in (
        (1, 1, 3),
        (3, 2, 5),
        (2, 5, 7),
        (4, 7, 1),
        (2, 3, 9),
        (1, 2, 16),
    ):
        p = dict(
            token_map=torch.arange(63, dtype=torch.int32) % 29,
            multipliers=torch.randint(
                1, 997, (layers, history_tokens + 1), dtype=torch.int64
            ),
            primes=torch.randint(
                1009, 4093, (layers, history_tokens, heads), dtype=torch.int64
            ),
            offsets=torch.arange(layers * history_tokens * heads).view(layers, -1)
            * 4096,
            pad_id=29,
            image_id=62,
        )
        parameters = HashParameters(**p)
        cpu = [
            torch.randint(0, 63, (17,), dtype=torch.int32),
            torch.arange(7, 24),
            torch.tensor([0, 0, 6, 17], dtype=torch.int32),
            torch.tensor([-1, 2, 0], dtype=torch.int32),
            torch.randint(0, 63, (4, history_tokens), dtype=torch.int32),
            torch.ones(17, dtype=torch.int32),
        ]
        dev = [v.npu() for v in cpu]
        accepted = torch.tensor([0, 3, 11], dtype=torch.int32)
        accepted_npu = accepted.npu()
        out = torch.empty(
            (layers, 17, history_tokens * heads), dtype=torch.int64, device="npu"
        )
        hash_bound = op.bind_hash(*dev, parameters, out=out)
        commit_bound = op.bind_commit(dev[0], dev[2], dev[3], accepted_npu, dev[4])
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            hash_bound()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            hash_bound()
            commit_bound()
        pointers = [v.data_ptr() for v in (*dev, out)]
        for generation in range(3):
            cpu[0].random_(0, 63)
            cpu[4].random_(0, 63)
            cpu[5].fill_(1)
            cpu[5][generation] = 0
            cpu[0][3] = 1_000_003
            for dst, src in zip(dev, cpu):
                dst.copy_(src)
            out.fill_(-987654321)
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(out.cpu(), oracle_hash(*cpu, p), rtol=0, atol=0)
            torch.testing.assert_close(
                dev[4].cpu(),
                oracle_commit(cpu[0], cpu[2], cpu[3], accepted, cpu[4]),
                rtol=0,
                atol=0,
            )
            assert pointers == [v.data_ptr() for v in (*dev, out)]
            cases += 1
        del graph
    return cases


def _repeated_commit_reference(ids, cu, slots, accepted, history, calls):
    """Concatenate the accepted sequence repeatedly, then retain its suffix."""
    result = history.clone()
    width = history.shape[1]
    for request, slot_value in enumerate(slots.tolist()):
        slot, n = int(slot_value), int(accepted[request])
        begin, end = int(cu[request]), int(cu[request + 1])
        if not (0 <= slot < history.shape[0] and 0 < n <= end - begin):
            continue
        sequence = ids[begin : begin + n]
        repeats = min(calls, (width + n - 1) // n)
        result[slot] = torch.cat((history[slot], sequence.repeat(repeats)))[-width:]
    return result


def run_commit_pipeline(op):
    torch.manual_seed(846231)
    cases = 0
    # arch2201 usable UB contract: 192KiB less the SDK's 256-byte reserve.
    usable_ub_bytes = 192 * 1024 - 256
    tail_capacity = usable_ub_bytes // 4
    double_capacity = (tail_capacity // 2) // 8 * 8
    for requests, width in (
        (1, 3),
        (6, 3),
        (33, 17),
        (41, 1),
        (128, 3),
        (257, 8),
        (41, 257),
        (41, double_capacity),
        (41, double_capacity + 1),
        (41, tail_capacity),
    ):
        # The last three cases straddle two-tail UB capacity and its fallback.
        large = width >= double_capacity
        dispatches, replays = (2, 2) if large else (20, 20)
        sequence_length = width + 3 if large else max(5, width // 2)
        ids = torch.randint(0, 100003, (requests * sequence_length,), dtype=torch.int32)
        cu = torch.arange(requests + 1, dtype=torch.int32) * sequence_length
        slots = torch.arange(requests, dtype=torch.int32)
        accepted = torch.ones(requests, dtype=torch.int32)
        history = torch.randint(0, 100003, (requests, width), dtype=torch.int32)
        cpu = [ids, cu, slots, accepted, history]
        dev = [t.npu() for t in cpu]
        op.commit(*dev)
        torch.npu.synchronize()
        torch.testing.assert_close(dev[-1].cpu(), oracle_commit(*cpu), rtol=0, atol=0)
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            for _ in range(dispatches):
                op.commit(*dev)
        pointers = [t.data_ptr() for t in dev]
        for generation in range(3):
            ids.random_(0, 100003)
            history.random_(0, 100003)
            accepted.random_(-1, sequence_length + 3)
            if large:
                accepted.fill_(width + 1)
            else:
                accepted[0] = 1 + generation % min(width, sequence_length)
            slots.copy_(torch.arange(requests, dtype=torch.int32))
            slots[1::11] = -1
            slots[7::17] = requests + 3
            for target, source in zip(dev, cpu):
                target.copy_(source)
            expected = _repeated_commit_reference(*cpu, dispatches * replays)
            torch.npu.synchronize()
            for _ in range(replays):
                graph.replay()
            stream.synchronize()
            torch.testing.assert_close(dev[-1].cpu(), expected, rtol=0, atol=0)
            assert pointers == [t.data_ptr() for t in dev]
            cases += 1
        del graph
    return cases


def run_graph_stress(op):
    torch.manual_seed(414181)
    count = 0
    for width in (32, 288, 768):
        for host in (False, True):
            codes = torch.randint(0, 127, (19, width), dtype=torch.uint8)
            scales = torch.randint(123, 131, (19, width // 32), dtype=torch.uint8)
            owners = (
                [HostBuffer(t.shape, device=0) for t in (codes, scales)] if host else []
            )
            device_tables = (
                [o.tensor for o in owners] if host else [codes.npu(), scales.npu()]
            )
            for target, source in zip(device_tables, (codes, scales)):
                target.copy_(source)
            table = EngramTable(*owners) if host else EngramTable(*device_tables)
            for rows in (6, 41):
                ids = torch.zeros(rows, device="npu", dtype=torch.int64)
                out = torch.empty((rows, width), device="npu", dtype=torch.bfloat16)
                call = table.bind(ids, out=out)
                call()
                stream = torch.npu.Stream()
                stream.wait_stream(torch.npu.current_stream())
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    for _ in range(20):
                        call()
                for generation in range(6):
                    ids_cpu = torch.randint(-1, 20, (rows,), dtype=torch.int64)
                    if generation == 3:
                        # At least one actor loads a valid row, then sees
                        # only invalid rows and performs no later raw DMA.
                        ids_cpu.fill_(-1)
                        ids_cpu[: rows // 2] = 0
                    elif generation == 4:
                        # The reverse order first reaches raw storage only
                        # after one or more zero-output tiles.
                        ids_cpu.fill_(0)
                        ids_cpu[: rows // 2] = -1
                    elif generation == 5:
                        ids_cpu.fill_(-1)
                    codes.random_(0, 127)
                    scales.random_(123, 131)
                    for target, source in zip(device_tables, (codes, scales)):
                        target.copy_(source)
                    ids.copy_(ids_cpu)
                    out.fill_(float("nan"))
                    torch.npu.synchronize()
                    for _ in range(20):
                        graph.replay()
                    stream.synchronize()
                    check_engram_table(out, engram_table_reference(codes, scales, ids_cpu))
                    count += 1
                del graph
            for owner in owners:
                owner.close()
    for width in (256, 5120):
        for rows in (1, 6, 41):
            cpu = [
                torch.randn(rows, 4, width).bfloat16(),
                torch.randn(rows, 5 * width).bfloat16(),
                torch.randn(4, width).bfloat16(),
                torch.randn(4, width).bfloat16(),
                torch.ones(rows, dtype=torch.int32),
            ]
            tensors = [x.npu() for x in cpu]
            out = torch.empty_like(tensors[0])
            call = op.bind_gate(*tensors, out=out)
            call()
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                for _ in range(20):
                    call()
            for generation in range(3):
                for source in cpu[:4]:
                    source.normal_()
                cpu[4].random_(0, 2)
                for target, source in zip(tensors, cpu):
                    target.copy_(source)
                call()
                torch.npu.synchronize()
                eager = out.clone()
                torch.testing.assert_close(
                    eager.cpu(), oracle_gate(*cpu), rtol=0.008, atol=0.001
                )
                out.fill_(float("nan"))
                torch.npu.synchronize()
                for _ in range(20):
                    graph.replay()
                stream.synchronize()
                torch.testing.assert_close(out, eager, rtol=0, atol=0)
                count += 1
            del graph
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, default=None)
    parser.add_argument("--library", type=Path, default=None)
    parser.add_argument("--model-parameters", action="store_true")
    parser.add_argument(
        "--phase",
        choices=("all", "ops", "boundaries", "hash_arith", "axes", "commit", "stress"),
        default="all",
    )
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if not visible:
        raise ValueError("bind one physical NPU with ASCEND_RT_VISIBLE_DEVICES")
    if args.physical is not None:
        assert visible == str(args.physical), (
            f"expected NPU {args.physical}, got {visible!r}"
        )
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    op = EngramOps(library=args.library)
    records = []
    totals = {}
    if args.phase in ("all", "ops"):
        totals["ops"] = run_ops(op, args.model_parameters, records)
    if args.phase in ("all", "boundaries"):
        totals["boundaries"] = run_boundaries(op, args.model_parameters, records)
    if args.phase in ("all", "hash_arith"):
        totals["hash_arith"] = run_hash_arithmetic(op)
    if args.phase in ("all", "axes"):
        totals["axes"] = run_runtime_axes(op)
    if args.phase in ("all", "commit"):
        totals["commit"] = run_commit_pipeline(op)
    if args.phase in ("all", "stress"):
        totals["stress"] = run_graph_stress(op)
    report = {
        "status": "passed",
        "phase": args.phase,
        "physical_device": visible if args.physical is None else args.physical,
        "library": str(native_library_path(args.library)),
        "model_parameters": args.model_parameters,
        "totals": totals,
        "records": len(records),
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
