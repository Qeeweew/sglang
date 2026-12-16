"""NPU QSA grouped FP4 cache, physical slots and FP16 Cube path."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.utils import is_npu

pytestmark = pytest.mark.skipif(not is_npu(), reason="Ascend 910B NPU required")


def _pool(size=1024):
    from sglang.srt.hardware_backend.npu.qwen4.fp4_pool import QSAFP4Pool

    return QSAFP4Pool(
        size=size,
        page_size=64,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=256,
        layer_num=2,
        device="npu",
        enable_memory_saver=False,
        enable_kv_cache_copy=True,
    )


def _quantize(x):
    # CPU reference with explicit E2M1 grid and nearest-even midpoint rules.
    x = x.cpu().float().reshape(-1, 16)
    scale = (x.abs().amax(1, keepdim=True) * (1 / 6)).clamp(2**-9, 448).half()
    a = (x.abs() / scale.float()).clamp_max(6)
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
    q = torch.round(a / step) * step
    r = torch.where(q <= 2, q * 2, torch.where(q <= 4, q + 2, q / 2 + 4))
    r = (r * x.sign()).int() & 15
    codes = (r[:, ::2] | (r[:, 1::2] << 4)).byte()
    return (
        codes.reshape(-1, 2, 128).transpose(0, 1),
        (scale / 2).view(torch.uint8).reshape(-1, 2, 32).transpose(0, 1),
        (q * x.sign() * scale.float()).half().reshape(-1, 2, 256),
    )


@pytest.mark.parametrize("rows", [0, 1, 4, 17, 128, 163, 8192])
def test_fp4_store(rows):
    torch.manual_seed(rows + 43)
    pool = _pool(8192)
    assert pool.get_kv_size_bytes() == (2 * 2 * 8256 * 160,) * 2
    loc = torch.randperm(8192)[:rows] + 64
    k, v = torch.randn(2, rows, 2, 256).bfloat16()
    if rows:
        k[0, 0, :16] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6] * 2)
        k[0, 0, 8:16].neg_()
        k[0, 1, :16].zero_()
        v[0, 0, :16] = torch.linspace(-1e5, 1e5, 16)
        v[0, 1, :16] = torch.linspace(-1e-4, 1e-4, 16)
    pool.set_kv_buffer(SimpleNamespace(layer_id=0), loc.npu(), k.npu(), v.npu())
    for x, raw in zip((k, v), pool.get_kv_buffer(0)):
        expected = torch.zeros_like(raw.cpu())
        if rows:
            p, s, _ = _quantize(x)
            expected[:, : 8256 * 128].view(2, 8256, 128)[:, loc] = p
            expected[:, 8256 * 128 :].view(2, 8256, 32)[:, loc] = s
        assert torch.equal(expected, raw.cpu())
    assert not pool.get_key_buffer(1).cpu().any()


def test_fp4_speculative_move_and_mask():
    torch.manual_seed(5)
    pool = _pool()
    x = torch.randn(8, 2, 256).bfloat16().npu()
    loc = torch.arange(64, 72, device="npu")
    pool.set_kv_buffer_prefix_valid(
        SimpleNamespace(layer_id=0),
        loc.view(2, 4),
        torch.tensor([1, 3]).npu(),
        x,
        -x,
        layer_id_override=1,
    )
    before = pool.get_cpu_copy(loc)
    for plane in before:
        assert not plane[0].any()
        assert not plane[1, :, [1, 2, 3, 7]].any()
        assert plane[1, :, [0, 4, 5, 6]].any()
    pool.move_kv_cache(loc.flip(0), loc)
    for old, new in zip(before, pool.get_cpu_copy(loc)):
        assert torch.equal(old.flip(2), new)
    pool.load_cpu_copy(before, loc)
    for old, new in zip(before, pool.get_cpu_copy(loc)):
        assert torch.equal(old, new)


@pytest.mark.parametrize("packed,rows", [(False, 4), (True, 41)])
def test_fp4_attention_replay(packed, rows):
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
        _npu_sparse_attention,
    )

    torch.manual_seed(118)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        pool = _pool()
        layer = SimpleNamespace(layer_id=0)
        k, v = (torch.randn(1024, 2, 256).mul_(0.4).bfloat16().npu() for _ in range(2))
        q = torch.randn(rows, 16, 256).bfloat16().npu()
        full_gate = torch.randn(rows, 9216).bfloat16().npu()
        gate = full_gate[:, :8192].view(rows, 16, 2, 256)[:, :, 1, :]
        loc = torch.arange(64, 1088).npu()
        idx = torch.empty(
            (rows, 520 if packed else 2051), dtype=torch.int32, device="npu"
        )

        def run():
            pool.set_kv_buffer(layer, loc, k, v)
            return _npu_sparse_attention(
                q, *pool.get_kv_buffer(0), idx, 1 / 16, gate, physical_blocks=packed
            )

        def prepare():
            bases = torch.randint(0, 256, (rows, 513), dtype=torch.int32) * 4
            lengths = torch.tensor([2051, 0, 257, 1024, 64, 3, 2048])[
                torch.arange(rows) % 7
            ]
            slots = (bases[:, :, None] + torch.arange(4)).reshape(rows, -1)[:, :2051]
            slots[torch.arange(2051) >= lengths[:, None]] = -1
            if packed:
                meta = torch.full((rows, 520), -1, dtype=torch.int32)
                meta[:, :513] = bases + 64
                meta[:, -1] = lengths
            else:
                slots[:, 4::23] = -1
                meta = torch.where(slots < 0, -1, slots + 64).int()
            idx.copy_(meta.npu())
            return slots

        prepare()
        run()
        stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
        out = run()
    with torch.npu.stream(stream):
        for _ in range(2):
            q.neg_()
            gate.neg_()
            k.neg_()
            v.neg_()
            loc.copy_(loc.flip(0))
            slots = prepare()
            graph.replay()
            actual = out.cpu()
            assert torch.equal(actual, run().cpu())
            assert torch.isfinite(actual).all()
            order = (loc.cpu() - 64).argsort()
            keys, values = (_quantize(x)[2][order].float() for x in (k, v))
            for i in range(min(8, rows)):
                take = slots[i, slots[i] >= 0]
                if not len(take):
                    assert not actual[i].any()
                    continue
                query = q[i].cpu().float().view(2, 8, 256)
                scores = query @ keys[take].permute(1, 2, 0) / 16
                ref = (scores.softmax(-1) @ values[take].transpose(0, 1)).reshape(
                    16, 256
                )
                ref *= gate[i].cpu().float().sigmoid()
                torch.testing.assert_close(
                    actual[i].float(), ref, rtol=0.015, atol=0.002
                )


def test_fp4_wide_draft_slots():
    """Padded draft tables can exceed the 2,051 positions of one packed row."""
    from sglang.kernels.ops.attention.qsa_ascend.sparse import qsa_sparse_attention

    pool = _pool()
    x = torch.randn(64, 2, 256).bfloat16().npu()
    pool.set_kv_buffer(SimpleNamespace(layer_id=0), torch.arange(64, 128).npu(), x, x)
    q = torch.randn(16, 16, 256).bfloat16().npu()
    ids = torch.arange(64, 128, dtype=torch.int32).repeat(16, 1).npu()
    padded = torch.full((16, 8195), -1, dtype=torch.int32, device="npu")
    padded[:, 4096:4160].copy_(ids)
    pair = pool.get_kv_buffer(0)
    small = qsa_sparse_attention(q, *pair, ids)
    wide = qsa_sparse_attention(q, *pair, padded)
    assert torch.equal(wide.cpu(), small.cpu())
