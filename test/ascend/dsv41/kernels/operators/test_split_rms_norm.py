"""Packed/whole-row dual RMSNorm, fused KV RoPE + store, and dual BF16 scatter on 910B."""

import os
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.hardware_backend.npu.dsv41.attention import projections
from sglang.srt.hardware_backend.npu.dsv41.kernels.ops import PositionQuant

torch_npu = pytest.importorskip("torch_npu")


@pytest.fixture(scope="module")
def library():
    from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import (
        load_library,
    )

    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES") or torch.npu.device_count() != 1:
        pytest.skip("select one 910B with ASCEND_RT_VISIBLE_DEVICES")
    return load_library()


@pytest.fixture(scope="module")
def native(library):
    return library.split_rms_norm


@pytest.fixture(scope="module")
def position():
    return PositionQuant(device=torch.device("npu:0"))


def check_outputs(outputs, packed, weights, epsilons):
    parts = packed.split([w.numel() for w in weights], dim=-1)
    for result, part, weight, eps in zip(outputs, parts, weights, epsilons):
        assert result.is_contiguous() and result.dtype == torch.bfloat16
        assert result.shape == part.shape
        source = part.cpu().double()
        oracle = (
            source
            * (source.square().mean(-1, keepdim=True) + eps).rsqrt()
            * weight.cpu().double()
        ).bfloat16()
        torch.testing.assert_close(
            result.cpu(), oracle, rtol=1 / 128, atol=0, equal_nan=True
        )
        if part.numel():
            vendor = torch_npu.npu_rms_norm(part, weight, eps)[0]
            torch.testing.assert_close(
                result.cpu(), vendor.cpu(), rtol=1 / 128, atol=0, equal_nan=True
            )


def _reference_split_kv_rope(library, position, packed, w1, w2, cos, sin, eps1, eps2):
    q_ref, kv_norm = library.split_rms_norm(packed, w1, w2, eps1, eps2)
    kv_ref = kv_norm.clone()
    if packed.size(0):
        position.rope(kv_ref, cos, sin, inverse=False, out=kv_ref)
    return q_ref, kv_ref


def _make_unique_slots(rows, cap, *, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    slots = torch.full((rows,), -1, dtype=dtype)
    if rows == 0:
        return slots.npu()
    perm = torch.randperm(cap, generator=g)
    live_n = min(rows, cap)
    slots[:live_n] = perm[:live_n].to(dtype)
    # Mix negative and out-of-bounds slots for boundary checks.
    for i in range(0, rows, 7):
        slots[i] = -1 if (i // 7) % 3 == 0 else (cap + (i % 5) if (i // 7) % 3 == 1 else -99)
    return slots.npu()


@pytest.mark.parametrize(
    "rows", [0, 1, 7, 11, 12, 16, 21, 40, 41, 47, 128, 129, 2048, 4096, 8192]
)
@pytest.mark.parametrize("widths,padding", [((1280, 512), 0), ((320, 64), 13)])
def test_split_norm(native, rows, widths, padding):
    if rows > 2048 and padding != 0:
        pytest.skip("strided padding covered on smaller/medium shapes")
    torch.manual_seed(rows + 101)
    width = sum(widths)
    storage = torch.randn(rows, width + padding, dtype=torch.bfloat16)
    source = storage[:, padding:]
    if rows:
        source[0].zero_()
    if rows > 2:
        source[1].mul_(1e-9)
        source[2, widths[0]] = float("nan")
        source[-1, 0] = float("inf")
    packed = storage.npu()[:, padding:]
    weights = tuple(torch.randn(n, dtype=torch.bfloat16).npu() for n in widths)
    eps = (1e-20, 1e-5)
    check_outputs(native(packed, *weights, *eps), packed, weights, eps)


@pytest.mark.parametrize("rows", [0, 1, 7, 16, 40, 41, 128, 2048, 4096, 8192])
@pytest.mark.parametrize(
    "mode",
    ["kv_out", "kv_cache", "kv_out+kv_cache", "kv_cache+ring", "all"],
)
def test_split_rms_norm_kv_rope_store(library, position, rows, mode):
    if rows > 2048 and mode not in ("kv_out", "kv_cache+ring"):
        pytest.skip("all combinations checked up to 2048; large shapes check key paths")
    torch.manual_seed(rows + 307)
    w1_dim, w2_dim = 1280, 512
    padding = 13 if rows in (7, 41) else 0
    storage = torch.randn(rows, w1_dim + w2_dim + padding, dtype=torch.bfloat16, device="npu")
    packed = storage[:, padding:]
    w1 = torch.randn(w1_dim, dtype=torch.bfloat16, device="npu")
    w2 = torch.randn(w2_dim, dtype=torch.bfloat16, device="npu")
    angles = torch.randn(rows, 32, dtype=torch.float32, device="npu")
    cos, sin = angles.cos().contiguous(), angles.sin().contiguous()
    eps1, eps2 = 1e-20, 1e-6

    q_ref, kv_ref = _reference_split_kv_rope(
        library, position, packed, w1, w2, cos, sin, eps1, eps2
    )

    kv_out = (
        torch.full((rows, w2_dim), 77.0, dtype=torch.bfloat16, device="npu")
        if mode in ("kv_out", "kv_out+kv_cache", "all")
        else None
    )
    kv_cap = max(rows + 32, 64)
    ring_cap = max(rows + 19, 64)
    canary = 123.0

    kv_guard = kv_cache = swa_slots = None
    if mode in ("kv_cache", "kv_out+kv_cache", "kv_cache+ring", "all"):
        kv_guard = torch.full((kv_cap + 4, w2_dim), canary, dtype=torch.bfloat16, device="npu")
        kv_cache = kv_guard[2:-2]
        swa_slots = _make_unique_slots(rows, kv_cap, dtype=torch.int64, seed=rows + 17)

    ring_guard = ring_cache = commit_dst = None
    if mode in ("kv_cache+ring", "all"):
        ring_guard = torch.full((ring_cap + 4, w2_dim), canary, dtype=torch.bfloat16, device="npu")
        ring_cache = ring_guard[2:-2]
        commit_dst = _make_unique_slots(rows, ring_cap, dtype=torch.int32, seed=rows + 29)

    q_out = library.split_rms_norm_kv_rope_store(
        packed,
        w1,
        w2,
        cos,
        sin,
        position.tables,
        eps1,
        eps2,
        kv_out,
        kv_cache,
        swa_slots,
        ring_cache,
        commit_dst,
    )
    torch.testing.assert_close(q_out.cpu(), q_ref.cpu(), rtol=0, atol=0)
    if kv_out is not None:
        torch.testing.assert_close(kv_out.cpu(), kv_ref.cpu(), rtol=0, atol=0)
    if kv_cache is not None:
        assert bool((kv_guard[:2] == canary).all()) and bool((kv_guard[-2:] == canary).all())
        expected = torch.full((kv_cap, w2_dim), canary, dtype=torch.bfloat16)
        s_cpu = swa_slots.cpu()
        live = (s_cpu >= 0) & (s_cpu < kv_cap)
        expected[s_cpu[live]] = kv_ref.cpu()[live]
        torch.testing.assert_close(kv_cache.cpu(), expected, rtol=0, atol=0)
    if ring_cache is not None:
        assert bool((ring_guard[:2] == canary).all()) and bool((ring_guard[-2:] == canary).all())
        expected = torch.full((ring_cap, w2_dim), canary, dtype=torch.bfloat16)
        d_cpu = commit_dst.cpu().long()
        live = (d_cpu >= 0) & (d_cpu < ring_cap)
        expected[d_cpu[live]] = kv_ref.cpu()[live]
        torch.testing.assert_close(ring_cache.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [0, 1, 7, 16, 40, 41, 128, 2048, 4096])
def test_rms_norm_kv_rope_store(library, position, rows):
    torch.manual_seed(rows + 509)
    dim = 512
    x = torch.randn(rows, dim, dtype=torch.bfloat16, device="npu")
    w = torch.randn(dim, dtype=torch.bfloat16, device="npu")
    angles = torch.randn(rows, 32, dtype=torch.float32, device="npu")
    cos, sin = angles.cos().contiguous(), angles.sin().contiguous()
    eps = 1e-6

    # Bitwise reference: same whole-row RMSNorm + PositionQuant.rope
    dummy_w = torch.ones(64, dtype=torch.bfloat16, device="npu")
    packed_ref = torch.cat((torch.zeros(rows, 64, dtype=torch.bfloat16, device="npu"), x), dim=1)
    _, kv_ref = _reference_split_kv_rope(
        library, position, packed_ref, dummy_w, w, cos, sin, eps, eps
    )

    kv_cap = max(rows + 17, 64)
    ring_cap = max(rows + 23, 64)
    canary = 123.0
    kv_out = torch.full((rows, dim), canary, dtype=torch.bfloat16, device="npu")
    kv_cache = torch.full((kv_cap, dim), canary, dtype=torch.bfloat16, device="npu")
    ring_cache = torch.full((ring_cap, dim), canary, dtype=torch.bfloat16, device="npu")
    swa_slots = _make_unique_slots(rows, kv_cap, dtype=torch.int64, seed=rows + 61)
    commit_dst = _make_unique_slots(rows, ring_cap, dtype=torch.int32, seed=rows + 73)

    library.rms_norm_kv_rope_store(
        x, w, cos, sin, position.tables, eps, kv_out, kv_cache, swa_slots, ring_cache, commit_dst
    )
    torch.testing.assert_close(kv_out.cpu(), kv_ref.cpu(), rtol=0, atol=0)
    expected_kv = torch.full((kv_cap, dim), canary, dtype=torch.bfloat16)
    s_cpu = swa_slots.cpu()
    live = (s_cpu >= 0) & (s_cpu < kv_cap)
    expected_kv[s_cpu[live]] = kv_ref.cpu()[live]
    torch.testing.assert_close(kv_cache.cpu(), expected_kv, rtol=0, atol=0)

    expected_ring = torch.full((ring_cap, dim), canary, dtype=torch.bfloat16)
    d_cpu = commit_dst.cpu().long()
    live = (d_cpu >= 0) & (d_cpu < ring_cap)
    expected_ring[d_cpu[live]] = kv_ref.cpu()[live]
    torch.testing.assert_close(ring_cache.cpu(), expected_ring, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [0, 1, 7, 16, 40, 41, 128, 2048, 8192])
@pytest.mark.parametrize("with_ring", [False, True])
def test_dual_scatter_bf16(library, rows, with_ring):
    torch.manual_seed(rows + 809)
    dim = 512
    values = torch.randn(rows, dim, dtype=torch.bfloat16, device="npu")
    kv_cap = max(rows + 32, 64)
    ring_cap = max(rows + 19, 64)
    canary = 123.0
    kv_guard = torch.full((kv_cap + 4, dim), canary, dtype=torch.bfloat16, device="npu")
    kv_cache = kv_guard[2:-2]
    swa_slots = _make_unique_slots(rows, kv_cap, dtype=torch.int64, seed=rows + 91)
    ring_guard = ring_cache = commit_dst = None
    if with_ring:
        ring_guard = torch.full((ring_cap + 4, dim), canary, dtype=torch.bfloat16, device="npu")
        ring_cache = ring_guard[2:-2]
        commit_dst = _make_unique_slots(rows, ring_cap, dtype=torch.int32, seed=rows + 97)

    library.dual_scatter_bf16(values, swa_slots, kv_cache, commit_dst, ring_cache)
    assert bool((kv_guard[:2] == canary).all()) and bool((kv_guard[-2:] == canary).all())
    expected_kv = torch.full((kv_cap, dim), canary, dtype=torch.bfloat16)
    s_cpu = swa_slots.cpu()
    live = (s_cpu >= 0) & (s_cpu < kv_cap)
    expected_kv[s_cpu[live]] = values.cpu()[live]
    torch.testing.assert_close(kv_cache.cpu(), expected_kv, rtol=0, atol=0)
    if with_ring:
        assert bool((ring_guard[:2] == canary).all()) and bool((ring_guard[-2:] == canary).all())
        expected_ring = torch.full((ring_cap, dim), canary, dtype=torch.bfloat16)
        d_cpu = commit_dst.cpu().long()
        live = (d_cpu >= 0) & (d_cpu < ring_cap)
        expected_ring[d_cpu[live]] = values.cpu()[live]
        torch.testing.assert_close(ring_cache.cpu(), expected_ring, rtol=0, atol=0)


def test_changed_graph_inputs(native):
    widths, eps = (1280, 512), (1e-6, 1e-4)
    packed = torch.randn(12, sum(widths), device="npu", dtype=torch.bfloat16)
    weights = tuple(torch.randn_like(packed[0, :width]) for width in widths)
    native(packed, *weights, *eps)
    stream = torch.npu.Stream()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
        outputs = native(packed, *weights, *eps)
    for scale in (1.0, 1e-7):
        packed.copy_(torch.randn_like(packed) * scale)
        for weight in weights:
            weight.copy_(torch.randn_like(weight))
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            graph.replay()
        stream.synchronize()
        check_outputs(outputs, packed, weights, eps)


def test_fused_kv_rope_store_graph_replay(library, position):
    rows, w1_dim, w2_dim = 128, 1280, 512
    kv_cap, ring_cap = 256, 200
    eps1, eps2 = 1e-6, 1e-5
    packed = torch.randn(rows, w1_dim + w2_dim, device="npu", dtype=torch.bfloat16)
    w1 = torch.randn(w1_dim, device="npu", dtype=torch.bfloat16)
    w2 = torch.randn(w2_dim, device="npu", dtype=torch.bfloat16)
    angles = torch.randn(rows, 32, device="npu", dtype=torch.float32)
    cos, sin = angles.cos().contiguous(), angles.sin().contiguous()
    kv_out = torch.empty((rows, w2_dim), device="npu", dtype=torch.bfloat16)
    kv_cache = torch.zeros((kv_cap, w2_dim), device="npu", dtype=torch.bfloat16)
    ring_cache = torch.zeros((ring_cap, w2_dim), device="npu", dtype=torch.bfloat16)
    swa_slots = _make_unique_slots(rows, kv_cap, dtype=torch.int64, seed=11)
    commit_dst = _make_unique_slots(rows, ring_cap, dtype=torch.int32, seed=13)

    # Prepare before first Graph capture (no eager call required).
    library.prepare_split_rms_norm_kv_rope_store(
        packed, w1, w2, cos, sin, position.tables, eps1, eps2,
        kv_out, kv_cache, swa_slots, ring_cache, commit_dst,
    )
    stream = torch.npu.Stream()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
        q_out = library.split_rms_norm_kv_rope_store(
            packed, w1, w2, cos, sin, position.tables, eps1, eps2,
            kv_out, kv_cache, swa_slots, ring_cache, commit_dst,
        )
    ptrs = (q_out.data_ptr(), kv_out.data_ptr(), kv_cache.data_ptr(), ring_cache.data_ptr())
    for gen in range(2):
        packed.copy_(torch.randn_like(packed) * (1e-6 if gen else 1.0))
        w1.copy_(torch.randn_like(w1))
        w2.copy_(torch.randn_like(w2))
        new_ang = torch.randn_like(angles)
        cos.copy_(new_ang.cos())
        sin.copy_(new_ang.sin())
        swa_slots.copy_(_make_unique_slots(rows, kv_cap, dtype=torch.int64, seed=200 + gen))
        commit_dst.copy_(_make_unique_slots(rows, ring_cap, dtype=torch.int32, seed=300 + gen))
        kv_cache.fill_(99.0)
        ring_cache.fill_(88.0)
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            graph.replay()
        stream.synchronize()
        assert ptrs == (
            q_out.data_ptr(), kv_out.data_ptr(), kv_cache.data_ptr(), ring_cache.data_ptr()
        )
        q_ref, kv_ref = _reference_split_kv_rope(
            library, position, packed, w1, w2, cos, sin, eps1, eps2
        )
        torch.testing.assert_close(q_out.cpu(), q_ref.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(kv_out.cpu(), kv_ref.cpu(), rtol=0, atol=0)
        exp_kv = torch.full((kv_cap, w2_dim), 99.0, dtype=torch.bfloat16)
        s_cpu = swa_slots.cpu()
        live = (s_cpu >= 0) & (s_cpu < kv_cap)
        exp_kv[s_cpu[live]] = kv_ref.cpu()[live]
        torch.testing.assert_close(kv_cache.cpu(), exp_kv, rtol=0, atol=0)
        exp_ring = torch.full((ring_cap, w2_dim), 88.0, dtype=torch.bfloat16)
        d_cpu = commit_dst.cpu().long()
        live = (d_cpu >= 0) & (d_cpu < ring_cap)
        exp_ring[d_cpu[live]] = kv_ref.cpu()[live]
        torch.testing.assert_close(ring_cache.cpu(), exp_ring, rtol=0, atol=0)


def test_precompile_for_first_graph(library, native, position):
    widths, rows = (192, 128), 12
    workers = torch.npu.get_device_properties(0).vector_core_num
    library.precompile_elementwise(
        "split_rms_norm", rows, widths[0], workers, second_width=widths[1]
    )
    library.precompile_elementwise(
        "split_rms_norm_kv_rope_store", rows, widths[0], workers, second_width=widths[1]
    )
    library.precompile_elementwise("rms_norm_kv_rope_store", rows, 512, workers)
    library.precompile_elementwise("dual_scatter_bf16", rows, 512, workers)
    packed = torch.randn(rows, sum(widths), device="npu", dtype=torch.bfloat16)
    weights = tuple(torch.randn_like(packed[0, :width]) for width in widths)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, auto_dispatch_capture=True):
        outputs = native(packed, *weights, 1e-20, 1e-20)
    graph.replay()
    check_outputs(outputs, packed, weights, (1e-20, 1e-20))


@pytest.mark.parametrize(
    "path", ["fused", "old_library", "separate", "unsupported_width", "large", "large_8192"]
)
def test_projection_dispatch(native, monkeypatch, path):
    calls = []

    class Norm:
        def __init__(self, width, eps):
            self.weight = torch.randn(width, device="npu", dtype=torch.bfloat16)
            self.variance_epsilon = eps

        def __call__(self, value):
            calls.append("vendor")
            return torch_npu.npu_rms_norm(value, self.weight, self.variance_epsilon)[0]

    def fused(*args):
        calls.append("native")
        return native(*args)

    widths = (80 if path == "unsupported_width" else 128, 64)
    eps = (1e-6, 1e-3)
    rows = 8192 if path == "large_8192" else (4096 if path == "large" else 12)
    packed = torch.randn(rows, sum(widths), device="npu", dtype=torch.bfloat16)
    layer = SimpleNamespace(
        fuse_wqa_wkv=path != "separate",
        q_lora_rank=widths[0],
        q_norm=Norm(widths[0], eps[0]),
        kv_norm=Norm(widths[1], eps[1]),
        wqkv_a=lambda value: (value, None),
        wq_a=lambda value: (value[:, : widths[0]], None),
        wkv=lambda value: (value[:, widths[0] :], None),
    )
    monkeypatch.setattr(
        projections,
        "_split_rms_operator",
        lambda: None if path == "old_library" else fused,
    )
    outputs = projections._normalized_qkv(layer, packed)
    expected_calls = ["native"] if path in ("fused", "large", "large_8192") else ["vendor", "vendor"]
    assert calls == expected_calls
    check_outputs(outputs, packed, (layer.q_norm.weight, layer.kv_norm.weight), eps)


@pytest.mark.parametrize("fuse_wqa_wkv", [True, False])
@pytest.mark.parametrize(
    "scenario",
    [
        "dp8_paged",
        "dp8_ring",
        "dp8_verify_ring",
        "dp4_decode_ring",
        "dp4_decode_paged",
        "dp4_prefill_paged",
        "dp4_prefill_ring",
    ],
)
def test_prepare_qkv_and_store_kv_all_branches(
    library, position, monkeypatch, fuse_wqa_wkv, scenario
):
    from sglang.srt.hardware_backend.npu.dsv41 import group_cp2_dp2
    from sglang.srt.hardware_backend.npu.dsv41.attention.backend import (
        DSV41AttentionBackend,
    )
    from sglang.srt.hardware_backend.npu.dsv41.attention.request_window import (
        BF16RequestWindow,
    )

    device = torch.device("npu:0")
    torch.manual_seed(700 + hash((fuse_wqa_wkv, scenario)) % 1000)
    rows = 32
    q_dim, kv_dim = 1280, 512
    x = torch.randn(rows, q_dim + kv_dim, dtype=torch.bfloat16, device=device)
    wq = torch.randn(q_dim, dtype=torch.bfloat16, device=device)
    wkv = torch.randn(kv_dim, dtype=torch.bfloat16, device=device)
    eps_q, eps_kv = 1e-6, 1e-5
    angles = torch.randn(rows, 32, dtype=torch.float32, device=device)
    cos, sin = angles.cos().contiguous(), angles.sin().contiguous()
    cos4 = cos.repeat_interleave(2, dim=-1).view(-1, 1, 1, 64)
    sin4 = sin.repeat_interleave(2, dim=-1).view(-1, 1, 1, 64)
    sin4._dsv41_compact_rope = (cos, sin, False)

    class Norm:
        def __init__(self, weight, eps):
            self.weight = weight
            self.variance_epsilon = eps

        def __call__(self, value):
            return torch_npu.npu_rms_norm(value, self.weight, self.variance_epsilon)[0]

    layer = SimpleNamespace(
        layer_id=0,
        fuse_wqa_wkv=fuse_wqa_wkv,
        q_lora_rank=q_dim,
        qk_nope_head_dim=448,
        q_norm=Norm(wq, eps_q),
        kv_norm=Norm(wkv, eps_kv),
        wqkv_a=lambda inp: (inp, None),
        wq_a=lambda inp: (inp[:, :q_dim].contiguous(), None),
        wkv=lambda inp: (inp[:, q_dim:].contiguous(), None),
        _get_npu_rope_position_cache=lambda fb, pos, dt, inverse=False: (cos4, sin4),
    )

    # Reference outputs
    q_ref_split, kv_ref = _reference_split_kv_rope(
        library, position, x, wq, wkv, cos, sin, eps_q, eps_kv
    )
    q_ref = q_ref_split if fuse_wqa_wkv else layer.q_norm(x[:, :q_dim].contiguous())

    use_ring = scenario in ("dp8_ring", "dp8_verify_ring", "dp4_decode_ring", "dp4_prefill_ring")
    backend = DSV41AttentionBackend.__new__(DSV41AttentionBackend)
    backend.device = device
    backend.position = position

    # Build SWA pool / request_window
    paged_buf = torch.full((4, 128, 1, 512), 55.0, dtype=torch.bfloat16, device=device)
    window = None
    if use_ring:
        window = BF16RequestWindow(
            num_slots=2, layers=1, page_size=128, capacity=128, workspace_rows=512
        )
        window.ring.normal_()
        init_ring = window.ring.clone()
        # Prepare a plan whose commit_dst intentionally overlaps history_src slots
        # to verify request_window.buffer() copies history BEFORE ring overwrite!
        plan = SimpleNamespace(
            history_src=torch.arange(128, 256, dtype=torch.int32, device=device),
            history_dst=torch.arange(128, 256, dtype=torch.int32, device=device),
            commit_dst=torch.arange(128, 128 + rows, dtype=torch.int32, device=device),
        )
        window.activate(plan)
        prior_workspace = window.workspace.kv_buffer[0].clone()
        get_swa_buffer = window.buffer
    else:
        get_swa_buffer = lambda _: paged_buf

    backend.request_window = window
    backend.pool = SimpleNamespace(
        _swa_local_layer_id=lambda lid: lid,
        get_swa_buffer=get_swa_buffer,
    )

    swa_slots = torch.arange(256, 256 + rows, dtype=torch.int64, device=device)
    pending = torch.full((1, rows, 512), 44.0, dtype=torch.bfloat16, device=device)

    if scenario == "dp8_paged":
        meta = SimpleNamespace(verify_window=None, swa_slots=swa_slots, rows=rows)
    elif scenario == "dp8_ring":
        meta = SimpleNamespace(verify_window=None, swa_slots=swa_slots, rows=rows)
    elif scenario == "dp8_verify_ring":
        meta = SimpleNamespace(
            verify_window=window, swa_slots=swa_slots, swa_pending=pending, rows=rows
        )
    elif scenario == "dp4_decode_ring":
        local = SimpleNamespace(
            verify_window=window, swa_slots=swa_slots, swa_pending=pending, rows=rows
        )
        meta = SimpleNamespace(group_decode=True, group_queries=local, rows=rows)
    elif scenario == "dp4_decode_paged":
        local = SimpleNamespace(
            verify_window=None, swa_slots=swa_slots, swa_pending=pending, rows=rows
        )
        meta = SimpleNamespace(group_decode=True, group_queries=local, rows=rows)
    elif scenario in ("dp4_prefill_paged", "dp4_prefill_ring"):
        # Verify interleave_gather runs BEFORE scatter!
        events = []

        def fake_gather(tensor, total_rows, role=None):
            events.append("gather")
            if use_ring:
                assert window.prepared is None, "must not materialize workspace before gather"
            return tensor.flip(0).contiguous()

        monkeypatch.setattr(group_cp2_dp2, "interleave_gather", fake_gather)
        meta = SimpleNamespace(
            group_decode=None,
            group_queries=SimpleNamespace(rows=rows),
            verify_window=None,
            swa_slots=swa_slots,
            rows=rows,
        )
    backend.forward_metadata = meta

    q_out, got_cos4, got_sin4 = projections._prepare_qkv_and_store_kv(
        layer, x, torch.arange(rows, device=device), SimpleNamespace(), backend
    )
    assert got_cos4 is cos4 and got_sin4 is sin4
    torch.testing.assert_close(q_out.cpu(), q_ref.cpu(), rtol=0, atol=0)

    expected_kv = kv_ref.flip(0) if scenario.startswith("dp4_prefill") else kv_ref
    if scenario in ("dp8_verify_ring", "dp4_decode_ring"):
        torch.testing.assert_close(pending[0].cpu(), expected_kv.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(window.ring.cpu(), init_ring.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(
            window.workspace.kv_buffer[0].cpu(), prior_workspace.cpu(), rtol=0, atol=0
        )
    elif scenario == "dp4_decode_paged":
        torch.testing.assert_close(pending[0].cpu(), expected_kv.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(
            paged_buf.view(-1, 512)[swa_slots].cpu(), expected_kv.cpu(), rtol=0, atol=0
        )
    elif scenario in ("dp8_paged", "dp4_prefill_paged"):
        torch.testing.assert_close(
            paged_buf.view(-1, 512)[swa_slots].cpu(), expected_kv.cpu(), rtol=0, atol=0
        )
    elif scenario in ("dp8_ring", "dp4_prefill_ring"):
        ws = window.workspace.kv_buffer[0].view(-1, 512)
        # History rows 128..255 MUST contain ORIGINAL init_ring[0, 128..255], NOT overwritten!
        torch.testing.assert_close(
            ws[128:256].cpu(), init_ring[0, 128:256].cpu(), rtol=0, atol=0
        )
        # New query rows 256..256+rows MUST contain expected_kv
        torch.testing.assert_close(ws[swa_slots].cpu(), expected_kv.cpu(), rtol=0, atol=0)
        # Ring commit rows 128..128+rows MUST contain expected_kv
        torch.testing.assert_close(
            window.ring[0, 128 : 128 + rows].cpu(), expected_kv.cpu(), rtol=0, atol=0
        )


def test_single_and_dual_scatter_graph_replay(library, position):
    rows, dim, kv_cap, ring_cap = 128, 512, 256, 200
    eps = 1e-5
    x = torch.randn(rows, dim, device="npu", dtype=torch.bfloat16)
    w = torch.randn(dim, device="npu", dtype=torch.bfloat16)
    angles = torch.randn(rows, 32, device="npu", dtype=torch.float32)
    cos, sin = angles.cos().contiguous(), angles.sin().contiguous()
    kv_out = torch.empty((rows, dim), device="npu", dtype=torch.bfloat16)
    kv_cache = torch.zeros((kv_cap, dim), device="npu", dtype=torch.bfloat16)
    ring_cache = torch.zeros((ring_cap, dim), device="npu", dtype=torch.bfloat16)
    scatter_kv = torch.zeros((kv_cap, dim), device="npu", dtype=torch.bfloat16)
    scatter_ring = torch.zeros((ring_cap, dim), device="npu", dtype=torch.bfloat16)
    swa_slots = _make_unique_slots(rows, kv_cap, dtype=torch.int64, seed=41)
    commit_dst = _make_unique_slots(rows, ring_cap, dtype=torch.int32, seed=43)

    library.prepare_rms_norm_kv_rope_store(
        x, w, cos, sin, position.tables, eps, kv_out, kv_cache, swa_slots, ring_cache, commit_dst
    )
    library.prepare_dual_scatter_bf16(kv_out, swa_slots, scatter_kv, commit_dst, scatter_ring)

    stream = torch.npu.Stream()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
        library.rms_norm_kv_rope_store(
            x, w, cos, sin, position.tables, eps, kv_out, kv_cache, swa_slots, ring_cache, commit_dst
        )
        library.dual_scatter_bf16(kv_out, swa_slots, scatter_kv, commit_dst, scatter_ring)

    for gen in range(2):
        x.copy_(torch.randn_like(x) * (1e-6 if gen else 1.0))
        w.copy_(torch.randn_like(w))
        new_ang = torch.randn_like(angles)
        cos.copy_(new_ang.cos())
        sin.copy_(new_ang.sin())
        swa_slots.copy_(_make_unique_slots(rows, kv_cap, dtype=torch.int64, seed=400 + gen))
        commit_dst.copy_(_make_unique_slots(rows, ring_cap, dtype=torch.int32, seed=500 + gen))
        kv_cache.fill_(77.0)
        ring_cache.fill_(66.0)
        scatter_kv.fill_(77.0)
        scatter_ring.fill_(66.0)
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            graph.replay()
        stream.synchronize()
        torch.testing.assert_close(scatter_kv.cpu(), kv_cache.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(scatter_ring.cpu(), ring_cache.cpu(), rtol=0, atol=0)
        dummy_w = torch.ones(64, dtype=torch.bfloat16, device="npu")
        packed_ref = torch.cat((torch.zeros(rows, 64, dtype=torch.bfloat16, device="npu"), x), dim=1)
        _, kv_ref = _reference_split_kv_rope(library, position, packed_ref, dummy_w, w, cos, sin, eps, eps)
        torch.testing.assert_close(kv_out.cpu(), kv_ref.cpu(), rtol=0, atol=0)
