"""Correctness, contention stress, Verify slot-0 safety, and Graph replay tests for
Fusion 3A (compressor_prepare_rope_scatter) and Fusion 3B (index_k_norm_rope_quant_scatter).
"""

from __future__ import annotations

import argparse
import os
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from sglang.srt.hardware_backend.npu.dsv41.attention.backend import (
    DSV41AttentionBackend,
)
from sglang.srt.hardware_backend.npu.dsv41.attention.projections import (
    _padded_rope_tables,
)
from sglang.srt.hardware_backend.npu.dsv41.attention.request_window import (
    BF16RequestWindow,
)
from sglang.srt.hardware_backend.npu.dsv41.dspark.verify import (
    write_provisional_source_kv,
)
from sglang.kernels.ops.attention.dsv41_ascend.compressor import (
    CompressorState,
    ProjectedCompressor,
)
from sglang.kernels.ops.attention.dsv41_ascend.position_quant import PositionQuant
from sglang.srt.layers.attention.dsv4.dsv41_sparse import RMSNorm as SparseRMSNorm
from sglang.srt.model_executor.forward_mode import ForwardMode


def _make_rope_tables(limit: int, device: torch.device):
    phase = torch.arange(limit, dtype=torch.float32)[:, None] * torch.linspace(
        0.013, 0.17, 32
    )
    freqs_cis = torch.polar(torch.ones_like(phase), phase).to(device)
    cos_pad, sin_pad, lim = _padded_rope_tables(freqs_cis)
    assert lim == limit
    return freqs_cis, cos_pad, sin_pad


def _ref_prepare_rope_scatter(
    engine: ProjectedCompressor,
    pq: PositionQuant,
    kv: torch.Tensor,
    scores: torch.Tensor | None,
    cu: torch.Tensor,
    req_ids: torch.Tensor,
    full_slots: torch.Tensor,
    cos_pad: torch.Tensor,
    sin_pad: torch.Tensor,
    cache_init: torch.Tensor,
):
    ratio = engine.ratio
    ref_prov = engine.prepare(kv, scores, cu, req_ids)
    out_slots = torch.where(
        (ref_prov.positions >= 0) & (full_slots >= 0),
        full_slots // ratio,
        torch.full_like(full_slots, -1),
    )
    kv_cache = cache_init.clone()
    cap = kv_cache.shape[0]
    limit = cos_pad.shape[0] - 1
    valid = (out_slots >= 0) & (out_slots < cap)
    if valid.any():
        idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        rp = ref_prov.rope_positions.index_select(0, idx)
        p = torch.where((rp >= 0) & (rp < limit), rp, torch.full_like(rp, limit))
        cos = cos_pad.index_select(0, p)
        sin = sin_pad.index_select(0, p)
        rot = pq.rope(ref_prov.latent.index_select(0, idx), cos, sin)
        pq.scatter_bf16(rot, out_slots.index_select(0, idx), kv_cache)
    return ref_prov, out_slots, kv_cache


def test_fusion_3a_accuracy(pq: PositionQuant, device: torch.device, library: str | None):
    limit = 2048
    _, cos_pad, sin_pad = _make_rope_tables(limit, device)
    for ratio in (1, 2):
        for tokens in (0, 1, 16, 64, 128, 2048, 4096):
            for with_pooled in (False, True) if tokens in (1, 64, 2048) else (False,):
                torch.manual_seed(1000 + ratio * 100 + tokens)
                num_slots = 16
                pending = torch.randn((num_slots, 2, 512), dtype=torch.float32, device=device)
                lengths = torch.tensor(
                    [0, 1, 2, 3, 127, 128, 129, 2045, 2048, 5, 6, 7, 8, 9, 10, 11],
                    dtype=torch.int64,
                    device=device,
                )
                state = CompressorState(pending.clone(), lengths.clone())
                gamma = (torch.randn(512, dtype=torch.float32, device=device) * 0.1 + 1.0)
                engine = ProjectedCompressor(ratio, gamma, state, library=library)

                if tokens == 0:
                    cu = torch.tensor([0, 0], dtype=torch.int32, device=device)
                    req_ids = torch.tensor([1], dtype=torch.int32, device=device)
                elif tokens == 1:
                    cu = torch.tensor([0, 1], dtype=torch.int32, device=device)
                    req_ids = torch.tensor([1], dtype=torch.int32, device=device)
                else:
                    # Mix normal, odd-start, empty, and invalid request IDs
                    b0 = tokens // 3
                    b1 = tokens // 3
                    b2 = tokens - b0 - b1
                    cu = torch.tensor(
                        [0, b0, b0, b0 + b1, b0 + b1 + b2],
                        dtype=torch.int32,
                        device=device,
                    )
                    req_ids = torch.tensor([1, 2, 7, 99], dtype=torch.int32, device=device)

                kv = torch.randn(
                    (tokens, 512),
                    dtype=torch.bfloat16 if ratio == 1 else torch.float32,
                    device=device,
                )
                scores = (
                    torch.randn((tokens, 512), dtype=torch.float32, device=device) * 10.0
                    if ratio == 2
                    else None
                )
                # Assign distinct compressed slots across requests (matching 128-aligned paging)
                cap = max(tokens + 32, 64)
                full_slots = torch.arange(tokens, dtype=torch.int64, device=device) * ratio + 4
                if tokens >= 16:
                    full_slots[0] = -1  # masked
                    full_slots[3] = cap * ratio + 10  # OOB
                canary = torch.full((cap, 512), -3.5, dtype=torch.bfloat16, device=device)

                pooled_out = (
                    torch.empty((tokens, 512), dtype=torch.float32, device=device)
                    if with_pooled
                    else None
                )
                kv_cache = canary.clone()
                prov, out_slots = engine.prepare_rope_scatter(
                    kv,
                    scores,
                    cu,
                    req_ids,
                    full_slots,
                    cos_pad,
                    sin_pad,
                    pq.tables,
                    kv_cache,
                    pooled=pooled_out,
                )
                ref_prov, ref_slots, ref_cache = _ref_prepare_rope_scatter(
                    engine, pq, kv, scores, cu, req_ids, full_slots, cos_pad, sin_pad, canary
                )

                assert torch.equal(prov.positions.cpu(), ref_prov.positions.cpu()), (
                    f"3A positions C{ratio} T={tokens}"
                )
                assert torch.equal(prov.rope_positions.cpu(), ref_prov.rope_positions.cpu()), (
                    f"3A rope_positions C{ratio} T={tokens}"
                )
                assert torch.equal(prov.starts.cpu(), ref_prov.starts.cpu()), (
                    f"3A starts C{ratio} T={tokens}"
                )
                assert torch.equal(out_slots.cpu(), ref_slots.cpu()), (
                    f"3A out_slots C{ratio} T={tokens}"
                )
                if tokens > 0:
                    # PrepareRopeScatter uses exact 24-bit sqrt+div RMSNorm vs legacy rsqrt+NR:
                    # latent matches legacy Prepare within <= 1 BF16 ULP everywhere, and the
                    # fused RoPE+scatter on latent matches standalone rope+scatter_bf16 BIT-EXACT.
                    ulp = (
                        prov.latent.cpu().view(torch.uint16).to(torch.int32)
                        - ref_prov.latent.cpu().view(torch.uint16).to(torch.int32)
                    ).abs()
                    assert int(ulp.max().item()) <= 1, (
                        f"3A latent C{ratio} T={tokens} max_ulp={int(ulp.max().item())}"
                    )
                    # Verify fused RoPE + scatter is bit-exact on prov.latent
                    exact_cache = canary.clone()
                    valid = (out_slots >= 0) & (out_slots < cap)
                    if valid.any():
                        idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                        rp = prov.rope_positions.index_select(0, idx)
                        p = torch.where((rp >= 0) & (rp < limit), rp, torch.full_like(rp, limit))
                        rot = pq.rope(
                            prov.latent.index_select(0, idx),
                            cos_pad.index_select(0, p),
                            sin_pad.index_select(0, p),
                        )
                        pq.scatter_bf16(rot, out_slots.index_select(0, idx), exact_cache)
                    torch.testing.assert_close(
                        kv_cache.cpu(), exact_cache.cpu(), atol=0, rtol=0
                    )
                    if with_pooled:
                        torch.testing.assert_close(
                            pooled_out.cpu(), ref_prov.pooled.cpu(), atol=0, rtol=0
                        )
                # Prepare must remain read-only on persistent state.
                assert torch.equal(state.pending.cpu(), pending.cpu())
                assert torch.equal(state.committed_lengths.cpu(), lengths.cpu())
    print("PASS Fusion 3A accuracy (C1/C2, T=0..4096, pooled=None/tensor, bit-exact)")


def _ref_index_k_scatter(
    pq: PositionQuant,
    key_raw: torch.Tensor,
    norm_w: torch.Tensor | None,
    eps: float,
    rope_pos: torch.Tensor,
    slots: torch.Tensor,
    cos_pad: torch.Tensor,
    sin_pad: torch.Tensor,
    k_init: torch.Tensor,
    s_init: torch.Tensor,
):
    x = key_raw
    if norm_w is not None:
        norm = SparseRMSNorm(key_raw.shape[-1], eps=eps).to(key_raw.device)
        with torch.no_grad():
            norm.weight.data = norm_w.clone()
        x = norm(x)
    k_ref = k_init.clone()
    s_ref = s_init.clone()
    cap = k_ref.shape[0]
    valid = (slots >= 0) & (slots < cap)
    if valid.any():
        v_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        x_v = x.index_select(0, v_idx)
        rp_v = rope_pos.index_select(0, v_idx)
        sl_v = slots.index_select(0, v_idx)
        limit = cos_pad.shape[0] - 1
        p = torch.where((rp_v >= 0) & (rp_v < limit), rp_v, torch.full_like(rp_v, limit))
        x_rot = pq.rope(x_v, cos_pad.index_select(0, p), sin_pad.index_select(0, p))
        codes, scales = pq.quantize_key(x_rot)
        scales_f16 = scales.to(torch.float16)
        sl_cpu = sl_v.cpu().tolist()
        k_cpu = k_ref.cpu()
        s_cpu = s_ref.cpu()
        codes_cpu = codes.cpu()
        sf16_cpu = scales_f16.cpu()
        for i, s in enumerate(sl_cpu):
            k_cpu[s] = codes_cpu[i]
            s_cpu[s] = sf16_cpu[i]
        return k_cpu, s_cpu
    return k_ref.cpu(), s_ref.cpu()


def test_fusion_3b_accuracy_and_edges(pq: PositionQuant, device: torch.device):
    limit = 2048
    _, cos_pad, sin_pad = _make_rope_tables(limit, device)
    for mode in ("none", "fp32", "bf16"):
        for tokens in (0, 1, 16, 64, 128, 2048, 4096):
            torch.manual_seed(2000 + tokens + len(mode))
            cap = max(tokens + 64, 128)
            key_raw = torch.randn((tokens, 128), dtype=torch.bfloat16, device=device) * 2.0
            if tokens >= 4:
                key_raw[0].zero_()  # exact zero row
                key_raw[1].fill_(torch.tensor(2.0**-125, dtype=torch.bfloat16))  # subnormal
                key_raw[2].fill_(torch.tensor(1024.0, dtype=torch.bfloat16))  # large
            rope_pos = torch.randint(-3, limit + 3, (tokens,), dtype=torch.int64, device=device)
            slots = torch.arange(tokens, dtype=torch.int64, device=device) + 3
            if tokens >= 16:
                slots[0::4] = -1
                slots[3] = cap + 5  # OOB
                slots[5] = 17
                slots[11] = 17  # duplicate slot (last-write-wins)
            norm_w = (
                None
                if mode == "none"
                else torch.randn(
                    (128,),
                    dtype=torch.float32 if mode == "fp32" else torch.bfloat16,
                    device=device,
                )
            )
            eps = 1e-6
            k_init = torch.full((cap, 128), 55, dtype=torch.int8, device=device)
            s_init = torch.full((cap,), 1.5, dtype=torch.float16, device=device)
            k_out, s_out = k_init.clone(), s_init.clone()

            pq.index_k_norm_rope_quant_scatter(
                key_raw, norm_w, eps, rope_pos, slots, cos_pad, sin_pad, k_out, s_out
            )
            k_ref, s_ref = _ref_index_k_scatter(
                pq, key_raw, norm_w, eps, rope_pos, slots, cos_pad, sin_pad, k_init, s_init
            )
            k_diff = (k_out.cpu().to(torch.int32) - k_ref.to(torch.int32)).abs()
            assert int(k_diff.max().item()) <= (0 if mode == "none" else 1), (
                f"3B codes mismatch mode={mode} T={tokens}"
            )
            assert torch.equal(s_out.cpu(), s_ref), (
                f"3B scales mismatch mode={mode} T={tokens}"
            )
    print("PASS Fusion 3B accuracy & edges (FP32/BF16/None, T=0..4096, zero/subnormal/large/dup)")


def test_fusion_3b_scale_group_contention_stress(pq: PositionQuant, device: torch.device):
    """Stress all 16 lanes of shared 32B FP16 scale lines across all 40 cores."""
    limit = 4096
    _, cos_pad, sin_pad = _make_rope_tables(limit, device)
    cap = 4096
    norm_w = torch.randn((128,), dtype=torch.float32, device=device)
    eps = 1e-6

    patterns = [
        ("consecutive_0_4095", torch.arange(cap, dtype=torch.int64, device=device)),
        ("reverse_4095_0", torch.arange(cap - 1, -1, -1, dtype=torch.int64, device=device)),
    ]
    for seed in (11, 29, 73):
        g = torch.Generator().manual_seed(seed)
        patterns.append((f"randperm_seed{seed}", torch.randperm(cap, generator=g).to(device)))
    # Interleaved stride-16 hits all 16 lanes of each 32B line non-contiguously
    stride16 = (
        torch.arange(cap, dtype=torch.int64).view(16, cap // 16).t().reshape(-1).to(device)
    )
    patterns.append(("interleaved_stride16", stride16))

    for name, slots in patterns:
        torch.manual_seed(3000 + len(name))
        key_raw = torch.randn((cap, 128), dtype=torch.bfloat16, device=device) * 3.0
        rope_pos = torch.arange(cap, dtype=torch.int64, device=device)
        k_init = torch.full((cap, 128), -99, dtype=torch.int8, device=device)
        s_init = torch.full((cap,), 7.25, dtype=torch.float16, device=device)
        k_out, s_out = k_init.clone(), s_init.clone()

        for _ in range(5):
            k_out.copy_(k_init)
            s_out.copy_(s_init)
            pq.index_k_norm_rope_quant_scatter(
                key_raw, norm_w, eps, rope_pos, slots, cos_pad, sin_pad, k_out, s_out
            )
            if _ == 0:
                k_ref, s_ref = _ref_index_k_scatter(
                    pq, key_raw, norm_w, eps, rope_pos, slots, cos_pad, sin_pad, k_init, s_init
                )
            assert torch.equal(k_out.cpu(), k_ref), f"Contention k corruption on {name}"
            assert torch.equal(s_out.cpu(), s_ref), f"Contention scale corruption on {name}"
    print("PASS Fusion 3B 16-slot scale-group contention stress (6 patterns x 5 runs, 0 corruption)")


def _make_verify_harness(device: torch.device, *, ratio: int, request_window: bool):
    os.environ["SGLANG_OPT_DSV41_GROUP_CP2_DP2"] = "0"
    backend = DSV41AttentionBackend.__new__(DSV41AttentionBackend)
    backend.device = device
    backend.max_seq = 512
    backend.local_heads = 16
    backend.batch_capacity = 4
    backend.invalid_requests = set()
    backend.page_columns = torch.arange(0, 512, 128, device=device)
    backend.config = SimpleNamespace(
        index_source_layer_ids=[0],
        candidate_source_layer_id=0,
        compress_ratios=[ratio],
    )
    backend.ced_enabled, backend.ced_cut, backend.ced_window = False, 0, 4
    backend.buckets, backend.operators, backend.sources = {}, {}, {}
    backend.forward_metadata = backend.tail_forward_metadata = backend._tail_saved = None
    backend.position = PositionQuant(device=device)

    pages_total = 16
    full_cap = pages_total * 128
    cmp_cap = full_cap // ratio
    window = (
        BF16RequestWindow(num_slots=5, layers=1, capacity=256, page_size=128)
        if request_window
        else None
    )
    backend.request_window = window

    kv_buf = torch.zeros((pages_total, 128 // ratio, 1, 512), dtype=torch.bfloat16, device=device)
    idx_k = torch.zeros((pages_total, 128 // ratio, 1, 128), dtype=torch.int8, device=device)
    idx_s = torch.zeros((pages_total, 128 // ratio, 1, 1), dtype=torch.float16, device=device)
    swa_buf = torch.zeros((pages_total, 128, 1, 512), dtype=torch.bfloat16, device=device)
    full_to_swa = torch.arange(full_cap, dtype=torch.int64, device=device)

    backend.pool = SimpleNamespace(
        num_req_slots=5,
        _swa_local_layer_id=lambda lid: lid,
        get_key_buffer=lambda lid: kv_buf,
        get_swa_buffer=window.buffer if request_window else (lambda lid: swa_buf),
        translate_loc_from_full_to_swa=lambda idx: full_to_swa[idx],
        index_pools={ratio: SimpleNamespace(index_k_buffer=[idx_k], index_scale_buffer=[idx_s])},
        layer_mapping={0: SimpleNamespace(compress_layer_id=0)},
    )
    # Assign distinct non-zero pages (page 0 is reserved/poisoned!) to req slots 1..4
    req_pages = torch.tensor(
        [
            [0, 0, 0, 0],  # req 0 (dummy)
            [1, 2, 3, 4],  # req 1
            [5, 6, 7, 8],  # req 2
            [9, 10, 11, 12],  # req 3
            [13, 14, 15, 0],  # req 4
        ],
        dtype=torch.int64,
        device=device,
    )
    backend.req_pool = SimpleNamespace(
        req_to_token=(req_pages[:, :, None] * 128 + torch.arange(128, device=device)).reshape(5, 512)
    )

    freqs_cis, _, _ = _make_rope_tables(512, device)
    k_norm = SparseRMSNorm(128, eps=1e-6).to(device)
    with torch.no_grad():
        k_norm.weight.copy_(torch.randn(128, dtype=torch.float32, device=device) * 0.2 + 1.0)
    wk_w = torch.randn((512, 128), dtype=torch.bfloat16, device=device) * 0.1
    layer = SimpleNamespace(
        layer_id=0,
        compress_ratio=ratio,
        compressor=SimpleNamespace(
            norm=SimpleNamespace(weight=torch.ones(512, dtype=torch.float32, device=device)),
            project=lambda x: (
                (x.contiguous(), None)
                if ratio == 1
                else (x.float().contiguous(), (x.float() * 0.25).contiguous())
            ),
        ),
        indexer=SimpleNamespace(
            owns_k=True,
            wk=lambda lat: (lat @ wk_w).contiguous(),
            k_norm=k_norm,
        ),
        freqs_cis=freqs_cis,
    )
    assert cmp_cap == kv_buf.view(-1, 512).shape[0]
    return backend, layer, kv_buf, idx_k, idx_s, swa_buf


def test_verify_slot0_non_corruption_and_graph_replay(device: torch.device):
    """Poison slot 0 and verify padded/dummy requests + Graph replay NEVER touch slot 0."""
    for ratio in (1, 2):
        for request_window in (False, True):
            torch.manual_seed(4000 + ratio * 10 + int(request_window))
            backend, layer, kv_buf, idx_k, idx_s, swa_buf = _make_verify_harness(
                device, ratio=ratio, request_window=request_window
            )
            kv_flat = kv_buf.view(-1, 512)
            k_flat = idx_k.view(-1, 128)
            s_flat = idx_s.view(-1)
            swa_flat = swa_buf.view(-1, 512)

            # Poison slot 0 in every cache buffer!
            poison_kv = torch.full((512,), -6.25, dtype=torch.bfloat16, device=device)
            poison_k = torch.full((128,), -77, dtype=torch.int8, device=device)
            poison_s = torch.tensor(3.75, dtype=torch.float16, device=device)
            kv_flat[0].copy_(poison_kv)
            k_flat[0].copy_(poison_k)
            s_flat[0].copy_(poison_s)
            swa_flat[0].copy_(poison_kv)

            batch, width = 4, 6
            rows = batch * width
            x = torch.randn((rows, 512), dtype=torch.bfloat16, device=device)

            def make_fb(req_list, start_list, trunc_slots=None):
                reqs = torch.tensor(req_list, dtype=torch.int64, device=device)
                starts = torch.tensor(start_list, dtype=torch.int64, device=device)
                pos = (starts[:, None] + torch.arange(width, device=device)).flatten()
                # Deliberately put 0 in dummy requests' out_cache_loc to test masking!
                raw_slots = []
                for r, st in zip(req_list, start_list):
                    if r == 0:
                        raw_slots.extend([0] * width)
                    else:
                        raw_slots.extend(
                            backend.req_pool.req_to_token[r, st : st + width].cpu().tolist()
                        )
                if trunc_slots is not None:
                    raw_slots = raw_slots[:trunc_slots]
                out_loc = torch.tensor(raw_slots, dtype=torch.int64, device=device)
                return SimpleNamespace(
                    batch_size=batch,
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    spec_info=SimpleNamespace(draft_token_num=width),
                    positions=pos,
                    input_ids=pos,
                    req_pool_indices=reqs,
                    out_cache_loc=out_loc,
                )

            # 1) Eager verify with dummy requests (slot 0 in out_cache_loc) + truncated out_cache_loc
            fb0 = make_fb([1, 0, 2, 0], [11, 0, 20, 0], trunc_slots=18)
            backend.init_forward_metadata_out_graph(fb0)
            backend.init_forward_metadata_in_graph(fb0)
            # Confirm full_slots has -1 for dummy & truncated padded rows
            meta = backend.forward_metadata
            assert (meta.full_slots[6:12] == -1).all()
            assert (meta.full_slots[18:24] == -1).all()
            if not request_window:
                assert (meta.swa_slots[6:12] == -1).all()
                assert (meta.swa_slots[18:24] == -1).all()

            source = backend._source(layer)
            source.state.committed_lengths[1] = 11
            source.state.committed_lengths[2] = 20
            pending_before = source.state.pending.clone()

            write_provisional_source_kv(backend, layer, x)
            # Slot 0 MUST be 100% untouched!
            assert torch.equal(kv_flat[0].cpu(), poison_kv.cpu()), "Slot 0 KV corrupted!"
            assert torch.equal(k_flat[0].cpu(), poison_k.cpu()), "Slot 0 index_k corrupted!"
            assert torch.equal(s_flat[0].cpu(), poison_s.cpu()), "Slot 0 index_scale corrupted!"
            assert torch.equal(swa_flat[0].cpu(), poison_kv.cpu()), "Slot 0 SWA corrupted!"
            # Provisional write MUST NOT mutate persistent state!
            assert torch.equal(source.state.pending.cpu(), pending_before.cpu())
            assert source.state.committed_lengths[1].item() == 11
            assert source.state.committed_lengths[2].item() == 20

            # All-reject commit -> lengths & pending unchanged!
            backend.commit_after_verify(torch.tensor([0, 0, 0, 0], dtype=torch.int32))
            assert source.state.committed_lengths[1].item() == 11
            assert source.state.committed_lengths[2].item() == 20
            assert torch.equal(source.state.pending.cpu(), pending_before.cpu())

            # 2) NPU Graph capture & mutated-input replay (swapping live vs dummy requests)
            stream = torch.npu.Stream(device=device)
            stream.wait_stream(torch.npu.current_stream(device))
            fb_cap = make_fb([1, 2, 0, 0], [11, 20, 0, 0])
            with torch.npu.stream(stream):
                backend.init_forward_metadata_out_graph(fb_cap)
                backend.init_forward_metadata_in_graph(fb_cap)
                write_provisional_source_kv(backend, layer, x)
            stream.synchronize()
            # Reset provisional commit state before graph capture
            backend.commit_after_verify(torch.tensor([0, 0, 0, 0], dtype=torch.int32))

            graph = torch.npu.NPUGraph()
            with torch.npu.stream(stream):
                backend.init_forward_metadata_out_graph(fb_cap)
            with torch.npu.graph(graph, stream=stream):
                backend.init_forward_metadata_in_graph(fb_cap)
                write_provisional_source_kv(backend, layer, x)
            stream.synchronize()

            # Replay 1: mutate live/dummy requests, positions, and x; partial accept [3, 0, 5, 0]
            fb_r1 = make_fb([0, 3, 1, 0], [0, 33, 11, 0])
            source.state.committed_lengths[3] = 33
            with torch.npu.stream(stream):
                x.normal_()
                backend.init_forward_metadata_out_graph(fb_r1)
                graph.replay()
            stream.synchronize()
            assert torch.equal(kv_flat[0].cpu(), poison_kv.cpu()), "Graph replay 1 KV slot 0!"
            assert torch.equal(k_flat[0].cpu(), poison_k.cpu()), "Graph replay 1 k slot 0!"
            assert torch.equal(s_flat[0].cpu(), poison_s.cpu()), "Graph replay 1 scale slot 0!"
            backend.commit_after_verify(torch.tensor([0, 3, 5, 0], dtype=torch.int32))
            assert source.state.committed_lengths[3].item() == 36
            assert source.state.committed_lengths[1].item() == 16

            # Replay 2: all-dummy batch (worst case for slot-0 poison!)
            fb_r2 = make_fb([0, 0, 0, 0], [0, 0, 0, 0])
            with torch.npu.stream(stream):
                x.normal_()
                backend.init_forward_metadata_out_graph(fb_r2)
                graph.replay()
            stream.synchronize()
            assert torch.equal(kv_flat[0].cpu(), poison_kv.cpu()), "All-dummy replay KV slot 0!"
            assert torch.equal(k_flat[0].cpu(), poison_k.cpu()), "All-dummy replay k slot 0!"
            assert torch.equal(s_flat[0].cpu(), poison_s.cpu()), "All-dummy replay scale slot 0!"
            backend.commit_after_verify(torch.tensor([0, 0, 0, 0], dtype=torch.int32))

    print(
        "PASS Verify slot-0 non-corruption, transactional all-reject/partial-accept & NPU Graph replay "
        "(C1/C2 x paged-SWA/BF16RequestWindow)"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, default=None)
    parser.add_argument("--library-dir", type=str, default=None)
    args = parser.parse_args()
    if args.physical is not None:
        assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    library = (
        os.path.join(args.library_dir, "libdsv41_kernels.so") if args.library_dir else None
    )
    pq = PositionQuant(rotary_dim=64, device=device, library_dir=args.library_dir)
    test_fusion_3a_accuracy(pq, device, library)
    test_fusion_3b_accuracy_and_edges(pq, device)
    test_fusion_3b_scale_group_contention_stress(pq, device)
    test_verify_slot0_non_corruption_and_graph_replay(device)
    print("ALL COMPRESSOR & INDEX FUSION STRESS TESTS PASSED!")


if __name__ == "__main__":
    main()
