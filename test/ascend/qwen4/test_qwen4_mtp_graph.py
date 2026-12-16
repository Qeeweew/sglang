"""Unit, parity, and NPU Graph capture/replay tests for Qwen4 MTP Graph adaptation."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.utils import is_npu

pytestmark = pytest.mark.skipif(not is_npu(), reason="Ascend 910B NPU required")


def _ref_qsa_graph_metadata(
    *,
    mode: int,
    bs: int,
    num_rows: int,
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    extend_lens: torch.Tensor | None,
    extend_len: int,
    num_padding: int,
    req_to_token: torch.Tensor,
    max_pages: int,
    ratio: int,
    ring: int,
    full_page: int,
    seq_offset: int = 0,
):
    sl_cpu = seq_lens[:bs].cpu().tolist()
    rp_cpu = req_pool_indices[:bs].cpu().tolist()
    ext_cpu = extend_lens[:bs].cpu().tolist() if extend_lens is not None else None
    rtt_cpu = req_to_token.cpu()
    num_req_slots, row_stride = rtt_cpu.shape
    real_reqs = max(0, min(bs - num_padding, bs))

    row_seq_lens = torch.zeros(num_rows, dtype=torch.int32)
    row_req_pool = torch.zeros(num_rows, dtype=torch.int32)
    row_prefix_lens = torch.zeros(num_rows, dtype=torch.int32)
    compressed_lens = torch.zeros(num_rows, dtype=torch.int32)
    write_locs = torch.zeros(num_rows, dtype=torch.int32)
    logical_positions = torch.zeros(num_rows, dtype=torch.int32)
    state_slots = torch.zeros(num_rows, dtype=torch.int64)
    ring_locs = torch.zeros((num_rows, ratio), dtype=torch.int32)
    page_table = torch.zeros((num_rows, max_pages), dtype=torch.int32)

    valid_pages = min(max_pages, row_stride // full_page)

    for r in range(num_rows):
        if mode == 0:
            if r < real_reqs:
                sl = int(sl_cpu[r]) + seq_offset
                req = int(rp_cpu[r])
                pre = max(sl - 1, 0)
            else:
                sl, req, pre = 1, 0, 0
        elif mode == 1:
            req_row = r // extend_len
            local = r % extend_len
            if req_row < real_reqs:
                base = int(sl_cpu[req_row])
                sl = base + local + 1
                req = int(rp_cpu[req_row])
                pre = base
            else:
                sl, req, pre = 1, 0, 0
        else:
            offset = 0
            fallback_ext = num_rows // max(bs, 1)
            sl, req, pre = 1, 0, 0
            for j in range(real_reqs):
                eff = max(int(ext_cpu[j]) if ext_cpu is not None else fallback_ext, 0)
                if r < offset + eff:
                    local = r - offset
                    base = int(sl_cpu[j])
                    pre = max(base - eff, 0)
                    sl = min(pre + 1 + local, base)
                    req = int(rp_cpu[j])
                    break
                offset += eff

        cur = max(sl - 1, 0)
        last_loc = int(rtt_cpu[req, cur].item()) if 0 <= req < num_req_slots and cur < row_stride else 0
        cmp_len = sl // ratio if sl > 0 else 0
        boundary = sl > 0 and (sl % ratio == 0)
        wloc = (last_loc // ratio) if (boundary and last_loc >= 0) else 0

        row_seq_lens[r] = sl
        row_req_pool[r] = req
        row_prefix_lens[r] = pre
        compressed_lens[r] = cmp_len
        write_locs[r] = wloc
        logical_positions[r] = cur
        state_slots[r] = req * ring + (cur % ring)
        for k in range(ratio):
            member = max(cur - (ratio - 1 - k), 0)
            ring_locs[r, k] = req * ring + (member % ring)
        for p in range(valid_pages):
            loc = int(rtt_cpu[req, p * full_page].item()) if 0 <= req < num_req_slots else 0
            page_table[r, p] = max(loc // full_page, 0)

    return {
        "row_seq_lens": row_seq_lens,
        "row_req_pool": row_req_pool,
        "row_prefix_lens": row_prefix_lens,
        "compressed_lens": compressed_lens,
        "write_locs": write_locs,
        "logical_positions": logical_positions,
        "state_slots": state_slots,
        "ring_locs": ring_locs,
        "page_table": page_table,
    }


def _make_qsa_metadata_bundle(num_rows: int, max_pages: int, ratio: int, ring: int, cpage: int):
    indexer = SimpleNamespace(
        compress_ratio=ratio,
        graph_prefix_lengths=torch.full((num_rows,), -7, dtype=torch.int32, device="npu"),
        graph_compressed_lengths=torch.full((num_rows,), -7, dtype=torch.int32, device="npu"),
        graph_write_locs=torch.full((num_rows,), -7, dtype=torch.int32, device="npu"),
        graph_compressed_page_table=torch.full(
            (num_rows, max_pages), -7, dtype=torch.int32, device="npu"
        ),
        decode_logical_positions=torch.full((num_rows,), -7, dtype=torch.int32, device="npu"),
        pending_ring_slots=torch.full((num_rows,), -7, dtype=torch.int64, device="npu"),
        graph_ring_group_locs=torch.full((num_rows, ratio), -7, dtype=torch.int32, device="npu"),
    )
    metadata = SimpleNamespace(
        sequence_lengths=torch.full((num_rows,), -7, dtype=torch.int32, device="npu"),
        row_req_pool_indices=torch.full((num_rows,), -7, dtype=torch.int32, device="npu"),
        indexer_metadata=indexer,
    )
    pool = SimpleNamespace(qsa_ring_size=ring, qsa_compressed_page_size=cpage)
    return metadata, pool


def _assert_qsa_metadata_close(metadata, ref):
    indexer = metadata.indexer_metadata
    torch.testing.assert_close(metadata.sequence_lengths.cpu(), ref["row_seq_lens"], atol=0, rtol=0)
    torch.testing.assert_close(
        metadata.row_req_pool_indices.cpu(), ref["row_req_pool"], atol=0, rtol=0
    )
    torch.testing.assert_close(
        indexer.graph_prefix_lengths.cpu(), ref["row_prefix_lens"], atol=0, rtol=0
    )
    torch.testing.assert_close(
        indexer.graph_compressed_lengths.cpu(), ref["compressed_lens"], atol=0, rtol=0
    )
    torch.testing.assert_close(indexer.graph_write_locs.cpu(), ref["write_locs"], atol=0, rtol=0)
    torch.testing.assert_close(
        indexer.decode_logical_positions.cpu(), ref["logical_positions"], atol=0, rtol=0
    )
    torch.testing.assert_close(
        indexer.pending_ring_slots.cpu(), ref["state_slots"], atol=0, rtol=0
    )
    torch.testing.assert_close(
        indexer.graph_ring_group_locs.cpu(), ref["ring_locs"], atol=0, rtol=0
    )
    torch.testing.assert_close(
        indexer.graph_compressed_page_table.cpu(), ref["page_table"], atol=0, rtol=0
    )


def test_no_sgl_kernel_npu_installed():
    assert importlib.util.find_spec("sgl_kernel_npu") is None


@pytest.mark.parametrize(
    "mode,bs,num_rows,extend_len,num_padding,seq_offset,idx_dtype",
    [
        (0, 1, 1, 0, 0, 0, torch.int32),
        (0, 4, 4, 0, 1, 2, torch.int64),
        (1, 3, 12, 4, 1, 0, torch.int32),
        (1, 5, 20, 4, 2, 0, torch.int64),
        (2, 4, 16, 0, 1, 0, torch.int32),
        (2, 3, 12, 0, 0, 0, torch.int64),
    ],
)
def test_qsa_graph_metadata_modes_and_odd_pages(
    mode, bs, num_rows, extend_len, num_padding, seq_offset, idx_dtype
):
    from sglang.kernels.ops.attention.qsa_ascend.metadata import qsa_graph_metadata

    torch.manual_seed(42 + mode * 17 + bs)
    ratio, cpage, ring = 4, 16, 8
    full_page = ratio * cpage  # 64
    max_pages = 513  # odd page count to test 32B-sector safety across AIV cores
    row_stride = max_pages * full_page + 7  # 32839, matches real Qwen4 req_to_token width
    num_req_slots = 16

    rtt = torch.zeros((num_req_slots, row_stride), dtype=torch.int32, device="npu")
    # Populate realistic page-aligned token slots for active request slots 1..num_req_slots-1
    page_ids = torch.randint(1, 1024, (num_req_slots, max_pages), dtype=torch.int32)
    page_ids[0].zero_()
    # Inject a few zero/negative holes to verify clamping behavior
    page_ids[2, 5] = 0
    for r in range(1, num_req_slots):
        base_slots = (page_ids[r].unsqueeze(1) * full_page + torch.arange(full_page)).reshape(-1)
        rtt[r, : max_pages * full_page].copy_(base_slots.to("npu"))
    rtt[2, 5 * full_page] = -64

    seq_lens = torch.tensor(
        [1, 4, 15, 64, 512][:bs], dtype=idx_dtype, device="npu"
    )
    req_pool = torch.tensor([3, 1, 7, 2, 5][:bs], dtype=idx_dtype, device="npu")
    extend_lens = (
        torch.tensor([4, 0, 2, 3, 1][:bs], dtype=idx_dtype, device="npu")
        if mode == 2
        else None
    )

    metadata, pool = _make_qsa_metadata_bundle(num_rows, max_pages, ratio, ring, cpage)
    qsa_graph_metadata(
        mode=mode,
        bs=bs,
        num_rows=num_rows,
        seq_lens=seq_lens,
        req_pool_indices=req_pool,
        extend_lens=extend_lens,
        extend_len=extend_len,
        num_padding=num_padding,
        metadata=metadata,
        req_to_token=rtt,
        pool=pool,
        seq_offset=seq_offset,
    )
    torch.npu.synchronize()

    ref = _ref_qsa_graph_metadata(
        mode=mode,
        bs=bs,
        num_rows=num_rows,
        seq_lens=seq_lens,
        req_pool_indices=req_pool,
        extend_lens=extend_lens,
        extend_len=extend_len,
        num_padding=num_padding,
        req_to_token=rtt,
        max_pages=max_pages,
        ratio=ratio,
        ring=ring,
        full_page=full_page,
        seq_offset=seq_offset,
    )
    _assert_qsa_metadata_close(metadata, ref)


def test_qsa_graph_metadata_npu_graph_replay():
    from sglang.kernels.ops.attention.qsa_ascend.metadata import qsa_graph_metadata

    torch.manual_seed(99)
    ratio, cpage, ring, full_page = 4, 16, 8, 64
    bs, extend_len, num_rows, max_pages = 3, 4, 12, 129
    row_stride = max_pages * full_page + 7
    rtt = torch.arange(16 * row_stride, dtype=torch.int32).reshape(16, row_stride).to("npu")
    rtt[0].zero_()

    seq_lens = torch.tensor([10, 23, 35], dtype=torch.int32, device="npu")
    req_pool = torch.tensor([2, 5, 9], dtype=torch.int32, device="npu")
    metadata, pool = _make_qsa_metadata_bundle(num_rows, max_pages, ratio, ring, cpage)

    stream = torch.npu.Stream()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g, stream=stream, auto_dispatch_capture=True):
        qsa_graph_metadata(
            mode=1,
            bs=bs,
            num_rows=num_rows,
            seq_lens=seq_lens,
            req_pool_indices=req_pool,
            extend_lens=None,
            extend_len=extend_len,
            num_padding=1,
            metadata=metadata,
            req_to_token=rtt,
            pool=pool,
        )

    # Mutate inputs before replay and verify replayed metadata matches new values.
    seq_lens.copy_(torch.tensor([128, 7, 99], dtype=torch.int32, device="npu"))
    req_pool.copy_(torch.tensor([4, 11, 6], dtype=torch.int32, device="npu"))
    g.replay()
    torch.npu.synchronize()

    ref = _ref_qsa_graph_metadata(
        mode=1,
        bs=bs,
        num_rows=num_rows,
        seq_lens=seq_lens,
        req_pool_indices=req_pool,
        extend_lens=None,
        extend_len=extend_len,
        num_padding=1,
        req_to_token=rtt,
        max_pages=max_pages,
        ratio=ratio,
        ring=ring,
        full_page=full_page,
    )
    _assert_qsa_metadata_close(metadata, ref)


@pytest.mark.parametrize(
    "shape,dtype",
    [
        # 5D GDN SSM state
        ((4, 16, 4, 32, 32), torch.bfloat16),
        # 4D PLE short_conv state
        ((6, 16, 128, 3), torch.bfloat16),
        # 3D 16-byte PLE ngram state (state_bytes=16 < 32B sector boundary!)
        ((6, 16, 4), torch.int32),
    ],
)
def test_gdn_move_intermediate_cache_generalized_and_graph(shape, dtype):
    from sglang.kernels.ops.mamba.ascend_state import gdn_move_intermediate_cache

    torch.manual_seed(123)
    L, pool_size = shape[0], shape[1]
    W = 4
    N_inter = 8
    inter_shape = (L, N_inter, W, *shape[2:])
    if dtype.is_floating_point:
        dst = torch.randn(shape, dtype=dtype, device="npu")
        inter = torch.randn(inter_shape, dtype=dtype, device="npu")
    else:
        dst = torch.randint(-1000, 1000, shape, dtype=dtype, device="npu")
        inter = torch.randint(-1000, 1000, inter_shape, dtype=dtype, device="npu")

    # Include adjacent dst slots (2, 3, 4) and invalid (-1) step to verify 16B safety.
    dst_ref = dst.clone()
    dst_idx = torch.tensor([2, 3, 4, 10, 15], dtype=torch.int64, device="npu")
    src_idx = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64, device="npu")
    step_idx = torch.tensor([1, 3, -1, 0, 2], dtype=torch.int64, device="npu")

    # Reference
    for i in range(dst_idx.numel()):
        st = int(step_idx[i].item())
        if st >= 0:
            dst_ref[:, int(dst_idx[i].item())] = inter[:, int(src_idx[i].item()), st]

    gdn_move_intermediate_cache(dst, inter, dst_idx, src_idx, step_idx)
    torch.npu.synchronize()
    torch.testing.assert_close(dst.cpu(), dst_ref.cpu(), atol=0, rtol=0)

    # Also verify inside NPUGraph with mutated step_idx
    step_idx2 = torch.tensor([0, -1, 2, 3, -1], dtype=torch.int64, device="npu")
    dst_g = dst.clone()
    dst_ref2 = dst.clone()
    for i in range(dst_idx.numel()):
        st = int(step_idx2[i].item())
        if st >= 0:
            dst_ref2[:, int(dst_idx[i].item())] = inter[:, int(src_idx[i].item()), st]

    stream = torch.npu.Stream()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g, stream=stream, auto_dispatch_capture=True):
        gdn_move_intermediate_cache(dst_g, inter, dst_idx, src_idx, step_idx)
    step_idx.copy_(step_idx2)
    g.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(dst_g.cpu(), dst_ref2.cpu(), atol=0, rtol=0)


def test_gdn_copy_slots_active_skip_and_graph():
    from sglang.kernels.ops.mamba.ascend_state import gdn_copy_slots

    torch.manual_seed(77)
    states = torch.randn((8, 16, 256, 3), dtype=torch.bfloat16, device="npu")
    dst_idx = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device="npu")
    src_idx = torch.tensor([6, 7, 8, 9], dtype=torch.int64, device="npu")
    step_idx = torch.tensor([-1, 0, -1, 2], dtype=torch.int64, device="npu")

    ref = states.clone()
    ref[:, 2] = states[:, 7]
    ref[:, 4] = states[:, 9]

    gdn_copy_slots(states, dst_idx, src_idx, step_idx)
    torch.npu.synchronize()
    torch.testing.assert_close(states.cpu(), ref.cpu(), atol=0, rtol=0)

    # Verify all-negative step_idx leaves states untouched under NPUGraph replay.
    before = states.clone()
    step_idx.fill_(-1)
    stream = torch.npu.Stream()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g, stream=stream, auto_dispatch_capture=True):
        gdn_copy_slots(states, dst_idx, src_idx, step_idx)
    g.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(states.cpu(), before.cpu(), atol=0, rtol=0)


@pytest.mark.parametrize("use_draft_probs", [False, True])
def test_verify_sampling_chain_fast_path_matches_reference(use_draft_probs):
    from sglang.kernels.ops.speculative.verify_sampling import (
        _torch_tree_speculative_sampling,
    )

    torch.manual_seed(2026 + int(use_draft_probs))
    bs, num_draft, vocab = 4, 4, 64
    candidates = torch.randint(0, vocab, (bs, num_draft), dtype=torch.int32, device="npu")
    retrive_index = torch.arange(bs * num_draft, dtype=torch.int32, device="npu").reshape(
        bs, num_draft
    )
    retrive_next_token = torch.tensor(
        [[1, 2, 3, -1]] * bs, dtype=torch.int32, device="npu"
    )
    retrive_next_sibling = torch.full((bs, num_draft), -1, dtype=torch.int32, device="npu")
    uniform_samples = torch.rand((bs, num_draft), dtype=torch.float32, device="npu")
    uniform_final = torch.rand((bs,), dtype=torch.float32, device="npu")

    target_probs = torch.softmax(
        torch.randn((bs, num_draft, vocab), dtype=torch.float32, device="npu"), dim=-1
    )
    draft_probs = torch.softmax(
        torch.randn((bs, num_draft, vocab), dtype=torch.float32, device="npu"), dim=-1
    )
    # Force row 0 to accept all, row 1 to reject at step 0, row 2 identical draft/target residual==0
    for j in range(num_draft - 1):
        target_probs[0, j].zero_()
        target_probs[0, j, candidates[0, j + 1]] = 1.0
        target_probs[1, j, candidates[1, j + 1]] = 0.0
    if use_draft_probs:
        draft_probs[2] = target_probs[2].clone()
        uniform_samples[2, 1] = 0.99999

    # Fast path (num_draft == max_accept)
    pred_fast = torch.full((bs * num_draft,), -99, dtype=torch.int32, device="npu")
    acc_idx_fast = torch.full((bs, num_draft), -1, dtype=torch.int32, device="npu")
    acc_num_fast = torch.zeros((bs,), dtype=torch.int32, device="npu")
    _torch_tree_speculative_sampling(
        predicts=pred_fast,
        accept_index=acc_idx_fast,
        accept_token_num=acc_num_fast,
        candidates=candidates,
        retrive_index=retrive_index,
        retrive_next_token=retrive_next_token,
        retrive_next_sibling=retrive_next_sibling,
        uniform_samples=uniform_samples,
        uniform_samples_for_final_sampling=uniform_final,
        target_probs=target_probs,
        draft_probs=draft_probs,
        use_draft_probs=use_draft_probs,
    )

    # Scalar reference path (force max_accept = num_draft + 1 so scalar tree loop runs)
    pred_ref = torch.full((bs * num_draft,), -99, dtype=torch.int32, device="npu")
    acc_idx_ref = torch.full((bs, num_draft + 1), -1, dtype=torch.int32, device="npu")
    acc_num_ref = torch.zeros((bs,), dtype=torch.int32, device="npu")
    _torch_tree_speculative_sampling(
        predicts=pred_ref,
        accept_index=acc_idx_ref,
        accept_token_num=acc_num_ref,
        candidates=candidates,
        retrive_index=retrive_index,
        retrive_next_token=retrive_next_token,
        retrive_next_sibling=retrive_next_sibling,
        uniform_samples=uniform_samples,
        uniform_samples_for_final_sampling=uniform_final,
        target_probs=target_probs,
        draft_probs=draft_probs,
        use_draft_probs=use_draft_probs,
    )
    torch.npu.synchronize()

    torch.testing.assert_close(acc_num_fast.cpu(), acc_num_ref.cpu(), atol=0, rtol=0)
    torch.testing.assert_close(
        acc_idx_fast.cpu(), acc_idx_ref[:, :num_draft].cpu(), atol=0, rtol=0
    )
    torch.testing.assert_close(pred_fast.cpu(), pred_ref.cpu(), atol=0, rtol=0)


def test_eagle_post_verify_graphs_npu_capture_and_replay(monkeypatch):
    """End-to-end NPU Graph capture & multi-replay test of EaglePostVerifyGraphs."""
    import contextlib

    @contextlib.contextmanager
    def _fake_graph_capture(stream=None):
        with torch.npu.stream(stream):
            yield SimpleNamespace(stream=stream)

    monkeypatch.setattr("sglang.srt.runtime_context.mamba_track_grid", lambda _page: 64)
    monkeypatch.setattr(
        "sglang.srt.speculative.eagle_utils.get_spec",
        lambda: SimpleNamespace(
            speculative_use_rejection_sampling=False,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        ),
    )
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_parallel",
        lambda: SimpleNamespace(
            tp_group=SimpleNamespace(world_size=1),
            attn_tp_group=SimpleNamespace(world_size=1),
        ),
    )
    monkeypatch.setattr(
        "sglang.srt.distributed.parallel_state.graph_capture",
        _fake_graph_capture,
    )
    from sglang.kernels.ops.mamba.ascend_state import (
        gdn_copy_slots,
        gdn_move_intermediate_cache,
    )
    from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.sampling.sampling_batch_info import SamplingFacts
    from sglang.srt.speculative.eagle_post_verify_graphs import EaglePostVerifyGraphs

    torch.manual_seed(314)
    bs, W, vocab = 2, 4, 128
    L, pool_size = 2, 16
    device = torch.device("npu")

    # Mock GDN + PLE recurrent state commit inside target_worker.model_runner
    ssm_states = torch.randn((L, pool_size, 2, 16, 16), dtype=torch.bfloat16, device=device)
    inter_ssm = torch.randn((L, bs, W, 2, 16, 16), dtype=torch.bfloat16, device=device)
    conv_states = torch.randn((L, pool_size, 64, 3), dtype=torch.bfloat16, device=device)
    ngram_states = torch.randint(0, 500, (L, pool_size, 4), dtype=torch.int32, device=device)
    inter_ngram = torch.randint(0, 500, (L, bs, W, 4), dtype=torch.int32, device=device)

    class _FakeAttnBackend:
        def forward_state_slots(self, n, track_indices):
            working = torch.tensor([1, 2][:n], dtype=torch.int64, device=device)
            track = (
                torch.tensor([5, 6][:n], dtype=torch.int64, device=device)
                if track_indices is not None
                else None
            )
            return ForwardStateSlots(working=working, track=track, ring=None)

        def commit_mamba_states_after_verify(
            self,
            *,
            batch_size,
            req_pool_indices,
            mamba_track_indices,
            mamba_track_seqlens,
            accept_lengths,
            accept_index,
            num_draft_tokens,
            prepared_step_indices=None,
            state_slots=None,
            **_kwargs,
        ):
            src_idx = torch.arange(batch_size, dtype=torch.int64, device=device)
            step = (accept_lengths.to(torch.int64) - 1).clamp(min=0, max=W - 1)
            gdn_move_intermediate_cache(ssm_states, inter_ssm, state_slots.working, src_idx, step)
            gdn_move_intermediate_cache(
                ngram_states, inter_ngram, state_slots.working, src_idx, step
            )
            if mamba_track_indices is not None and prepared_step_indices is not None:
                track_steps = (
                    prepared_step_indices[1]
                    if isinstance(prepared_step_indices, tuple)
                    else prepared_step_indices
                )
                if track_steps is not None:
                    gdn_copy_slots(
                        conv_states, state_slots.track, state_slots.working, track_steps
                    )

    model_runner = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_5")),
        attn_backend=_FakeAttnBackend(),
        req_to_token_pool=SimpleNamespace(req_to_token=None),
    )
    target_worker = SimpleNamespace(model_runner=model_runner)

    # Monkeypatch mambaish_config & commit_mamba_states_after_verify hooks via real path:
    # We patch mambaish_config check by setting _stages_state_slots=True and testing
    # commit_mamba_states_after_verify directly via a thin subclass.
    class _TestPostVerifyGraphs(EaglePostVerifyGraphs):
        def _commit(self, slot, outputs):
            staged = slot.staged
            state_slots = ForwardStateSlots(
                staged["state_slots"], staged.get("track_state_slots"), staged.get("ring_rows")
            )
            self._target_worker.model_runner.attn_backend.commit_mamba_states_after_verify(
                batch_size=slot.num_requests,
                req_pool_indices=staged["req_pool_indices"],
                mamba_track_indices=staged.get("track_indices"),
                mamba_track_seqlens=None,
                accept_lengths=outputs[1],
                accept_index=outputs[2],
                num_draft_tokens=slot.tokens_per_request,
                prepared_step_indices=outputs[6],
                state_slots=state_slots,
            )

    pvg = _TestPostVerifyGraphs(
        target_worker=target_worker,
        simulated_acc_len_rng=torch.Generator(),
    )
    pvg._stages_state_slots = True

    logits_buf = torch.zeros((bs * W, vocab), dtype=torch.bfloat16, device=device)
    logits_output = SimpleNamespace(
        next_token_logits=logits_buf,
        next_token_logits_vocab_shard=None,
    )
    ridx = torch.arange(bs * W, dtype=torch.int32, device=device).reshape(bs, W)
    rnext = torch.tensor([[1, 2, 3, -1]] * bs, dtype=torch.int32, device=device)
    rsib = torch.full((bs, W), -1, dtype=torch.int32, device=device)

    def _make_round(
        draft_toks,
        target_argm,
        seq_lens_val,
        greedy=True,
        *,
        need_top_k=False,
        need_top_p=False,
        max_top_k=None,
    ):
        logits_buf.fill_(-10.0)
        for i, tok in enumerate(target_argm):
            logits_buf[i, tok] = 10.0
        verify_input = SimpleNamespace(
            draft_token=torch.tensor(draft_toks, dtype=torch.int32, device=device),
            draft_token_num=W,
            max_tree_depth=W,
            topk=1,
            draft_probs=None,
            retrieve_index=ridx,
            retrieve_next_token=rnext,
            retrieve_next_sibling=rsib,
        )
        batch = SimpleNamespace(
            device=device,
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens=torch.tensor(seq_lens_val, dtype=torch.int32, device=device),
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int32, device=device),
            mamba_track_indices=torch.tensor([5, 6], dtype=torch.int64, device=device),
            hisparse_coordinator=None,
            return_logprob=False,
            tree_cache=SimpleNamespace(page_size=64),
            sampling_info=SimpleNamespace(
                temperatures=torch.ones((bs, 1), dtype=torch.float32, device=device),
                top_ks=torch.full((bs,), max_top_k or 20, dtype=torch.int32, device=device),
                top_ps=torch.full((bs,), 0.95, dtype=torch.float32, device=device),
                facts=SamplingFacts(
                    all_greedy=greedy,
                    need_top_k=need_top_k,
                    need_top_p=need_top_p,
                    need_min_p=False,
                    max_top_k=max_top_k,
                ),
            ),
        )
        return batch, verify_input

    # 1. Heterogeneous top_k (need_top_k=True with unbounded max_top_k=None) falls back to eager.
    b_unb, v_unb = _make_round(
        [1, 2, 3, 4, 5, 6, 7, 8],
        [2, 3, 4, 5, 6, 7, 8, 9],
        [10, 20],
        greedy=False,
        need_top_k=True,
        need_top_p=True,
        max_top_k=None,
    )
    assert (
        pvg.run(
            batch=b_unb,
            verify_input=v_unb,
            logits_output=logits_output,
            can_run_cuda_graph=True,
        )
        is None
    )

    # 1b. Non-greedy compact top_k + top_p captures & replays NPUGraph cleanly on NPU.
    for _ in range(8):
        b_ng, v_ng = _make_round(
            [10, 11, 12, 13, 20, 21, 22, 23],
            [11, 12, 99, 14, 21, 88, 23, 24],
            [10, 20],
            greedy=False,
            need_top_k=True,
            need_top_p=True,
            max_top_k=20,
        )
        res_ng = pvg.run(
            batch=b_ng,
            verify_input=v_ng,
            logits_output=logits_output,
            can_run_cuda_graph=True,
        )
        assert res_ng is not None
        torch.npu.synchronize()
        assert res_ng[1].cpu().tolist() == [3, 2]
        assert res_ng[4].cpu().tolist() == [99, 88]

    # 2. Run 4 warmup rounds (2 per alternating slot) + 2 capture rounds + 2 pure-replay rounds.
    test_rounds = [
        # (draft_tokens, target_argmax, seq_lens, expected_accept_lens, expected_bonus)
        ([10, 11, 12, 13, 20, 21, 22, 23], [11, 12, 99, 14, 21, 88, 23, 24], [10, 20], [3, 2], [99, 88]),
        ([10, 11, 12, 13, 20, 21, 22, 23], [11, 12, 13, 77, 70, 22, 23, 24], [15, 25], [4, 1], [77, 70]),
        ([10, 11, 12, 13, 20, 21, 22, 23], [50, 12, 13, 14, 21, 22, 23, 60], [30, 40], [1, 4], [50, 60]),
        ([10, 11, 12, 13, 20, 21, 22, 23], [11, 44, 13, 14, 21, 22, 55, 24], [61, 62], [2, 3], [44, 55]),
        # Capture rounds (turn 0 & turn 1)
        ([1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 33, 6, 7, 44, 9], [62, 12], [4, 3], [33, 44]),
        ([1, 2, 3, 4, 5, 6, 7, 8], [2, 55, 4, 5, 66, 7, 8, 9], [10, 63], [2, 1], [55, 66]),
        # Pure NPU Graph replay rounds (must reflect mutated inputs & update recurrent states!)
        ([7, 8, 9, 10, 30, 31, 32, 33], [8, 9, 10, 111, 31, 32, 33, 122], [63, 127], [4, 4], [111, 122]),
        ([7, 8, 9, 10, 30, 31, 32, 33], [101, 9, 10, 11, 31, 102, 33, 34], [20, 30], [1, 2], [101, 102]),
    ]

    for idx, (dtok, targ, sl_val, exp_acc, exp_bonus) in enumerate(test_rounds):
        batch, v_in = _make_round(dtok, targ, sl_val, greedy=True)
        res = pvg.run(
            batch=batch,
            verify_input=v_in,
            logits_output=logits_output,
            can_run_cuda_graph=True,
        )
        assert res is not None
        predict, accept_lens, accept_index, new_seq_lens, bonus_tokens, _draft_ext = res
        torch.npu.synchronize()
        assert accept_lens.cpu().tolist() == exp_acc, f"round {idx} accept_lens mismatch"
        assert bonus_tokens.cpu().tolist() == exp_bonus, f"round {idx} bonus mismatch"
        assert new_seq_lens.cpu().tolist() == [
            sl_val[0] + exp_acc[0],
            sl_val[1] + exp_acc[1],
        ], f"round {idx} new_seq_lens mismatch"
        # Verify committed GDN SSM and PLE ngram states match the accepted step!
        torch.testing.assert_close(
            ssm_states[:, 1].cpu(), inter_ssm[:, 0, exp_acc[0] - 1].cpu(), atol=0, rtol=0
        )
        torch.testing.assert_close(
            ngram_states[:, 2].cpu(), inter_ngram[:, 1, exp_acc[1] - 1].cpu(), atol=0, rtol=0
        )

    # Confirm both alternating slots actually captured NPUGraphs.
    state = next(iter(pvg._graphs._states.values()))
    assert all(slot.graph is not None and slot.commit_graph is None for slot in state.slots)


@pytest.mark.parametrize("page_size", [16, 64, 128])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_npu_paged_allocator_alloc_extend_triton_parity(page_size, idx_dtype):
    from sglang.srt.hardware_backend.npu.allocator_npu import (
        NPUPagedTokenToKVPoolAllocator,
    )
    from sglang.srt.mem_cache.allocator.paged import alloc_extend_naive

    alloc = NPUPagedTokenToKVPoolAllocator(
        size=page_size * 64,
        page_size=page_size,
        dtype=torch.bfloat16,
        device="npu",
        kvcache=SimpleNamespace(),
        need_sort=False,
    )
    free_snapshot = alloc.free_pages.clone()
    pre_cpu = torch.tensor([0, page_size - 2, page_size], dtype=idx_dtype)
    ext_cpu = torch.tensor([page_size + 3, 5, 0], dtype=idx_dtype)
    seq_cpu = pre_cpu + ext_cpu
    pre = pre_cpu.to("npu")
    seq = seq_cpu.to("npu")
    last = torch.tensor(
        [-1, 5 * page_size + page_size - 3, 9 * page_size + page_size - 1],
        dtype=idx_dtype,
        device="npu",
    )
    total_ext = int(ext_cpu.sum().item())

    out_ref = torch.empty((total_ext,), dtype=torch.int32, device="npu")
    alloc_extend_naive(pre, seq, last, free_snapshot, out_ref, page_size, "npu")

    out_act = alloc.alloc_extend(
        pre, pre_cpu, seq, seq_cpu, last, total_ext
    )
    torch.npu.synchronize()
    assert out_act is not None and out_act.dtype == torch.int32
    torch.testing.assert_close(out_act.cpu(), out_ref.cpu(), atol=0, rtol=0)


def test_stage_spec_kv_lens_h2d_ring_wrap():
    from sglang.srt.speculative.eagle_utils import _stage_spec_kv_lens_h2d

    results = []
    for k in range(16):
        alloc_l = [k + 1, k + 10, k + 100]
        targ_l = [k + 5, k + 14, k + 104]
        c_cpu, n_cpu, c_dev, n_dev = _stage_spec_kv_lens_h2d(alloc_l, targ_l, "npu")
        results.append((alloc_l, targ_l, c_cpu, n_cpu, c_dev, n_dev))
    torch.npu.synchronize()
    for alloc_l, targ_l, c_cpu, n_cpu, c_dev, n_dev in results:
        assert c_cpu.tolist() == alloc_l
        assert n_cpu.tolist() == targ_l
        assert c_dev.cpu().tolist() == alloc_l
        assert n_dev.cpu().tolist() == targ_l

