"""DSpark linear target verification with provisional C1/C2 state.

Verify writes tentative cache rows for causal attention, but never publishes
compressor state. The sampler subsequently commits exactly anchor+accepted
draft inputs; the sampled bonus has no KV/state entry until the next verify.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from functools import wraps
from types import SimpleNamespace

import torch

from .. import group_cp2_dp2
from sglang.kernels.arch.ascend import dsv41_enabled as enabled

logger = logging.getLogger(__name__)


def _metadata(self, fb, in_capture=False):
    batch, rows = fb.batch_size, fb.input_ids.numel()
    info = fb.spec_info
    width = int(getattr(info, "draft_token_num", 6))
    if width < 1 or rows != batch * width:
        raise ValueError(
            f"910B DSpark target verify requires width >= 1 linear input rows per request "
            f"(got width={width}, batch={batch}, rows={rows})"
        )
    if getattr(info, "ragged_verify_layout", None) is not None:
        raise ValueError(
            "910B DSpark target verify currently uses static uniform-width schedules"
        )
    grouped = group_cp2_dp2.decode_step(fb)
    meta = self._bucket(batch, rows, "verify", with_queries=not grouped)
    if grouped:
        self._stage_group_decode(meta, width, "verify_group_query")
    if not hasattr(meta, "verify_sources"):
        meta.verify_sources = {}
        meta.verify_token_mask = torch.empty(rows, dtype=torch.bool, device=self.device)
        meta.verify_commit_lens = torch.empty(
            batch, dtype=torch.int32, device=self.device
        )
        meta.verify_requests = torch.empty(batch, dtype=torch.int64, device=self.device)
        if meta.verify_window is not None and not grouped:
            meta.verify_window.init_verify(meta, width)
        meta.verify_generation = 0
        meta.verify_committed_generation = -1
    meta.verify_generation += 1
    if self.invalid_requests:
        requests = fb.req_pool_indices[:batch].cpu().tolist()
        if self.invalid_requests.intersection(requests):
            raise RuntimeError(
                "release V4.1 request slots invalidated by a failed CED forward"
            )
    # Replay's view retains the unpadded locations. Stage only this input;
    # requests and positions already live in the runner's static buffers.
    meta.full_slots.fill_(-1)
    slots = fb.out_cache_loc[:rows]
    meta.full_slots[: slots.numel()].copy_(slots)
    meta.verify_requests.copy_(fb.req_pool_indices[:batch])
    meta.starts.copy_(fb.positions.view(batch, width)[:, 0])
    meta.verify_width = width
    self.forward_metadata = self._dsv41_verify_meta = meta
    if self.ced_enabled:
        self.tail_forward_metadata = None
        self._ced_pending = None
        # Allocator free/remap already invalidates CED coverage. Verify only
        # writes the reserved suffix, whose coverage has never been published.


def _metadata_in_graph(self, fb):
    meta = self.forward_metadata
    batch, width = meta.batch, meta.verify_width
    requests = meta.verify_requests
    live = requests != 0
    # Positions are authoritative for both upstream prefix-only seq_lens and
    # standalone expanded-length batches. They also avoid a CPU length mirror.
    prefix = torch.where(live, meta.starts, 0)
    total = (prefix + width).int()
    cu = torch.arange(batch + 1, dtype=torch.int32, device=self.device) * width
    token_table = self.req_pool.req_to_token
    page_indices = requests[:, None] * token_table.shape[1] + self.page_columns[None, :]
    full_pages = (
        token_table.view(-1).index_select(0, page_indices.flatten()).view(batch, -1)
    )
    pages = (full_pages // 128).int()

    meta.cu.copy_(cu)
    meta.lengths.copy_(total)
    state_ids = torch.where(
        live,
        requests,
        self.pool.num_req_slots + torch.arange(batch, device=self.device),
    )
    meta.requests.copy_(state_ids.int())
    meta.accepted.copy_(live.int() * width)
    meta.starts.copy_(prefix)
    meta.compressed_table.copy_(pages)
    meta.verify_token_mask.copy_(live.repeat_interleave(width))
    meta.full_slots.masked_fill_(~meta.verify_token_mask, -1)
    if self.request_window is None:
        swa_pages = (
            self.pool.translate_loc_from_full_to_swa(full_pages.long()) // 128
        ).int()
        meta.table.copy_(swa_pages)
        translated = self.pool.translate_loc_from_full_to_swa(
            meta.full_slots.clamp_min(0)
        )
        meta.swa_slots.copy_(
            torch.where(meta.verify_token_mask & (meta.full_slots >= 0), translated, -1)
        )
    for ratio in (1, 2):
        meta.cmp_lengths[ratio].copy_(total // ratio)
        meta.residual[ratio].copy_(total % ratio)
    if getattr(meta, "group_decode", None) is not None:
        if self.request_window is None:
            meta.swa_slots.masked_fill_(~meta.verify_token_mask, -1)
        self._prepare_group_decode(meta, requests)


def _record(self, layer, source):
    from sglang.kernels.ops.attention.dsv41_ascend.compressor import (
        CompressorState,
        ProjectedCompressor,
    )

    meta, ratio = self.forward_metadata, layer.compress_ratio
    records = meta.verify_sources
    if layer.layer_id not in records:
        rows, batch = meta.rows, meta.batch

        def allocate(shape, dtype):
            return torch.empty(shape, dtype=dtype, device=self.device)

        state = CompressorState.allocate(source.slots, device=self.device)
        records[layer.layer_id] = SimpleNamespace(
            source=source,
            shadow=ProjectedCompressor(ratio, source.gamma, state),
            kv=allocate((rows, 512), torch.bfloat16 if ratio == 1 else torch.float32),
            scores=allocate((rows, 512), torch.float32) if ratio == 2 else None,
            latent=allocate((rows, 512), torch.bfloat16),
            slots=allocate((rows,), torch.int64),
            positions=allocate((rows,), torch.int64),
            rope=allocate((rows,), torch.int64),
            starts=allocate((batch,), torch.int64),
            committed_positions=allocate((rows,), torch.int64),
            committed_rope=allocate((rows,), torch.int64),
            status=allocate((batch,), torch.int32),
            provisional=None,
        )
    return records[layer.layer_id]


def write_provisional_source_kv(self, layer, x):
    meta = self.forward_metadata
    source = self._source(layer)
    record = _record(self, layer, source)
    # Copy only to a bucket-owned shadow. Rejected drafts never become the
    # next call's pending partner, including replayed all-reject verifies.
    if layer.compress_ratio == 2:
        record.shadow.state.pending.copy_(source.state.pending)
    record.shadow.state.committed_lengths.copy_(source.state.committed_lengths)
    record.shadow.state.committed_lengths[meta.requests.long()] = meta.starts
    kv, scores = layer.compressor.project(x)
    if getattr(meta, "group_decode", None) is not None:
        meta.group_decode.gather_projection(
            kv, scores, out_kv=record.kv, out_scores=record.scores
        )
    else:
        record.kv.copy_(kv)
        if scores is not None:
            record.scores.copy_(scores)
    from sglang.srt.hardware_backend.npu.dsv41.attention.projections import (
        _padded_rope_tables,
    )

    cos_pad, sin_pad, _ = _padded_rope_tables(layer.freqs_cis)
    prepared, slots = record.shadow.prepare_rope_scatter(
        record.kv,
        record.scores,
        meta.cu[: meta.batch + 1],
        meta.requests,
        meta.full_slots,
        cos_pad,
        sin_pad,
        self.position.tables,
        self.pool.get_key_buffer(layer.layer_id).squeeze(2),
        out=record.latent,
        positions=record.positions,
        rope_positions=record.rope,
        starts=record.starts,
        out_slots=record.slots,
    )
    # Every tensor in this object has a stable bucket-owned address. It is
    # safe to retain across Graph replay and an intervening eager verify.
    record.provisional = replace(prepared, owner=source)
    self.store_compressed_kv(
        layer,
        prepared.latent,
        prepared.rope_positions,
        slots,
        kv_scattered=True,
    )


def _commit_sources(meta):
    requests = meta.requests.long()
    for record in meta.verify_sources.values():
        record.source.state.committed_lengths[requests] = meta.starts
        record.source.commit(
            record.provisional,
            meta.verify_commit_lens,
            positions=record.committed_positions,
            rope_positions=record.committed_rope,
            status=record.status,
        )
    if meta.verify_window is not None:
        meta.verify_window.commit_verify(meta, comm_role="commit")


def _commit_graph(meta, device, capture_resources=None):
    """Capture once per verify bucket, using a zero-length warmup commit.

    Zero accepts leave pending payloads untouched. Prefix lengths are seeded
    exactly as in an ordinary commit; live accepts are uploaded after capture.
    Provisional objects are replaced on each forward, but all their tensors
    and every source state have bucket-owned stable addresses.
    """
    sources = tuple(meta.verify_sources)
    if getattr(meta, "commit_graph_sources", None) != sources:
        meta.verify_commit_lens.zero_()
        stream, pool = (
            (torch.npu.Stream(device=device), None)
            if capture_resources is None
            else capture_resources
        )
        stream.wait_stream(torch.npu.current_stream(device))
        with torch.npu.stream(stream):
            _commit_sources(meta)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, pool=pool):
            _commit_sources(meta)
        stream.synchronize()
        meta.commit_graph, meta.commit_graph_sources = graph, sources
    return meta.commit_graph


def _commit(self, commit_lens, req_pool_indices=None, *, folded=False):
    """Publish verified input prefix, including anchor and excluding bonus.

    Device accepts never round-trip through the host. Device value/order errors
    are reported in the compressor status, checked at a result boundary; CPU
    inputs can be validated immediately. ``folded`` accounts for a commit
    already recorded in the target epilogue, without submitting it twice.
    """
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError("DSpark acceptance commit runs outside target Graph capture")
    meta = getattr(self, "_dsv41_verify_meta", None)
    if meta is None:
        raise RuntimeError("no target-verify metadata is available to commit")
    if meta.verify_committed_generation == meta.verify_generation:
        raise RuntimeError("target-verify state was already committed")
    counts = commit_lens.detach().flatten()
    if counts.numel() > meta.batch or (
        counts.device.type == "cpu"
        and bool(((counts < 0) | (counts > meta.verify_width)).any())
    ):
        raise ValueError(
            f"commit_lens must count 0..{meta.verify_width} verified inputs, "
            "never the sampled bonus"
        )
    if not folded and (meta.verify_sources or meta.verify_window is not None):
        # Commits run in stream order. Share one capture stream and graph pool
        # across verify buckets (multi-width static schedules and group decode).
        if not hasattr(self, "_verify_commit_capture"):
            self._verify_commit_capture = (
                torch.npu.Stream(device=self.device),
                torch.npu.graph_pool_handle(),
            )
        graph = _commit_graph(meta, self.device, self._verify_commit_capture)
        accepted = meta.verify_commit_lens
        accepted.zero_()
        accepted[: counts.numel()].copy_(counts, non_blocking=True)
        if req_pool_indices is not None:
            if req_pool_indices.numel() != counts.numel():
                raise ValueError(
                    "verify commit requests and lengths have different sizes"
                )
            request_ids = req_pool_indices.to(self.device, non_blocking=True).flatten()
            accepted[: counts.numel()].masked_fill_(
                request_ids != meta.verify_requests[: counts.numel()], -1
            )
        accepted.masked_fill_(meta.verify_requests == 0, 0)
        graph.replay()
    statuses = {number: record.status for number, record in meta.verify_sources.items()}
    meta.verify_committed_generation = meta.verify_generation
    return statuses


def _precapture_commit_graphs(self) -> int:
    """Eagerly capture _commit_graph for all prepared static verify buckets."""
    buckets = getattr(self, "buckets", None)
    if not buckets:
        return 0
    captured = 0
    for key, meta in buckets.items():
        if len(key) < 3 or key[2] != "verify":
            continue
        if not hasattr(meta, "verify_sources"):
            continue
        if not (meta.verify_sources or meta.verify_window is not None):
            continue
        if any(rec.provisional is None for rec in meta.verify_sources.values()):
            continue
        if not hasattr(self, "_verify_commit_capture"):
            self._verify_commit_capture = (
                torch.npu.Stream(device=self.device),
                torch.npu.graph_pool_handle(),
            )
        meta.verify_requests.zero_()
        _commit_graph(meta, self.device, self._verify_commit_capture)
        captured += 1
    return captured


def adapt_metadata(original_meta):
    if not enabled():
        return original_meta

    @wraps(original_meta)
    def metadata(self, fb, in_capture=False):
        if fb.forward_mode.is_target_verify():
            return _metadata(self, fb, in_capture)
        return original_meta(self, fb, in_capture)

    return metadata


def adapt_metadata_in_graph(original_in_graph):
    if not enabled():
        return original_in_graph

    @wraps(original_in_graph)
    def metadata_in_graph(self, fb):
        if fb.forward_mode.is_target_verify():
            return _metadata_in_graph(self, fb)
        return original_in_graph(self, fb)

    return metadata_in_graph
