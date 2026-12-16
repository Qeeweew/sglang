"""V4.1/910B BF16 Q/K preparation and FP32 compressor projections.

The C2 GEMMs consume startup-repacked BF16 weights and publish FP32 directly.
JIT specializations are prepared before Graph capture; repacking occurs at load time.
"""

from __future__ import annotations

import logging
from functools import cache, wraps

import torch
from sglang.srt.hardware_backend.npu.dsv41.dense_weights import enabled
from sglang.srt.hardware_backend.npu.dsv41.geometry import V41

logger = logging.getLogger(__name__)


class _CompactRope:
    """Zero-launch carrier for compact FP32 RoPE lanes across the 64-lane interface."""

    __slots__ = ("_dsv41_compact_rope", "shape", "dtype", "device")

    def __init__(self, cos, sin, inverse):
        self._dsv41_compact_rope = (cos, sin, inverse)
        self.shape = (cos.shape[0], 1, 1, cos.shape[-1] * 2)
        self.dtype = cos.dtype
        self.device = cos.device


def _can_native_rope_gather(cos_pad):
    half = cos_pad.shape[1]
    return (
        cos_pad.device.type == "npu"
        and cos_pad.dtype == torch.float32
        and 0 < half <= 32
        and half % 8 == 0
    )


def _padded_rope_tables(freqs_cis):
    """Return [limit+1, half] FP32 (cos_pad, sin_pad, limit) and warm native gather."""
    cached = getattr(freqs_cis, "_dsv41_cos_sin_padded", None)
    if cached is not None:
        return cached
    if freqs_cis.device.type == "npu" and torch.npu.is_current_stream_capturing():
        raise RuntimeError("warm padded RoPE table before Graph capture")
    table = torch.view_as_real(freqs_cis).flatten(-2)
    limit = table.shape[0]
    half = table.shape[1] // 2
    cos = torch.cat((table[:, 0::2], table.new_ones((1, half))), dim=0).contiguous()
    sin = torch.cat((table[:, 1::2], table.new_zeros((1, half))), dim=0).contiguous()
    if _can_native_rope_gather(cos):
        pos0 = torch.empty((1,), dtype=torch.int64, device=freqs_cis.device)
        position_operator(freqs_cis.device).prepare(
            cos[:limit],
            sin[:limit],
            pos0,
            None,
            cos.new_empty((1, half)),
            sin.new_empty((1, half)),
            pos0.new_empty((1,), dtype=torch.int32),
            None,
            operation=3,
        )
    cached = (cos, sin, limit)
    freqs_cis._dsv41_cos_sin_padded = cached
    return cached


def gather_rope(freqs_cis, positions):
    """Gather compact FP32 cos/sin rows; uses native AIV gather_cos_sin on NPU."""
    from sglang.kernels.ops.attention.dsv41_ascend.position_quant import RopeTables

    cos_pad, sin_pad, limit = _padded_rope_tables(freqs_cis)
    pos = positions if positions.dtype == torch.int64 else positions.long()
    if pos.ndim != 1:
        pos = pos.reshape(-1)
    if _can_native_rope_gather(cos_pad) and pos.device == freqs_cis.device:
        if not pos.is_contiguous():
            pos = pos.contiguous()
        return position_operator(pos.device).gather_cos_sin(
            cos_pad[:limit], sin_pad[:limit], pos
        )
    valid = (pos >= 0) & (pos < limit)
    idx = torch.where(valid, pos, limit)
    cos = cos_pad.index_select(0, idx)
    sin = sin_pad.index_select(0, idx)
    return RopeTables(cos, sin, valid.int(), None)


def expanded_rope(trig):
    """Carry compact FP32 RoPE lanes without launching 64-lane expansions."""
    fwd = _CompactRope(trig.cos, trig.sin, False)
    inv = _CompactRope(trig.cos, trig.sin, True)
    return (fwd, fwd), (inv, inv)


def prime_rope(attentions, forward_batch, positions):
    memo = {}
    for attn in attentions:
        key = id(attn.freqs_cis)
        if key not in memo:
            trig = gather_rope(attn.freqs_cis, positions)
            memo[key] = (positions, trig, expanded_rope(trig))
    forward_batch._dsv41_rope_memo = memo


def cached_rope(freqs_cis, positions, forward_batch):
    """Reuse only this forward's memo with the same position tensor view."""
    entry = getattr(forward_batch, "_dsv41_rope_memo", {}).get(id(freqs_cis))
    if entry is not None and entry[0] is positions:
        return entry[1]
    return gather_rope(freqs_cis, positions)


def _same_rope_table(first, second):
    if first is second:
        return True
    if (
        first.device != second.device
        or first.dtype != second.dtype
        or first.shape != second.shape
    ):
        return False
    if (
        first.untyped_storage().data_ptr() == second.untyped_storage().data_ptr()
        and first.storage_offset() == second.storage_offset()
        and first.stride() == second.stride()
    ):
        return True
    a = torch.view_as_real(first) if first.is_complex() else first
    b = torch.view_as_real(second) if second.is_complex() else second
    return bool(torch.equal(a, b))


def deduplicate_rope_tables(model):
    """Share identical freqs_cis tensors across modules so id(freqs_cis) matches."""
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE

    canonical = {}
    for module in model.modules():
        if "freqs_cis" not in module._buffers and "freqs_cis" not in module.__dict__:
            continue
        freqs = getattr(module, "freqs_cis", None)
        if not isinstance(freqs, torch.Tensor) or freqs.device.type == "meta":
            continue
        bucket = canonical.setdefault(
            (freqs.device, freqs.dtype, tuple(freqs.shape)), []
        )
        shared = next((item for item in bucket if _same_rope_table(item, freqs)), None)
        if shared is None:
            bucket.append(freqs)
        elif freqs is not shared:
            cached = Dsv4NpuRoPE._instances.pop(id(freqs), None)
            if cached is not None:
                cached._real_imag = None
                cached._tables.clear()
            setattr(module, "freqs_cis", shared)
    return [item for bucket in canonical.values() for item in bucket]


def compact_rope_storage(model):
    """Deduplicate freqs_cis, drop legacy full-table copies, and warm compact tables."""
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE

    has_npu = torch.npu.is_available()
    before = torch.npu.memory_allocated() if has_npu else 0
    for module in model.modules():
        freqs = getattr(module, "freqs_cis", None)
        if not isinstance(freqs, torch.Tensor) or freqs.device.type != "npu":
            continue
        owner = getattr(module, "rotary_emb", None)
        if owner is not None:
            for name in tuple(owner._buffers):
                if "cos_sin_cache" in name or name.startswith("_npu_interleaved_rope_"):
                    delattr(owner, name)
            for name in ("cos_cached_total", "sin_cached_total"):
                if hasattr(owner, name):
                    setattr(owner, name, None)
        cached = Dsv4NpuRoPE._instances.get(id(freqs))
        if cached is not None:
            cached._real_imag = None
            cached._tables.clear()
        for name in ("_dsv41_cos", "_dsv41_sin"):
            if name in module._buffers:
                delattr(module, name)
    tables = deduplicate_rope_tables(model)
    npu_tables = [table for table in tables if table.device.type == "npu"]
    for freqs in npu_tables:
        _padded_rope_tables(freqs)
    if has_npu:
        logger.debug(
            "V4.1 compact RoPE: %d shared frequency tables; released %.3f GiB full-table copies",
            len(npu_tables),
            (before - torch.npu.memory_allocated()) / 2**30,
        )


@cache
def compressor_projection():
    from sglang.kernels.ops.gemm.ascend.projection import DenseProjection

    return DenseProjection(k=V41.hidden, columns=V41.head_dim, out_dtype="f32")


@cache
def wo_a_operator(groups=V41.wo_groups):
    from sglang.kernels.ops.gemm.ascend.projection import WoAProjection

    return WoAProjection(groups=groups)


@cache
def position_operator(device):
    from sglang.kernels.ops.attention.dsv41_ascend.position_quant import PositionQuant

    return PositionQuant(device=device)


def prepare_compressor(module):
    """Load-time repack only; keep source parameters for checkpoint bookkeeping."""
    if module.compress_ratio != 2:
        return
    if module.use_fused_gate:
        raise ValueError(
            "V4.1/910B requires separate C2 wkv and wgate checkpoint weights"
        )
    from sglang.kernels.ops.gemm.ascend.projection import repack_linear

    for suffix in ("wkv", "wgate"):
        weight = getattr(module, suffix).weight
        if (
            weight.shape != (V41.head_dim, V41.hidden)
            or weight.dtype != torch.bfloat16
            or weight.device.type != "npu"
        ):
            raise ValueError(
                "V4.1/910B compressor weights must be BF16 [512,5120] on NPU"
            )
        value = repack_linear(weight.detach())
        name = "_dsv41_packed_" + suffix
        if name in module._buffers:
            setattr(module, name, value)
        else:
            module.register_buffer(name, value, persistent=False)


def adapt_kernel_heads(original_kernel_heads):
    if not enabled():
        return original_kernel_heads

    @wraps(original_kernel_heads)
    def kernel_heads(self, num_tokens):
        if enabled() and self.is_dsv41:
            if self.n_local_heads not in (16, 32, 64):
                raise ValueError("V4.1/910B requires attention TP1/2/4")
            return self.n_local_heads
        return original_kernel_heads(self, num_tokens)

    return kernel_heads


def adapt_wo_a(original_wo_a):
    if not enabled():
        return original_wo_a

    @wraps(original_wo_a)
    def wo_a(o, weight, *args, **kwargs):
        if enabled() and weight.dtype == torch.int8:
            from sglang.srt.hardware_backend.npu.dsv41.linear import project_wo_a

            return project_wo_a(o, weight)
        if (
            enabled()
            and o.device.type == "npu"
            and (o.dtype == weight.dtype == torch.bfloat16)
            and (o.ndim == 3)
            and (o.shape[1] in (2, 4, 8))
            and (o.shape[2] == V41.wo_k)
            and (weight.shape == (o.shape[1], V41.wo_rank, V41.wo_k))
        ):
            if kwargs.get("fuse_mxfp8_quant") or kwargs.get("emit_fp8"):
                raise ValueError("V4.1/910B wo_a requires BF16 output")
            return wo_a_operator(o.shape[1])(o, weight)
        return original_wo_a(o, weight, *args, **kwargs)

    return wo_a


@cache
def _split_rms_operator():
    from sglang.kernels.jit.ascend.runtime.native import load_library

    return getattr(load_library(), "split_rms_norm", None)


@cache
def _split_rms_kv_rope_operator():
    from sglang.kernels.jit.ascend.runtime.native import load_library

    return getattr(load_library(), "split_rms_norm_kv_rope_store", None)


@cache
def _rms_kv_rope_operator():
    from sglang.kernels.jit.ascend.runtime.native import load_library

    return getattr(load_library(), "rms_norm_kv_rope_store", None)


@cache
def _dual_scatter_operator():
    from sglang.kernels.jit.ascend.runtime.native import load_library

    return getattr(load_library(), "dual_scatter_bf16", None)


def _compact_rope_inputs(cos4, sin4, rows):
    compact = getattr(sin4, "_dsv41_compact_rope", None)
    if compact is not None:
        return compact
    cos = cos4.reshape(rows, 64)[:, ::2].float().contiguous()
    sin = sin4.reshape(rows, 64)[:, ::2].float().contiguous()
    return cos, sin, False


def _can_whole_row_bf16(tensor, *weights):
    import torch_npu

    return (
        tensor.ndim == 2
        and tensor.stride(1) == 1
        and tensor.stride(0) >= tensor.size(1)
        and all(
            w.is_contiguous() and 0 < w.numel() <= 4096 and w.numel() % 64 == 0
            for w in weights
        )
        and sum(w.numel() for w in weights) <= 7680
        and all(
            t.dtype == torch.bfloat16 and torch_npu.get_npu_format(t) in (0, 2)
            for t in (tensor, *weights)
        )
    )


def _normalized_qkv(layer, x):
    if not layer.fuse_wqa_wkv:
        return layer.q_norm(layer.wq_a(x)[0]), layer.kv_norm(layer.wkv(x)[0])

    packed, _ = layer.wqkv_a(x)
    first, second = layer.q_norm.weight, layer.kv_norm.weight
    split_norm = _split_rms_operator()
    if split_norm is not None and _can_whole_row_bf16(packed, first, second):
        return split_norm(
            packed,
            first,
            second,
            layer.q_norm.variance_epsilon,
            layer.kv_norm.variance_epsilon,
        )
    return layer.q_norm(packed[..., : layer.q_lora_rank]), layer.kv_norm(
        packed[..., layer.q_lora_rank :]
    )


def _prepare_qkv_and_store_kv(layer, x, positions, forward_batch, attn_backend):
    """Project Q/KV, normalize, apply KV RoPE and store KV in one fused pass."""
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE

    cos4, sin4 = layer._get_npu_rope_position_cache(
        forward_batch, positions, x.dtype, inverse=False
    )
    rows = x.shape[0]
    cos, sin, inverse = _compact_rope_inputs(cos4, sin4, rows)
    kv_norm = layer.kv_norm
    can_rope = (
        not inverse
        and cos.shape == (rows, 32)
        and sin.shape == (rows, 32)
        and cos.dtype == torch.float32
        and sin.dtype == torch.float32
        and cos.is_contiguous()
        and sin.is_contiguous()
        and hasattr(kv_norm, "weight")
        and hasattr(kv_norm, "variance_epsilon")
        and kv_norm.weight.numel() - layer.qk_nope_head_dim == 64
    )
    if can_rope and layer.fuse_wqa_wkv:
        fused = _split_rms_kv_rope_operator()
        packed, _ = layer.wqkv_a(x)
        first, second = layer.q_norm.weight, kv_norm.weight
        if fused is not None and _can_whole_row_bf16(packed, first, second):
            resolver = getattr(attn_backend, "_swa_store_targets", None)
            targets = None if resolver is None else resolver(layer.layer_id, rows)
            tables = position_operator(x.device).tables
            if targets is not None:
                kv_out, kv_cache, swa_slots, ring_cache, commit_dst = targets
                q_lora = fused(
                    packed,
                    first,
                    second,
                    cos,
                    sin,
                    tables,
                    layer.q_norm.variance_epsilon,
                    kv_norm.variance_epsilon,
                    kv_out,
                    kv_cache,
                    swa_slots,
                    ring_cache,
                    commit_dst,
                )
                return q_lora, cos4, sin4
            kv_out = packed.new_empty((rows, second.numel()))
            q_lora = fused(
                packed,
                first,
                second,
                cos,
                sin,
                tables,
                layer.q_norm.variance_epsilon,
                kv_norm.variance_epsilon,
                kv_out,
            )
            attn_backend.store_cache(
                layer_id=layer.layer_id, swa_k=kv_out, forward_batch=forward_batch
            )
            return q_lora, cos4, sin4
        split_norm = _split_rms_operator()
        if split_norm is not None and _can_whole_row_bf16(packed, first, second):
            q_lora, kv = split_norm(
                packed,
                first,
                second,
                layer.q_norm.variance_epsilon,
                kv_norm.variance_epsilon,
            )
        else:
            q_lora = layer.q_norm(packed[..., : layer.q_lora_rank])
            kv = kv_norm(packed[..., layer.q_lora_rank :])
    elif can_rope:
        fused_kv = _rms_kv_rope_operator()
        q_lora = layer.q_norm(layer.wq_a(x)[0])
        kv_raw = layer.wkv(x)[0]
        if fused_kv is not None and _can_whole_row_bf16(kv_raw, kv_norm.weight):
            resolver = getattr(attn_backend, "_swa_store_targets", None)
            targets = None if resolver is None else resolver(layer.layer_id, rows)
            tables = position_operator(x.device).tables
            if targets is not None:
                kv_out, kv_cache, swa_slots, ring_cache, commit_dst = targets
                fused_kv(
                    kv_raw,
                    kv_norm.weight,
                    cos,
                    sin,
                    tables,
                    kv_norm.variance_epsilon,
                    kv_out,
                    kv_cache,
                    swa_slots,
                    ring_cache,
                    commit_dst,
                )
                return q_lora, cos4, sin4
            kv_out = kv_raw.new_empty((rows, kv_norm.weight.numel()))
            fused_kv(
                kv_raw,
                kv_norm.weight,
                cos,
                sin,
                tables,
                kv_norm.variance_epsilon,
                kv_out,
            )
            attn_backend.store_cache(
                layer_id=layer.layer_id, swa_k=kv_out, forward_batch=forward_batch
            )
            return q_lora, cos4, sin4
        kv = kv_norm(kv_raw)
    else:
        q_lora, kv = _normalized_qkv(layer, x)

    Dsv4NpuRoPE.apply_rotary_mul_inplace(
        kv.unsqueeze(1), None, cos4, sin4, qk_nope_dim=layer.qk_nope_head_dim
    )
    attn_backend.store_cache(
        layer_id=layer.layer_id, swa_k=kv, forward_batch=forward_batch
    )
    return q_lora, cos4, sin4


def adapt_prepare(original_prepare):
    if not enabled():
        return original_prepare

    @wraps(original_prepare)
    def prepare(
        self,
        x,
        positions,
        forward_batch,
        attn_backend,
        q_out=None,
        x_quant=None,
        q_rope_out=None,
        k_nope_out=None,
        k_rope_out=None,
    ):
        import torch_npu
        from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE

        if not (enabled() and self.is_dsv41 and (x.device.type == "npu")):
            return original_prepare(
                self,
                x,
                positions,
                forward_batch,
                attn_backend,
                q_out,
                x_quant=x_quant,
                q_rope_out=q_rope_out,
                k_nope_out=k_nope_out,
                k_rope_out=k_rope_out,
            )
        if x_quant is not None or any(
            (t is not None for t in (q_rope_out, k_nope_out, k_rope_out))
        ):
            raise ValueError(
                "V4.1/910B preparation uses BF16 projections and a BF16 KV cache"
            )
        if x.dtype != torch.bfloat16:
            raise ValueError("V4.1/910B attention input must be BF16")
        source = attn_backend.forward_metadata.tail_source
        if source is not None and self.layer_id == source.layer_id:
            q_lora = source.q_lora
            cos, sin = self._get_npu_rope_position_cache(
                forward_batch, positions, x.dtype, inverse=False
            )
        else:
            q_lora, cos, sin = _prepare_qkv_and_store_kv(
                self, x, positions, forward_batch, attn_backend
            )
        q, _ = self.wq_b(q_lora)
        q = q.view(-1, self.n_local_heads, self.head_dim)
        fused_q = False
        if (
            q_out is None
            and getattr(attn_backend, "supports_fused_rope", False)
            and self.qk_rope_head_dim == 64
            and self.head_dim == 512
            and isinstance(cos, _CompactRope)
        ):
            cos_t, sin_t, inverse = cos._dsv41_compact_rope
            if (
                not inverse
                and cos_t.dtype == torch.float32
                and sin_t.dtype == torch.float32
                and cos_t.device == q.device
                and sin_t.device == q.device
                and cos_t.shape == (q.shape[0], 32)
                and sin_t.shape == (q.shape[0], 32)
            ):
                attn_backend._set_pending_q_rope(
                    self.layer_id,
                    cos_t,
                    sin_t,
                    float(self.eps) if self.q_head_norm else 0.0,
                )
                fused_q = True
        if not fused_q:
            if self.q_head_norm:
                q = torch_npu.npu_rms_norm(q, self.q_rms_norm_ones, self.eps)[0]
            Dsv4NpuRoPE.apply_rotary_mul_inplace(
                q,
                None,
                cos,
                sin,
                qk_nope_dim=self.qk_nope_head_dim,
            )
            if q_out is not None:
                if q_out.dtype != torch.bfloat16:
                    raise ValueError("V4.1/910B Q storage must be BF16")
                q_out.copy_(q)
        if self.compress_ratio in (1, 2) and (
            self.compressor is not None or self.indexer is not None
        ):
            attn_backend.forward_low_ratio_sources(
                layer=self,
                x=x,
                q_lora=q_lora,
                positions=positions,
                forward_batch=forward_batch,
            )
        return (q, None)

    return prepare



def fused_o_rope(layer, forward_batch, positions, attn_backend):
    """Return FP32 (cos, sin) [T, 32] when 910B attention fuses inverse O-RoPE."""
    if (
        not enabled()
        or not getattr(attn_backend, "supports_fused_rope", False)
        or not getattr(layer, "is_dsv41", False)
        or getattr(layer, "qk_rope_head_dim", 0) != 64
        or getattr(layer, "head_dim", 0) != 512
        or positions.device.type != "npu"
    ):
        return None
    trig = cached_rope(layer.freqs_cis, positions, forward_batch)
    if (
        trig.cos.dtype != torch.float32
        or trig.sin.dtype != torch.float32
        or trig.cos.ndim != 2
        or trig.cos.shape[1] != 32
        or trig.sin.shape != trig.cos.shape
    ):
        return None
    return (trig.cos, trig.sin)


def adapt_rope_positions(original_rope_positions):
    if not enabled():
        return original_rope_positions

    @wraps(original_rope_positions)
    def rope_positions(self, forward_batch, positions, dtype, inverse=False):
        if enabled() and self.is_dsv41 and (positions.device.type == "npu"):
            memo = getattr(forward_batch, "_dsv41_rope_memo", {})
            entry = memo.get(id(self.freqs_cis))
            if entry is not None and entry[0] is positions:
                return entry[2][int(inverse)]
            return expanded_rope(gather_rope(self.freqs_cis, positions))[int(inverse)]
        return original_rope_positions(self, forward_batch, positions, dtype, inverse)

    return rope_positions


def adapt_multi_prepare(original_multi_prepare):
    if not enabled():
        return original_multi_prepare

    @wraps(original_multi_prepare)
    def multi_prepare(
        self, x, positions, forward_batch, attn_backend, q_out=None, x_quant=None
    ):
        if enabled() and self.is_dsv41 and (x.device.type == "npu"):
            return self._forward_prepare(
                x,
                positions,
                forward_batch,
                attn_backend,
                q_out=q_out,
                x_quant=x_quant,
            )[0]
        return original_multi_prepare(
            self, x, positions, forward_batch, attn_backend, q_out, x_quant=x_quant
        )

    return multi_prepare


def adapt_project(original_project):
    if not enabled():
        return original_project

    @wraps(original_project)
    def project(self, x):
        if not enabled() or x.device.type != "npu":
            return original_project(self, x)
        if self.compress_ratio == 1:
            return (self.wkv(x), None)
        if not hasattr(self, "_dsv41_packed_wkv"):
            raise RuntimeError(
                "C2 weights must be repacked with prepare_compressor after checkpoint load"
            )
        op = compressor_projection()
        return (op(x, self._dsv41_packed_wkv), op(x, self._dsv41_packed_wgate))

    return project


def adapt_post_load(original_post_load):
    if not enabled():
        return original_post_load

    @wraps(original_post_load)
    def post_load(model, *args, **kwargs):
        from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Compressor

        result = original_post_load(model, *args, **kwargs)
        if getattr(model.config, "model_type", None) == "deepseek_v41":
            for module in model.modules():
                if (
                    isinstance(module, DeepseekV41Compressor)
                    and module.norm.weight.device.type == "npu"
                ):
                    prepare_compressor(module)
            compact_rope_storage(model)
        return result

    return post_load


def adapt_rotary(original_rotary):
    if not enabled():
        return original_rotary

    @wraps(original_rotary)
    def rotary(q_rope, kv_rope, cos4, sin4, qk_nope_dim=0):
        if not enabled() or q_rope.device.type != "npu":
            return original_rotary(q_rope, kv_rope, cos4, sin4, qk_nope_dim)
        if q_rope.shape[-1] - qk_nope_dim != 64 or cos4.shape[-1] != 64:
            raise ValueError(
                "V4.1/910B rotary adapter requires a tail of 64 adjacent-pair dimensions"
            )
        rows = q_rope.shape[0]
        compact = getattr(sin4, "_dsv41_compact_rope", None)
        if compact is None:
            cos = cos4.reshape(rows, 64)[:, ::2].float().contiguous()
            sin = sin4.reshape(rows, 64)[:, ::2].float().contiguous()
            inverse = False
        else:
            cos, sin, inverse = compact
        op = position_operator(q_rope.device)
        for value in (q_rope, kv_rope):
            if value is None:
                continue
            target = value if value.is_contiguous() else value.contiguous()
            op.rope(target, cos, sin, inverse=inverse, out=target)
            if target is not value:
                value.copy_(target)

    return rotary
