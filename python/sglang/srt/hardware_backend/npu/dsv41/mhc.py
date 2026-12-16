"""Run SGLang's V4.1 mHC state machine with offline 910B kernels."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import torch
from sglang.kernels.arch.ascend import dsv41_enabled as enabled
from sglang.kernels.ops.layernorm.ascend_mhc_dispatch import operator
from sglang.srt.hardware_backend.npu.dsv41.geometry import V41

logger = logging.getLogger(__name__)
_prefill_fusions = ContextVar("dsv41_prefill_fusions", default=None)


@contextmanager
def prefill_fusions(enabled):
    """Enable prefill fusions; tensors keep independent output storage."""
    token = _prefill_fusions.set({} if enabled else None)
    try:
        yield
    finally:
        _prefill_fusions.reset(token)


def prefill_fusions_enabled():
    return _prefill_fusions.get() is not None


def prefill_fusion_state():
    return _prefill_fusions.get()


def _head_input(model, residual):
    if (
        enabled()
        and model.config.model_type == "deepseek_v41"
        and residual.device.type == "npu"
    ):
        return residual
    return residual.float()


def _head_combine(model, residual, pre, mult, dtype):
    from sglang.kernels.ops.layernorm.mhc import mhc_combine

    if prefill_fusions_enabled() and residual.device.type == "npu":
        # Fuse collapse and normalization, preserving the BF16 handoff.
        residual = residual.view(-1, mult, V41.hidden)
        return operator().combine(
            residual,
            pre,
            _norm_weight(model.norm),
        )
    return mhc_combine(residual, pre, mult, dtype)


def _head_norm(model, value):
    if prefill_fusions_enabled() and value.device.type == "npu":
        return value
    return model.norm(value)


def _supported(cfg, residual):
    return enabled() and residual.device.type == "npu" and cfg.pre_from_prev


def _validate_config(cfg):
    if (cfg.mult, cfg.hidden, cfg.sinkhorn_iters, cfg.eps, cfg.rms_eps) != (
        4,
        V41.hidden,
        20,
        1e-6,
        1e-20,
    ):
        raise ValueError(
            "V4.1/910B mHC requires H=4,D=5120,20 Sinkhorn iterations,eps=1e-6,rms_eps=1e-20"
        )


def cache_norm_weight(norm):
    """Refresh after checkpoint load; keep the BF16 parameter name unchanged."""
    if norm.variance_epsilon != 1e-20:
        raise ValueError("V4.1/910B mHC main RMSNorm requires epsilon=1e-20")
    norm._dsv41_mhc_norm_fp32 = norm.weight.detach().float().contiguous()
    return norm._dsv41_mhc_norm_fp32


def _norm_weight(norm):
    weight = getattr(norm, "_dsv41_mhc_norm_fp32", None)
    if weight is None:
        weight = cache_norm_weight(norm)
    return weight


def adapt_stats(original_stats):
    if not enabled():
        return original_stats

    @wraps(original_stats)
    def stats(hc, x):
        if not _supported(hc.cfg, x):
            return original_stats(hc, x)
        _validate_config(hc.cfg)
        return tuple(operator().stats(x.contiguous(), hc.fn, hc.scale, hc.base))

    return stats


def adapt_combine(original_combine):
    if not enabled():
        return original_combine

    @wraps(original_combine)
    def combine(hc, state, quantized):
        residual = state.residual
        if not _supported(hc.cfg, residual):
            return original_combine(hc, state, quantized)
        _validate_config(hc.cfg)
        if quantized is not None:
            raise ValueError("V4.1/910B mHC does not produce FP8 activations")
        return operator().combine(
            residual.contiguous(), state.pre, _norm_weight(hc.norm)
        )

    return combine


def adapt_post(original_post):
    if not enabled():
        return original_post

    @wraps(original_post)
    def post(cfg, x, residual, post_mix, comb):
        if not _supported(cfg, residual):
            return original_post(cfg, x, residual, post_mix, comb)
        _validate_config(cfg)
        return operator().post(
            x.contiguous(),
            residual.contiguous(),
            post_mix.contiguous(),
            comb.contiguous(),
        )

    return post


def _can_mega(cfg, residual, next):
    return (
        _supported(cfg, residual)
        and next is not None
        and (next.hc is not None)
        and next.hc.cfg.pre_from_prev
        and next.norm_fusable
        and residual.shape[0] > 0
    )


def adapt_post_fusion(original_post_fusion):
    if not enabled():
        return original_post_fusion

    @wraps(original_post_fusion)
    def post_fusion(hc, y, residual, coefficients, next):
        from sglang.srt.models import deepseek_v4_mhc as mhc

        if _can_mega(hc.cfg, residual, next):
            _validate_config(hc.cfg)
            _validate_config(next.hc.cfg)
            pre, post_mix, comb = coefficients
            next_hc = next.hc
            updated, normalized, next_stats = operator().mega(
                y.contiguous(),
                residual.contiguous(),
                pre.contiguous(),
                post_mix.contiguous(),
                comb.contiguous(),
                _norm_weight(next.norm),
                next_hc.fn,
                next_hc.scale,
                next_hc.base,
            )
            return mhc.HcState(
                updated, pre, mhc.HcNormed(normalized), tuple(next_stats)
            )
        return original_post_fusion(hc, y, residual, coefficients, next)

    return post_fusion


def try_draft_stage(stage, positions, hidden_states, batch, previous_pre):
    """Run one DSpark draft stage using mega_mhc between attention and FFN.

    DSpark uses its own plain stage runner rather than the target HcState runner.
    Its attention post fuses FFN input norm and FFN mHC stats via mega_mhc; its
    FFN returns a plain BF16 tensor (via PeerMoE or HCCL) and closes with mhc_post.
    """
    if (
        not _supported(stage.hc_cfg, hidden_states)
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.ndim != 3
        or hidden_states.shape[0] <= 0
        or hidden_states.shape[1:] != (4, V41.hidden)
        or stage.hc_stats_stream is not None
    ):
        return None
    from sglang.srt.models import deepseek_v4_mhc as mhc

    _validate_config(stage.hc_cfg)
    x = mhc.combine(stage.attn_hc, mhc.HcState(hidden_states, previous_pre))
    with stage.self_attn.maybe_use_decode_attn_tp(batch):
        y = stage.self_attn(positions, x, batch)
    pre, post_mix, comb = mhc.mix_stats(stage.attn_hc, hidden_states, None)
    weight = _norm_weight(stage.post_attention_layernorm)
    residual, normalized, ffn_stats = operator().mega(
        y.contiguous(),
        hidden_states.contiguous(),
        pre.contiguous(),
        post_mix.contiguous(),
        comb.contiguous(),
        weight,
        stage.ffn_hc.fn,
        stage.ffn_hc.scale,
        stage.ffn_hc.base,
    )
    y = stage._run_moe_ffn_dp_sync(
        normalized, batch, input_ids=None, input_ids_global=None
    )
    ffn_pre, ffn_post_mix, ffn_comb = ffn_stats
    updated = operator().post(
        y.contiguous(),
        residual,
        ffn_post_mix.contiguous(),
        ffn_comb.contiguous(),
    )
    return updated, ffn_pre


def adapt_boundary(original_boundary):
    if not enabled():
        return original_boundary

    @wraps(original_boundary)
    def boundary(
        norm,
        *,
        accepts_mxfp8,
        hc=None,
        accepts_mxfp8_deepgemm=False,
        mega_moe_input=None,
        extend=False,
    ):
        if norm.weight.device.type == "npu" and (hc is None or hc.cfg.pre_from_prev):
            return original_boundary(
                norm,
                accepts_mxfp8=False,
                hc=hc,
                accepts_mxfp8_deepgemm=False,
                mega_moe_input=None,
                extend=extend,
            )
        return original_boundary(
            norm,
            accepts_mxfp8=accepts_mxfp8,
            hc=hc,
            accepts_mxfp8_deepgemm=accepts_mxfp8_deepgemm,
            mega_moe_input=mega_moe_input,
            extend=extend,
        )

    return boundary


def adapt_refresh(original_refresh):
    if not enabled():
        return original_refresh

    @wraps(original_refresh)
    def refresh(layer):
        result = original_refresh(layer)
        if (
            layer.hc_pre_from_prev_sublayer
            and layer.input_layernorm.weight.device.type == "npu"
        ):
            cache_norm_weight(layer.input_layernorm)
            cache_norm_weight(layer.post_attention_layernorm)
        return result

    return refresh
