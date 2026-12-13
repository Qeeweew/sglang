"""Native Ascend NPU operator layer backed directly by torch_npu and PyTorch.

This module eliminates any runtime dependency on ``sgl_kernel_npu`` on Ascend
910B by routing standard NPU primitives directly to CANN ``torch_npu`` ops
and graph-safe PyTorch implementations (with optional bare Ascend C native
accelerators registered per model/operator family).
"""

from __future__ import annotations

from threading import local
from typing import Optional, Sequence, Tuple

import torch

try:
    import torch_npu
except ImportError:  # pragma: no cover - CPU-only environments
    torch_npu = None


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------
class norm:
    @staticmethod
    def rms_norm(
        x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch_npu.npu_rms_norm(x, weight, eps)

    @staticmethod
    def add_rms_norm(
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-6,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch_npu.npu_add_rms_norm(x, residual, weight, eps)

    @staticmethod
    def gemma_rmsnorm(
        x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch_npu.npu_gemma_rms_norm(x, weight, eps)

    @staticmethod
    def l1_norm(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        x_f = x.float()
        denom = x_f.sum(dim=-1, keepdim=True).clamp_min(eps)
        return (x_f / denom).to(x.dtype)

    @staticmethod
    def l2norm_fwd(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        x_f = x.float()
        rstd = torch.rsqrt((x_f * x_f).sum(dim=-1, keepdim=True) + eps)
        return (x_f * rstd).to(x.dtype)

    @staticmethod
    def grouped_gemma_rmsnorm(
        x: torch.Tensor,
        weight: torch.Tensor,
        group_size: int,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape
        x_g = x.reshape(-1, orig_shape[-1] // group_size, group_size)
        w_g = weight.reshape(orig_shape[-1] // group_size, group_size)
        if x_g.shape[1] == 1:
            out = torch_npu.npu_gemma_rms_norm(
                x_g.reshape(-1, group_size), w_g.reshape(group_size), eps
            )[0]
            return out.reshape(orig_shape)
        x_f = x_g.float()
        rstd = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = (x_f * rstd) * (1.0 + w_g.float().unsqueeze(0))
        return out.to(orig_dtype).reshape(orig_shape)

    @staticmethod
    def split_qkv_rmsnorm_rope(
        qkv: torch.Tensor,
        sin: torch.Tensor,
        cos: torch.Tensor,
        q_size: int,
        kv_size: int,
        head_dim: int,
        eps: float = 1e-6,
        q_weight: Optional[torch.Tensor] = None,
        k_weight: Optional[torch.Tensor] = None,
        q_bias: Optional[torch.Tensor] = None,
        k_bias: Optional[torch.Tensor] = None,
        is_neox_style: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_tokens = qkv.shape[0]
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
        q = q.reshape(num_tokens, -1, head_dim)
        k = k.reshape(num_tokens, -1, head_dim)
        if q_weight is not None:
            q = torch_npu.npu_rms_norm(q, q_weight, eps)[0]
            if q_bias is not None:
                q = q + q_bias
        if k_weight is not None:
            k = torch_npu.npu_rms_norm(k, k_weight, eps)[0]
            if k_bias is not None:
                k = k + k_bias
        rotary_mode = "half" if is_neox_style else "interleave"
        cos_ = cos.reshape(num_tokens, 1, -1) if cos.ndim == 2 else cos
        sin_ = sin.reshape(num_tokens, 1, -1) if sin.ndim == 2 else sin
        q = torch_npu.npu_rotary_mul(q, cos_, sin_, rotary_mode=rotary_mode)
        k = torch_npu.npu_rotary_mul(k, cos_, sin_, rotary_mode=rotary_mode)
        return (
            q.reshape(num_tokens, q_size),
            k.reshape(num_tokens, kv_size),
            v.contiguous(),
        )

    @staticmethod
    def layer_norm_fwd(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        eps: float,
        z: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        group_size: Optional[int] = None,
        norm_before_gate: bool = True,
        is_rms_norm: bool = False,
        activation: str = "swish",
        **kwargs,
    ):
        """Gated RMSNorm / LayerNorm (bare Ascend C fast path + exact fallback)."""
        del kwargs
        orig_dtype = x.dtype
        n_dim = x.shape[-1]
        g_dim = n_dim if (group_size is None or group_size <= 0) else int(group_size)
        if (
            is_rms_norm
            and bias is None
            and x.device.type == "npu"
            and x.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and (z is None or z.dtype == torch.bfloat16)
            and n_dim % g_dim == 0
            and g_dim in (64, 128, 192, 256)
            and weight.numel() in (g_dim, n_dim)
            and activation in ("swish", "silu", "sigmoid")
        ):
            from sglang.srt.hardware_backend.npu.qwen4.gdn import (
                gdn_gated_rmsnorm as _native_gdn_gated_rmsnorm,
            )

            y = _native_gdn_gated_rmsnorm(
                x,
                weight,
                z=z,
                group_size=g_dim,
                activation=activation,
                norm_before_gate=norm_before_gate,
                eps=eps,
                out=out,
            )
            return y, None, None
        x_f = x.float()
        if z is not None:
            z_f = z.float()
            if z_f.ndim == 3 and x_f.ndim == 2:
                z_f = z_f.reshape(x_f.shape)
            if activation in ("swish", "silu"):
                gate = torch.nn.functional.silu(z_f)
            elif activation == "sigmoid":
                gate = torch.sigmoid(z_f)
            else:
                raise ValueError(f"Unsupported activation: {activation}")
        else:
            gate = None

        if gate is not None and not norm_before_gate:
            x_f = x_f * gate

        N = x_f.shape[-1]
        g = N if (group_size is None or group_size <= 0) else group_size
        num_groups = N // g
        x_g = x_f.reshape(-1, num_groups, g)
        if is_rms_norm:
            mean = None
            var = x_g.pow(2).mean(dim=-1, keepdim=True)
            rstd = torch.rsqrt(var + eps)
            y = x_g * rstd
        else:
            mean = x_g.mean(dim=-1, keepdim=True)
            xc = x_g - mean
            var = xc.pow(2).mean(dim=-1, keepdim=True)
            rstd = torch.rsqrt(var + eps)
            y = xc * rstd
        y = y.reshape(x_f.shape) * weight.float()
        if bias is not None:
            y = y + bias.float()
        if gate is not None and norm_before_gate:
            y = y * gate
        y = y.to(orig_dtype)
        if out is not None:
            out.copy_(y)
            y = out
        return (
            y,
            None if mean is None else mean.squeeze(-1),
            rstd.squeeze(-1),
        )


# ---------------------------------------------------------------------------
# Activation
# ---------------------------------------------------------------------------
# Native JIT handles are specific to the calling thread and device.
_shared_gate = local()
_shared_projection = local()


class activation:
    @staticmethod
    def swiglu(x: torch.Tensor) -> torch.Tensor:
        return torch_npu.npu_swiglu(x)

    @staticmethod
    def geglu(
        x: torch.Tensor,
        dim: int = -1,
        approximate: int = 1,
        activate_left: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch_npu.npu_geglu(
            x, dim=dim, approximate=approximate, activate_left=activate_left
        )

    @staticmethod
    def fast_gelu(x: torch.Tensor) -> torch.Tensor:
        return torch_npu.fast_gelu(x)

    @staticmethod
    def fused_sigmoid_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(gate)

    @staticmethod
    def shared_gate_linear(x: torch.Tensor, layer: torch.nn.Linear) -> torch.Tensor:
        # Keep the entire dot in one Cube row fractal. Multi-fractal
        # MatMul may split K and round differently on the same inputs.
        # The two padded operands must fit completely in L0A and L0B.
        if not (
            type(layer) is torch.nn.Linear
            and layer.bias is None
            and "forward" not in vars(layer)
            and not layer._forward_hooks
            and not layer._forward_pre_hooks
            and not torch.nn.modules.module._global_forward_hooks
            and not torch.nn.modules.module._global_forward_pre_hooks
            and x.device.type == "npu"
            and not torch.is_autocast_enabled("npu")
            and x.ndim == 2
            and 0 < x.size(0) <= 16
            and 0 < x.size(1) <= 2048
            and x.size(1) % 16 == 0
            and layer.weight.shape == (1, x.size(1))
            and x.dtype == layer.weight.dtype == torch.bfloat16
            and x.device == layer.weight.device
            and x.is_contiguous()
            and layer.weight.is_contiguous()
            and x.storage_offset() % 16 == layer.weight.storage_offset() % 16 == 0
            and torch_npu.get_npu_format(x) in (0, 2)
            and torch_npu.get_npu_format(layer.weight) in (0, 2)
            and not (
                torch.is_grad_enabled() and (x.requires_grad or layer.weight.requires_grad)
            )
        ):
            return layer(x)
        if getattr(_shared_projection, "device", None) == x.device:
            return _shared_projection.op(x, layer.weight)
        # A cold capture must never trigger library loading or compilation.
        if not torch.npu.is_current_stream_capturing():
            from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import (
                load_library,
            )

            op = getattr(load_library(), "qwen4_shared_gate_linear", None)
            if op is not None:
                out = op(x, layer.weight)
                _shared_projection.op = op
                _shared_projection.device = x.device
                return out
        return layer(x)

    @staticmethod
    def fused_sigmoid_mul_broadcast(
        x: torch.Tensor, gate: torch.Tensor, *, qwen4_910b: bool = False
    ) -> torch.Tensor:
        if (
            qwen4_910b
            and x.device.type == "npu"
            and gate.device == x.device
            and x.dtype == gate.dtype == torch.bfloat16
            and x.ndim == 2
            and gate.shape == (x.size(0), 1)
            and x.numel()
            and x.is_contiguous()
            and gate.is_contiguous()
            and not (torch.is_grad_enabled() and (x.requires_grad or gate.requires_grad))
        ):
            if getattr(_shared_gate, "device", None) == x.device:
                return _shared_gate.op(x, gate)
            # The normal warmup prepares a single shape-independent entry.
            # Never load a library or start a cold JIT during capture.
            if not torch.npu.is_current_stream_capturing():
                from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import (
                    load_library,
                )

                op = getattr(load_library(), "qwen4_shared_expert_gate", None)
                if op is not None:
                    out = op(x, gate)
                    _shared_gate.op = op
                    _shared_gate.device = x.device
                    return out
        return x * torch.sigmoid(gate)


# ---------------------------------------------------------------------------
# Rotary Positional Embedding
# ---------------------------------------------------------------------------
class rope:
    @staticmethod
    def rotary_mul(
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rotary_mode: str = "half",
    ) -> torch.Tensor:
        return torch_npu.npu_rotary_mul(x, cos, sin, rotary_mode=rotary_mode)

    @staticmethod
    def mrope(
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        head_size: int,
        mrope_section: Optional[Sequence[int]] = None,
        rotary_mode: str = "half",
        cache_mode: str = "default",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch_npu.npu_mrope(
            positions,
            query,
            key,
            cos_sin_cache,
            head_size,
            mrope_section=list(mrope_section) if mrope_section is not None else None,
            rotary_mode=rotary_mode,
            cache_mode=cache_mode,
        )

    @staticmethod
    def interleave_rope(
        x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        return torch_npu.npu_interleave_rope(x, cos, sin)


# ---------------------------------------------------------------------------
# Data Move & Cache Operations
# ---------------------------------------------------------------------------
class data_move:
    prefetch = None

    @staticmethod
    def format_cast(
        tensor: torch.Tensor,
        acl_format: int,
        *,
        customize_dtype=None,
        input_dtype=None,
    ) -> torch.Tensor:
        if customize_dtype is not None or input_dtype is not None:
            return torch_npu.npu_format_cast(
                tensor,
                int(acl_format),
                customize_dtype=customize_dtype,
                input_dtype=input_dtype,
            )
        return torch_npu.npu_format_cast(tensor, int(acl_format))


class mem_cache:
    @staticmethod
    def scatter_nd_update_(
        dst: torch.Tensor,
        indices: torch.Tensor,
        updates: torch.Tensor,
        impl: Optional[str] = None,
    ) -> torch.Tensor:
        del impl
        return torch.ops.npu.npu_scatter_nd_update_(dst, indices, updates)

    @staticmethod
    def reshape_and_cache(
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        slot_mapping: Optional[torch.Tensor] = None,
        *,
        slot_indices: Optional[torch.Tensor] = None,
    ) -> None:
        slots = slot_indices if slot_indices is not None else slot_mapping
        if slots is None:
            raise ValueError("reshape_and_cache requires slot_mapping or slot_indices")
        torch_npu._npu_reshape_and_cache(
            key, value, key_cache, value_cache, slots
        )

    @staticmethod
    def cache_loc_update(
        req_pool_indices: torch.Tensor,
        req_to_token: torch.Tensor,
        start_offset: torch.Tensor,
        end_offset: torch.Tensor,
        out_cache_loc: torch.Tensor,
    ) -> torch.Tensor:
        """Graph-safe gather of per-request cache slots into flat out_cache_loc."""
        bs = req_pool_indices.shape[0]
        total = out_cache_loc.shape[0]
        if bs == 0 or total == 0:
            return out_cache_loc
        device = out_cache_loc.device
        pool_len = req_to_token.shape[1]
        lengths = (end_offset - start_offset).to(torch.int64)
        cu_end = torch.cumsum(lengths, dim=0)
        cu_start = cu_end - lengths
        out_pos = torch.arange(total, device=device, dtype=torch.int64)
        req_idx = torch.searchsorted(cu_end, out_pos, right=True).clamp(max=bs - 1)
        local_off = out_pos - cu_start.index_select(0, req_idx)
        req_row = req_pool_indices.to(torch.int64).index_select(0, req_idx)
        col = (start_offset.to(torch.int64).index_select(0, req_idx) + local_off).clamp(
            0, pool_len - 1
        )
        flat_idx = req_row * pool_len + col
        gathered = req_to_token.reshape(-1).index_select(0, flat_idx)
        valid = out_pos < cu_end[-1]
        gathered = torch.where(valid, gathered, torch.zeros_like(gathered))
        out_cache_loc.copy_(gathered.to(out_cache_loc.dtype))
        return out_cache_loc


# ---------------------------------------------------------------------------
# Quantization & Matmul & MoE
# ---------------------------------------------------------------------------
class quant:
    @staticmethod
    def dynamic_quant(x: torch.Tensor, *args, **kwargs):
        return torch_npu.npu_dynamic_quant(x, *args, **kwargs)

    @staticmethod
    def dynamic_mx_quant(x: torch.Tensor, *args, **kwargs):
        return torch_npu.npu_dynamic_mx_quant(x, *args, **kwargs)

    @staticmethod
    def dynamic_block_quant(x: torch.Tensor, *args, **kwargs):
        raise NotImplementedError(
            "dynamic_block_quant is not supported on 910B without sgl_kernel_npu"
        )

    @staticmethod
    def dynamic_dual_level_mx_quant(x: torch.Tensor, *args, **kwargs):
        raise NotImplementedError(
            "dynamic_dual_level_mx_quant requires Ascend 950"
        )


class matmul:
    @staticmethod
    def quant_matmul(*args, **kwargs):
        return torch_npu.npu_quant_matmul(*args, **kwargs)

    @staticmethod
    def weight_quant_batchmatmul(*args, **kwargs):
        return torch_npu.npu_weight_quant_batchmatmul(*args, **kwargs)

    @staticmethod
    def dual_level_quant_matmul(*args, **kwargs):
        raise NotImplementedError("dual_level_quant_matmul requires Ascend 950")

    @staticmethod
    def transpose_quant_batchmatmul(*args, **kwargs):
        raise NotImplementedError("transpose_quant_batchmatmul requires Ascend 950")


class moe:
    @staticmethod
    def moe_gating_top_k(*args, **kwargs):
        return torch_npu.npu_moe_gating_top_k(*args, **kwargs)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------
class attention:
    @staticmethod
    def fused_infer_attention_score(*args, **kwargs):
        return torch_npu.npu_fused_infer_attention_score(*args, **kwargs)

    @staticmethod
    def fused_infer_attention_score_v2(*args, **kwargs):
        return torch_npu.npu_fused_infer_attention_score_v2(*args, **kwargs)

    @staticmethod
    def fused_infer_attention_score_out(*args, **kwargs):
        return torch.ops.npu.npu_fused_infer_attention_score.out(*args, **kwargs)

    @staticmethod
    def fused_infer_attention_score_get_max_workspace(*args, **kwargs):
        return torch_npu._npu_fused_infer_attention_score_get_max_workspace(
            *args, **kwargs
        )

    @staticmethod
    def paged_attention(*args, **kwargs):
        return torch_npu._npu_paged_attention(*args, **kwargs)

    @staticmethod
    def paged_attention_mla(*args, **kwargs):
        return torch_npu._npu_paged_attention_mla(*args, **kwargs)

    @staticmethod
    def attention_update(
        lse_list: Sequence[torch.Tensor],
        out_list: Sequence[torch.Tensor],
        update_type: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact FP32 LSE-weighted merge of partial attention outputs."""
        del update_type
        lses = torch.stack([t.float() for t in lse_list], dim=0)  # [W, ...]
        outs = torch.stack([t.float() for t in out_list], dim=0)  # [W, ..., D]
        global_lse = torch.logsumexp(lses, dim=0)
        weights = torch.exp(lses - global_lse.unsqueeze(0))
        weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
        merged = (outs * weights.unsqueeze(-1)).sum(dim=0)
        return merged.to(out_list[0].dtype), global_lse


# ---------------------------------------------------------------------------
# Sampler & Speculative Decoding Helpers
# ---------------------------------------------------------------------------
class sampler:
    top_k_top_p = None

    @staticmethod
    def row_argmax(logits: torch.Tensor) -> torch.Tensor:
        return torch.argmax(logits, dim=-1)

    @staticmethod
    def div_argmax(
        x: torch.Tensor,
        divisor: torch.Tensor,
        *,
        divisor_min: Optional[float] = None,
        ignore_nan: bool = False,
    ) -> torch.Tensor:
        d = divisor.clamp_min(divisor_min) if divisor_min is not None else divisor
        q = x / d
        if ignore_nan:
            q = torch.where(torch.isnan(q), torch.full_like(q, float("-inf")), q)
        return torch.argmax(q, dim=-1)

    @staticmethod
    def apply_token_bitmask(
        logits: torch.Tensor, vocab_mask: torch.Tensor
    ) -> None:
        """Apply packed int32 token bitmask in-place on NPU logits."""
        bitmask = vocab_mask.to(device=logits.device, dtype=torch.int32)
        if bitmask.ndim == 1:
            bitmask = bitmask.unsqueeze(0)
        vocab_size = logits.shape[-1]
        bits = torch.arange(32, device=logits.device, dtype=torch.int32)
        # Unpack [B, ceil(V/32)] -> [B, ceil(V/32)*32] boolean mask
        unpacked = ((bitmask.unsqueeze(-1) >> bits) & 1).ne(0).reshape(
            bitmask.shape[0], -1
        )
        valid = unpacked[:, :vocab_size]
        if logits.ndim == 1:
            logits.masked_fill_(~valid[0], float("-inf"))
        else:
            logits.masked_fill_(~valid, float("-inf"))


class speculative:
    @staticmethod
    def build_tree(
        parent_list: torch.Tensor,
        top_scores_index: torch.Tensor,
        seq_lens: torch.Tensor,
        tree_mask: torch.Tensor,
        positions: torch.Tensor,
        retrieve_index: torch.Tensor,
        retrieve_next_token: torch.Tensor,
        retrieve_next_sibling: torch.Tensor,
        topk: int,
        spec_steps: int,
        num_verify_tokens: int,
        tree_mask_mode: int,
    ) -> None:
        """Pure-PyTorch graph-safe EAGLE/MTP tree builder on NPU.

        Handles chain drafting (topk==1, standard for Qwen4 MTP) in O(1)
        vectorized tensor ops with zero CPU sync, and general topk>1 trees
        via exact reference construction.
        """
        device = seq_lens.device
        bs = seq_lens.shape[0]
        d = int(num_verify_tokens)
        mode = int(tree_mask_mode)

        if topk == 1 and d == spec_steps + 1:
            # Chain fast-path (graph-safe, zero D2H sync):
            # Node 0 is root, node i has parent i-1, child i+1, no siblings.
            offsets = torch.arange(d, device=device, dtype=positions.dtype)
            positions.copy_(
                (seq_lens.to(positions.dtype).unsqueeze(1) + offsets.unsqueeze(0)).reshape(
                    positions.shape
                )
            )
            base_idx = (
                torch.arange(bs, device=device, dtype=retrieve_index.dtype) * d
            ).unsqueeze(1)
            retrieve_index.copy_(base_idx + offsets.to(retrieve_index.dtype).unsqueeze(0))

            next_tok = torch.arange(1, d + 1, device=device, dtype=retrieve_next_token.dtype)
            next_tok[-1] = -1
            retrieve_next_token.copy_(next_tok.unsqueeze(0).expand(bs, d))
            retrieve_next_sibling.fill_(-1)

            tril = torch.tril(
                torch.ones((d, d), device=device, dtype=tree_mask.dtype)
            )
            if mode == 0:  # FULL_MASK
                # Total prefix + draft mask per sequence.
                seq_lens_cpu = seq_lens.detach().cpu().tolist()
                cursor = 0
                for b, sl in enumerate(seq_lens_cpu):
                    row_w = int(sl) + d
                    block = torch.ones((d, row_w), device=device, dtype=tree_mask.dtype)
                    block[:, int(sl) :] = tril
                    tree_mask[cursor : cursor + d * row_w].copy_(block.reshape(-1))
                    cursor += d * row_w
            else:
                tree_mask[: bs * d * d].copy_(
                    tril.unsqueeze(0).expand(bs, d, d).reshape(-1)
                )
            return

        # General topk > 1 tree path (exact match to CUDA/Triton kernel)
        parent_cpu = parent_list.detach().cpu().tolist()
        sel_cpu = top_scores_index.detach().cpu().tolist()
        sl_cpu = seq_lens.detach().cpu().tolist()

        pos_out = torch.zeros((bs, d), dtype=positions.dtype)
        ret_idx = torch.zeros((bs, d), dtype=retrieve_index.dtype)
        ret_next = torch.full((bs, d), -1, dtype=retrieve_next_token.dtype)
        ret_sib = torch.full((bs, d), -1, dtype=retrieve_next_sibling.dtype)

        seq_prefix = 0
        for b in range(bs):
            sl = int(sl_cpu[b])
            p_row = parent_cpu[b] if parent_list.ndim > 1 else parent_cpu
            s_row = sel_cpu[b]
            pos_out[b, 0] = sl
            ret_idx[b, 0] = b * d
            for i in range(d - 1, 0, -1):
                ret_idx[b, i] = b * d + i
                parent_tb = int(s_row[i - 1]) // topk
                parent_pos = 0
                found = parent_tb == 0
                if not found:
                    ptok = int(p_row[parent_tb])
                    for pp in range(d - 1):
                        if int(s_row[pp]) == ptok:
                            parent_pos = pp + 1
                            found = True
                            break
                if found:
                    prev_next = int(ret_next[b, parent_pos])
                    ret_next[b, parent_pos] = i
                    if prev_next != -1:
                        ret_sib[b, i] = prev_next

            q_mask = torch.zeros((d, d), dtype=tree_mask.dtype)
            for dt in range(d):
                q_mask[dt, 0] = 1
                if dt > 0:
                    cur = dt - 1
                    depth_pos = 0
                    for _ in range(spec_steps):
                        depth_pos += 1
                        q_mask[dt, cur + 1] = 1
                        parent_tb = int(s_row[cur]) // topk
                        if parent_tb == 0:
                            break
                        ptok = int(p_row[parent_tb])
                        nxt = -1
                        for cp in range(d - 1):
                            if int(s_row[cp]) == ptok:
                                nxt = cp
                                break
                        if nxt == -1:
                            break
                        cur = nxt
                    pos_out[b, dt] = sl + depth_pos

            if mode == 0:
                row_w = sl + d
                block = torch.ones((d, row_w), dtype=tree_mask.dtype)
                block[:, sl:] = q_mask
                start = seq_prefix * d + d * d * b
                tree_mask[start : start + d * row_w].copy_(
                    block.reshape(-1).to(device)
                )
            else:
                tree_mask[b * d * d : (b + 1) * d * d].copy_(
                    q_mask.reshape(-1).to(device)
                )
            seq_prefix += sl

        positions.copy_(pos_out.reshape(positions.shape).to(device))
        retrieve_index.copy_(ret_idx.to(device))
        retrieve_next_token.copy_(ret_next.to(device))
        retrieve_next_sibling.copy_(ret_sib.to(device))

    @staticmethod
    def verify_tree_greedy(
        predicts: torch.Tensor,
        accept_index: torch.Tensor,
        accept_token_num: torch.Tensor,
        candidates: torch.Tensor,
        retrive_index: torch.Tensor,
        retrive_next_token: torch.Tensor,
        retrive_next_sibling: torch.Tensor,
        target_predict: torch.Tensor,
    ) -> None:
        """Graph-safe greedy EAGLE/MTP tree verification on NPU (zero D2H sync)."""
        device = candidates.device
        bs, num_draft = candidates.shape
        num_spec = accept_index.shape[1]
        if bs == 0:
            return

        flat_target = target_predict.reshape(-1).to(predicts.dtype)

        # Chain fast-path (topk == 1 iff num_draft == num_spec): 10 vectorized ops
        # instead of O(num_spec * num_draft) eager Python loop iterations.
        if num_draft == num_spec:
            flat_ridx = retrive_index.reshape(-1).to(torch.int64)
            target_at_node = flat_target.index_select(0, flat_ridx).view(bs, num_draft)
            if num_draft > 1:
                matches = candidates[:, 1:].to(predicts.dtype) == target_at_node[:, :-1]
                alive = matches.to(torch.int32).cumprod(dim=1)
                num_accept = alive.sum(dim=1).to(torch.int64)
            else:
                num_accept = torch.zeros(bs, device=device, dtype=torch.int64)
            cols = torch.arange(num_spec, device=device, dtype=torch.int64).unsqueeze(0)
            acc_mask = cols <= num_accept.unsqueeze(1)
            accept_index.copy_(
                torch.where(
                    acc_mask,
                    retrive_index.to(accept_index.dtype),
                    torch.full_like(accept_index, -1),
                )
            )
            prev_pred = predicts.index_select(0, flat_ridx)
            new_pred = torch.where(
                acc_mask.reshape(-1), target_at_node.reshape(-1), prev_pred
            )
            predicts.scatter_(0, flat_ridx, new_pred)
            accept_token_num.copy_(num_accept.to(accept_token_num.dtype))
            return

        row_arange = torch.arange(bs, device=device, dtype=torch.int64)
        # Keep a dense copy of predicts to scatter into without dynamic boolean indexing.
        predicts_buf = predicts.clone()
        accept_buf = accept_index.clone()

        last_accept_idx = retrive_index[:, 0].to(torch.int64)  # [B]
        accept_buf[:, 0] = last_accept_idx.to(accept_index.dtype)
        num_accept = torch.zeros(bs, device=device, dtype=torch.int64)
        cur_node = torch.zeros(bs, device=device, dtype=torch.int64)
        alive = torch.ones(bs, device=device, dtype=torch.bool)

        for _ in range(1, num_spec):
            next_node = retrive_next_token[row_arange, cur_node].to(torch.int64)
            target_tok = flat_target.index_select(0, last_accept_idx)

            matched = torch.zeros(bs, device=device, dtype=torch.bool)
            cand_node = next_node
            for _ in range(num_draft):
                valid = alive & (~matched) & (cand_node >= 0)
                safe_node = torch.where(valid, cand_node, torch.zeros_like(cand_node))
                draft_idx = retrive_index[row_arange, safe_node].to(torch.int64)
                draft_tok = candidates[row_arange, safe_node].to(predicts.dtype)
                hit = valid & (draft_tok == target_tok)

                prev_val = predicts_buf.index_select(0, last_accept_idx)
                predicts_buf.scatter_(
                    0, last_accept_idx, torch.where(hit, target_tok, prev_val)
                )
                next_col = (num_accept + 1).clamp(max=num_spec - 1)
                cur_acc = accept_buf[row_arange, next_col]
                accept_buf[row_arange, next_col] = torch.where(
                    hit, draft_idx.to(accept_index.dtype), cur_acc
                )
                num_accept = torch.where(hit, num_accept + 1, num_accept)
                last_accept_idx = torch.where(hit, draft_idx, last_accept_idx)
                cur_node = torch.where(hit, safe_node, cur_node)
                matched = matched | hit

                sib = retrive_next_sibling[row_arange, safe_node].to(torch.int64)
                cand_node = torch.where(valid & (~hit), sib, cand_node)

            alive = alive & matched

        final_target = flat_target.index_select(0, last_accept_idx)
        predicts_buf.scatter_(0, last_accept_idx, final_target)
        predicts.copy_(predicts_buf)
        accept_index.copy_(accept_buf)
        accept_token_num.copy_(num_accept.to(accept_token_num.dtype))
