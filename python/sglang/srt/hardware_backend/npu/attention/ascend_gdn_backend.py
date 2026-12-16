"""Clean Ascend NPU GDN attention backend backed by bare Ascend C kernels.

Implements ``AscendGDNKernel(LinearAttnKernelBase)`` with unified decode, MTP
target_verify, and chunked prefill (fused gating + in-place pool
updates; zero ``sgl_kernel_npu`` legacy glue).
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
from sgl_kernel_npu.fla.fused_gdn_gating import (
    fused_gdn_gating_kernel_without_sigmoid,
    fused_gdn_gating_npu,
)
from sgl_kernel_npu.fla.l2norm import l2norm_fwd
from sgl_kernel_npu.fla.utils import prepare_chunk_indices

from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (
    AscendMambaAttnBackendBase,
)
from sglang.srt.layers.attention.linear.gdn_backend import GDNKernelDispatcher
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.speculative.eagle_info import EagleDraftInput, EagleVerifyInput

fused_gdn_gating = fused_gdn_gating_npu


class AscendGDNKernel(LinearAttnKernelBase):
    """Unified bare Ascend C GDN kernel implementing LinearAttnKernelBase."""

    supports_packed_decode: bool = True
    defers_prefill_gates: bool = True
    extend_honors_slot_pitch: bool = True

    def packed_decode(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        **kwargs,
    ) -> torch.Tensor:
        del kwargs
        bs = cache_indices.shape[0]
        out = gdn_recurrent(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            ssm_states,
            cache_indices,
            hk=num_k_heads,
            hv=num_v_heads,
            dk=head_k_dim,
            dv=head_v_dim,
            scale=scale,
            use_qk_l2norm=True,
        )
        return out.view(1, bs, num_v_heads, head_v_dim)

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        del query_start_loc, kwargs
        hk, dk = k.shape[-2], k.shape[-1]
        hv, dv = v.shape[-2], v.shape[-1]
        out = gdn_recurrent(
            q,
            a,
            b,
            A_log,
            dt_bias,
            ssm_states,
            cache_indices,
            k=k,
            v=v,
            hk=hk,
            hv=hv,
            dk=dk,
            dv=dv,
            use_qk_l2norm=True,
        )
        return out.reshape(v.shape)

    def target_verify(
        self,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_state: Optional[torch.Tensor] = None,
        inter_indices: Optional[torch.Tensor] = None,
        num_k_heads: Optional[int] = None,
        num_v_heads: Optional[int] = None,
        head_k_dim: int = 128,
        head_v_dim: int = 128,
        **kwargs,
    ) -> torch.Tensor:
        del query_start_loc, kwargs
        hk = num_k_heads if num_k_heads is not None else k.shape[-2]
        hv = num_v_heads if num_v_heads is not None else v.shape[-2]
        dk = head_k_dim if k is None else k.shape[-1]
        dv = head_v_dim if v is None else v.shape[-1]
        return gdn_recurrent(
            q,
            a,
            b,
            A_log,
            dt_bias,
            ssm_states,
            cache_indices,
            k=k,
            v=v,
            hk=hk,
            hv=hv,
            dk=dk,
            dv=dv,
            use_qk_l2norm=True,
            intermediate_state=intermediate_state,
            inter_indices=inter_indices,
        )

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: Optional[torch.Tensor],
        beta: Optional[torch.Tensor],
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        a: Optional[torch.Tensor] = None,
        b: Optional[torch.Tensor] = None,
        A_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        has_initial_states: Optional[torch.Tensor] = None,
        track_chunk_states: bool = False,
        chunk_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        del kwargs
        ga = a if (A_log is not None and a is not None) else g
        bb = b if (A_log is not None and b is not None) else beta
        assert ga is not None and bb is not None
        qsl_i32 = query_start_loc.to(torch.int32)
        if chunk_indices is None:
            chunk_indices = gdn_prepare_chunk_indices(qsl_i32)
        hv, dk, dv = v.shape[-2], k.shape[-1], v.shape[-1]
        chunk_state = (
            torch.empty(
                (chunk_indices.shape[0], hv, dv, dk),
                dtype=torch.bfloat16,
                device=q.device,
            )
            if track_chunk_states and chunk_indices.shape[0] > 0
            else None
        )
        # In-place pool update via state_indices (zero gather/scatter, zero CPU sync!).
        # MambaPool zeroes freshly allocated slots, matching CUDA Triton/CuteDSL extend().
        out, _, h = gdn_chunk_prefill(
            q,
            k,
            v,
            ga,
            bb,
            qsl_i32,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=ssm_states,
            final_state=ssm_states,
            state_indices=cache_indices,
            chunk_state=chunk_state,
            chunk_indices=chunk_indices,
            use_qk_l2norm=True,
            workspace=reserve_workspace(
                q.device,
                "gdn_chunk",
                chunk_workspace_bytes(chunk_indices.shape[0], hv),
                minimum_mib=16,
            )
            if chunk_indices.shape[0]
            else None,
        )
        return out, None, h


class AscendGDNAttnBackend(AscendMambaAttnBackendBase):
    # GDN + QSA graphs do not use FIA cpu seq_lens updates (fixes P0-10).
    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner: ModelRunner):
        super().__init__(model_runner)
        conv0 = model_runner.req_to_token_pool.mamba_pool.mamba_cache.conv[0]
        self.conv_states_shape = torch.Size(
            (*conv0.shape[:-2], conv0.shape[-1], conv0.shape[-2])
        )
        backends = model_runner.linear_attn_backends
        decode_backend = backends.decode
        prefill_backend = backends.prefill
        self.kernel_dispatcher = GDNKernelDispatcher(decode_backend, prefill_backend)

    def _prepare_mamba_track_metadata(self, forward_batch: ForwardBatch):
        if self.forward_metadata.has_mamba_track_mask:
            mask_idx = forward_batch.mamba_track_mask.nonzero(as_tuple=True)[0]
            self.forward_metadata.conv_states_mask_indices = (
                forward_batch.mamba_track_indices[mask_idx]
            )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        if forward_batch.forward_mode.is_draft_extend_v2():
            return
        super().init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)
        self._prepare_mamba_track_metadata(forward_batch)
        self.graph_mode = True

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        if forward_batch.forward_mode.is_draft_extend_v2():
            return
        super().init_forward_metadata(forward_batch)
        self._prepare_mamba_track_metadata(forward_batch)
        self.graph_mode = False
        if forward_batch.logical_forward_mode in (
            ForwardMode.EXTEND,
            ForwardMode.MIXED,
        ):
            self.forward_metadata.gdn_chunk_indices = self._prefill_chunk_indices(
                forward_batch
            )

    def _prefill_chunk_indices(self, forward_batch: ForwardBatch) -> torch.Tensor:
        # Match the base backend's host-length guard. A TBO slice may still
        # carry its parent's lengths, and token buffers may contain padding.
        lengths = forward_batch.extend_seq_lens_cpu
        if (
            lengths is None
            or len(lengths) != forward_batch.batch_size
            or forward_batch.tbo_parent_token_range is not None
        ):
            return gdn_prepare_chunk_indices(self.forward_metadata.query_start_loc)

        pairs = [
            (seq, chunk)
            for seq, length in enumerate(lengths)
            for chunk in range((length + 63) // 64)
        ]
        return self._track_indices_to_device(pairs, torch.int32).view(-1, 2)

    @staticmethod
    def _get_conv_weights_t(layer: RadixLinearAttention) -> torch.Tensor:
        w = getattr(layer, "_conv_weights_t", None)
        if w is None:
            w = layer.conv_weights.transpose(0, 1).contiguous()
            layer._conv_weights_t = w
        return w

    def forward_decode(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        del kwargs
        layer_cache = self.state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        query_start_loc = self.forward_metadata.query_start_loc
        cache_indices = self.forward_metadata.mamba_cache_indices

        assert isinstance(mixed_qkv, torch.Tensor)
        mixed_qkv = torch.ops.npu.causal_conv1d(
            mixed_qkv,
            self._get_conv_weights_t(layer),
            conv_states=conv_states,
            bias=layer.bias,
            query_start_loc=query_start_loc,
            cache_indices=cache_indices,
            activation_mode=1,
            pad_slot_id=-1,
            run_mode=1,
        )

        # Packed decode: zero torch.split/contiguous overhead!
        core_attn_out = self.kernel.packed_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            scale=layer.head_k_dim**-0.5,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            num_k_heads=layer.num_k_heads,
            num_v_heads=layer.num_v_heads,
            head_k_dim=layer.head_k_dim,
            head_v_dim=layer.head_v_dim,
        )

        self._track_mamba_state_decode(
            forward_batch, conv_states, ssm_states, cache_indices
        )
        return core_attn_out

    def forward_extend(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        del kwargs
        assert isinstance(mixed_qkv, torch.Tensor)
        is_target_verify = forward_batch.forward_mode.is_target_verify()
        forward_metadata = self.forward_metadata
        query_start_loc = forward_metadata.query_start_loc
        cache_indices = forward_metadata.mamba_cache_indices
        retrieve_next_token = forward_metadata.retrieve_next_token
        retrieve_next_sibling = forward_metadata.retrieve_next_sibling
        retrieve_parent_token = forward_metadata.retrieve_parent_token

        mamba_cache_params = self.state_layer_cache(layer.layer_id)
        conv_states = mamba_cache_params.conv[0]
        ssm_states = mamba_cache_params.temporal

        if is_target_verify:
            assert isinstance(mamba_cache_params, MambaPool.SpeculativeState)
            intermediate_state_cache = mamba_cache_params.intermediate_ssm
            num_token_padding = mixed_qkv.shape[0]
            if (
                not self.graph_mode
                and forward_batch.global_num_token_non_padded_cpu != num_token_padding
            ):
                n_real = forward_batch.global_num_token_non_padded_cpu
                mixed_qkv = mixed_qkv[:n_real]
                a = a[:n_real]
                b = b[:n_real]

            batch_size = cache_indices.shape[0]
            draft_token_num = forward_batch.spec_info.draft_token_num
            num_accepted_tokens = torch.full(
                (batch_size,),
                draft_token_num,
                dtype=torch.int32,
                device=mixed_qkv.device,
            )
            mixed_qkv = torch.ops.npu.causal_conv1d(
                mixed_qkv,
                self._get_conv_weights_t(layer),
                conv_states=conv_states,
                bias=layer.bias,
                query_start_loc=query_start_loc,
                cache_indices=cache_indices,
                activation_mode=1,
                pad_slot_id=-1,
                run_mode=1,
            )
        else:
            if forward_metadata.has_mamba_track_mask:
                mixed_qkv_to_track = mixed_qkv[forward_metadata.track_conv_indices]
                conv_states[forward_metadata.conv_states_mask_indices] = (
                    mixed_qkv_to_track
                )
            kernel_size = layer.conv_weights.shape[-1]
            conv_states_for_prefill = conv_states[
                :, -(kernel_size - 1) :, :
            ].contiguous()
            mixed_qkv = torch.ops.npu.causal_conv1d(
                mixed_qkv,
                self._get_conv_weights_t(layer),
                conv_states=conv_states,
                bias=layer.bias,
                query_start_loc=query_start_loc,
                cache_indices=cache_indices,
                has_initial_state=has_initial_states,
                activation_mode=1,
                pad_slot_id=-1,
                run_mode=0,
            )
        if is_target_verify:
            g, beta = fused_gdn_gating_kernel_without_sigmoid(
                layer.A_log, a, b, layer.dt_bias
            )
            beta = beta.unsqueeze(0)
            num_heads, head_k_dim = layer.num_q_heads, layer.head_q_dim
            num_value_heads, head_v_dim = layer.num_v_heads, layer.head_v_dim

            mixed_qkv_last_dim = mixed_qkv.shape[-1]

            mixed_qkv = mixed_qkv.view(batch_size, -1, mixed_qkv_last_dim)
            beta = beta.view(batch_size, -1, num_value_heads)
            g = g.view(batch_size, -1, num_value_heads)

            core_attn_out = self.fused_recurrent_gated_delta_rule_update(
                mixed_qkv,
                num_heads,
                num_value_heads,
                head_k_dim,
                head_v_dim,
                recurrent_state=ssm_states,
                beta=beta,
                g=g,
                cache_indices=cache_indices,
                intermediate_state=intermediate_state_cache,
                inter_indices=None,
                num_k_heads=layer.num_k_heads,
                num_v_heads=layer.num_v_heads,
                head_k_dim=layer.head_k_dim,
                head_v_dim=layer.head_v_dim,
            )
            if (not self.graph_mode) and core_attn_out.shape[0] < num_token_padding:
                core_attn_out = torch.cat(
                    [
                        core_attn_out,
                        core_attn_out.new_zeros(
                            num_token_padding - core_attn_out.shape[0],
                            *core_attn_out.shape[1:],
                        ),
                    ],
                    dim=0,
                )
            return core_attn_out

            actual_seq_len = query.shape[0]
            query = query.view(
                actual_seq_len, layer.num_q_heads, layer.head_q_dim
            ).contiguous()
            key = key.view(
                actual_seq_len, layer.num_k_heads, layer.head_k_dim
            ).contiguous()
            value = value.view(
                actual_seq_len, layer.num_v_heads, layer.head_v_dim
            ).contiguous()
            g, beta = fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)

            core_attn_out, last_recurrent_state, h = self.chunk_gdn(
                query, key, value, g, beta, ssm_states[cache_indices], query_start_loc
            )

            if last_recurrent_state is not None:
                last_recurrent_state = last_recurrent_state.to(
                    ssm_states.dtype, copy=False
                )
                ssm_states[cache_indices] = last_recurrent_state
            if h is not None:
                self._track_mamba_state_extend(
                    forward_batch, h, ssm_states, forward_metadata
                )

        return core_attn_out

    def chunk_gdn(
        self,
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        cu_seqlens,
    ):
        g = g.to(torch.float32)  # [T, Nv]
        scale = k.shape[-1] ** -0.5

        chunk_size = 64
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, chunk_size)
            if cu_seqlens is not None
            else None
        )
        h = (
            k.new_empty(len(chunk_indices), v.shape[-2], v.shape[-1], k.shape[-1])
            if chunk_indices is not None
            else None
        )  # [NT, NH, DV, Dk]

        core_attn_out, last_recurrent_state = torch.ops.npu.chunk_gated_delta_rule(
            q,
            k,
            v,
            beta=beta,
            initial_state=initial_state,
            actual_seq_lengths=self.actual_seq_lengths,
            cu_seqlens=cu_seqlens,
            scale=scale,
            chunk_state=h,
            g=g,
            use_qk_l2norm_in_kernel=True,
        )
        return core_attn_out, last_recurrent_state, h

    def fused_recurrent_gated_delta_rule_update(
        self,
        mix_qkv: torch.Tensor,
        num_heads,
        num_value_heads,
        head_k_dim,
        head_v_dim,
        recurrent_state: torch.Tensor,
        beta: torch.Tensor,
        g: torch.Tensor,
        cache_indices: torch.Tensor,
        intermediate_state: Optional[torch.Tensor] = None,
    ):
        beta = beta.to(torch.bfloat16)
        g = g.to(torch.float32)
        batch_size = mix_qkv.shape[0]
        seq_len = mix_qkv.shape[1]
        scale = 1 / (head_k_dim**0.5)

        if intermediate_state is not None:
            intermediate_state = intermediate_state.view(
                -1, num_value_heads, head_k_dim, head_v_dim
            )

        if self.graph_mode:
            num_accept_tokens = torch.full(
                [batch_size], 1, dtype=torch.int32, device=cache_indices.device
            )
            actual_seq_lengths = torch.full(
                [batch_size], seq_len, dtype=torch.int32, device=cache_indices.device
            )
            ssm_state_indices = self.forward_metadata.mamba_cache_indices_gdn
        else:
            num_accept_tokens = self.num_accept_tokens
            actual_seq_lengths = self.actual_seq_lengths
            ssm_state_indices = self.ssm_state_indices

        attn_core_out = torch.ops.npu.recurrent_gated_delta_rule(
            mix_qkv,
            recurrent_state,
            beta=beta,
            scale=scale,
            actual_seq_lengths=actual_seq_lengths,
            ssm_state_indices=ssm_state_indices.view(batch_size, seq_len),
            nk=num_heads,
            nv=num_value_heads,
            intermediate_state=intermediate_state,
            cache_indices=cache_indices,
            has_initial_state=has_initial_states,
            activation_mode=1,
            pad_slot_id=-1,
            run_mode=0,
        )

        actual_seq_len = mixed_qkv.shape[0]
        query, key, value = torch.split(
            mixed_qkv, [layer.q_dim, layer.k_dim, layer.v_dim], dim=-1
        )
        query = query.view(actual_seq_len, layer.num_q_heads, layer.head_q_dim)
        key = key.view(actual_seq_len, layer.num_k_heads, layer.head_k_dim)
        value = value.view(actual_seq_len, layer.num_v_heads, layer.head_v_dim)

        core_attn_out, _, h = self.kernel.extend(
            q=query,
            k=key,
            v=value,
            g=None,
            beta=None,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            has_initial_states=has_initial_states,
            track_chunk_states=bool(forward_metadata.has_mamba_track_mask),
            chunk_indices=forward_metadata.gdn_chunk_indices,
        )
        if h is not None:
            self._track_mamba_state_extend(
                forward_batch, h, ssm_states, forward_metadata
            )
        return core_attn_out
