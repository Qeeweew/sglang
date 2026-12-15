"""Qwen4 TP1 QSA cache for the 910B sparse FP16 attention path."""

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.hardware_backend.npu.qwen4.qsa import _native_lib
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, unwrap_write_loc


class QSAFP4Pool(MHATokenToKVPool):
    """K and V each have [layer, head, codes | scales] storage.

    Each physical slot has 128 code bytes and 16 half-precision S/2 factors.
    Moving a slot must move both planes, including for speculative commit.
    """

    CODE_BYTES = 128
    FACTOR_BYTES = 32
    HEAD_BYTES = CODE_BYTES + FACTOR_BYTES

    def __init__(self, *, dtype, **kwargs):
        if dtype != torch.bfloat16 or kwargs.get("quant_method") is not None:
            raise ValueError(
                "910B QSA FP4 requires BF16 model inputs and no other KV recipe"
            )
        super().__init__(dtype=torch.uint8, **kwargs)

    def _create_buffers(self):
        if (
            self.head_num != 2
            or self.head_dim != 256
            or self.v_head_dim != 256
            or self.use_hnd
            or self.post_capture_active
        ):
            raise ValueError(
                "910B QSA FP4 requires two 256-dim heads and fixed NHD allocation"
            )
        self.capacity = self.size + self.page_size
        shape = (self.layer_num, self.head_num, self.capacity * self.HEAD_BYTES)
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            self.k_buffer = torch.zeros(shape, dtype=torch.uint8, device=self.device)
            self.v_buffer = torch.zeros_like(self.k_buffer)
        offsets = torch.arange(256, dtype=torch.int32) * 8
        self._offsets = torch.cat((offsets, offsets + 4)).to(self.device)

    def _init_kv_copy_and_warmup(self):
        # The common row-copy kernel assumes one contiguous region per token.
        self._kv_copy_config = None

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k,
        cache_v,
        k_scale=None,
        v_scale=None,
        layer_id_override=None,
        dcp_kv_mask=None,
    ):
        if dcp_kv_mask is not None:
            raise ValueError("QSA FP4 does not support DCP")
        loc, _, _ = unwrap_write_loc(loc_info)
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        k, v = self.get_kv_buffer(layer_id)
        loc = loc.reshape(-1).to(torch.int32).contiguous()
        shape = (loc.numel(), self.head_num, self.head_dim)
        _native_lib().qwen4_qsa_fp4_store(
            cache_k.reshape(shape).contiguous(),
            cache_v.reshape(shape).contiguous(),
            loc,
            k,
            v,
            self._offsets,
        )

    def set_kv_buffer_prefix_valid(
        self,
        layer,
        loc_2d,
        commit_lens,
        cache_k,
        cache_v,
        k_scale=None,
        v_scale=None,
        layer_id_override=None,
    ):
        cols = torch.arange(loc_2d.shape[1], device=loc_2d.device)
        masked = loc_2d.masked_fill(cols >= commit_lens.reshape(-1, 1), -1)
        self.set_kv_buffer(
            layer, masked, cache_k, cache_v, k_scale, v_scale, layer_id_override
        )

    def _planes(self):
        split = self.capacity * self.CODE_BYTES
        for buf in (self.k_buffer, self.v_buffer):
            for plane in (buf[..., :split], buf[..., split:]):
                yield plane.view(self.layer_num, self.head_num, self.capacity, -1)

    def _move_kv_cache_impl(self, tgt_loc, src_loc):
        if not tgt_loc.numel():
            return
        tgt, src = tgt_loc.long(), src_loc.long()
        for plane in self._planes():
            # Snapshot all sources before the possibly overlapping writes.
            plane[:, :, tgt] = plane[:, :, src]

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        return tuple(plane[:, :, indices].cpu() for plane in self._planes())

    def load_cpu_copy(
        self, kv_cache_cpu, indices, mamba_indices=None, req_pool_index=None
    ):
        for plane, saved in zip(self._planes(), kv_cache_cpu, strict=True):
            plane[:, :, indices] = saved.to(self.device)

    def get_contiguous_buf_infos(self):
        raise NotImplementedError("The QSA FP4 pool has no PD transfer layout")
