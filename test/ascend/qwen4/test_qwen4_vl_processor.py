"""Unit tests for Qwen4VLProcessor multimodal token-count & token-space preservation."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.serving_preprocessing import resolve_hf_image_token_counts


class _FakeQwen2VLImageProcessor:
    merge_size = 2

    def get_number_of_image_patches(self, height: int, width: int, images_kwargs=None):
        del images_kwargs
        return (height // 16) * (width // 16)


class _FakeTupleImageProcessor:
    merge_size = 2

    def get_number_of_image_patches(self, height: int, width: int, images_kwargs=None):
        del images_kwargs
        return (height // 16, width // 16)


def test_resolve_hf_image_token_counts_uses_image_processor_fallback():
    class Qwen4VLProcessor:
        image_processor = _FakeQwen2VLImageProcessor()

    imgs = [Image.new("RGB", (640, 480)), torch.zeros((3, 320, 320))]
    counts = resolve_hf_image_token_counts(Qwen4VLProcessor(), imgs)
    assert counts == [(480 // 16) * (640 // 16) // 4, (320 // 16) * (320 // 16) // 4]


def test_resolve_hf_image_token_counts_prefers_native_method():
    class _NativeProc:
        def _get_num_multimodal_tokens(self, image_sizes):
            return SimpleNamespace(num_image_tokens=[len(image_sizes) * 10] * len(image_sizes))

    counts = resolve_hf_image_token_counts(_NativeProc(), [Image.new("RGB", (64, 64))])
    assert counts == [10]


def test_resolve_hf_image_token_counts_rejects_tuple_or_missing():
    class _TupleProc:
        image_processor = _FakeTupleImageProcessor()

    with pytest.raises(AttributeError, match="_get_num_multimodal_tokens"):
        resolve_hf_image_token_counts(_TupleProc(), [Image.new("RGB", (64, 64))])

    class _BareProc:
        pass

    with pytest.raises(AttributeError, match="_get_num_multimodal_tokens"):
        resolve_hf_image_token_counts(_BareProc(), [Image.new("RGB", (64, 64))])


def test_call_processor_omits_text_when_input_ids_provided():
    calls = []

    class _Recorder:
        def __call__(self, **kwargs):
            calls.append(kwargs)
            return {"input_ids": torch.tensor([[1, 2, 3]])}

    class _Dummy(BaseMultimodalProcessor):
        def _temporary_fast_processor_cuda_pool(self, _dev):
            import contextlib

            return contextlib.nullcontext()

        def _move_processor_output_to_cpu(self, _res):
            pass

        async def process_mm_data_async(self, *args, **kwargs):
            raise NotImplementedError

    dummy = object.__new__(_Dummy)
    rec = _Recorder()

    dummy._call_processor(rec, "hello", None, {"input_ids": [1, 2, 3]})
    assert "input_ids" in calls[-1]
    assert "text" not in calls[-1]

    dummy._call_processor(rec, "hello", None, {})
    assert calls[-1]["text"] == ["hello"]
    assert "input_ids" not in calls[-1]
