"""Pure-torch FP4 fake quantization for DeepSeek-V4.1.

Indexer values use per-32 UE8M0 scales; compressed KV uses per-16 E4M3 scales.
Both paths round to the E2M1 grid with ties to even.
"""

import torch

FP8_MAX = 448.0
FP4_MAX = 6.0
FP8_BLOCK_SIZE = 32
FP4_BLOCK_SIZE = 32
FP4_AMAX_FLOOR = 6 * 2.0**-126


def ceil_pow2(x: torch.Tensor) -> torch.Tensor:
    """2 ** ceil(log2(x)) for positive fp32 x, computed on the IEEE bits so the
    result is exact at powers of two."""
    bits = x.contiguous().view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) - 127
    has_mantissa = (bits & 0x7FFFFF) != 0
    exponent = exponent + has_mantissa.to(torch.int32)
    return ((exponent + 127) << 23).view(torch.float32)


def block_scale(x: torch.Tensor, block_size: int, fmax: float, amax_floor: float):
    """Per-block ue8m0 scale, as fp32 powers of two, shape [..., N // block_size]."""
    amax = x.float().unflatten(-1, (-1, block_size)).abs().amax(dim=-1)
    amax = amax.clamp_min(amax_floor)
    # The kernel multiplies by the fp32 reciprocal rather than dividing. A Python
    # scalar keeps this free of host tensors, so it can run under CUDA graph capture.
    return ceil_pow2(amax * (1.0 / fmax))


def round_fp4(x: torch.Tensor) -> torch.Tensor:
    """Round fp32 values in [-6, 6] onto the e2m1 grid with round-to-nearest-even."""
    magnitude = x.abs()
    step = torch.where(magnitude < 2.0, 0.5, torch.where(magnitude < 4.0, 1.0, 2.0))
    return torch.round(magnitude / step) * step * torch.sign(x)


def fake_quant_fp4(x: torch.Tensor, block_size: int = FP4_BLOCK_SIZE) -> torch.Tensor:
    """Quantize to fp4 (per-block ue8m0 scale) and back, in x's dtype."""
    scale = block_scale(x, block_size, FP4_MAX, FP4_AMAX_FLOOR)
    scaled = x.float().unflatten(-1, (-1, block_size)) / scale.unsqueeze(-1)
    deq = round_fp4(scaled.clamp(-FP4_MAX, FP4_MAX)) * scale.unsqueeze(-1)
    return deq.flatten(-2).to(x.dtype)


def _round_e4m3fn_positive_fp32(scale: torch.Tensor) -> torch.Tensor:
    """Bit-exact positive E4M3FN rounding in pure FP32 for ``scale in [2**-9, 448]``.

    Avoids ``torch.float8_e4m3fn`` casts on backends without hardware FP8 support
    (e.g. Ascend 910B). Uses IEEE round-to-nearest-even across both subnormal
    (``[2**-9, 2**-6)``) and normal (``[2**-6, 448]``) E4M3FN ranges.
    """
    subnormal_min = 2.0**-6
    bits = scale.contiguous().view(torch.int32)
    exp = ((bits >> 23) & 0xFF) - 127
    # Normal step = 2**(exp - 3); subnormal step = 2**-9
    step_exp = (exp - 3 + 127).clamp(min=1)
    normal_step = (step_exp << 23).view(torch.float32)
    step = torch.where(scale < subnormal_min, torch.full_like(scale, 2.0**-9), normal_step)
    return (torch.round(scale / step) * step).clamp(min=2.0**-9, max=FP8_MAX)


def fake_quant_compressed_kv(x: torch.Tensor) -> torch.Tensor:
    """FP4 round-trip with one E4M3FN scale per 16 compressed-KV elements.

    Round amax / 6 to E4M3 with ties to even, clamping the scale to its
    positive finite range [2**-9, 448]. Zero blocks remain zero.
    """
    if (
        x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and x.ndim >= 1
        and x.shape[-1] > 0
        and x.shape[-1] % 16 == 0
    ):
        from sglang.kernels.ops.quantization.ascend_fp4 import qsa_fp4_fake_quant_kv

        return qsa_fp4_fake_quant_kv(x)
    blocks = x.float().unflatten(-1, (-1, 16))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = (amax * (1.0 / FP4_MAX)).clamp(min=2**-9, max=FP8_MAX)
    if x.device.type == "npu":
        scale = _round_e4m3fn_positive_fp32(scale)
    else:
        scale = scale.to(torch.float8_e4m3fn).float()
    scaled = (blocks / scale).clamp(-FP4_MAX, FP4_MAX)
    deq = round_fp4(scaled) * scale
    return deq.flatten(-2).to(x.dtype)
