"""Reusable RMS normalization variants."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from backends.backend import DeviceLike
from core import Tensor

from ...core.module import Module


def _float_dtype(dtype: Any) -> np.dtype:
    result = np.dtype(dtype)
    if result not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise ValueError("NN layer dtype must be np.float16 or np.float32")
    return result


def _normalized_shape(value: int | Sequence[int]) -> tuple[int, ...]:
    shape = (value,) if isinstance(value, int) else tuple(value)
    if not shape or any(
        isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in shape
    ):
        raise ValueError("normalized_shape must contain positive integers")
    return shape


def _validate_eps(eps: float) -> float:
    if eps <= 0:
        raise ValueError("eps must be positive")
    return float(eps)


def _normalize_fp32(input: Tensor, normalized_shape: tuple[int, ...], eps: float) -> Tensor:
    if input.shape[-len(normalized_shape) :] != normalized_shape:
        raise ValueError(
            f"input trailing shape {input.shape} does not match {normalized_shape}"
        )
    source = input if input.dtype == np.dtype(np.float32) else input.cast(np.float32)
    axes = tuple(range(source.ndim - len(normalized_shape), source.ndim))
    mean_square = (source * source).mean(axis=axes, keepdims=True)
    return source * (mean_square + eps).rsqrt()


class RMSNorm(Module):
    """RMS normalization with a one-initialized scale parameter."""

    def __init__(
        self,
        normalized_shape: int | Sequence[int],
        eps: float = 1e-5,
        *,
        dtype: Any = np.float32,
        device: DeviceLike = "cpu",
    ) -> None:
        super().__init__()
        if device != "cpu":
            raise ValueError("NN layers currently support device='cpu' only")
        self.normalized_shape = _normalized_shape(normalized_shape)
        self.eps = _validate_eps(eps)
        dtype = _float_dtype(dtype)
        self.weight = Tensor.tensor(
            np.ones(self.normalized_shape, dtype=dtype), dtype=dtype, device=device
        )

    def forward(self, input: Tensor) -> Tensor:
        output_dtype = input.dtype
        normalized = _normalize_fp32(input, self.normalized_shape, self.eps)
        result = normalized * self.weight.cast(np.float32)
        return result if output_dtype == np.dtype(np.float32) else result.cast(output_dtype)


class GemmaRMSNorm(Module):
    """Gemma RMS normalization with zero-offset weight semantics."""

    def __init__(
        self,
        normalized_shape: int | Sequence[int],
        eps: float = 1e-6,
        *,
        dtype: Any = np.float32,
        device: DeviceLike = "cpu",
    ) -> None:
        super().__init__()
        if device != "cpu":
            raise ValueError("NN layers currently support device='cpu' only")
        self.normalized_shape = _normalized_shape(normalized_shape)
        self.eps = _validate_eps(eps)
        dtype = _float_dtype(dtype)
        self.weight = Tensor.tensor(
            np.zeros(self.normalized_shape, dtype=dtype), dtype=dtype, device=device
        )

    def forward(self, input: Tensor) -> Tensor:
        output_dtype = input.dtype
        normalized = _normalize_fp32(input, self.normalized_shape, self.eps)
        result = normalized * (1 + self.weight.cast(np.float32))
        return result if output_dtype == np.dtype(np.float32) else result.cast(output_dtype)


class RMSNormGated(Module):
    """RMS normalization gated by a separate SiLU activation."""

    def __init__(
        self,
        normalized_shape: int | Sequence[int],
        eps: float = 1e-5,
        *,
        dtype: Any = np.float32,
        device: DeviceLike = "cpu",
    ) -> None:
        super().__init__()
        if device != "cpu":
            raise ValueError("NN layers currently support device='cpu' only")
        self.normalized_shape = _normalized_shape(normalized_shape)
        self.eps = _validate_eps(eps)
        dtype = _float_dtype(dtype)
        self.weight = Tensor.tensor(
            np.ones(self.normalized_shape, dtype=dtype), dtype=dtype, device=device
        )

    def forward(self, input: Tensor, gate: Tensor) -> Tensor:
        output_dtype = input.dtype
        normalized = _normalize_fp32(input, self.normalized_shape, self.eps)
        scaled = normalized.cast(output_dtype) * self.weight.cast(output_dtype)
        result = scaled.cast(np.float32) * gate.cast(np.float32).silu()
        return result if output_dtype == np.dtype(np.float32) else result.cast(output_dtype)
