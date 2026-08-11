"""Reusable RMS normalization variants."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from backends.backend import DeviceLike
from core import Tensor

from ..._validation import _validate_float_dtype, _validate_normalized_shape
from ...core.module import Module


def _validate_eps(eps: float) -> float:
    if eps <= 0:
        raise ValueError("eps must be positive")
    return float(eps)


class _RMSNorm(Module):
    _initial_weight = 1.0

    def __init__(
        self,
        normalized_shape: int | Sequence[int],
        eps: float = 1e-5,
        *,
        dtype: Any = np.float32,
        device: DeviceLike = "cpu",
    ) -> None:
        super().__init__()
        self.normalized_shape = _validate_normalized_shape(normalized_shape)
        self.eps = _validate_eps(eps)
        dtype = _validate_float_dtype(dtype)
        self.weight = Tensor.tensor(
            np.full(self.normalized_shape, self._initial_weight, dtype=dtype),
            dtype=dtype,
            device=device,
        )

    def _normalize(self, input: Tensor) -> Tensor:
        if input.shape[-len(self.normalized_shape) :] != self.normalized_shape:
            raise ValueError(
                f"input trailing shape {input.shape} does not match "
                f"{self.normalized_shape}"
            )
        source = input if input.dtype == np.dtype(np.float32) else input.cast(np.float32)
        axes = tuple(range(source.ndim - len(self.normalized_shape), source.ndim))
        mean_square = (source * source).mean(axis=axes, keepdims=True)
        return source * (mean_square + self.eps).rsqrt()

    @staticmethod
    def _restore_dtype(input: Tensor, result: Tensor) -> Tensor:
        return result if input.dtype == np.dtype(np.float32) else result.cast(input.dtype)


class RMSNorm(_RMSNorm):
    """RMS normalization with a one-initialized scale parameter."""

    def forward(self, input: Tensor) -> Tensor:
        normalized = self._normalize(input)
        result = normalized * self.weight.cast(np.float32)
        return self._restore_dtype(input, result)


class GemmaRMSNorm(_RMSNorm):
    """Gemma RMS normalization with zero-offset weight semantics."""

    _initial_weight = 0.0

    def __init__(
        self,
        normalized_shape: int | Sequence[int],
        eps: float = 1e-6,
        *,
        dtype: Any = np.float32,
        device: DeviceLike = "cpu",
    ) -> None:
        super().__init__(
            normalized_shape,
            eps,
            dtype=dtype,
            device=device,
        )

    def forward(self, input: Tensor) -> Tensor:
        normalized = self._normalize(input)
        result = normalized * (1 + self.weight.cast(np.float32))
        return self._restore_dtype(input, result)


class RMSNormGated(_RMSNorm):
    """RMS normalization gated by a separate SiLU activation."""

    def forward(self, input: Tensor, gate: Tensor) -> Tensor:
        output_dtype = input.dtype
        normalized = self._normalize(input)
        scaled = normalized.cast(output_dtype) * self.weight.cast(output_dtype)
        result = scaled.cast(np.float32) * gate.cast(np.float32).silu()
        return self._restore_dtype(input, result)
