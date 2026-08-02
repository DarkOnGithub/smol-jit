"""Layer normalization."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np

from backends.backend import DeviceLike
from core import Tensor

from ...core.module import Module


def _float_dtype(dtype: Any) -> np.dtype:
    result = np.dtype(dtype)
    if result not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise ValueError("NN layer dtype must be np.float16 or np.float32")
    return result


def _validate_device(device: DeviceLike) -> DeviceLike:
    if not isinstance(device, str) or device not in {"cpu", "gpu"}:
        raise ValueError("device must be one of {'cpu', 'gpu'}")
    return cast(DeviceLike, device)


def _normalized_shape(value: int | Sequence[int]) -> tuple[int, ...]:
    shape = (value,) if isinstance(value, int) else tuple(value)
    if not shape or any(
        isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in shape
    ):
        raise ValueError("normalized_shape must contain positive integers")
    return shape


class LayerNorm(Module):
    """Layer normalization with fp32 statistics and input-dtype output."""

    def __init__(
        self,
        normalized_shape: int | Sequence[int],
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        *,
        dtype: Any = np.float32,
        device: DeviceLike = "cpu",
    ) -> None:
        super().__init__()
        device = _validate_device(device)
        if eps <= 0:
            raise ValueError("eps must be positive")
        if not isinstance(elementwise_affine, bool):
            raise TypeError("elementwise_affine must be a bool")
        self.normalized_shape = _normalized_shape(normalized_shape)
        self.eps = float(eps)
        self.device = device
        dtype = _float_dtype(dtype)
        if elementwise_affine:
            self.weight = Tensor.tensor(
                np.ones(self.normalized_shape, dtype=dtype), dtype=dtype, device=device
            )
            self.bias = Tensor.tensor(
                np.zeros(self.normalized_shape, dtype=dtype), dtype=dtype, device=device
            )
        else:
            self.weight = None
            self.bias = None

    def forward(self, input: Tensor) -> Tensor:
        if input.device != self.device:
            raise ValueError(f"input must be on device {self.device!r}")
        if input.shape[-len(self.normalized_shape) :] != self.normalized_shape:
            raise ValueError(
                f"input trailing shape {input.shape} does not match {self.normalized_shape}"
            )
        output_dtype = input.dtype
        source = input if output_dtype == np.dtype(np.float32) else input.cast(np.float32)
        axes = tuple(range(source.ndim - len(self.normalized_shape), source.ndim))
        mean = source.mean(axis=axes, keepdims=True)
        centered = source - mean
        variance = (centered * centered).mean(axis=axes, keepdims=True)
        result = centered * (variance + self.eps).rsqrt()
        if self.weight is not None:
            result = result * self.weight.cast(np.float32)
        if self.bias is not None:
            result = result + self.bias.cast(np.float32)
        return result if output_dtype == np.dtype(np.float32) else result.cast(output_dtype)
