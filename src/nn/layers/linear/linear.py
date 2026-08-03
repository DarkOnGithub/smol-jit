"""Dense and GPT-2 compatibility projections."""

from __future__ import annotations

from typing import Any

import numpy as np

from backends.backend import DeviceLike
from core import Tensor

from ..._validation import (
    _validate_device,
    _validate_float_dtype,
    _validate_positive_int,
)
from ...core.module import Module
from ...functional import linear
from ...initializers import normal


def _zeros(shape: tuple[int, ...], dtype: np.dtype, device: DeviceLike) -> Tensor:
    return Tensor.tensor(np.zeros(shape, dtype=dtype), dtype=dtype, device=device)


class Linear(Module):
    """A projection with weight layout ``(out_features, in_features)``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        dtype: Any = np.float32,
        device: DeviceLike = "cpu",
    ) -> None:
        super().__init__()
        device = _validate_device(device)
        in_features = _validate_positive_int("in_features", in_features)
        out_features = _validate_positive_int("out_features", out_features)
        dtype = _validate_float_dtype(dtype)
        if not isinstance(bias, bool):
            raise TypeError("bias must be a bool")
        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        self.weight = normal(
            (out_features, in_features), mean=0.0, std=0.02, dtype=dtype, device=device
        )
        self.bias = _zeros((out_features,), dtype, device) if bias else None

    def forward(self, input: Tensor) -> Tensor:
        if input.device != self.device:
            raise ValueError(f"input must be on device {self.device!r}")
        return linear(input, self.weight, self.bias)


class Conv1D(Module):
    """GPT-2 compatibility projection with weight layout ``(in, out)``.

    This is a matrix projection, not a spatial convolution: its operation is
    ``input @ weight + bias``.  A future real ``Conv1d`` belongs in a separate
    convolution package.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        dtype: Any = np.float32,
        device: DeviceLike = "cpu",
    ) -> None:
        super().__init__()
        device = _validate_device(device)
        in_features = _validate_positive_int("in_features", in_features)
        out_features = _validate_positive_int("out_features", out_features)
        dtype = _validate_float_dtype(dtype)
        if not isinstance(bias, bool):
            raise TypeError("bias must be a bool")
        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        self.weight = normal(
            (in_features, out_features), mean=0.0, std=0.02, dtype=dtype, device=device
        )
        self.bias = _zeros((out_features,), dtype, device) if bias else None

    def forward(self, input: Tensor) -> Tensor:
        if input.device != self.device:
            raise ValueError(f"input must be on device {self.device!r}")
        result = input.matmul(self.weight)
        return result if self.bias is None else result + self.bias
