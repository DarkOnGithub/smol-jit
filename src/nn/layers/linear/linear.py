"""Dense and GPT-2 compatibility projections."""

from __future__ import annotations

from typing import Any

import numpy as np

from backends.backend import DeviceLike
from core import Tensor

from ...core.module import Module
from ...functional import linear
from ...initializers import normal


def _float_dtype(dtype: Any) -> np.dtype:
    result = np.dtype(dtype)
    if result not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise ValueError("NN layer dtype must be np.float16 or np.float32")
    return result


def _zeros(shape: tuple[int, ...], dtype: np.dtype, device: DeviceLike) -> Tensor:
    return Tensor.tensor(np.zeros(shape, dtype=dtype), dtype=dtype, device=device)


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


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
        if device != "cpu":
            raise ValueError("NN layers currently support device='cpu' only")
        in_features = _positive_int("in_features", in_features)
        out_features = _positive_int("out_features", out_features)
        dtype = _float_dtype(dtype)
        if not isinstance(bias, bool):
            raise TypeError("bias must be a bool")
        self.in_features = in_features
        self.out_features = out_features
        self.weight = normal(
            (out_features, in_features), mean=0.0, std=0.02, dtype=dtype, device=device
        )
        self.bias = _zeros((out_features,), dtype, device) if bias else None

    def forward(self, input: Tensor) -> Tensor:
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
        if device != "cpu":
            raise ValueError("NN layers currently support device='cpu' only")
        in_features = _positive_int("in_features", in_features)
        out_features = _positive_int("out_features", out_features)
        dtype = _float_dtype(dtype)
        if not isinstance(bias, bool):
            raise TypeError("bias must be a bool")
        self.in_features = in_features
        self.out_features = out_features
        self.weight = normal(
            (in_features, out_features), mean=0.0, std=0.02, dtype=dtype, device=device
        )
        self.bias = _zeros((out_features,), dtype, device) if bias else None

    def forward(self, input: Tensor) -> Tensor:
        result = input.matmul(self.weight)
        return result if self.bias is None else result + self.bias
