"""NumPy-backed tensor initializers for NN parameters."""

from __future__ import annotations

from typing import Any

import numpy as np

from backends.backend import DeviceLike
from core import Tensor


def _float_dtype(dtype: Any) -> np.dtype:
    result = np.dtype(dtype)
    if result not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise ValueError("NN initializers support np.float16 and np.float32")
    return result


def uniform(
    shape: Any,
    low: float,
    high: float,
    *,
    dtype: Any = np.float32,
    device: DeviceLike = "cpu",
) -> Tensor:
    """Create a uniform floating-point constant tensor."""
    if low > high:
        raise ValueError("uniform low must not exceed high")
    output_dtype = _float_dtype(dtype)
    values = np.random.default_rng().uniform(low, high, size=shape).astype(output_dtype)
    return Tensor.tensor(values, dtype=output_dtype, device=device)


def normal(
    shape: Any,
    *,
    mean: float = 0.0,
    std: float = 1.0,
    dtype: Any = np.float32,
    device: DeviceLike = "cpu",
) -> Tensor:
    """Create a normally distributed floating-point constant tensor."""
    if std < 0:
        raise ValueError("normal std must be non-negative")
    output_dtype = _float_dtype(dtype)
    values = np.random.default_rng().normal(mean, std, size=shape).astype(output_dtype)
    return Tensor.tensor(values, dtype=output_dtype, device=device)
