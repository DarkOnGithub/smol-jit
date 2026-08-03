"""Validation helpers shared by NN layers and model configuration."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np

from backends.backend import DeviceLike


def _validate_float_dtype(dtype: Any) -> np.dtype:
    result = np.dtype(dtype)
    if result not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise ValueError("NN layer dtype must be np.float16 or np.float32")
    return result


def _validate_device(device: DeviceLike) -> DeviceLike:
    if not isinstance(device, str) or device not in {"cpu", "gpu"}:
        raise ValueError("device must be one of {'cpu', 'gpu'}")
    return cast(DeviceLike, device)


def _validate_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_normalized_shape(value: int | Sequence[int]) -> tuple[int, ...]:
    shape = (value,) if isinstance(value, int) else tuple(value)
    if not shape or any(
        isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in shape
    ):
        raise ValueError("normalized_shape must contain positive integers")
    return shape
