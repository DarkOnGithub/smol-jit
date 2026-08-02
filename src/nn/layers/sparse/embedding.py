"""Embedding lookup layer."""

from __future__ import annotations

from typing import Any, cast

import numpy as np

from backends.backend import DeviceLike
from core import Tensor

from ...core.module import Module
from ...initializers import normal


def _float_dtype(dtype: Any) -> np.dtype:
    result = np.dtype(dtype)
    if result not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise ValueError("NN layer dtype must be np.float16 or np.float32")
    return result


def _validate_device(device: DeviceLike) -> DeviceLike:
    if not isinstance(device, str) or device not in {"cpu", "gpu"}:
        raise ValueError("device must be one of {'cpu', 'gpu'}")
    return cast(DeviceLike, device)


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


class Embedding(Module):
    """A vocabulary table whose output appends ``embedding_dim`` to indices."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        dtype: Any = np.float32,
        device: DeviceLike = "cpu",
    ) -> None:
        super().__init__()
        device = _validate_device(device)
        num_embeddings = _positive_int("num_embeddings", num_embeddings)
        embedding_dim = _positive_int("embedding_dim", embedding_dim)
        dtype = _float_dtype(dtype)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device
        self.weight = normal(
            (num_embeddings, embedding_dim),
            mean=0.0,
            std=0.02,
            dtype=dtype,
            device=device,
        )

    def forward(self, indices: Tensor) -> Tensor:
        if indices.device != self.device:
            raise ValueError(f"indices must be on device {self.device!r}")
        return self.weight.embedding(indices)
