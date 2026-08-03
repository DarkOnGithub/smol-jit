"""Embedding lookup layer."""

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
from ...initializers import normal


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
        num_embeddings = _validate_positive_int("num_embeddings", num_embeddings)
        embedding_dim = _validate_positive_int("embedding_dim", embedding_dim)
        dtype = _validate_float_dtype(dtype)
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
