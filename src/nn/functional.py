"""Neural-network composites built only from current core Tensor operations."""

from __future__ import annotations

import numpy as np

from core import Tensor, arange
from core.tensor import where


def linear(input: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """Apply ``input @ weight.T + bias`` with GPT-2/PyTorch weight layout."""
    result = input.matmul(weight.T)
    return result if bias is None else result + bias


def gelu(input: Tensor) -> Tensor:
    """Use the tanh-approximated GELU composite provided by ``Tensor``."""
    return input.gelu()


def softmax(input: Tensor, axis: int = -1, *, dim: int | None = None) -> Tensor:
    """Compute softmax entirely in float32 and return a float32 tensor."""
    if dim is not None:
        if axis != -1 and axis != dim:
            raise ValueError("axis and dim disagree")
        axis = dim
    source = input if input.dtype == np.dtype(np.float32) else input.cast(np.float32)
    return source.softmax(axis)


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    is_causal: bool = False,
    past_length: int = 0,
) -> Tensor:
    """Compute attention for ``(B, H, T, D)`` tensors.

    ``past_length`` is the number of cached key/value positions before the
    query sequence.  Thus a causal key sequence has length
    ``past_length + query_length`` and query position ``i`` may attend through
    key position ``past_length + i``.
    """
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("attention expects query/key/value with shape (B, H, T, D)")
    if query.shape[:2] != key.shape[:2] or key.shape != value.shape:
        raise ValueError("attention batch/head and key/value shapes must match")
    if query.shape[-1] != key.shape[-1] or key.shape[-1] != value.shape[-1]:
        raise ValueError("attention head dimensions must match")
    if not isinstance(is_causal, bool):
        raise TypeError("is_causal must be a bool")
    if isinstance(past_length, bool) or not isinstance(past_length, int) or past_length < 0:
        raise ValueError("past_length must be a non-negative integer")

    query_length = query.shape[-2]
    key_length = key.shape[-2]
    if is_causal and key_length != past_length + query_length:
        raise ValueError(
            "causal attention requires key length == past_length + query length"
        )

    scores = query.matmul(key.transpose(-2, -1)) / np.sqrt(query.shape[-1])
    if is_causal:
        query_positions = arange(
            past_length, past_length + query_length, dtype=np.int64, device=query.device
        )
        key_positions = arange(0, key_length, dtype=np.int64, device=query.device)
        allowed = query_positions.unsqueeze(-1) >= key_positions
        scores = where(allowed, scores, -np.finfo(scores.dtype).max)
    probabilities = softmax(scores, axis=-1)
    return probabilities.matmul(value)
