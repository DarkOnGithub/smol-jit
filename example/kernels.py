"""Shared smol-infer Tensor graph builders used by the examples."""

from __future__ import annotations

from collections.abc import Callable
from math import sqrt

from core import Tensor
from core.tensor import where


def _f(name: str, shape: tuple[int, ...]) -> Tensor:
    return Tensor.input(name, shape, dtype="float32")


def linear_bias_gelu() -> Tensor:
    x, weight, bias = _f("mlp_x", (2, 8)), _f("mlp_w", (16, 8)), _f("mlp_b", (16,))
    return (x.matmul(weight.transpose(1, 0)) + bias).gelu()


def softmax() -> Tensor:
    return _f("softmax_x", (4, 16)).softmax()


def rmsnorm() -> Tensor:
    x, weight = _f("rms_x", (2, 8)), _f("rms_w", (8,))
    return x * ((x * x).mean(axis=-1, keepdims=True) + 1e-6).rsqrt() * weight


def layernorm() -> Tensor:
    x, weight, bias = _f("ln_x", (2, 8)), _f("ln_w", (8,)), _f("ln_b", (8,))
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    variance = (centered * centered).mean(axis=-1, keepdims=True)
    return centered / (variance + 1e-5).sqrt() * weight + bias


def attention() -> Tensor:
    query, key, value = _f("q", (2, 4, 8)), _f("k", (2, 4, 8)), _f("v", (2, 4, 8))
    scores = query.matmul(key.transpose(-2, -1)) * (1.0 / sqrt(8))
    return scores.softmax().matmul(value)


def masked_attention() -> Tensor:
    query, key, value = _f("mq", (1, 4, 8)), _f("mk", (1, 4, 8)), _f("mv", (1, 4, 8))
    rows = Tensor.arange(4).reshape(1, 4, 1)
    cols = Tensor.arange(4).reshape(1, 1, 4)
    scores = query.matmul(key.transpose(-2, -1)) * (1.0 / sqrt(8))
    masked = where(cols <= rows, scores, -float("inf"))
    return masked.softmax().matmul(value)


def elementwise_fanout() -> tuple[Tensor, Tensor]:
    x = _f("fanout_x", (4, 8))
    shared = (x + 1).relu()
    return shared * 2, shared + 3


def broadcast_view_chain() -> Tensor:
    x, bias = _f("view_x", (2, 3, 4)), _f("view_bias", (4,))
    return (x.reshape(6, 4) + bias).reshape(2, 3, 4).permute(0, 2, 1).exp()


def multi_reduction_epilogue() -> Tensor:
    x, y = _f("multi_x", (2, 3, 4)), _f("multi_y", (2, 3, 4))
    left = (x * x).sum(axis=1)
    right = (y + 1).sum(axis=1)
    return (left + right).relu()


def incompatible_fanout() -> tuple[Tensor, Tensor]:
    """One shared matrix producer demanded by row and column reductions."""
    producer = _f("incompatible_matrix", (2, 3)) + 1
    return producer.sum(1), producer.max(0)


def transformer_fragment() -> tuple[Tensor, Tensor]:
    x = _f("block_x", (2, 4, 8))
    wq, wk, wv, wo = (_f(name, (8, 8)) for name in ("wq", "wk", "wv", "wo"))
    w1, w2 = _f("w1", (16, 8)), _f("w2", (8, 16))
    q = x.matmul(wq.transpose(1, 0))
    k = x.matmul(wk.transpose(1, 0))
    v = x.matmul(wv.transpose(1, 0))
    attn = (q.matmul(k.transpose(-2, -1)) * (1.0 / sqrt(8))).softmax().matmul(v)
    projected = attn.matmul(wo.transpose(1, 0))
    mlp = x.matmul(w1.transpose(1, 0)).gelu().matmul(w2.transpose(1, 0))
    return projected, mlp


CASES: tuple[tuple[str, Callable[[], Tensor | tuple[Tensor, ...]]], ...] = (
    ("linear_bias_gelu", linear_bias_gelu),
    ("softmax", softmax),
    ("rmsnorm", rmsnorm),
    ("layernorm", layernorm),
    ("attention", attention),
    ("masked_attention", masked_attention),
    ("elementwise_fanout", elementwise_fanout),
    ("incompatible_fanout", incompatible_fanout),
    ("broadcast_view_chain", broadcast_view_chain),
    ("multi_reduction_epilogue", multi_reduction_epilogue),
    ("transformer_fragment", transformer_fragment),
)
