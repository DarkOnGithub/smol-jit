"""Conservative bottom-up rewrites for the current primitive graph."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from .ops import GraphOp


def rewrite_graph(root: Any, *, constant_fold_limit: int = 4096) -> Any:
    """Rewrite one output node, returning the original node when unchanged."""
    return rewrite_graph_outputs((root,), constant_fold_limit=constant_fold_limit)[0]


def rewrite_graph_outputs(
    roots: Sequence[Any], *, constant_fold_limit: int = 4096
) -> tuple[Any, ...]:
    """Rewrite several outputs together, sharing rewritten dependencies.

    Rebuilding uses :func:`dataclasses.replace`, so operation metadata, attrs,
    shape trackers, and names are retained unless a rule intentionally changes
    the operation or constant value.
    """
    rewritten: dict[int, Any] = {}
    stack = [(root, False) for root in reversed(tuple(roots))]
    while stack:
        node, expanded = stack.pop()
        identity = id(node)
        if identity in rewritten:
            continue
        if not expanded:
            stack.append((node, True))
            stack.extend(
                (child, False)
                for child in reversed(node.inputs)
                if id(child) not in rewritten
            )
            continue

        inputs = tuple(rewritten[id(child)] for child in node.inputs)
        current = node if inputs == node.inputs else replace(node, inputs=inputs)
        while True:
            updated = _rewrite_local(current, constant_fold_limit)
            if updated is current:
                break
            current = updated
        rewritten[identity] = current

    return tuple(rewritten[id(root)] for root in roots)


def _rewrite_local(node: Any, constant_fold_limit: int) -> Any:
    folded = _fold_constants(node, constant_fold_limit)
    if folded is not node:
        return folded

    if node.op is GraphOp.NEG and len(node.inputs) == 1:
        source = node.inputs[0]
        if source.op is GraphOp.NEG and _same_result(source.inputs[0], node):
            return source.inputs[0]

    if node.op is GraphOp.CAST:
        source = node.inputs[0]
        target = np.dtype(node.attrs.get("to_dtype", node.dtype))
        if source.dtype == target and _same_result(source, node):
            return source
        # Repeated casts to the same dtype contain a redundant node.  Do not
        # collapse casts to different dtypes: intermediate rounding matters.
        if source.op is GraphOp.CAST:
            inner_target = np.dtype(source.attrs.get("to_dtype", source.dtype))
            if inner_target == target and _same_result(source, node):
                return source

    if node.op in {GraphOp.ADD, GraphOp.SUB, GraphOp.MUL, GraphOp.DIV}:
        arithmetic = _rewrite_arithmetic(node)
        if arithmetic is not node:
            return arithmetic

    if node.op is GraphOp.WHERE:
        condition, left, right = node.inputs
        if left is right and _same_result(left, node):
            return left
        value = _scalar_value(condition)
        if value is not None:
            selected = left if bool(value) else right
            if _same_result(selected, node):
                return selected

    if node.op in {GraphOp.RESHAPE, GraphOp.PERMUTE, GraphOp.EXPAND, GraphOp.SLICE}:
        return _rewrite_movement(node)
    return node


def _rewrite_arithmetic(node: Any) -> Any:
    left, right = node.inputs
    left_value, right_value = _scalar_value(left), _scalar_value(right)

    if node.op is GraphOp.SUB:
        if _is_zero(right_value) and _same_result(left, node):
            return left
        if _is_zero(left_value) and _same_result(right, node):
            return replace(node, op=GraphOp.NEG, inputs=(right,), attrs={})
    elif node.op is GraphOp.MUL:
        if _is_one(right_value) and _same_result(left, node):
            return left
        if _is_one(left_value) and _same_result(right, node):
            return right
        if _is_negative_one(right_value) and _same_result(left, node):
            return replace(node, op=GraphOp.NEG, inputs=(left,), attrs={})
        if _is_negative_one(left_value) and _same_result(right, node):
            return replace(node, op=GraphOp.NEG, inputs=(right,), attrs={})
    elif node.op is GraphOp.DIV:
        if _is_one(right_value) and _same_result(left, node):
            return left
        if _is_negative_one(right_value) and _same_result(left, node):
            return replace(node, op=GraphOp.NEG, inputs=(left,), attrs={})
    return node


def _rewrite_movement(node: Any) -> Any:
    source = node.inputs[0]
    if node.op is GraphOp.RESHAPE and node.shape == source.shape:
        return source if _same_result(source, node) else node
    if node.op is GraphOp.PERMUTE:
        dims = tuple(node.attrs.get("dims", ()))
        if dims == tuple(range(len(source.shape))):
            return source if _same_result(source, node) else node
    if node.op is GraphOp.EXPAND and node.shape == source.shape:
        return source if _same_result(source, node) else node
    if node.op is GraphOp.SLICE and _is_full_slice(node.attrs.get("slices"), source.shape):
        return source if _same_result(source, node) else node
    return node


_BINARY_EVALUATORS = {
    GraphOp.ADD: np.add,
    GraphOp.SUB: np.subtract,
    GraphOp.MUL: np.multiply,
    GraphOp.DIV: np.divide,
    GraphOp.MAXIMUM: np.maximum,
    GraphOp.EQ: np.equal,
    GraphOp.LT: np.less,
    GraphOp.LE: np.less_equal,
    GraphOp.GT: np.greater,
    GraphOp.GE: np.greater_equal,
}
_UNARY_EVALUATORS = {
    GraphOp.NEG: np.negative,
    GraphOp.EXP: np.exp,
    GraphOp.LOG: np.log,
    GraphOp.RSQRT: lambda value: 1 / np.sqrt(value),
    GraphOp.SIN: np.sin,
    GraphOp.COS: np.cos,
}


def _fold_constants(node: Any, limit: int) -> Any:
    """Fold small all-constant elementwise/view subgraphs only."""
    if node.op in {GraphOp.INPUT, GraphOp.CONST, GraphOp.ARANGE}:
        return node
    if not _small_shape(node.shape, limit) or not node.inputs:
        return node
    values = tuple(_constant_array(child, limit) for child in node.inputs)
    if any(value is None for value in values):
        return node

    try:
        with np.errstate(all="ignore"):
            result = _evaluate(node, values)  # type: ignore[arg-type]
    except (ArithmeticError, FloatingPointError, IndexError, TypeError, ValueError):
        return node
    return node if result is None else _const_like(node, result)


def _constant_array(node: Any, limit: int) -> np.ndarray | None:
    if node.op is not GraphOp.CONST or not _small_shape(node.shape, limit):
        return None
    try:
        value = np.asarray(node.attrs["value"], dtype=node.dtype)
        return np.broadcast_to(value, node.shape)
    except (TypeError, ValueError):
        return None


def _evaluate(node: Any, values: tuple[np.ndarray, ...]) -> np.ndarray | None:
    if node.op in _BINARY_EVALUATORS:
        return _BINARY_EVALUATORS[node.op](values[0], values[1])
    if node.op in _UNARY_EVALUATORS:
        return _UNARY_EVALUATORS[node.op](values[0])
    if node.op is GraphOp.CAST:
        return values[0].astype(node.dtype)
    if node.op is GraphOp.WHERE:
        return np.where(values[0], values[1], values[2])
    if node.op is GraphOp.RESHAPE:
        return values[0].reshape(node.shape)
    if node.op is GraphOp.PERMUTE:
        return values[0].transpose(node.attrs["dims"])
    if node.op is GraphOp.EXPAND:
        return np.broadcast_to(values[0], node.shape)
    if node.op is GraphOp.SLICE:
        return values[0][tuple(node.attrs["slices"])]
    return None


def _const_like(node: Any, value: Any) -> Any | None:
    try:
        array = np.asarray(value, dtype=node.dtype)
        if array.shape != node.shape:
            array = np.broadcast_to(array, node.shape).copy()
        stored: Any = array.item() if array.ndim == 0 else array.copy()
    except (TypeError, ValueError):
        return None
    return replace(node, op=GraphOp.CONST, inputs=(), attrs={"value": stored})


def _scalar_value(node: Any) -> Any | None:
    if node.op is not GraphOp.CONST or node.shape != ():
        return None
    return node.attrs.get("value")


def _same_result(candidate: Any, node: Any) -> bool:
    return (
        candidate.shape == node.shape
        and candidate.dtype == node.dtype
        and candidate.device == node.device
    )


def _small_shape(shape: Sequence[Any], limit: int) -> bool:
    if any(not isinstance(dim, int) or isinstance(dim, bool) or dim < 0 for dim in shape):
        return False
    return int(np.prod(tuple(shape), dtype=np.int64)) <= limit


def _is_full_slice(slices: Any, shape: Sequence[Any]) -> bool:
    return isinstance(slices, tuple) and len(slices) == len(shape) and all(
        item.start is None and item.stop is None and item.step in (None, 1)
        for item in slices
        if isinstance(item, slice)
    ) and all(isinstance(item, slice) for item in slices)


def _is_zero(value: Any | None) -> bool:
    return value is not None and value == 0


def _is_one(value: Any | None) -> bool:
    return value is not None and value == 1


def _is_negative_one(value: Any | None) -> bool:
    return value is not None and value == -1
