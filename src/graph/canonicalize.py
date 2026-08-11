"""Small, per-call structural canonicalisation for tensor graphs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from enum import Enum
from typing import Any

import numpy as np

from .ops import GraphOp
from .rewrite import rewrite_graph_outputs
from .traversal import topological_order_outputs

_COMMUTATIVE = frozenset({GraphOp.ADD, GraphOp.MUL, GraphOp.MAXIMUM, GraphOp.EQ})


def canonicalize_graph(root: Any, *, constant_fold_limit: int = 4096) -> Any:
    """Rewrite and structurally CSE one graph output."""
    return canonicalize_graph_outputs((root,), constant_fold_limit=constant_fold_limit)[
        0
    ]


def canonicalize_graph_outputs(
    roots: Sequence[Any], *, constant_fold_limit: int = 4096
) -> tuple[Any, ...]:
    """Canonicalize several outputs using one local intern table.

    The table intentionally lives inside this call.  It shares equivalent
    non-input nodes across outputs without making separately canonicalized
    graphs object-identical.
    """
    rewritten = rewrite_graph_outputs(roots, constant_fold_limit=constant_fold_limit)
    records: dict[int, tuple[Any, tuple[Any, ...]]] = {}
    intern: dict[tuple[Any, ...], Any] = {}

    for node in topological_order_outputs(rewritten):
        children = tuple(records[id(child)] for child in node.inputs)
        inputs = tuple(item[0] for item in children)
        child_keys = tuple(item[1] for item in children)

        if node.op in _COMMUTATIVE and _commutative_is_exact(node):
            ordered = sorted(
                zip(inputs, child_keys, strict=True), key=lambda item: item[1]
            )
            inputs = tuple(item[0] for item in ordered)
            child_keys = tuple(item[1] for item in ordered)

        current = node if inputs == node.inputs else replace(node, inputs=inputs)
        key = _node_key(
            current,
            child_keys,
            input_token=id(current) if current.op is GraphOp.INPUT else None,
        )
        canonical = (
            current if current.op is GraphOp.INPUT else intern.setdefault(key, current)
        )
        records[id(node)] = (canonical, key)

    return tuple(records[id(root)][0] for root in rewritten)


def _commutative_is_exact(node: Any) -> bool:
    return np.dtype(node.dtype).kind in {"b", "i", "u"}


def _node_key(
    node: Any,
    child_keys: tuple[Any, ...],
    *,
    input_token: int | None = None,
) -> tuple[Any, ...]:
    input_key = ("input", input_token) if node.op is GraphOp.INPUT else None
    return (
        "node",
        node.op.name,
        _spec_key(node),
        _value_key(node.attrs),
        _value_key(node.name),
        input_key,
        child_keys,
    )


def _spec_key(node: Any) -> tuple[Any, ...]:
    return ("spec", _value_key(node.shape), node.dtype.str, _value_key(node.device))


def _value_key(value: Any) -> Any:
    """Convert current frozen attribute values into deterministic hashables."""
    if value is None:
        return ("none",)
    if isinstance(value, np.ndarray):
        contiguous = np.ascontiguousarray(value)
        return (
            "array",
            tuple(contiguous.shape),
            contiguous.dtype.str,
            contiguous.tobytes(),
        )
    if isinstance(value, np.generic):
        scalar = np.asarray(value)
        return ("numpy-scalar", scalar.dtype.str, scalar.tobytes())
    if isinstance(value, np.dtype):
        return ("dtype", value.str)
    if isinstance(value, slice):
        return (
            "slice",
            _value_key(value.start),
            _value_key(value.stop),
            _value_key(value.step),
        )
    if isinstance(value, Mapping):
        return (
            "mapping",
            tuple(
                sorted(
                    (_value_key(key), _value_key(item)) for key, item in value.items()
                )
            ),
        )
    if isinstance(value, tuple):
        return ("tuple", tuple(_value_key(item) for item in value))
    if isinstance(value, (set, frozenset)):
        return ("set", tuple(sorted(_value_key(item) for item in value)))
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        return ("float", np.asarray(value, dtype=np.float64).tobytes())
    if isinstance(value, complex):
        return ("complex", np.asarray(value, dtype=np.complex128).tobytes())
    if isinstance(value, (str, bytes)):
        return (type(value).__name__, value)
    if isinstance(value, Enum):
        return ("enum", type(value).__qualname__, value.name)
    return ("value", type(value).__qualname__, repr(value))
