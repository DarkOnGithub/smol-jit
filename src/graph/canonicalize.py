"""Small, per-call structural canonicalisation for tensor graphs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from enum import Enum
from typing import Any

import numpy as np

from .ops import GraphOp
from .rewrite import rewrite_graph_outputs
from .traversal import topological_order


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

    for node in _topological_order(rewritten):
        children = tuple(records[id(child)] for child in node.inputs)
        inputs = tuple(item[0] for item in children)
        child_keys = tuple(item[1] for item in children)

        if node.op in _COMMUTATIVE and _commutative_is_exact(node):
            ordered = sorted(
                zip(inputs, child_keys, strict=True), key=lambda item: item[1]
            )
            inputs = tuple(item[0] for item in ordered)
            child_keys = tuple(item[1] for item in ordered)

        current = node if inputs == node.inputs else _replace_inputs(node, inputs)
        key = _node_key(
            current,
            child_keys,
            input_identity=id(current) if current.op is GraphOp.INPUT else None,
        )
        if current.op is GraphOp.INPUT:
            canonical = current
        else:
            canonical = intern.setdefault(key, current)
        records[id(node)] = (canonical, key)

    return tuple(records[id(root)][0] for root in rewritten)


def graph_cache_key(root: Any) -> tuple[Any, ...]:
    """Return a deterministic, hashable key describing one graph.

    The graph is canonicalized before key construction so equivalent safe
    rewrites and exact commutative forms share a key.

    Input ordinals encode alias topology without using process-local object
    addresses, so separately-built equivalent graphs have equal keys.  Keys
    are stable for equivalent graphs within the same runtime and platform;
    they are not a persistent cross-architecture serialization format.
    """
    return graph_cache_key_outputs((root,))[0]


def graph_cache_key_outputs(roots: Sequence[Any]) -> tuple[tuple[Any, ...], ...]:
    """Return deterministic keys for a canonicalized multi-output graph union.

    One input-ordinal table is shared by every root.  Consequently the key
    preserves cross-output sharing and distinguishes it from two duplicated
    subgraphs, while remaining independent of TensorNode object identities.
    """
    canonical = canonicalize_graph_outputs(tuple(roots))
    keys: dict[int, tuple[Any, ...]] = {}
    input_ordinals: dict[int, int] = {}
    for node in _topological_order(canonical):
        if node.op is GraphOp.INPUT:
            input_ordinals.setdefault(id(node), len(input_ordinals))
        child_keys = tuple(keys[id(child)] for child in node.inputs)
        if node.op in _COMMUTATIVE and _commutative_is_exact(node):
            child_keys = tuple(sorted(child_keys))
        keys[id(node)] = _node_key(
            node,
            child_keys,
            input_ordinal=input_ordinals.get(id(node)),
        )
    return tuple(keys[id(root)] for root in canonical)


def _topological_order(roots: Iterable[Any]) -> tuple[Any, ...]:
    seen: set[int] = set()
    result: list[Any] = []
    for root in roots:
        for node in topological_order(root):
            if id(node) not in seen:
                seen.add(id(node))
                result.append(node)
    return tuple(result)


def _replace_inputs(node: Any, inputs: tuple[Any, ...]) -> Any:
    return replace(node, inputs=inputs)


def _commutative_is_exact(node: Any) -> bool:
    return np.dtype(node.dtype).kind in {"b", "i", "u"}


def _node_key(
    node: Any,
    child_keys: tuple[Any, ...],
    *,
    input_identity: int | None = None,
    input_ordinal: int | None = None,
) -> tuple[Any, ...]:
    input_key = None
    if node.op is GraphOp.INPUT:
        input_key = (
            "input",
            input_identity if input_identity is not None else input_ordinal,
        )
    return (
        "node",
        node.op.name,
        _spec_key(node),
        _value_key(node.attrs),
        _tracker_key(node.shape_tracker),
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
        items = [(_value_key(key), _value_key(item)) for key, item in value.items()]
        return ("mapping", tuple(sorted(items)))
    if isinstance(value, tuple):
        return ("tuple", tuple(_value_key(item) for item in value))
    if isinstance(value, list):
        return ("list", tuple(_value_key(item) for item in value))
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


def _tracker_key(tracker: Any) -> Any:
    if tracker is None:
        return ("tracker", None)
    return (
        "tracker",
        tuple(
            (
                _value_key(view.shape),
                _value_key(view.strides),
                _value_key(view.offset),
                _value_key(view.mask),
            )
            for view in tracker.views
        ),
    )
