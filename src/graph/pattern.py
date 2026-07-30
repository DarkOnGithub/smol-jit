"""Small, identity-aware graph pattern matching helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from .ops import GraphOp
from .traversal import normalize_graph_outputs, topological_order_outputs


@dataclass(frozen=True, slots=True)
class GraphPattern:
    """A structural constraint for one :class:`~core.tensor.tensor.TensorNode`.

    ``op=None`` and ``inputs=None`` are wildcards.  ``name`` captures the
    matched node; if a name occurs more than once, all occurrences must be the
    same object.  A predicate is deliberately the only escape hatch here --
    patterns do not try to define equality for graph nodes.
    """

    op: GraphOp | Iterable[GraphOp] | None = None
    inputs: tuple[GraphPattern, ...] | None = None
    name: str | None = None
    predicate: Callable[[Any], bool] | None = None


def match_pattern(node: Any, pattern: GraphPattern) -> dict[str, Any] | None:
    """Match ``pattern`` at ``node`` and return identity-based captures.

    The matcher is iterative so even a long, linear graph does not consume
    Python recursion depth.  ``node`` is intentionally duck-typed to keep the
    graph package independent of the tensor implementation.
    """
    captures: dict[str, Any] = {}
    stack = [(node, pattern)]
    while stack:
        current, expected = stack.pop()

        if expected.op is not None:
            accepted = (
                (expected.op,)
                if isinstance(expected.op, GraphOp)
                else frozenset(expected.op)
            )
            if current.op not in accepted:
                return None

        if expected.predicate is not None and not expected.predicate(current):
            return None

        if expected.name is not None:
            previous = captures.get(expected.name)
            if expected.name in captures and previous is not current:
                return None
            captures[expected.name] = current

        if expected.inputs is not None:
            if len(current.inputs) != len(expected.inputs):
                return None
            stack.extend(
                zip(reversed(current.inputs), reversed(expected.inputs), strict=True)
            )

    return captures


def find_matches(
    outputs: Any | Iterable[Any], pattern: GraphPattern
) -> tuple[tuple[Any, dict[str, Any]], ...]:
    """Find matches in deterministic dependency-before-user order.

    Multiple outputs are traversed in the order supplied.  Nodes are
    de-duplicated by object identity, matching ``TensorNode`` semantics.
    """
    matches: list[tuple[Any, dict[str, Any]]] = []
    for node in topological_order_outputs(normalize_graph_outputs(outputs)):
        captures = match_pattern(node, pattern)
        if captures is not None:
            matches.append((node, captures))
    return tuple(matches)
