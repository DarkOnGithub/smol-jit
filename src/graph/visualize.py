"""Deterministic DOT serialization for lazy tensor graphs."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def to_dot(outputs: Any | Iterable[Any]) -> str:
    """Return a dependency-free, deterministic Graphviz DOT representation.

    Node identifiers are assigned from a dependency-before-user traversal, not
    from object addresses.  Object identity is used only for de-duplication.
    """
    roots = _roots(outputs)
    ordered = _topological_order(roots)
    node_ids = {id(node): f"n{index}" for index, node in enumerate(ordered)}

    lines = ["digraph tensor_graph {", "  rankdir=LR;"]
    for node in ordered:
        label = _node_label(node)
        lines.append(f'  {node_ids[id(node)]} [label="{_escape(label)}"];')
    for node in ordered:
        for index, parent in enumerate(node.inputs):
            edge = f"  {node_ids[id(parent)]} -> {node_ids[id(node)]}"
            if len(node.inputs) > 1:
                edge += f' [label="{index}"]'
            lines.append(edge + ";")
    lines.append("}")
    return "\n".join(lines) + "\n"


graph_to_dot = to_dot


def _roots(outputs: Any | Iterable[Any]) -> tuple[Any, ...]:
    return (outputs,) if hasattr(outputs, "inputs") else tuple(outputs)


def _topological_order(roots: tuple[Any, ...]) -> tuple[Any, ...]:
    seen: set[int] = set()
    result: list[Any] = []

    def visit(node: Any) -> None:
        identity = id(node)
        if identity in seen:
            return
        seen.add(identity)
        for child in node.inputs:
            visit(child)
        result.append(node)

    for root in roots:
        visit(root)
    return tuple(result)


def _node_label(node: Any) -> str:
    shape = "(" + ", ".join(str(value) for value in node.shape)
    if len(node.shape) == 1:
        shape += ","
    shape += ")"
    title = node.op.name
    if node.op.name == "INPUT" and node.name:
        title += f" · {node.name}"
    return f"{title}\nshape={shape}\ndtype={node.dtype.name}\ndevice={node.device}"


def _escape(value: str) -> str:
    """Escape a string for a quoted DOT string literal."""
    return (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
