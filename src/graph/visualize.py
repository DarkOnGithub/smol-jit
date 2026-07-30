"""Deterministic DOT serialization for lazy tensor graphs."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .traversal import normalize_graph_outputs, topological_order_outputs


def to_dot(outputs: Any | Iterable[Any]) -> str:
    """Return a dependency-free, deterministic Graphviz DOT representation.

    Node identifiers are assigned from a dependency-before-user traversal, not
    from object addresses.  Object identity is used only for de-duplication.
    """
    ordered = topological_order_outputs(normalize_graph_outputs(outputs))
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
