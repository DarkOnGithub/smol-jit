from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.tensor.tensor import TensorNode


def topological_order(root: TensorNode) -> tuple[TensorNode, ...]:
    """Return unique graph nodes in dependency-before-user order."""
    seen: set[int] = set()
    result: list[TensorNode] = []

    def visit(node: TensorNode) -> None:
        if id(node) in seen:
            return
        seen.add(id(node))
        for child in node.inputs:
            visit(child)
        result.append(node)

    visit(root)
    return tuple(result)


def compute_use_counts(root: TensorNode) -> dict[TensorNode, int]:
    """Count direct consumers of every node reachable from ``root``."""
    counts: dict[TensorNode, int] = {}
    for node in topological_order(root):
        for child in node.inputs:
            counts[child] = counts.get(child, 0) + 1
    return counts


def compute_users(root: TensorNode) -> dict[TensorNode, tuple[TensorNode, ...]]:
    """Return each reachable node's direct user nodes."""
    users: dict[TensorNode, list[TensorNode]] = {}
    for node in topological_order(root):
        for child in node.inputs:
            users.setdefault(child, []).append(node)
    return {node: tuple(values) for node, values in users.items()}
