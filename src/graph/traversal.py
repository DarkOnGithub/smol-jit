from __future__ import annotations

from collections.abc import Iterable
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


def topological_order_outputs(
    outputs: Iterable[TensorNode],
) -> tuple[TensorNode, ...]:
    """Return one stable dependency-before-user order for several outputs.

    Outputs are visited in the order supplied, as are each node's inputs.  In
    particular, shared producers occur only once.  Keeping this operation
    separate from :func:`topological_order` avoids changing the long-standing
    single-root API while providing the ordering needed by multi-output
    scheduling.
    """
    seen: set[int] = set()
    result: list[TensorNode] = []

    def visit(node: TensorNode) -> None:
        if id(node) in seen:
            return
        seen.add(id(node))
        for child in node.inputs:
            visit(child)
        result.append(node)

    for output in outputs:
        visit(output)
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


def compute_use_counts_outputs(
    outputs: Iterable[TensorNode],
) -> dict[TensorNode, int]:
    """Count direct consumers across the union of several output graphs."""
    counts: dict[TensorNode, int] = {}
    for node in topological_order_outputs(outputs):
        for child in node.inputs:
            counts[child] = counts.get(child, 0) + 1
    return counts


def compute_users_outputs(
    outputs: Iterable[TensorNode],
) -> dict[TensorNode, tuple[TensorNode, ...]]:
    """Return direct users across several output graphs in stable order."""
    users: dict[TensorNode, list[TensorNode]] = {}
    for node in topological_order_outputs(outputs):
        for child in node.inputs:
            users.setdefault(child, []).append(node)
    return {node: tuple(values) for node, values in users.items()}
