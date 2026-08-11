from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.tensor.tensor import TensorNode


def topological_order(root: TensorNode) -> tuple[TensorNode, ...]:
    """Return unique graph nodes in dependency-before-user order."""
    return topological_order_outputs((root,))


def topological_order_outputs(
    outputs: Iterable[TensorNode],
) -> tuple[TensorNode, ...]:
    """Return one stable dependency-before-user order for several outputs.

    Outputs and inputs are visited in their supplied order, and shared
    producers occur only once.
    """
    seen: set[int] = set()
    result: list[TensorNode] = []
    for output in outputs:
        stack = [(output, False)]
        while stack:
            node, expanded = stack.pop()
            identity = id(node)
            if expanded:
                result.append(node)
                continue
            if identity in seen:
                continue
            seen.add(identity)
            stack.append((node, True))
            stack.extend((child, False) for child in reversed(node.inputs))
    return tuple(result)


def compute_users_outputs(
    outputs: Iterable[TensorNode],
) -> dict[TensorNode, tuple[TensorNode, ...]]:
    """Return direct users across several output graphs in stable order."""
    users: dict[TensorNode, list[TensorNode]] = {}
    for node in topological_order_outputs(outputs):
        for child in node.inputs:
            users.setdefault(child, []).append(node)
    return {node: tuple(values) for node, values in users.items()}
