from __future__ import annotations

from typing import TYPE_CHECKING
from graph.traversal import topological_order


if TYPE_CHECKING:
    from ..tensor import Tensor


class GraphTensorMixin:
    """Inspection helpers for traversing the immutable lazy graph."""

    def topo_sort(self: Tensor) -> tuple[Tensor, ...]:
        """Return graph nodes in input-before-user topological order."""
        return tuple(type(self)._wrap(node) for node in topological_order(self.node))

    def toposort(self: Tensor) -> tuple[Tensor, ...]:
        """Compatibility spelling for :meth:`topo_sort`."""
        return self.topo_sort()
