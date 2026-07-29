"""Primitive graph operations and dependency traversal utilities."""

from .ops import (
    ELEMENTWISE_OPS,
    INDEXING_OPS,
    MOVEMENT_OPS,
    REDUCTION_OPS,
    SOURCE_OPS,
    VIEW_OPS,
    GraphOp,
    is_elementwise,
    is_indexing,
    is_movement,
    is_reduction,
    is_source,
    is_view,
)
from .traversal import compute_use_counts, compute_users, topological_order
from .pattern import GraphPattern, find_matches, match_pattern
from .rewrite import rewrite_graph, rewrite_graph_outputs
from .visualize import graph_to_dot, to_dot
from .canonicalize import (
    canonicalize_graph,
    canonicalize_graph_outputs,
    graph_cache_key,
)

__all__ = [
    "GraphOp",
    "SOURCE_OPS",
    "ELEMENTWISE_OPS",
    "VIEW_OPS",
    "MOVEMENT_OPS",
    "INDEXING_OPS",
    "REDUCTION_OPS",
    "is_source",
    "is_elementwise",
    "is_view",
    "is_movement",
    "is_indexing",
    "is_reduction",
    "topological_order",
    "compute_use_counts",
    "compute_users",
    "GraphPattern",
    "match_pattern",
    "find_matches",
    "rewrite_graph",
    "rewrite_graph_outputs",
    "to_dot",
    "graph_to_dot",
    "canonicalize_graph",
    "canonicalize_graph_outputs",
    "graph_cache_key",
]
