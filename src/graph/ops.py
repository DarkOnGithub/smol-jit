from __future__ import annotations

from enum import Enum, auto

SEMANTIC_ATTR = "semantic"


class GraphSemantic(str, Enum):
    """Validated semantic markers attached to graph composite roots."""

    NONLINEAR_ACTIVATION = "NONLINEAR_ACTIVATION"


class GraphOp(Enum):
    """Primitive lazy graph operations grouped by source, elementwise, movement, indexing, and reduction roles.

    High-level matmul, softmax, and tanh are intentionally composites of this
    enum rather than graph nodes of their own.
    """

    INPUT = auto()
    CONST = auto()
    ARANGE = auto()

    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    NEG = auto()
    EXP = auto()
    LOG = auto()
    RSQRT = auto()
    SIN = auto()
    COS = auto()
    CAST = auto()
    MAXIMUM = auto()
    WHERE = auto()
    EQ = auto()
    LT = auto()
    LE = auto()
    GT = auto()
    GE = auto()

    RESHAPE = auto()
    PERMUTE = auto()
    EXPAND = auto()
    SLICE = auto()
    CONCAT = auto()

    GATHER = auto()

    SUM = auto()
    MAX = auto()
    ARGMAX = auto()

    @property
    def is_source(self) -> bool:
        """Whether this operation creates a graph value without tensor inputs."""
        return self in SOURCE_OPS

    @property
    def is_elementwise(self) -> bool:
        """Whether this operation preserves the broadcasted logical shape."""
        return self in ELEMENTWISE_OPS

    @property
    def is_view(self) -> bool:
        """Whether this movement operation can describe a layout-only view."""
        return self in VIEW_OPS

    @property
    def is_movement(self) -> bool:
        """Whether this operation changes logical layout or combines dimensions."""
        return self in MOVEMENT_OPS

    @property
    def is_indexing(self) -> bool:
        """Whether this operation performs data-dependent indexed access."""
        return self in INDEXING_OPS

    @property
    def is_reduction(self) -> bool:
        """Whether this operation removes or collapses one or more axes."""
        return self in REDUCTION_OPS


SOURCE_OPS = frozenset({GraphOp.INPUT, GraphOp.CONST, GraphOp.ARANGE})
ELEMENTWISE_OPS = frozenset(
    {
        GraphOp.ADD,
        GraphOp.SUB,
        GraphOp.MUL,
        GraphOp.DIV,
        GraphOp.NEG,
        GraphOp.EXP,
        GraphOp.LOG,
        GraphOp.RSQRT,
        GraphOp.SIN,
        GraphOp.COS,
        GraphOp.CAST,
        GraphOp.MAXIMUM,
        GraphOp.WHERE,
        GraphOp.EQ,
        GraphOp.LT,
        GraphOp.LE,
        GraphOp.GT,
        GraphOp.GE,
    }
)
VIEW_OPS = frozenset({GraphOp.RESHAPE, GraphOp.PERMUTE, GraphOp.EXPAND, GraphOp.SLICE})
MOVEMENT_OPS = VIEW_OPS | {GraphOp.CONCAT}
INDEXING_OPS = frozenset({GraphOp.GATHER})
REDUCTION_OPS = frozenset({GraphOp.SUM, GraphOp.MAX, GraphOp.ARGMAX})


def is_source(op: GraphOp) -> bool:
    """Classify a graph operation as a source."""
    return op.is_source


def is_elementwise(op: GraphOp) -> bool:
    """Classify a graph operation as elementwise."""
    return op.is_elementwise


def is_view(op: GraphOp) -> bool:
    """Classify a graph operation as a pure view movement."""
    return op.is_view


def is_movement(op: GraphOp) -> bool:
    """Classify a graph operation as movement, including concat."""
    return op.is_movement


def is_indexing(op: GraphOp) -> bool:
    """Classify a graph operation as indexed access."""
    return op.is_indexing


def is_reduction(op: GraphOp) -> bool:
    """Classify a graph operation as a reduction."""
    return op.is_reduction
