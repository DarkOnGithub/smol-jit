from __future__ import annotations

from enum import Enum, auto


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
