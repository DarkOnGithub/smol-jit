"""Backend-neutral closed Linear Kernel IR schema."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Final, cast

import numpy as np

ValueId = int
AccumulatorId = int
ScalarLiteral = int | float | bool


def _int(value: object, name: str, *, non_negative: bool = False) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if non_negative and value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _tuple_int(value: object, name: str) -> tuple[int, ...]:
    try:
        items = value if isinstance(value, tuple) else tuple(cast(Any, value))
    except TypeError as error:
        raise TypeError(f"{name} must be a tuple of integers") from error
    return tuple(_int(item, name) for item in items)


def _dtype(value: object, name: str) -> np.dtype:
    if value is None:
        raise TypeError(f"{name} must be an explicit numpy dtype")
    try:
        result = np.dtype(cast(Any, value))
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be an explicit numpy dtype") from error
    return result


def _shape(value: object, name: str, *, nonempty: bool = False) -> tuple[int, ...]:
    result = _tuple_int(value, name)
    if nonempty and not result:
        raise ValueError(f"{name} must be nonempty")
    if any(item <= 0 for item in result):
        raise ValueError(f"{name} dimensions must be positive")
    return result


@dataclass(frozen=True, slots=True)
class ValueType:
    dtype: np.dtype
    shape: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        dtype = _dtype(self.dtype, "value dtype")
        if dtype.kind not in {"b", "i", "u", "f"}:
            raise ValueError("value dtype must be boolean, integer, or floating point")
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "shape", _shape(self.shape, "value shape"))


class LinearOp(Enum):
    LOOP_BEGIN = auto()
    LOOP_END = auto()
    PROGRAM_ID = auto()
    IOTA = auto()
    CONST = auto()
    BROADCAST = auto()
    ALU = auto()
    CAST = auto()
    COMPARE = auto()
    SELECT = auto()
    LOAD = auto()
    STORE = auto()
    ASSERT = auto()
    REDUCE_INIT = auto()
    REDUCE_UPDATE = auto()
    REDUCE_FINAL = auto()
    ARG_REDUCE_INIT = auto()
    ARG_REDUCE_UPDATE = auto()
    ARG_REDUCE_FINAL = auto()
    REDUCE_AXIS = auto()
    ARG_REDUCE_AXIS = auto()


class ALUOp(Enum):
    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    MOD = auto()
    NEG = auto()
    EXP = auto()
    LOG = auto()
    RSQRT = auto()
    SIN = auto()
    COS = auto()
    MAXIMUM = auto()
    MINIMUM = auto()


class CompareOp(Enum):
    EQ = auto()
    LT = auto()
    LE = auto()
    GT = auto()
    GE = auto()


class ReduceOp(Enum):
    SUM = auto()
    MAX = auto()


class TieBreak(Enum):
    FIRST = auto()


class BoundsPolicy(Enum):
    ERROR = auto()
    CLAMP = auto()
    IGNORE = auto()


class IntegerOverflowPolicy(Enum):
    WRAP = auto()


class FloatingPointPolicy(Enum):
    STRICT_IEEE = auto()
    INFERENCE_FAST = auto()


@dataclass(frozen=True, slots=True)
class LinearSemantics:
    integer_overflow: IntegerOverflowPolicy = IntegerOverflowPolicy.WRAP
    floating_point: FloatingPointPolicy = FloatingPointPolicy.STRICT_IEEE

    def __post_init__(self) -> None:
        if type(self.integer_overflow) is not IntegerOverflowPolicy:
            raise TypeError("integer_overflow must be an IntegerOverflowPolicy")
        if type(self.floating_point) is not FloatingPointPolicy:
            raise TypeError("floating_point must be a FloatingPointPolicy")


class LinearAttrs:
    """Closed marker base for the attributes of one instruction."""

    __slots__ = ()


@dataclass(frozen=True, slots=True)
class NoAttrs(LinearAttrs):
    pass


@dataclass(frozen=True, slots=True)
class LoopBeginAttrs(LinearAttrs):
    axis_id: int
    start: int
    stop: int
    step: int


@dataclass(frozen=True, slots=True)
class ProgramIdAttrs(LinearAttrs):
    dimension: int


@dataclass(frozen=True, slots=True)
class IotaAttrs(LinearAttrs):
    start: int
    stop: int
    step: int = 1


@dataclass(frozen=True, slots=True)
class BroadcastAttrs(LinearAttrs):
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", _shape(self.shape, "broadcast shape"))


@dataclass(frozen=True, slots=True)
class ConstAttrs(LinearAttrs):
    value: ScalarLiteral


@dataclass(frozen=True, slots=True)
class ALUAttrs(LinearAttrs):
    op: ALUOp


@dataclass(frozen=True, slots=True)
class CastAttrs(LinearAttrs):
    dtype: np.dtype

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", _dtype(self.dtype, "cast dtype"))


@dataclass(frozen=True, slots=True)
class CompareAttrs(LinearAttrs):
    op: CompareOp


@dataclass(frozen=True, slots=True)
class LoadAttrs(LinearAttrs):
    buffer_id: int
    bounds: BoundsPolicy
    has_mask: bool = False
    has_other: bool = False


@dataclass(frozen=True, slots=True)
class StoreAttrs(LinearAttrs):
    buffer_id: int
    bounds: BoundsPolicy
    has_mask: bool = False


@dataclass(frozen=True, slots=True)
class ReduceInitAttrs(LinearAttrs):
    op: ReduceOp
    value_type: ValueType
    identity: ScalarLiteral
    axis_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "axis_ids", _tuple_int(self.axis_ids, "reduction axis_ids"))


@dataclass(frozen=True, slots=True)
class ArgReduceInitAttrs(LinearAttrs):
    value_type: ValueType
    value_identity: ScalarLiteral
    index_type: ValueType
    index_identity: int
    tie_break: TieBreak
    axis_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "axis_ids", _tuple_int(self.axis_ids, "arg-reduction axis_ids"))


@dataclass(frozen=True, slots=True)
class ReduceAxisAttrs(LinearAttrs):
    op: ReduceOp
    axis: int
    identity: ScalarLiteral


@dataclass(frozen=True, slots=True)
class ArgReduceAxisAttrs(LinearAttrs):
    axis: int
    tie_break: TieBreak


@dataclass(frozen=True, slots=True)
class Result:
    id: ValueId
    type: ValueType


@dataclass(frozen=True, slots=True)
class LinearInstr:
    id: int
    op: LinearOp
    result: Result | None
    operands: tuple[ValueId, ...]
    attrs: LinearAttrs
    accumulator: AccumulatorId | None = None

    def __post_init__(self) -> None:
        _int(self.id, "instruction id", non_negative=True)
        if type(self.op) is not LinearOp:
            raise TypeError("instruction op must be a LinearOp")
        if not isinstance(self.attrs, LinearAttrs):
            raise TypeError("instruction attrs must be a LinearAttrs record")
        object.__setattr__(self, "operands", _tuple_int(self.operands, "instruction operands"))


@dataclass(frozen=True, slots=True)
class LinearKernelIR:
    input_buffer_ids: tuple[int, ...]
    output_buffer_ids: tuple[int, ...]
    program_rank: int
    instructions: tuple[LinearInstr, ...]
    semantics: LinearSemantics

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_buffer_ids", _tuple_int(self.input_buffer_ids, "input buffer IDs"))
        object.__setattr__(self, "output_buffer_ids", _tuple_int(self.output_buffer_ids, "output buffer IDs"))
        _int(self.program_rank, "program_rank", non_negative=True)
        object.__setattr__(self, "instructions", tuple(self.instructions))
        if type(self.semantics) is not LinearSemantics:
            raise TypeError("semantics must be a LinearSemantics record")

    def validate(self) -> None:
        from .validate import validate_linear_kernel

        validate_linear_kernel(self)

    def render(self) -> str:
        from .render import render_linear_kernel

        return render_linear_kernel(self)

    def __str__(self) -> str:
        return self.render()


@dataclass(frozen=True, slots=True)
class ALUSemanticRule:
    """The target-independent semantic entry for one ALU operation."""

    arity: int
    accepted_kinds: tuple[str, ...]
    result_kind: str
    domain_behavior: str
    overflow_policy: str
    floating_point_policy: str
    lane_wise: bool = True


_INTEGER_FLOAT = ("integer", "floating")
ALU_RULES: Final[dict[ALUOp, ALUSemanticRule]] = {
    ALUOp.ADD: ALUSemanticRule(2, _INTEGER_FLOAT, "same", "defined arithmetic", "WRAP for integers", "STRICT_IEEE/INFERENCE_FAST"),
    ALUOp.SUB: ALUSemanticRule(2, _INTEGER_FLOAT, "same", "defined arithmetic", "WRAP for integers", "STRICT_IEEE/INFERENCE_FAST"),
    ALUOp.MUL: ALUSemanticRule(2, _INTEGER_FLOAT, "same", "defined arithmetic", "WRAP for integers", "STRICT_IEEE/INFERENCE_FAST"),
    ALUOp.DIV: ALUSemanticRule(2, _INTEGER_FLOAT, "same", "integer floor; IEEE floating", "WRAP for MIN_INT/-1", "STRICT_IEEE/INFERENCE_FAST"),
    ALUOp.MOD: ALUSemanticRule(2, _INTEGER_FLOAT, "same", "floor remainder; zero float divisor is NaN", "WRAP for integers", "STRICT_IEEE/INFERENCE_FAST"),
    ALUOp.NEG: ALUSemanticRule(1, _INTEGER_FLOAT, "same", "signed negation", "WRAP for integers", "STRICT_IEEE/INFERENCE_FAST"),
    ALUOp.EXP: ALUSemanticRule(1, ("floating",), "same", "IEEE domain/infinity behavior", "not applicable", "reference/1-ULP or native fast"),
    ALUOp.LOG: ALUSemanticRule(1, ("floating",), "same", "positive domain; zero=-inf; negative=NaN", "not applicable", "reference/1-ULP or native fast"),
    ALUOp.RSQRT: ALUSemanticRule(1, ("floating",), "same", "1/sqrt with selected domain policy", "not applicable", "reference/1-ULP or native fast"),
    ALUOp.SIN: ALUSemanticRule(1, ("floating",), "same", "infinity=NaN", "not applicable", "reference/1-ULP or native fast"),
    ALUOp.COS: ALUSemanticRule(1, ("floating",), "same", "infinity=NaN", "not applicable", "reference/1-ULP or native fast"),
    ALUOp.MAXIMUM: ALUSemanticRule(2, ("boolean", "integer", "floating"), "same", "ordered; NaN propagates; second wins equality", "WRAP for integer inputs", "STRICT_IEEE/INFERENCE_FAST"),
    ALUOp.MINIMUM: ALUSemanticRule(2, ("boolean", "integer", "floating"), "same", "ordered; NaN propagates; second wins equality", "WRAP for integer inputs", "STRICT_IEEE/INFERENCE_FAST"),
}
# A descriptive alias makes the table easy to discover without creating a
# second mutable source of truth.
ALU_SEMANTIC_RULES = ALU_RULES


OP_ATTRS: Final[dict[LinearOp, type[LinearAttrs]]] = {
    LinearOp.LOOP_BEGIN: LoopBeginAttrs,
    LinearOp.LOOP_END: NoAttrs,
    LinearOp.PROGRAM_ID: ProgramIdAttrs,
    LinearOp.IOTA: IotaAttrs,
    LinearOp.CONST: ConstAttrs,
    LinearOp.BROADCAST: BroadcastAttrs,
    LinearOp.ALU: ALUAttrs,
    LinearOp.CAST: CastAttrs,
    LinearOp.COMPARE: CompareAttrs,
    LinearOp.SELECT: NoAttrs,
    LinearOp.LOAD: LoadAttrs,
    LinearOp.STORE: StoreAttrs,
    LinearOp.ASSERT: NoAttrs,
    LinearOp.REDUCE_INIT: ReduceInitAttrs,
    LinearOp.REDUCE_UPDATE: NoAttrs,
    LinearOp.REDUCE_FINAL: NoAttrs,
    LinearOp.ARG_REDUCE_INIT: ArgReduceInitAttrs,
    LinearOp.ARG_REDUCE_UPDATE: NoAttrs,
    LinearOp.ARG_REDUCE_FINAL: NoAttrs,
    LinearOp.REDUCE_AXIS: ReduceAxisAttrs,
    LinearOp.ARG_REDUCE_AXIS: ArgReduceAxisAttrs,
}



ALURule = ALUSemanticRule
