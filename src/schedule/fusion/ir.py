"""Small, backend-independent range kernel IR.

This module deliberately contains no indexing or lowering policy.  It is the
immutable value language consumed by those later passes, together with the
local checks which make hand-built kernels useful in tests and diagnostics.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from core.tensor.dtypes import normalize_dtype

if TYPE_CHECKING:
    from core.tensor.tensor import TensorNode


class ExprOp(Enum):
    CONST = auto()
    AXIS = auto()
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
    # Boolean minimum is the explicit symbolic conjunction used by guards.
    MINIMUM = auto()
    EQ = auto()
    LT = auto()
    LE = auto()
    GT = auto()
    GE = auto()
    CAST = auto()
    SELECT = auto()
    LOAD = auto()
    REDUCE = auto()
    ARG_REDUCE = auto()
    REF = auto()


class RangeKind(Enum):
    LOOP = auto()
    REDUCE = auto()


class BoundsPolicy(Enum):
    ERROR = auto()
    CLAMP = auto()


class ReduceOp(Enum):
    SUM = auto()
    MAX = auto()


class TieBreak(Enum):
    FIRST = auto()


def _is_expr(value: object) -> bool:
    return isinstance(value, Expr)


@dataclass(frozen=True, slots=True)
class Range:
    id: int
    extent: int
    kind: RangeKind

    def __post_init__(self) -> None:
        if not isinstance(self.id, int) or isinstance(self.id, bool) or self.id < 0:
            raise ValueError(
                f"range id must be a non-negative integer, got {self.id!r}"
            )
        if not isinstance(self.extent, int) or isinstance(self.extent, bool):
            raise TypeError(f"range {self.id} extent must be an integer")
        if self.extent < 0:
            raise ValueError(f"range {self.id} extent must be non-negative")
        if not isinstance(self.kind, RangeKind):
            raise TypeError(f"range {self.id} has invalid kind {self.kind!r}")


@dataclass(frozen=True, slots=True)
class BoundsCheck:
    index: Expr
    extent: int
    policy: BoundsPolicy = BoundsPolicy.ERROR

    def __post_init__(self) -> None:
        if not _is_expr(self.index):
            raise TypeError("bounds check index must be an Expr")
        if not isinstance(self.policy, BoundsPolicy):
            raise TypeError(f"invalid bounds-check policy: {self.policy!r}")
        if (
            not isinstance(self.extent, int)
            or isinstance(self.extent, bool)
            or self.extent < 0
        ):
            raise ValueError("bounds check extent must be a non-negative integer")
        if self.policy is BoundsPolicy.CLAMP and self.extent == 0:
            raise ValueError("CLAMP bounds check extent must be positive")


@dataclass(frozen=True, slots=True)
class Load:
    """Metadata carried by an ``ExprOp.LOAD`` expression."""

    buffer: object
    indices: tuple[Expr, ...]
    predicate: Expr | None = None
    bounds_checks: tuple[BoundsCheck, ...] = ()
    flat_offset: Expr | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "indices", tuple(self.indices))
        object.__setattr__(self, "bounds_checks", tuple(self.bounds_checks))
        if any(not _is_expr(index) for index in self.indices):
            raise TypeError("load indices must be Expr instances")
        if self.predicate is not None and not _is_expr(self.predicate):
            raise TypeError("load predicate must be an Expr or None")
        if any(not isinstance(check, BoundsCheck) for check in self.bounds_checks):
            raise TypeError("load bounds_checks must contain BoundsCheck records")
        if self.flat_offset is not None and not _is_expr(self.flat_offset):
            raise TypeError("load flat_offset must be an Expr or None")


@dataclass(frozen=True, slots=True)
class Reduce:
    op: ReduceOp
    ranges: tuple[Range, ...]
    value: Expr
    identity: Expr

    def __post_init__(self) -> None:
        object.__setattr__(self, "ranges", tuple(self.ranges))
        if not isinstance(self.op, ReduceOp):
            raise TypeError(f"invalid reduction operation: {self.op!r}")
        if any(not isinstance(item, Range) for item in self.ranges):
            raise TypeError("reduction ranges must be Range records")
        if any(item.kind is not RangeKind.REDUCE for item in self.ranges):
            raise ValueError("reduction ranges must have RangeKind.REDUCE")
        if not _is_expr(self.value) or not _is_expr(self.identity):
            raise TypeError("reduction value and identity must be Expr instances")


@dataclass(frozen=True, slots=True)
class ArgReduce:
    """Arg-reduction with a first row-major flattened-index tie break.

    The ordered ``ranges`` define the row-major traversal whose first index is
    retained when values tie.  The expression consequently carries both the
    best value semantics and its intrinsic flattened index for later lowering.
    """

    ranges: tuple[Range, ...]
    value: Expr
    tie_break: TieBreak = TieBreak.FIRST

    def __post_init__(self) -> None:
        object.__setattr__(self, "ranges", tuple(self.ranges))
        if any(not isinstance(item, Range) for item in self.ranges):
            raise TypeError("arg-reduction ranges must be Range records")
        if any(item.kind is not RangeKind.REDUCE for item in self.ranges):
            raise ValueError("arg-reduction ranges must have RangeKind.REDUCE")
        if not _is_expr(self.value):
            raise TypeError("arg-reduction value must be an Expr")
        if not isinstance(self.tie_break, TieBreak):
            raise TypeError(f"invalid arg-reduction tie break: {self.tie_break!r}")


@dataclass(frozen=True, slots=True)
class Expr:
    op: ExprOp
    dtype: np.dtype
    inputs: tuple[Expr, ...] = ()
    arg: object | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.op, ExprOp):
            raise TypeError(f"invalid expression operation: {self.op!r}")
        # np.dtype(None) silently means float64, which would violate the IR's
        # explicit-dtype contract, hence the separate check here.
        if self.dtype is None:
            raise ValueError("expression dtype must be explicit")
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))
        object.__setattr__(self, "inputs", tuple(self.inputs))
        if any(not _is_expr(item) for item in self.inputs):
            raise TypeError("expression inputs must be Expr instances")

    def render(self) -> str:
        return render_expr(self)

    def __str__(self) -> str:
        return self.render()


def _scalar_key(value: object) -> object:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and np.isnan(value):
        return ("nan",)
    if isinstance(value, float) and value == 0.0:
        return 0.0
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def _const_value(value: object, dtype: np.dtype) -> object:
    try:
        array = np.asarray(value, dtype=dtype)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"cannot represent constant in dtype {dtype.name}") from error
    if array.ndim != 0:
        raise ValueError("expression constants must be scalar")
    return array[()].item() if dtype.kind not in {"f", "i", "u", "b"} else array[()]


_BINARY_IMPLS = {
    ExprOp.ADD: np.add,
    ExprOp.SUB: np.subtract,
    ExprOp.MUL: np.multiply,
    ExprOp.DIV: np.divide,
    ExprOp.MOD: np.mod,
    ExprOp.MAXIMUM: np.maximum,
    ExprOp.MINIMUM: np.minimum,
    ExprOp.EQ: np.equal,
    ExprOp.LT: np.less,
    ExprOp.LE: np.less_equal,
    ExprOp.GT: np.greater,
    ExprOp.GE: np.greater_equal,
}
_BINARY = frozenset(_BINARY_IMPLS)
_COMPARISONS = frozenset({ExprOp.EQ, ExprOp.LT, ExprOp.LE, ExprOp.GT, ExprOp.GE})
_UNARY = frozenset(
    {ExprOp.NEG, ExprOp.EXP, ExprOp.LOG, ExprOp.RSQRT, ExprOp.SIN, ExprOp.COS}
)
_ARITY = {
    **dict.fromkeys(_BINARY, 2),
    **dict.fromkeys(_UNARY, 1),
    ExprOp.CAST: 1,
    ExprOp.REF: 1,
}


class ExprFactory:
    """Create immutable, structurally hash-consed expressions."""

    def __init__(self) -> None:
        self._cache: dict[tuple[object, ...], Expr] = {}

    def _make(
        self,
        op: ExprOp,
        dtype: Any,
        inputs: Iterable[Expr] = (),
        arg: object | None = None,
    ) -> Expr:
        if dtype is None:
            raise ValueError("expression dtype must be explicit")
        normalized_dtype = normalize_dtype(dtype)
        normalized_inputs = tuple(inputs)
        key = (op, normalized_dtype.str, normalized_inputs, _arg_key(arg))
        result = self._cache.get(key)
        if result is None:
            result = Expr(op, normalized_dtype, normalized_inputs, arg)
            self._cache[key] = result
        return result

    def constant(self, value: object, dtype: Any | None = None) -> Expr:
        normalized_dtype = normalize_dtype(
            np.asarray(value).dtype if dtype is None else dtype
        )
        normalized = _const_value(value, normalized_dtype)
        return self._make(ExprOp.CONST, normalized_dtype, arg=normalized)

    def axis(self, range_: Range, dtype: Any = np.int64) -> Expr:
        if not isinstance(range_, Range):
            raise TypeError("axis reference requires a Range")
        return self._make(ExprOp.AXIS, dtype, arg=range_)

    def unary(self, op: ExprOp, value: Expr, dtype: Any | None = None) -> Expr:
        if op not in _UNARY:
            raise ValueError(f"unsupported unary expression operation: {op.name}")
        output_dtype = value.dtype if dtype is None else normalize_dtype(dtype)
        return self._make(op, output_dtype, (value,))

    def neg(self, value: Expr, dtype: Any | None = None) -> Expr:
        return self.unary(ExprOp.NEG, value, dtype)

    def exp(self, value: Expr, dtype: Any | None = None) -> Expr:
        return self.unary(ExprOp.EXP, value, dtype)

    def log(self, value: Expr, dtype: Any | None = None) -> Expr:
        return self.unary(ExprOp.LOG, value, dtype)

    def rsqrt(self, value: Expr, dtype: Any | None = None) -> Expr:
        return self.unary(ExprOp.RSQRT, value, dtype)

    def sin(self, value: Expr, dtype: Any | None = None) -> Expr:
        return self.unary(ExprOp.SIN, value, dtype)

    def cos(self, value: Expr, dtype: Any | None = None) -> Expr:
        return self.unary(ExprOp.COS, value, dtype)

    def binary(
        self,
        op: ExprOp,
        left: Expr,
        right: Expr,
        dtype: Any | None = None,
    ) -> Expr:
        if op not in _BINARY:
            raise ValueError(f"unsupported binary expression operation: {op.name}")
        output_dtype = (
            (
                np.dtype(np.bool_)
                if op in _COMPARISONS
                else np.result_type(left.dtype, right.dtype)
            )
            if dtype is None
            else normalize_dtype(dtype)
        )

        # These are deliberately the only non-constant rewrites.  In
        # particular, no associative or commutative rewrite is performed.
        if op is ExprOp.ADD:
            if _is_zero(right):
                return (
                    left
                    if left.dtype == output_dtype
                    else self._make(op, output_dtype, (left, right))
                )
            if _is_zero(left):
                return (
                    right
                    if right.dtype == output_dtype
                    else self._make(op, output_dtype, (left, right))
                )
        if op is ExprOp.MUL:
            if _is_one(right):
                return (
                    left
                    if left.dtype == output_dtype
                    else self._make(op, output_dtype, (left, right))
                )
            if _is_one(left):
                return (
                    right
                    if right.dtype == output_dtype
                    else self._make(op, output_dtype, (left, right))
                )
        if (
            op is ExprOp.MOD
            and _is_one(right)
            and left.dtype.kind in "iu"
            and right.dtype.kind in "iu"
            and output_dtype.kind in "iu"
        ):
            return self.constant(0, output_dtype)

        integer_constants = left.dtype.kind in "iu" and right.dtype.kind in "iu"
        boolean_minimum = (
            op is ExprOp.MINIMUM and left.dtype.kind == right.dtype.kind == "b"
        )
        if (
            left.op is ExprOp.CONST
            and right.op is ExprOp.CONST
            and (integer_constants or boolean_minimum)
        ):
            try:
                with np.errstate(all="raise"):
                    comparison = op in _COMPARISONS
                    operand_dtype = None if comparison else output_dtype
                    a = np.asarray(left.arg, dtype=operand_dtype or left.dtype)[()]
                    b = np.asarray(right.arg, dtype=operand_dtype or right.dtype)[()]
                    return self.constant(_BINARY_IMPLS[op](a, b), output_dtype)
            except (
                FloatingPointError,
                OverflowError,
                ZeroDivisionError,
                ValueError,
                TypeError,
            ):
                pass
        return self._make(op, output_dtype, (left, right))

    def add(self, left: Expr, right: Expr, dtype: Any | None = None) -> Expr:
        return self.binary(ExprOp.ADD, left, right, dtype)

    def sub(self, left: Expr, right: Expr, dtype: Any | None = None) -> Expr:
        return self.binary(ExprOp.SUB, left, right, dtype)

    def mul(self, left: Expr, right: Expr, dtype: Any | None = None) -> Expr:
        return self.binary(ExprOp.MUL, left, right, dtype)

    def div(self, left: Expr, right: Expr, dtype: Any | None = None) -> Expr:
        return self.binary(ExprOp.DIV, left, right, dtype)

    def mod(self, left: Expr, right: Expr, dtype: Any | None = None) -> Expr:
        return self.binary(ExprOp.MOD, left, right, dtype)

    def compare(self, op: ExprOp, left: Expr, right: Expr) -> Expr:
        return self.binary(op, left, right, np.bool_)

    def maximum(self, left: Expr, right: Expr, dtype: Any | None = None) -> Expr:
        return self.binary(ExprOp.MAXIMUM, left, right, dtype)

    def minimum(self, left: Expr, right: Expr, dtype: Any | None = None) -> Expr:
        return self.binary(ExprOp.MINIMUM, left, right, dtype)

    def eq(self, left: Expr, right: Expr) -> Expr:
        return self.compare(ExprOp.EQ, left, right)

    def lt(self, left: Expr, right: Expr) -> Expr:
        return self.compare(ExprOp.LT, left, right)

    def le(self, left: Expr, right: Expr) -> Expr:
        return self.compare(ExprOp.LE, left, right)

    def gt(self, left: Expr, right: Expr) -> Expr:
        return self.compare(ExprOp.GT, left, right)

    def ge(self, left: Expr, right: Expr) -> Expr:
        return self.compare(ExprOp.GE, left, right)

    def cast(self, value: Expr, dtype: Any) -> Expr:
        output_dtype = normalize_dtype(dtype)
        if value.dtype == output_dtype:
            return value
        return self._make(ExprOp.CAST, output_dtype, (value,), output_dtype.str)

    def select(
        self,
        condition: Expr,
        when_true: Expr,
        when_false: Expr,
        dtype: Any | None = None,
    ) -> Expr:
        output_dtype = when_true.dtype if dtype is None else normalize_dtype(dtype)
        if when_true.dtype != output_dtype or when_false.dtype != output_dtype:
            raise ValueError("select branches must have the selected dtype")
        return self._make(
            ExprOp.SELECT, output_dtype, (condition, when_true, when_false)
        )

    def load(
        self,
        buffer: object,
        indices: Iterable[Expr],
        *,
        dtype: Any | None = None,
        predicate: Expr | None = None,
        bounds_checks: Iterable[BoundsCheck] = (),
        flat_offset: Expr | None = None,
    ) -> Expr:
        indices = tuple(indices)
        if dtype is None:
            dtype = getattr(buffer, "dtype", None)
        if dtype is None:
            raise ValueError("load dtype must be explicit")
        checks = tuple(bounds_checks)
        metadata = Load(buffer, indices, predicate, checks, flat_offset)
        inputs = (
            indices
            + (() if predicate is None else (predicate,))
            + tuple(check.index for check in checks)
            + (() if flat_offset is None else (flat_offset,))
        )
        return self._make(ExprOp.LOAD, dtype, inputs, metadata)

    def reduce(
        self,
        op: ReduceOp | str,
        ranges: Iterable[Range],
        value: Expr,
        identity: Expr | object,
        *,
        dtype: Any | None = None,
    ) -> Expr:
        reduction_op = _reduce_op(op)
        ranges = tuple(ranges)
        output_dtype = value.dtype if dtype is None else normalize_dtype(dtype)
        identity_expr = cast(
            Expr,
            identity if _is_expr(identity) else self.constant(identity, output_dtype),
        )
        metadata = Reduce(reduction_op, ranges, value, identity_expr)
        return self._make(ExprOp.REDUCE, output_dtype, (value, identity_expr), metadata)

    def arg_reduce(
        self,
        ranges: Iterable[Range],
        value: Expr,
        *,
        tie_break: TieBreak = TieBreak.FIRST,
        dtype: Any = np.int64,
    ) -> Expr:
        metadata = ArgReduce(tuple(ranges), value, tie_break)
        return self._make(ExprOp.ARG_REDUCE, dtype, (value,), metadata)

    def ref(self, value: Expr, *, dtype: Any | None = None) -> Expr:
        output_dtype = value.dtype if dtype is None else normalize_dtype(dtype)
        return self._make(ExprOp.REF, output_dtype, (value,))


def _predicate_and(
    factory: ExprFactory, left: Expr | None, right: Expr | None
) -> Expr | None:
    if left is None:
        return right
    if right is None:
        return left
    return factory.minimum(left, right, dtype=np.bool_)


def _predicate_not(factory: ExprFactory, value: Expr) -> Expr:
    return factory.eq(value, factory.constant(False, dtype=np.bool_))


def _arg_key(arg: object) -> object:
    if isinstance(arg, np.generic):
        return ("scalar", arg.dtype.str, _scalar_key(arg))
    if isinstance(arg, (str, int, float, bool, type(None))):
        return (type(arg).__name__, _scalar_key(arg))
    return arg


def _is_zero(expr: Expr) -> bool:
    return expr.op is ExprOp.CONST and _scalar_key(expr.arg) == 0


def _is_one(expr: Expr) -> bool:
    return expr.op is ExprOp.CONST and _scalar_key(expr.arg) == 1


def _reduce_op(value: ReduceOp | str) -> ReduceOp:
    if isinstance(value, ReduceOp):
        return value
    try:
        return ReduceOp[str(value).upper()]
    except KeyError as error:
        raise ValueError(f"invalid reduction operation: {value!r}") from error


def _range_text(range_: Range) -> str:
    return f"r{range_.id}:{range_.extent}:{range_.kind.name.lower()}"


def _buffer_text(buffer: object) -> str:
    name = getattr(buffer, "name", None)
    if name is not None:
        return str(name)
    op = getattr(getattr(buffer, "op", None), "name", None)
    shape = getattr(buffer, "shape", None)
    dtype = getattr(buffer, "dtype", None)
    if op is not None:
        return f"{op}{tuple(shape) if shape is not None else ''}:{np.dtype(dtype).name if dtype is not None else '?'}"
    return repr(buffer)


def render_expr(expr: Expr) -> str:
    """Render an expression as deterministic, nested text."""

    def render(value: Expr) -> str:
        dtype = value.dtype.name
        if value.op is ExprOp.CONST:
            return f"const({value.arg!r}:{dtype})"
        if value.op is ExprOp.AXIS:
            return f"axis({_range_text(cast(Range, value.arg))}:{dtype})"
        if value.op is ExprOp.LOAD:
            load = value.arg
            assert isinstance(load, Load)
            coords = ", ".join(render(item) for item in load.indices)
            predicate = (
                ""
                if load.predicate is None
                else f", predicate={render(load.predicate)}"
            )
            checks = (
                ""
                if not load.bounds_checks
                else ", bounds="
                + ",".join(
                    f"{render(check.index)}<{check.extent}:{check.policy.name}"
                    for check in load.bounds_checks
                )
            )
            flat = (
                "" if load.flat_offset is None else f", flat={render(load.flat_offset)}"
            )
            return f"load({_buffer_text(load.buffer)}; [{coords}]{predicate}{checks}{flat}:{dtype})"
        if value.op is ExprOp.REDUCE:
            reduction = value.arg
            assert isinstance(reduction, Reduce)
            ranges = ",".join(_range_text(item) for item in reduction.ranges)
            return f"reduce({reduction.op.name.lower()} [{ranges}] {render(reduction.value)} identity={render(reduction.identity)}:{dtype})"
        if value.op is ExprOp.ARG_REDUCE:
            reduction = value.arg
            assert isinstance(reduction, ArgReduce)
            ranges = ",".join(_range_text(item) for item in reduction.ranges)
            return f"arg_reduce([{ranges}] {render(reduction.value)} tie={reduction.tie_break.name}:{dtype})"
        if value.op is ExprOp.REF:
            return f"ref({render(value.inputs[0])}:{dtype})"
        args = ", ".join(render(item) for item in value.inputs)
        return f"{value.op.name.lower()}({args}:{dtype})"

    return render(expr)


@dataclass(frozen=True, slots=True)
class Store:
    output: TensorNode
    indices: tuple[Expr, ...]
    value: Expr
    flat_offset: Expr | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "indices", tuple(self.indices))


@dataclass(frozen=True, slots=True)
class RangeKernel:
    loop_ranges: tuple[Range, ...]
    inputs: tuple[TensorNode, ...]
    outputs: tuple[TensorNode, ...]
    stores: tuple[Store, ...]
    values: tuple[Expr, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "loop_ranges", tuple(self.loop_ranges))
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "stores", tuple(self.stores))
        object.__setattr__(self, "values", tuple(self.values))

    def validate(self) -> None:
        _validate_kernel(self)

    def render(self) -> str:
        return render_kernel(self)

    def __str__(self) -> str:
        return self.render()


def _canonical_store_offset(store: Store) -> Expr:
    factory = ExprFactory()
    offset = factory.constant(0, np.int64)
    for index, extent in zip(store.indices, store.output.shape, strict=True):
        offset = factory.add(
            factory.mul(offset, factory.constant(extent, np.int64), np.int64),
            factory.cast(index, np.int64),
            np.int64,
        )
    return offset


def _same_identity(value: object, candidates: Iterable[object]) -> bool:
    return any(value is candidate for candidate in candidates)


def _validate_kernel(kernel: RangeKernel) -> None:
    ranges: dict[int, Range] = {}
    for range_ in kernel.loop_ranges:
        if not isinstance(range_, Range):
            raise TypeError("kernel loop_ranges must contain Range records")
        if range_.kind is not RangeKind.LOOP:
            raise ValueError(f"kernel range r{range_.id} is not a loop range")
        if range_.id in ranges:
            raise ValueError(f"duplicate range id {range_.id} in kernel")
        ranges[range_.id] = range_

    expression_ranges: dict[int, Range] = {}
    range_seen: set[int] = set()
    collection_roots = list(kernel.values)
    for store in kernel.stores:
        collection_roots.extend((store.value, *store.indices))
        if store.flat_offset is not None:
            collection_roots.append(store.flat_offset)
    for root in collection_roots:
        if isinstance(root, Expr):
            _collect_reduction_ranges(root, expression_ranges, range_seen)
    for identifier, range_ in expression_ranges.items():
        if identifier in ranges:
            raise ValueError(f"duplicate range id {identifier} in kernel")

    for store in kernel.stores:
        if not _same_identity(store.output, kernel.outputs):
            raise ValueError("store output is not declared in kernel outputs")
        rank = _rank(store.output)
        if rank is not None and len(store.indices) != rank:
            raise ValueError(
                f"store for {_buffer_text(store.output)} has {len(store.indices)} indices; expected rank {rank}"
            )
        if store.flat_offset is not None and store.flat_offset.dtype != np.dtype(np.int64):
            raise ValueError("store flat_offset must have int64 dtype")
        if (
            store.flat_offset is not None
            and store.flat_offset != _canonical_store_offset(store)
        ):
            raise ValueError("store flat_offset must be canonical row-major indexing")
        output_dtype = getattr(store.output, "dtype", None)
        if output_dtype is not None:
            try:
                normalized_output_dtype = normalize_dtype(output_dtype)
            except (TypeError, ValueError) as error:
                raise ValueError("store output has an invalid dtype") from error
            if store.value.dtype != normalized_output_dtype:
                raise ValueError(
                    f"store value dtype {store.value.dtype.name} does not match output dtype "
                    f"{normalized_output_dtype.name}"
                )

    roots = list(kernel.values) + [store.value for store in kernel.stores]
    for store in kernel.stores:
        roots.extend(store.indices)
        if store.flat_offset is not None:
            roots.append(store.flat_offset)
    for root in roots:
        if not isinstance(root, Expr):
            raise TypeError("kernel values and stores must contain Expr records")
        _validate_expr(root, ranges, kernel.inputs, {}, False, set())


def _collect_reduction_ranges(
    expr: Expr,
    ranges: dict[int, Range],
    seen: set[int],
) -> None:
    """Collect reduction scopes before validation so sibling scopes also clash."""
    if id(expr) in seen:
        return
    seen.add(id(expr))
    if expr.op is ExprOp.REDUCE and isinstance(expr.arg, Reduce):
        declared = expr.arg.ranges
        for range_ in declared:
            previous = ranges.get(range_.id)
            if previous is not None:
                raise ValueError(f"duplicate range id {range_.id} in kernel")
            ranges[range_.id] = range_
        for child in (expr.arg.value, expr.arg.identity):
            _collect_reduction_ranges(child, ranges, seen)
        return
    if expr.op is ExprOp.ARG_REDUCE and isinstance(expr.arg, ArgReduce):
        for range_ in expr.arg.ranges:
            previous = ranges.get(range_.id)
            if previous is not None:
                raise ValueError(f"duplicate range id {range_.id} in kernel")
            ranges[range_.id] = range_
        _collect_reduction_ranges(expr.arg.value, ranges, seen)
        return
    if expr.op is ExprOp.LOAD and isinstance(expr.arg, Load):
        children = expr.arg.indices + (
            (expr.arg.predicate,) if expr.arg.predicate is not None else ()
        )
        children += tuple(check.index for check in expr.arg.bounds_checks)
        if expr.arg.flat_offset is not None:
            children += (expr.arg.flat_offset,)
    else:
        children = expr.inputs
    for child in children:
        _collect_reduction_ranges(child, ranges, seen)


def _rank(buffer: object) -> int | None:
    shape = getattr(buffer, "shape", None)
    if shape is not None:
        try:
            return len(shape)
        except TypeError:
            pass
    rank = getattr(buffer, "rank", None)
    return rank if isinstance(rank, int) else None


def _validate_expr(
    expr: Expr,
    scopes: dict[int, Range],
    inputs: tuple[TensorNode, ...],
    reduction_scopes: dict[int, Range],
    lazy_branch: bool,
    seen: set[tuple[int, tuple[int, ...], bool]],
) -> None:
    if not isinstance(expr.dtype, np.dtype):
        raise TypeError("every expression must have an explicit np.dtype")
    key = (id(expr), tuple(sorted(scopes)), lazy_branch)
    if key in seen:
        return
    seen.add(key)
    op = expr.op
    if op is ExprOp.CONST:
        if expr.inputs:
            raise ValueError("constant expression cannot have inputs")
        return
    if op is ExprOp.AXIS:
        if expr.inputs:
            raise ValueError("axis reference cannot have inputs")
        range_ = expr.arg
        if not isinstance(range_, Range) or range_.id not in scopes:
            identifier = getattr(range_, "id", range_)
            raise ValueError(f"axis reference r{identifier} is out of scope")
        if scopes[range_.id] != range_:
            raise ValueError(
                f"axis reference r{range_.id} does not match its scoped range"
            )
        return
    if op is ExprOp.LOAD:
        if not isinstance(expr.arg, Load):
            raise ValueError("load expression is missing Load metadata")
        load = expr.arg
        expected_inputs = load.indices + (
            (load.predicate,) if load.predicate is not None else ()
        )
        expected_inputs += tuple(check.index for check in load.bounds_checks)
        if load.flat_offset is not None:
            expected_inputs += (load.flat_offset,)
        if expr.inputs != expected_inputs:
            raise ValueError("load inputs do not match its metadata")
        if not _same_identity(load.buffer, inputs):
            raise ValueError(
                f"load buffer {_buffer_text(load.buffer)} is not a declared input"
            )
        if load.predicate is not None and load.predicate.dtype != np.dtype(np.bool_):
            raise ValueError("load predicate must have bool dtype")
        if load.flat_offset is not None and load.flat_offset.dtype != np.dtype(np.int64):
            raise ValueError("load flat_offset must have int64 dtype")
        for index in load.indices:
            _validate_expr(index, scopes, inputs, reduction_scopes, lazy_branch, seen)
        for check in load.bounds_checks:
            _validate_expr(
                check.index, scopes, inputs, reduction_scopes, lazy_branch, seen
            )
        if load.predicate is not None:
            _validate_expr(
                load.predicate, scopes, inputs, reduction_scopes, lazy_branch, seen
            )
        if load.flat_offset is not None:
            _validate_expr(
                load.flat_offset, scopes, inputs, reduction_scopes, lazy_branch, seen
            )
        return
    if op is ExprOp.SELECT:
        if len(expr.inputs) != 3:
            raise ValueError("select requires condition and two branches")
        if expr.inputs[0].dtype != np.dtype(np.bool_):
            raise ValueError("select condition must have bool dtype")
        _validate_expr(expr.inputs[0], scopes, inputs, reduction_scopes, False, seen)
        _validate_expr(expr.inputs[1], scopes, inputs, reduction_scopes, True, seen)
        _validate_expr(expr.inputs[2], scopes, inputs, reduction_scopes, True, seen)
        return
    if op in {ExprOp.REDUCE, ExprOp.ARG_REDUCE}:
        metadata = expr.arg
        red_ranges = (
            metadata.ranges if isinstance(metadata, (Reduce, ArgReduce)) else ()
        )
        if not isinstance(metadata, (Reduce, ArgReduce)) or len(red_ranges) == 0:
            raise ValueError("reduction must declare at least one range")
        if op is ExprOp.REDUCE:
            if len(expr.inputs) != 2 or not isinstance(metadata, Reduce):
                raise ValueError("reduce requires value and identity inputs")
            if expr.inputs != (metadata.value, metadata.identity):
                raise ValueError("reduce inputs do not match its metadata")
        elif len(expr.inputs) != 1 or not isinstance(metadata, ArgReduce):
            raise ValueError("arg-reduce requires one value input")
        elif expr.inputs[0] is not metadata.value:
            raise ValueError("arg-reduce input does not match its metadata")
        local = dict(scopes)
        for range_ in red_ranges:
            if range_.id in local:
                raise ValueError(
                    f"duplicate or shadowed reduction range id {range_.id}"
                )
            local[range_.id] = range_
        if isinstance(metadata, Reduce):
            _validate_expr(
                metadata.value, local, inputs, reduction_scopes, lazy_branch, seen
            )
            _validate_expr(
                metadata.identity, scopes, inputs, reduction_scopes, lazy_branch, seen
            )
        else:
            _validate_expr(
                metadata.value, local, inputs, reduction_scopes, lazy_branch, seen
            )
        return
    expected = _ARITY.get(op)
    if expected is not None and len(expr.inputs) != expected:
        raise ValueError(f"{op.name.lower()} expects {expected} inputs")
    for child in expr.inputs:
        _validate_expr(child, scopes, inputs, reduction_scopes, lazy_branch, seen)


def render_kernel(kernel: RangeKernel) -> str:
    """Render a kernel with one definition for each expression object.

    ``render_expr`` intentionally remains a compact, standalone nested
    renderer.  It is useful at call sites where the expression is small, but
    using it for every kernel root duplicates every shared subtree once per
    use.  Kernel diagnostics instead assign references by identity while
    walking the roots in their stable, source order, then print each DAG node
    exactly once.
    """

    def children(value: Expr) -> tuple[Expr, ...]:
        if value.op is ExprOp.LOAD and isinstance(value.arg, Load):
            load = value.arg
            return load.indices + (
                (load.predicate,) if load.predicate is not None else ()
            ) + tuple(check.index for check in load.bounds_checks) + (
                (load.flat_offset,) if load.flat_offset is not None else ()
            )
        if value.op is ExprOp.REDUCE and isinstance(value.arg, Reduce):
            return (value.arg.value, value.arg.identity)
        if value.op is ExprOp.ARG_REDUCE and isinstance(value.arg, ArgReduce):
            return (value.arg.value,)
        return value.inputs

    ordered: list[Expr] = []
    seen: set[int] = set()

    def visit(value: Expr) -> None:
        identity = id(value)
        if identity in seen:
            return
        seen.add(identity)
        for child in children(value):
            visit(child)
        ordered.append(value)

    roots = list(kernel.values)
    for store in kernel.stores:
        roots.extend(store.indices)
        roots.append(store.value)
        if store.flat_offset is not None:
            roots.append(store.flat_offset)
    for root in roots:
        visit(root)

    references = {id(value): f"e{index}" for index, value in enumerate(ordered)}

    def reference(value: Expr) -> str:
        return references[id(value)]

    def definition(value: Expr) -> str:
        dtype = value.dtype.name
        if value.op is ExprOp.CONST:
            return f"const({value.arg!r}:{dtype})"
        if value.op is ExprOp.AXIS:
            return f"axis({_range_text(cast(Range, value.arg))}:{dtype})"
        if value.op is ExprOp.LOAD:
            load = value.arg
            assert isinstance(load, Load)
            coords = ", ".join(reference(item) for item in load.indices)
            predicate = (
                ""
                if load.predicate is None
                else f", predicate={reference(load.predicate)}"
            )
            checks = (
                ""
                if not load.bounds_checks
                else ", bounds="
                + ",".join(
                    f"{reference(check.index)}<{check.extent}:{check.policy.name}"
                    for check in load.bounds_checks
                )
            )
            flat = (
                ""
                if load.flat_offset is None
                else f", flat={reference(load.flat_offset)}"
            )
            return f"load({_buffer_text(load.buffer)}; [{coords}]{predicate}{checks}{flat}:{dtype})"
        if value.op is ExprOp.REDUCE:
            reduction = value.arg
            assert isinstance(reduction, Reduce)
            ranges = ",".join(_range_text(item) for item in reduction.ranges)
            identity = reference(reduction.identity)
            return f"reduce({reduction.op.name.lower()} [{ranges}] {reference(reduction.value)} identity={identity}:{dtype})"
        if value.op is ExprOp.ARG_REDUCE:
            reduction = value.arg
            assert isinstance(reduction, ArgReduce)
            ranges = ",".join(_range_text(item) for item in reduction.ranges)
            return f"arg_reduce([{ranges}] {reference(reduction.value)} tie={reduction.tie_break.name}:{dtype})"
        if value.op is ExprOp.REF:
            return f"ref({reference(value.inputs[0])}:{dtype})"
        args = ", ".join(reference(item) for item in value.inputs)
        return f"{value.op.name.lower()}({args}:{dtype})"

    ranges = ", ".join(_range_text(item) for item in kernel.loop_ranges)
    inputs = ", ".join(_buffer_text(item) for item in kernel.inputs)
    outputs = ", ".join(_buffer_text(item) for item in kernel.outputs)
    lines = [f"kernel loops=[{ranges}] inputs=[{inputs}] outputs=[{outputs}]"]
    lines.extend(f"  {reference(value)} = {definition(value)}" for value in ordered)
    for index, value in enumerate(kernel.values):
        lines.append(f"  value{index} = {reference(value)}")
    for store in kernel.stores:
        indices = ", ".join(reference(item) for item in store.indices)
        flat = (
            ""
            if store.flat_offset is None
            else f" flat={reference(store.flat_offset)}"
        )
        lines.append(
            f"  store {_buffer_text(store.output)}[{indices}]{flat} = {reference(store.value)}"
        )
    return "\n".join(lines)


# A convenient process-local default factory is useful for small hand-built
# kernels, while callers constructing independent DAGs can instantiate their
# own ExprFactory.
default_factory = ExprFactory()


__all__ = [
    "ArgReduce",
    "BoundsCheck",
    "BoundsPolicy",
    "Expr",
    "ExprFactory",
    "ExprOp",
    "Load",
    "Range",
    "RangeKernel",
    "RangeKind",
    "Reduce",
    "ReduceOp",
    "Store",
    "TieBreak",
    "render_expr",
    "render_kernel",
]
