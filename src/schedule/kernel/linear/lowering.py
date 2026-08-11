"""Lower Scheduled Kernel IR and fusion expressions to Linear IR."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import numpy as np

from core.tensor.dtypes import is_float_dtype

from ...fusion.ir import ArgReduce as SourceArgReduce
from ...fusion.ir import BoundsPolicy as SourceBoundsPolicy
from ...fusion.ir import Expr as SourceExpr
from ...fusion.ir import ExprOp
from ...fusion.ir import Load as SourceLoad
from ...fusion.ir import Range as SourceRange
from ...fusion.ir import RangeKind as SourceRangeKind
from ...fusion.ir import Reduce as SourceReduce
from ...fusion.ir import Store as SourceStore
from ..scheduled import (
    AxisBinding,
    Block,
    ComputeReduction,
    For,
    ScheduledKernelIR,
    WriteStore,
)
from .schema import (
    ALUAttrs,
    ALUOp,
    ArgReduceAxisAttrs,
    ArgReduceInitAttrs,
    BoundsPolicy,
    BroadcastAttrs,
    CastAttrs,
    CompareAttrs,
    CompareOp,
    ConstAttrs,
    IotaAttrs,
    LinearAttrs,
    LinearInstr,
    LinearKernelIR,
    LinearMemoryProof,
    LinearOp,
    LoadAttrs,
    LoopBeginAttrs,
    MemoryProofKind,
    NoAttrs,
    ProgramIdAttrs,
    ReduceAxisAttrs,
    ReduceInitAttrs,
    ReduceOp,
    Result,
    ScalarLiteral,
    StoreAttrs,
    TieBreak,
    ValueType,
)

_SOURCE_ALU: dict[ExprOp, ALUOp] = {
    ExprOp.ADD: ALUOp.ADD,
    ExprOp.SUB: ALUOp.SUB,
    ExprOp.MUL: ALUOp.MUL,
    ExprOp.DIV: ALUOp.DIV,
    ExprOp.MOD: ALUOp.MOD,
    ExprOp.NEG: ALUOp.NEG,
    ExprOp.EXP: ALUOp.EXP,
    ExprOp.LOG: ALUOp.LOG,
    ExprOp.RSQRT: ALUOp.RSQRT,
    ExprOp.SIN: ALUOp.SIN,
    ExprOp.COS: ALUOp.COS,
    ExprOp.MAXIMUM: ALUOp.MAXIMUM,
    ExprOp.MINIMUM: ALUOp.MINIMUM,
}
_SOURCE_COMPARE: dict[ExprOp, CompareOp] = {
    ExprOp.EQ: CompareOp.EQ,
    ExprOp.LT: CompareOp.LT,
    ExprOp.LE: CompareOp.LE,
    ExprOp.GT: CompareOp.GT,
    ExprOp.GE: CompareOp.GE,
}


def _buffer_extent(buffer: object) -> int:
    """Return the exact flat element count carried by a scheduled buffer."""
    shape = tuple(getattr(buffer, "shape", ()))
    if any(type(dim) is not int or dim < 0 for dim in shape):
        raise ValueError("linearization requires a non-negative scheduled buffer shape")
    return math.prod(shape) if shape else 1


@dataclass(slots=True)
class _ReductionWork:
    expression: SourceExpr
    accumulator: int
    axis_ids: tuple[int, ...]
    finalized: bool = False


@dataclass(slots=True)
class _LinearLoopFrame:
    axis_id: int
    value_id: int
    attrs: LoopBeginAttrs
    instance_id: int


class _Linearizer:
    """Dependency-first lowering state for one validated scheduled kernel."""

    def __init__(self, scheduled: ScheduledKernelIR) -> None:
        scheduled.validate()
        self.scheduled = scheduled
        self.source = scheduled.source
        self.axis_by_id = {axis.id: axis for axis in scheduled.axes}
        self.binding_by_range = {
            binding.range_id: binding for binding in scheduled.bindings
        }
        self.instructions: list[LinearInstr] = []
        self.memory_proofs: list[LinearMemoryProof] = []
        self.next_instruction_id = 0
        self.next_value_id = 0
        self.next_accumulator_id = 0
        self.value_types: dict[int, ValueType] = {}
        self.constant_values: dict[int, ScalarLiteral] = {}
        self.broadcast_values: dict[int, ScalarLiteral] = {}
        self.constant_cache: dict[tuple[str, ScalarLiteral, tuple[int, ...]], int] = {}
        self.broadcast_cache: dict[tuple[int, tuple[int, ...], tuple[int, ...]], int] = {}
        # Pure values may be shared with a nested scope, but never with a
        # sibling/reopened loop instance.  The scope prefix in each key makes
        # that distinction explicit instead of treating value IDs as global
        # CSE handles.
        self.pure_cache: dict[
            tuple[tuple[int, ...], LinearOp, ValueType, tuple[int, ...], LinearAttrs],
            int,
        ] = {}
        self.modulo_divisors: dict[int, int] = {}
        self.memo: dict[tuple[object, ...], int] = {}
        self.axis_values: dict[int, int] = {}
        self.axis_masks: dict[tuple[int, tuple[int, ...]], int] = {}
        self.loop_frames: list[_LinearLoopFrame] = []
        self.next_loop_instance_id = 0
        # Reduction results are lexical values, rather than global CSE values.
        # A result may be used in a deeper scope while its defining scope is
        # still open, but it must not be reused after that scope has closed.
        self.reduction_values: dict[tuple[object, ...], int] = {}
        self.reductions: list[_ReductionWork] = []
        self.reduction_statements: dict[int, ComputeReduction] = {}
        self.expanded_reductions: set[int] = set()
        self.skipped_axes: set[int] = set()
        self.expr_uids: dict[int, int] = {}
        self._assign_expr_uids()

    def _assign_expr_uids(self) -> None:
        seen: set[int] = set()

        def visit(expression: SourceExpr) -> None:
            identity = id(expression)
            if identity in seen:
                return
            seen.add(identity)
            for child in expression.inputs:
                visit(child)
            self.expr_uids[identity] = len(self.expr_uids)

        for expression in self.source.values:
            visit(expression)
        for store in self.source.stores:
            visit(store.value)
            for index in store.indices:
                visit(index)
            if store.flat_offset is not None:
                visit(store.flat_offset)
        for statement in self._scheduled_statements(self.scheduled.body):
            if isinstance(statement, ComputeReduction):
                visit(statement.expression)
                identity = id(statement.expression)
                if identity in self.reduction_statements:
                    raise ValueError("scheduled reduction expression appears more than once")
                self.reduction_statements[identity] = statement

    def _scheduled_statements(self, block: Block) -> tuple[object, ...]:
        result: list[object] = []
        for statement in block.statements:
            result.append(statement)
            if isinstance(statement, For):
                result.extend(self._scheduled_statements(statement.body))
        return tuple(result)

    def _emit(
        self,
        op: LinearOp,
        result_type: ValueType | None,
        operands: tuple[int, ...],
        attrs: LinearAttrs,
        accumulator: int | None = None,
    ) -> int | None:
        result: Result | None = None
        result_id: int | None = None
        if result_type is not None:
            result_id = self.next_value_id
            self.next_value_id += 1
            result = Result(result_id, result_type)
            self.value_types[result_id] = result_type
        self.instructions.append(
            LinearInstr(
                self.next_instruction_id,
                op,
                result,
                operands,
                attrs,
                accumulator,
            )
        )
        self.next_instruction_id += 1
        return result_id

    def _scalar_literal(self, expression: SourceExpr) -> ScalarLiteral:
        if expression.op is not ExprOp.CONST or expression.inputs:
            raise ValueError("linearization requires reduction identities to be scalar constants")
        value = expression.arg
        if isinstance(value, np.generic):
            value = cast(ScalarLiteral, value.item())
        if type(value) not in {bool, int, float}:
            raise ValueError("linearization found a non-scalar reduction identity")
        return cast(ScalarLiteral, value)

    def _constant(self, value: ScalarLiteral, dtype: np.dtype) -> int:
        if isinstance(value, np.generic):
            value = cast(ScalarLiteral, value.item())
        dtype = np.dtype(dtype)
        scope = tuple(frame.instance_id for frame in self.loop_frames)
        key_base = (dtype.str, value)
        for length in range(len(scope), -1, -1):
            cached = self.constant_cache.get((*key_base, scope[:length]))
            if cached is not None:
                return cached
        result = self._emit(
            LinearOp.CONST,
            ValueType(dtype),
            (),
            ConstAttrs(value),
        )
        assert result is not None
        self.constant_cache[(*key_base, scope)] = result
        self.constant_values[result] = value
        return result

    def _scope(self) -> tuple[int, ...]:
        return tuple(frame.instance_id for frame in self.loop_frames)

    def _pure(
        self,
        op: LinearOp,
        result_type: ValueType,
        operands: tuple[int, ...],
        attrs: LinearAttrs,
    ) -> int:
        """Emit or reuse a pure instruction in a valid lexical scope.

        Looking through open-scope prefixes is safe for SSA: a definition made
        by an ancestor is visible in all of its descendants.  Conversely, a
        closed or sibling loop instance is not a prefix of the current scope,
        so reopened reductions cannot accidentally reuse its values.
        """
        scope = self._scope()
        for length in range(len(scope), -1, -1):
            cached = self.pure_cache.get(
                (scope[:length], op, result_type, operands, attrs)
            )
            if cached is not None:
                return cached
        result = self._emit(op, result_type, operands, attrs)
        assert result is not None
        self.pure_cache[(scope, op, result_type, operands, attrs)] = result
        return result

    def _zero(self, dtype: np.dtype, shape: tuple[int, ...] = ()) -> int:
        value: ScalarLiteral = False if np.dtype(dtype).kind == "b" else 0
        scalar = self._constant(value, dtype)
        return self._broadcast(scalar, shape) if shape else scalar

    def _broadcast(self, value_id: int, shape: tuple[int, ...]) -> int:
        value_type = self.value_types[value_id]
        if value_type.shape == shape:
            return value_id
        if value_type.shape or not shape:
            raise ValueError("linearization requires an explicit scalar-to-lane broadcast")
        key = (value_id, shape, tuple(frame.instance_id for frame in self.loop_frames))
        cached = self.broadcast_cache.get(key)
        if cached is not None:
            return cached
        result = self._pure(
            LinearOp.BROADCAST,
            ValueType(value_type.dtype, shape),
            (value_id,),
            BroadcastAttrs(shape),
        )
        assert result is not None
        self.broadcast_cache[key] = result
        literal = self.constant_values.get(value_id)
        if literal is None:
            literal = self.broadcast_values.get(value_id)
        if literal is not None:
            self.broadcast_values[result] = literal
        return result

    def _cast(self, value_id: int, dtype: np.dtype) -> int:
        value_type = self.value_types[value_id]
        dtype = np.dtype(dtype)
        if value_type.dtype == dtype:
            return value_id
        result = self._pure(
            LinearOp.CAST,
            ValueType(dtype, value_type.shape),
            (value_id,),
            CastAttrs(dtype),
        )
        assert result is not None
        return result

    def _align(
        self,
        left: int,
        right: int,
        dtype: np.dtype,
    ) -> tuple[int, int, tuple[int, ...]]:
        left = self._cast(left, dtype)
        right = self._cast(right, dtype)
        left_shape = self.value_types[left].shape
        right_shape = self.value_types[right].shape
        if left_shape == right_shape:
            return left, right, left_shape
        if not left_shape:
            return self._broadcast(left, right_shape), right, right_shape
        if not right_shape:
            return left, self._broadcast(right, left_shape), left_shape
        raise ValueError("linearization found incompatible non-scalar lane shapes")

    def _alu(self, op: ALUOp, left: int, right: int, dtype: np.dtype) -> int:
        left_literal = self.constant_values.get(left, self.broadcast_values.get(left))
        right_literal = self.constant_values.get(right, self.broadcast_values.get(right))
        left, right, shape = self._align(left, right, dtype)
        dtype = np.dtype(dtype)
        if dtype.kind in "iu":
            if op is ALUOp.ADD:
                if right_literal == 0:
                    return left
                if left_literal == 0:
                    return right
            elif op is ALUOp.MUL:
                if right_literal == 0 or left_literal == 0:
                    return self._zero(dtype, shape)
                if right_literal == 1:
                    return left
                if left_literal == 1:
                    return right

        # For a positive divisor, modulo is idempotent.  Keep this narrowly
        # typed and constant-driven; no algebraic assumptions are made for
        # floating point or a potentially invalid divisor.
        divisor = right_literal if op is ALUOp.MOD else None
        if (
            divisor is not None
            and dtype.kind in "iu"
            and isinstance(divisor, (int, np.integer))
            and int(divisor) > 0
            and self.modulo_divisors.get(left) == int(divisor)
        ):
            return left

        result = self._pure(
            LinearOp.ALU,
            ValueType(dtype, shape),
            (left, right),
            ALUAttrs(op),
        )
        if (
            divisor is not None
            and dtype.kind in "iu"
            and isinstance(divisor, (int, np.integer))
            and int(divisor) > 0
        ):
            self.modulo_divisors[result] = int(divisor)
        return result

    def _compare(self, op: CompareOp, left: int, right: int) -> int:
        dtype = self.value_types[left].dtype
        left, right, shape = self._align(left, right, dtype)
        result = self._pure(
            LinearOp.COMPARE,
            ValueType(np.dtype(np.bool_), shape),
            (left, right),
            CompareAttrs(op),
        )
        assert result is not None
        return result

    def _and(self, left: int | None, right: int | None) -> int | None:
        if left is None:
            return right
        if right is None:
            return left
        left, right, _ = self._align(left, right, np.dtype(np.bool_))
        return self._alu(ALUOp.MINIMUM, left, right, np.dtype(np.bool_))

    def _or(self, left: int, right: int) -> int:
        left, right, _ = self._align(left, right, np.dtype(np.bool_))
        return self._alu(ALUOp.MAXIMUM, left, right, np.dtype(np.bool_))

    def _not(self, value_id: int) -> int:
        value_type = self.value_types[value_id]
        false = self._zero(np.dtype(np.bool_), value_type.shape)
        return self._compare(CompareOp.EQ, value_id, false)

    def _select(
        self, condition: int, true_value: int, false_value: int, dtype: np.dtype
    ) -> int:
        true_value, false_value, shape = self._align(true_value, false_value, dtype)
        condition_type = self.value_types[condition]
        # A lane predicate may select between two scalar values.  Keep the
        # shape closure explicit in Linear IR: both branches become the one
        # supported lane shape before SELECT, rather than teaching the schema
        # or a renderer an implicit broadcast rule.
        if condition_type.shape and not shape:
            if len(condition_type.shape) != 1:
                raise ValueError("SELECT condition shape cannot be represented linearly")
            true_value = self._broadcast(true_value, condition_type.shape)
            false_value = self._broadcast(false_value, condition_type.shape)
            shape = condition_type.shape
        if condition_type.shape not in {(), shape}:
            raise ValueError("SELECT condition shape cannot be represented linearly")
        result = self._pure(
            LinearOp.SELECT,
            ValueType(dtype, shape),
            (condition, true_value, false_value),
            NoAttrs(),
        )
        assert result is not None
        return result

    def _open_scope_key(self, active: int | None) -> tuple[object, ...]:
        return (
            tuple(frame.instance_id for frame in self.loop_frames),
            active,
        )

    def _reduction_scope_key(
        self, expression: SourceExpr, active: int | None
    ) -> tuple[object, ...]:
        return (id(expression),) + self._open_scope_key(active)

    def _lookup_reduction(self, expression: SourceExpr, active: int | None) -> int | None:
        """Find a result defined in the current lexical scope or an ancestor."""
        scope = tuple(frame.instance_id for frame in self.loop_frames)
        # A predicate is part of the lexical definition.  In particular, do
        # not move a reduction computed in one SELECT arm into the other arm.
        for length in range(len(scope), -1, -1):
            key = (id(expression), scope[:length], active)
            result = self.reduction_values.get(key)
            if result is not None:
                return result
        return None

    def _reduction_is_available(self, statement: ComputeReduction) -> bool:
        """Whether the reduction update can be formed in the current scope.

        Reduction ranges are opened by ``_expand_reduction`` itself.  Every
        other axis referenced by the update must already have an open physical
        coordinate; otherwise this reduction is a lexical child of the
        reduction which owns that coordinate and must be expanded there.
        """
        metadata = statement.expression.arg
        if not isinstance(metadata, (SourceReduce, SourceArgReduce)):
            raise TypeError("scheduled reduction has invalid source metadata")
        own_axes = set(statement.axis_ids)
        ranges: set[int] = set()

        def visit(expression: SourceExpr, hidden: set[int]) -> None:
            if expression.op is ExprOp.AXIS and isinstance(expression.arg, SourceRange):
                if expression.arg.id not in hidden:
                    ranges.add(expression.arg.id)
                return
            if expression.op in {ExprOp.REDUCE, ExprOp.ARG_REDUCE}:
                nested = expression.arg
                if isinstance(nested, (SourceReduce, SourceArgReduce)):
                    hidden = hidden | {range_.id for range_ in nested.ranges}
            for child in expression.inputs:
                visit(child, hidden)

        visit(metadata.value, set())
        for range_id in ranges:
            binding = self.binding_by_range.get(range_id)
            if binding is None:
                raise ValueError(f"linearization has no binding for range r{range_id}")
            if any(
                axis_id not in own_axes and axis_id not in self.axis_values
                for axis_id in binding.axis_ids
            ):
                return False
        return True

    def _lower_axis(self, range_: SourceRange) -> int:
        binding = self.binding_by_range.get(range_.id)
        if binding is None:
            raise ValueError(f"linearization has no binding for range r{range_.id}")
        terms: list[int] = []
        if binding.offset:
            terms.append(self._constant(binding.offset, np.dtype(np.int64)))
        for axis_id, stride in zip(binding.axis_ids, binding.strides):
            coordinate = self.axis_values.get(axis_id)
            if coordinate is None:
                raise ValueError(
                    f"axis r{range_.id} requires unavailable physical axis s{axis_id}"
                )
            coordinate = self._cast(coordinate, np.dtype(np.int64))
            if stride == 1:
                terms.append(coordinate)
            elif stride:
                scale = self._constant(stride, np.dtype(np.int64))
                terms.append(self._alu(ALUOp.MUL, coordinate, scale, np.dtype(np.int64)))
        if not terms:
            return self._constant(0, np.dtype(np.int64))
        result = terms[0]
        for term in terms[1:]:
            result = self._alu(ALUOp.ADD, result, term, np.dtype(np.int64))
        return result

    def _lower_expr(self, expression: SourceExpr, active: int | None = None) -> int:
        if expression.op in {ExprOp.REDUCE, ExprOp.ARG_REDUCE}:
            reduction_value = self._lookup_reduction(expression, active)
            if reduction_value is None:
                statement = self.reduction_statements.get(id(expression))
                if statement is None:
                    raise ValueError("linearization encountered an un-scheduled reduction")
                if not self._expand_reduction(statement, active):
                    raise ValueError(
                        "reduction requires an unavailable non-local axis dependency"
                    )
                reduction_value = self._lookup_reduction(expression, active)
                if reduction_value is None:
                    raise ValueError("reduction expansion did not produce a result")
            return reduction_value
        uid = self.expr_uids.get(id(expression))
        if uid is None:
            raise ValueError("linearization encountered an unreachable expression")
        key = (uid,) + self._open_scope_key(active)
        cached = self.memo.get(key)
        if cached is not None:
            return cached
        op = expression.op
        if op is ExprOp.CONST:
            result = self._constant(self._scalar_literal(expression), expression.dtype)
        elif op is ExprOp.AXIS:
            if not isinstance(expression.arg, SourceRange):
                raise ValueError("AXIS expression has invalid range metadata")
            result = self._cast(self._lower_axis(expression.arg), expression.dtype)
        elif op is ExprOp.LOAD:
            if not isinstance(expression.arg, SourceLoad):
                raise ValueError("LOAD expression has invalid metadata")
            result = self._lower_load(expression, expression.arg, active)
        elif op in _SOURCE_ALU:
            if len(expression.inputs) == 1:
                operand = self._cast(
                    self._lower_expr(expression.inputs[0], active), expression.dtype
                )
                result = self._pure(
                    LinearOp.ALU,
                    ValueType(expression.dtype, self.value_types[operand].shape),
                    (operand,),
                    ALUAttrs(_SOURCE_ALU[op]),
                )
                assert result is not None
            else:
                left = self._lower_expr(expression.inputs[0], active)
                right = self._lower_expr(expression.inputs[1], active)
                result = self._alu(_SOURCE_ALU[op], left, right, expression.dtype)
        elif op in _SOURCE_COMPARE:
            left = self._lower_expr(expression.inputs[0], active)
            right = self._lower_expr(expression.inputs[1], active)
            result = self._compare(_SOURCE_COMPARE[op], left, right)
        elif op is ExprOp.CAST or op is ExprOp.REF:
            child = self._lower_expr(expression.inputs[0], active)
            result = self._cast(child, expression.dtype)
        elif op is ExprOp.SELECT:
            condition = self._lower_expr(expression.inputs[0], active)
            true_active = self._and(active, condition)
            false_active = self._and(active, self._not(condition))
            true_value = self._lower_expr(expression.inputs[1], true_active)
            false_value = self._lower_expr(expression.inputs[2], false_active)
            result = self._select(condition, true_value, false_value, expression.dtype)
        elif op in {ExprOp.REDUCE, ExprOp.ARG_REDUCE}:
            # REDUCE/ARG_REDUCE are handled before ordinary expression CSE so
            # their defining loop scope remains part of the value identity.
            raise AssertionError("reduction dispatch must happen before memoization")
        else:
            raise ValueError(f"no linearization rule for ExprOp.{op.name}")
        self.memo[key] = result
        return result

    def _expr_ranges(self, expression: SourceExpr) -> set[int]:
        result: set[int] = set()
        seen: set[int] = set()

        def visit(value: SourceExpr) -> None:
            if id(value) in seen:
                return
            seen.add(id(value))
            if value.op is ExprOp.AXIS and isinstance(value.arg, SourceRange):
                result.add(value.arg.id)
            for child in value.inputs:
                visit(child)

        visit(expression)
        return result

    def _range_tail_mask(self, range_id: int) -> int | None:
        binding = self.binding_by_range.get(range_id)
        if binding is None or not binding.needs_mask:
            return None
        key = (range_id, tuple(frame.instance_id for frame in self.loop_frames))
        cached = self.axis_masks.get(key)
        if cached is not None:
            return cached
        range_ = next(
            (
                candidate
                for candidate in self.source.loop_ranges
                if candidate.id == range_id
            ),
            None,
        )
        if range_ is None:
            # Reduction ranges are not in RangeKernel.loop_ranges.  Their
            # binding extent is the authoritative closed physical extent.
            extent = binding.extent
        else:
            extent = range_.extent
        coordinate = self._lower_axis(
            range_
            if range_ is not None
            else SourceRange(range_id, extent, SourceRangeKind.REDUCE)
        )
        zero = self._zero(np.dtype(np.int64), self.value_types[coordinate].shape)
        lower = self._compare(CompareOp.GE, coordinate, zero)
        upper = self._compare(
            CompareOp.LT,
            coordinate,
            self._constant(extent, np.dtype(np.int64)),
        )
        mask = self._and(lower, upper)
        assert mask is not None
        self.axis_masks[key] = mask
        return mask

    def _tail_for(self, expressions: tuple[SourceExpr, ...]) -> int | None:
        mask: int | None = None
        ranges: set[int] = set()
        for expression in expressions:
            ranges.update(self._expr_ranges(expression))
        for range_id in sorted(ranges):
            mask = self._and(mask, self._range_tail_mask(range_id))
        return mask

    def _flat_offset(
        self,
        buffer: object,
        indices: tuple[SourceExpr, ...],
        active: int | None,
        index_overrides: dict[int, int] | None = None,
    ) -> int:
        overrides = {} if index_overrides is None else index_overrides
        values: list[int] = []
        for index in indices:
            value = overrides.get(id(index))
            if value is None:
                value = self._lower_expr(index, active)
            values.append(self._cast(value, np.dtype(np.int64)))
        shape = tuple(getattr(buffer, "shape", ()))
        if len(shape) != len(values):
            if values or shape:
                raise ValueError("linearization cannot determine buffer rank for flat indexing")
            return self._constant(0, np.dtype(np.int64))
        if not values:
            return self._constant(0, np.dtype(np.int64))
        result: int | None = None
        for index, value in enumerate(values):
            stride = 1
            for extent in shape[index + 1:]:
                stride *= extent
            term = value
            if stride != 1:
                term = self._alu(
                    ALUOp.MUL,
                    value,
                    self._constant(stride, np.dtype(np.int64)),
                    np.dtype(np.int64),
                )
            result = term if result is None else self._alu(
                ALUOp.ADD, result, term, np.dtype(np.int64)
            )
        assert result is not None
        return result

    def _buffer_id(
        self,
        buffer: object,
        buffers: tuple[object, ...],
        buffer_ids: tuple[int, ...],
        kind: str,
    ) -> int:
        for index, candidate in enumerate(buffers):
            if buffer is candidate:
                return buffer_ids[index]
        raise ValueError(f"{kind} buffer is not owned by the scheduled kernel")

    def _lower_load(self, expression: SourceExpr, load: SourceLoad, active: int | None) -> int:
        index_overrides: dict[int, int] = {}
        bounds: int | None = None
        has_clamp = False
        for check in load.bounds_checks:
            if check.policy is SourceBoundsPolicy.CLAMP:
                if check.extent <= 0:
                    raise ValueError("CLAMP bounds check extent must be positive")
                if not any(check.index is index for index in load.indices):
                    raise ValueError(
                        "CLAMP bounds check must reference an actual load index"
                    )
                check_index = self._cast(
                    self._lower_expr(check.index, active), np.dtype(np.int64)
                )
                check_shape = self.value_types[check_index].shape
                lower = self._alu(
                    ALUOp.MAXIMUM,
                    check_index,
                    self._zero(np.dtype(np.int64), check_shape),
                    np.dtype(np.int64),
                )
                clamped = self._alu(
                    ALUOp.MINIMUM,
                    lower,
                    self._constant(check.extent - 1, np.dtype(np.int64)),
                    np.dtype(np.int64),
                )
                index_overrides[id(check.index)] = clamped
                has_clamp = True
                continue
            if check.policy is not SourceBoundsPolicy.ERROR:
                raise ValueError(f"unsupported source bounds policy {check.policy!r}")
            check_index = self._cast(
                self._lower_expr(check.index, active), np.dtype(np.int64)
            )
            check_zero = self._zero(
                np.dtype(np.int64), self.value_types[check_index].shape
            )
            check_bounds = self._and(
                self._compare(CompareOp.GE, check_index, check_zero),
                self._compare(
                    CompareOp.LT,
                    check_index,
                    self._constant(check.extent, np.dtype(np.int64)),
                ),
            )
            bounds = self._and(bounds, check_bounds)

        offset = (
            self._cast(self._lower_expr(load.flat_offset, active), np.dtype(np.int64))
            if load.flat_offset is not None and not index_overrides
            else self._flat_offset(load.buffer, load.indices, active, index_overrides)
        )
        predicate = active
        if load.predicate is not None:
            predicate = self._and(predicate, self._lower_expr(load.predicate, active))
        tail = self._tail_for(load.indices)
        predicate = self._and(predicate, tail)
        guard_instruction_id: int | None = None
        if bounds is not None:
            assertion = bounds if predicate is None else self._or(self._not(predicate), bounds)
            self._emit(LinearOp.ASSERT, None, (assertion,), NoAttrs())
            guard_instruction_id = self.instructions[-1].id
        memory_mask = predicate
        if has_clamp:
            linear_bounds = BoundsPolicy.CLAMP
        elif bounds is not None or tail is None:
            linear_bounds = BoundsPolicy.ERROR
        else:
            linear_bounds = BoundsPolicy.IGNORE
        has_mask = memory_mask is not None
        result_type = ValueType(expression.dtype, self.value_types[offset].shape)
        operands = [offset]
        if has_mask:
            assert memory_mask is not None
            operands.append(memory_mask)
            operands.append(self._zero(expression.dtype, result_type.shape))
        input_buffer_id = self._buffer_id(
            load.buffer,
            self.source.inputs,
            self.scheduled.input_buffer_ids,
            "input",
        )
        input_extent = _buffer_extent(load.buffer)
        result = self._emit(
            LinearOp.LOAD,
            result_type,
            tuple(operands),
            LoadAttrs(
                input_buffer_id,
                linear_bounds,
                has_mask,
                has_mask,
            ),
        )
        assert result is not None
        memory_instruction_id = self.instructions[-1].id
        if linear_bounds is BoundsPolicy.CLAMP:
            proof_kind = MemoryProofKind.CLAMP_OFFSET
        elif linear_bounds is BoundsPolicy.ERROR and bounds is not None:
            proof_kind = MemoryProofKind.ERROR_ASSERT
        elif linear_bounds is BoundsPolicy.ERROR:
            proof_kind = MemoryProofKind.SCHEDULE_BOUNDS
        elif linear_bounds is BoundsPolicy.IGNORE:
            proof_kind = MemoryProofKind.IGNORE_MASK
        else:
            proof_kind = MemoryProofKind.SCHEDULE_BOUNDS
        self.memory_proofs.append(
            LinearMemoryProof(
                memory_instruction_id,
                input_buffer_id,
                linear_bounds,
                proof_kind,
                input_extent,
                guard_instruction_id if proof_kind is MemoryProofKind.ERROR_ASSERT else None,
            )
        )
        return result

    def _lower_store(self, store: SourceStore) -> None:
        offset = (
            self._cast(self._lower_expr(store.flat_offset), np.dtype(np.int64))
            if store.flat_offset is not None
            else self._flat_offset(store.output, store.indices, None)
        )
        value = self._lower_expr(store.value, None)
        offset_shape = self.value_types[offset].shape
        value_type = self.value_types[value]
        if value_type.shape == () and offset_shape:
            value = self._broadcast(value, offset_shape)
        elif value_type.shape != offset_shape:
            raise ValueError("store value and flat offset have incompatible shapes")
        mask = self._tail_for(store.indices)
        if mask is None:
            attrs = StoreAttrs(
                self._buffer_id(
                    store.output,
                    self.source.outputs,
                    self.scheduled.output_buffer_ids,
                    "output",
                ),
                BoundsPolicy.ERROR,
                False,
            )
            operands = (offset, value)
        else:
            attrs = StoreAttrs(
                self._buffer_id(
                    store.output,
                    self.source.outputs,
                    self.scheduled.output_buffer_ids,
                    "output",
                ),
                BoundsPolicy.IGNORE,
                True,
            )
            operands = (offset, value, mask)
        self._emit(LinearOp.STORE, None, operands, attrs)
        self.memory_proofs.append(
            LinearMemoryProof(
                self.instructions[-1].id,
                attrs.buffer_id,
                attrs.bounds,
                MemoryProofKind.IGNORE_MASK if mask is not None else MemoryProofKind.SCHEDULE_BOUNDS,
                _buffer_extent(store.output),
            )
        )

    def _begin_loop(self, axis_id: int) -> _LinearLoopFrame:
        axis = self.axis_by_id[axis_id]
        attrs = LoopBeginAttrs(axis_id, 0, axis.extent, 1, axis.parallel_candidate)
        result = self._emit(
            LinearOp.LOOP_BEGIN, ValueType(np.dtype(np.int64)), (), attrs
        )
        assert result is not None
        frame = _LinearLoopFrame(
            axis_id, result, attrs, self.next_loop_instance_id
        )
        self.next_loop_instance_id += 1
        self.loop_frames.append(frame)
        self.axis_values[axis_id] = result
        return frame

    def _end_loop(self, frame: _LinearLoopFrame) -> None:
        self._emit(LinearOp.LOOP_END, None, (frame.value_id,), NoAttrs())
        self.loop_frames.pop()
        self.axis_values.pop(frame.axis_id, None)

    def _arg_index(self, axis_ids: tuple[int, ...], dtype: np.dtype) -> int:
        result: int | None = None
        for index, axis_id in enumerate(axis_ids):
            frame = next((item for item in self.loop_frames if item.axis_id == axis_id), None)
            if frame is None:
                raise ValueError("arg reduction index requires active reduction loops")
            induction = self._cast(frame.value_id, dtype)
            if frame.attrs.start:
                induction = self._alu(
                    ALUOp.SUB, induction, self._constant(frame.attrs.start, dtype), dtype
                )
            if frame.attrs.step != 1:
                induction = self._alu(
                    ALUOp.DIV, induction, self._constant(frame.attrs.step, dtype), dtype
                )
            suffix = 1
            for suffix_axis in axis_ids[index + 1:]:
                suffix *= self.axis_by_id[suffix_axis].extent
            if suffix != 1:
                induction = self._alu(
                    ALUOp.MUL, induction, self._constant(suffix, dtype), dtype
                )
            result = induction if result is None else self._alu(ALUOp.ADD, result, induction, dtype)
        if result is None:
            return self._constant(0, dtype)
        return result

    def _arg_value_identity(self, dtype: np.dtype) -> ScalarLiteral:
        if is_float_dtype(dtype):
            return float("-inf")
        if dtype.kind == "i":
            return int(np.iinfo(dtype).min)
        if dtype.kind == "u":
            return 0
        return False

    def _mask_reduction_value(
        self,
        value: int,
        active: int | None,
        identity: ScalarLiteral,
        dtype: np.dtype,
    ) -> int:
        if active is None:
            return value
        fallback = self._constant(identity, dtype)
        shape = self.value_types[value].shape
        if shape:
            fallback = self._broadcast(fallback, shape)
        return self._select(active, value, fallback, dtype)

    def _reduction_open_shape(
        self, expression: SourceExpr, reduction_axes: tuple[int, ...]
    ) -> tuple[int, ...]:
        """Return the one open lane shape carried by a serial reduction.

        Serial reduction axes are opened as lexical loops below the init.  The
        only dimensions which may remain in the accumulator are physical lane
        axes already available at the reduction site.  Do not infer a shape
        from arbitrary expression metadata: more than one independent lane
        axis is deliberately rejected until the IR has a multi-axis lane
        contract.
        """
        lane_axis_ids: set[int] = set()
        hidden: set[int] = set()

        def visit(value: SourceExpr, hidden_axes: set[int]) -> None:
            if value.op is ExprOp.AXIS and isinstance(value.arg, SourceRange):
                if value.arg.id in hidden_axes:
                    return
                binding = self.binding_by_range.get(value.arg.id)
                if binding is None:
                    raise ValueError(
                        f"linearization has no binding for range r{value.arg.id}"
                    )
                # ``ComputeReduction.axis_ids`` are physical axis IDs, while
                # source AXIS nodes carry logical range IDs.  They are not
                # interchangeable (and can numerically collide).
                if any(axis_id in reduction_axes for axis_id in binding.axis_ids):
                    return
                lane_axis_ids.update(
                    axis_id
                    for axis_id in binding.axis_ids
                    if self.axis_by_id[axis_id].binding is AxisBinding.LANE
                )
                return
            if value.op in {ExprOp.REDUCE, ExprOp.ARG_REDUCE}:
                nested = value.arg
                nested_ranges = (
                    nested.ranges
                    if isinstance(nested, (SourceReduce, SourceArgReduce))
                    else ()
                )
                hidden_axes = hidden_axes | {range_.id for range_ in nested_ranges}
            for child in value.inputs:
                visit(child, hidden_axes)

        visit(expression, hidden)
        if len(lane_axis_ids) > 1:
            raise ValueError(
                "serial reduction has multiple open lane shapes; "
                "multi-axis lane accumulators are unsupported"
            )
        if not lane_axis_ids:
            return ()
        axis_id = next(iter(lane_axis_ids))
        extent = self.axis_by_id[axis_id].extent
        if extent <= 0:
            raise ValueError("serial reduction lane shape must be positive")
        return (extent,)

    def _reduction_lane_tail_mask(
        self, expression: SourceExpr, reduction_axes: tuple[int, ...]
    ) -> int | None:
        """Build the inactive-lane predicate for a serial reduction update."""
        lane_ranges: set[int] = set()
        hidden: set[int] = set()

        def visit(value: SourceExpr, hidden_ranges: set[int]) -> None:
            if value.op is ExprOp.AXIS and isinstance(value.arg, SourceRange):
                if value.arg.id in hidden_ranges:
                    return
                binding = self.binding_by_range.get(value.arg.id)
                if binding is None:
                    raise ValueError(
                        f"linearization has no binding for range r{value.arg.id}"
                    )
                if any(axis_id in reduction_axes for axis_id in binding.axis_ids):
                    return
                if any(
                    self.axis_by_id[axis_id].binding is AxisBinding.LANE
                    for axis_id in binding.axis_ids
                ):
                    lane_ranges.add(value.arg.id)
                return
            if value.op in {ExprOp.REDUCE, ExprOp.ARG_REDUCE}:
                nested = value.arg
                if isinstance(nested, (SourceReduce, SourceArgReduce)):
                    hidden_ranges = hidden_ranges | {range_.id for range_ in nested.ranges}
            for child in value.inputs:
                visit(child, hidden_ranges)

        visit(expression, hidden)
        mask: int | None = None
        for range_id in sorted(lane_ranges):
            mask = self._and(mask, self._range_tail_mask(range_id))
        return mask

    def _expand_reduction(
        self, statement: ComputeReduction, active: int | None = None
    ) -> bool:
        expression = statement.expression
        metadata = expression.arg
        if self._lookup_reduction(expression, active) is not None:
            self.expanded_reductions.add(id(expression))
            return True
        if not self._reduction_is_available(statement):
            # The scheduled statement is intentionally retained as a source
            # dependency, but its expansion belongs inside the reduction that
            # opens the missing coordinate.
            return False
        scope_key = self._reduction_scope_key(expression, active)
        self.expanded_reductions.add(id(expression))
        if isinstance(metadata, SourceReduce) and expression.op is ExprOp.REDUCE:
            axis_ids = statement.axis_ids
            axis_bindings = [self.axis_by_id[axis_id].binding for axis_id in axis_ids]
            identity = self._scalar_literal(metadata.identity)
            work = _ReductionWork(expression, self.next_accumulator_id, axis_ids)
            self.reductions.append(work)
            if all(binding is AxisBinding.LANE for binding in axis_bindings):
                value = self._lower_expr(metadata.value, active)
                value = self._cast(value, expression.dtype)
                value = self._mask_reduction_value(value, active, identity, expression.dtype)
                if len(axis_ids) != 1 or not self.value_types[value].shape:
                    raise ValueError("lane reduction requires one one-dimensional lane axis")
                result = self._emit(
                    LinearOp.REDUCE_AXIS,
                    ValueType(expression.dtype),
                    (value,),
                    ReduceAxisAttrs(
                        ReduceOp[metadata.op.name],
                        0,
                        identity,
                    ),
                )
                assert result is not None
                self.reduction_values[scope_key] = result
                work.finalized = True
                return True
            if any(binding is not AxisBinding.SERIAL for binding in axis_bindings):
                raise ValueError("mixed serial/lane reductions are not representable in Phase 2")
            open_shape = self._reduction_open_shape(metadata.value, axis_ids)
            lane_tail = self._reduction_lane_tail_mask(metadata.value, axis_ids)
            accumulator = self.next_accumulator_id
            self.next_accumulator_id += 1
            self._emit(
                LinearOp.REDUCE_INIT,
                None,
                (),
                ReduceInitAttrs(
                    ReduceOp[metadata.op.name],
                    ValueType(expression.dtype, open_shape),
                    identity,
                    axis_ids,
                ),
                accumulator,
            )

            def visit(depth: int) -> None:
                if depth == len(axis_ids):
                    value = self._cast(
                        self._lower_expr(metadata.value, active), expression.dtype
                    )
                    update_active = self._and(active, lane_tail)
                    value = self._mask_reduction_value(
                        value, update_active, identity, expression.dtype
                    )
                    if self.value_types[value].shape != open_shape:
                        raise ValueError(
                            "serial reduction update shape does not match its open lane shape"
                        )
                    self._emit(LinearOp.REDUCE_UPDATE, None, (value,), NoAttrs(), accumulator)
                    return
                frame = self._begin_loop(axis_ids[depth])
                visit(depth + 1)
                self._end_loop(frame)

            self.skipped_axes.update(axis_ids)
            visit(0)
            result = self._emit(
                LinearOp.REDUCE_FINAL,
                ValueType(expression.dtype, open_shape),
                (),
                NoAttrs(),
                accumulator,
            )
            assert result is not None
            self.reduction_values[scope_key] = result
            work.finalized = True
            return True
        if isinstance(metadata, SourceArgReduce) and expression.op is ExprOp.ARG_REDUCE:
            axis_ids = statement.axis_ids
            axis_bindings = [self.axis_by_id[axis_id].binding for axis_id in axis_ids]
            work = _ReductionWork(expression, self.next_accumulator_id, axis_ids)
            self.reductions.append(work)
            if all(binding is AxisBinding.LANE for binding in axis_bindings):
                value = self._lower_expr(metadata.value, active)
                value = self._mask_reduction_value(
                    value,
                    active,
                    self._arg_value_identity(metadata.value.dtype),
                    metadata.value.dtype,
                )
                if len(axis_ids) != 1 or not self.value_types[value].shape:
                    raise ValueError("lane arg reduction requires one one-dimensional lane axis")
                index_type = ValueType(expression.dtype)
                index = self._cast(self.axis_values[axis_ids[0]], expression.dtype)
                result = self._emit(
                    LinearOp.ARG_REDUCE_AXIS,
                    index_type,
                    (value, index),
                    ArgReduceAxisAttrs(0, TieBreak.FIRST),
                )
                assert result is not None
                self.reduction_values[scope_key] = result
                work.finalized = True
                return True
            if any(binding is not AxisBinding.SERIAL for binding in axis_bindings):
                raise ValueError("mixed serial/lane arg reductions are not representable in Phase 2")
            open_shape = self._reduction_open_shape(metadata.value, axis_ids)
            lane_tail = self._reduction_lane_tail_mask(metadata.value, axis_ids)
            accumulator = self.next_accumulator_id
            self.next_accumulator_id += 1
            value_type = ValueType(metadata.value.dtype, open_shape)
            index_type = ValueType(expression.dtype, open_shape)
            self._emit(
                LinearOp.ARG_REDUCE_INIT,
                None,
                (),
                ArgReduceInitAttrs(
                    value_type,
                    self._arg_value_identity(metadata.value.dtype),
                    index_type,
                    0,
                    TieBreak.FIRST,
                    axis_ids,
                ),
                accumulator,
            )

            def visit(depth: int) -> None:
                if depth == len(axis_ids):
                    value = self._lower_expr(metadata.value, active)
                    update_active = self._and(active, lane_tail)
                    value = self._mask_reduction_value(
                        value,
                        update_active,
                        self._arg_value_identity(metadata.value.dtype),
                        metadata.value.dtype,
                    )
                    if self.value_types[value].shape != open_shape:
                        raise ValueError(
                            "serial arg reduction update shape does not match its open lane shape"
                        )
                    index = self._arg_index(axis_ids, expression.dtype)
                    if open_shape:
                        index = self._broadcast(index, open_shape)
                    self._emit(
                        LinearOp.ARG_REDUCE_UPDATE,
                        None,
                        (value, index),
                        NoAttrs(),
                        accumulator,
                    )
                    return
                frame = self._begin_loop(axis_ids[depth])
                visit(depth + 1)
                self._end_loop(frame)

            self.skipped_axes.update(axis_ids)
            visit(0)
            result = self._emit(
                LinearOp.ARG_REDUCE_FINAL,
                index_type,
                (),
                NoAttrs(),
                accumulator,
            )
            assert result is not None
            self.reduction_values[scope_key] = result
            work.finalized = True
            return True
        raise ValueError("scheduled reduction has invalid source metadata")

    def _visit_block(self, block: Block) -> None:
        for statement in block.statements:
            if isinstance(statement, For):
                if statement.axis_id in self.skipped_axes:
                    self._visit_block(statement.body)
                    continue
                axis = self.axis_by_id.get(statement.axis_id)
                if axis is None or axis.binding is not AxisBinding.SERIAL:
                    raise ValueError("scheduled For has no serial axis binding")
                frame = self._begin_loop(statement.axis_id)
                self._visit_block(statement.body)
                self._end_loop(frame)
            elif isinstance(statement, ComputeReduction):
                self._expand_reduction(statement)
            elif isinstance(statement, WriteStore):
                if statement.store_index >= len(self.source.stores):
                    raise ValueError("scheduled store index is outside the source kernel")
                self._lower_store(self.source.stores[statement.store_index])
            else:
                raise TypeError("unknown scheduled statement")

    def run(self) -> LinearKernelIR:
        program_axes = [
            axis for axis in self.scheduled.axes if axis.binding is AxisBinding.PROGRAM
        ]
        lane_axes = [
            axis for axis in self.scheduled.axes if axis.binding is AxisBinding.LANE
        ]
        for dimension, axis in enumerate(program_axes):
            result = self._emit(
                LinearOp.PROGRAM_ID,
                ValueType(np.dtype(np.int64)),
                (),
                ProgramIdAttrs(dimension),
            )
            assert result is not None
            self.axis_values[axis.id] = result
        for axis in lane_axes:
            if axis.extent <= 0:
                raise ValueError("lane axis extent must be positive for IOTA")
            result = self._emit(
                LinearOp.IOTA,
                ValueType(np.dtype(np.int64), (axis.extent,)),
                (),
                IotaAttrs(0, axis.extent, 1),
            )
            assert result is not None
            self.axis_values[axis.id] = result
        self._visit_block(self.scheduled.body)
        if self.loop_frames:
            raise ValueError("linearizer left a serial loop open")
        if any(not work.finalized for work in self.reductions):
            raise ValueError("linearizer left a reduction unfinished")
        if self.expanded_reductions != set(self.reduction_statements):
            missing = set(self.reduction_statements) - self.expanded_reductions
            raise ValueError(
                "linearizer did not expand every scheduled reduction "
                f"(missing={len(missing)})"
            )
        result = LinearKernelIR(
            self.scheduled.input_buffer_ids,
            self.scheduled.output_buffer_ids,
            len(program_axes),
            tuple(self.instructions),
            tuple(axis.extent for axis in program_axes),
            tuple(self.memory_proofs),
        )
        result.validate()
        return result


def linearize(scheduled: ScheduledKernelIR) -> LinearKernelIR:
    """Lower one validated scheduled kernel to deterministic closed Linear IR."""
    if not isinstance(scheduled, ScheduledKernelIR):
        raise TypeError("scheduled must be a ScheduledKernelIR")
    return _Linearizer(scheduled).run()
