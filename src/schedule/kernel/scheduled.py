"""Structured, per-kernel scheduling IR.

This module deliberately keeps the expression language in ``schedule.fusion``.
The records here only add execution axes, lexical loop scope, reduction
placement, and stores.  In particular, expressions are compared by identity;
the hash-consed DAG owned by a :class:`RangeKernel` is never copied.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Protocol, cast

from core.validation import require_integer

from ..fusion.ir import ArgReduce, Expr, ExprOp, Range, RangeKernel, Reduce

if TYPE_CHECKING:
    from ..ir import Schedule


class AxisBinding(Enum):
    SERIAL = auto()
    PROGRAM = auto()
    LANE = auto()


def _integer(value: object, name: str, *, non_negative: bool = False) -> int:
    """Validate a scheduling integer using the historical keyword spelling."""
    return require_integer(value, name, nonnegative=non_negative)


def _tuple_ints(value: Iterable[object], name: str) -> tuple[int, ...]:
    try:
        result = tuple(value)
    except TypeError as error:
        raise TypeError(f"{name} must be an iterable of integers") from error
    for item in result:
        _integer(item, name)
    return cast(tuple[int, ...], result)


@dataclass(frozen=True, slots=True)
class ScheduledAxis:
    id: int
    extent: int
    binding: AxisBinding
    parallel_candidate: bool = False

    def __post_init__(self) -> None:
        _integer(self.id, "scheduled axis id", non_negative=True)
        _integer(self.extent, f"scheduled axis {self.id} extent", non_negative=True)
        if not isinstance(self.binding, AxisBinding):
            raise TypeError(f"scheduled axis {self.id} has an invalid binding")
        if type(self.parallel_candidate) is not bool:
            raise TypeError(f"scheduled axis {self.id} parallel_candidate must be a bool")


@dataclass(frozen=True, slots=True)
class RangeBinding:
    range_id: int
    axis_ids: tuple[int, ...]
    strides: tuple[int, ...]
    offset: int
    extent: int
    needs_mask: bool = False

    def __post_init__(self) -> None:
        _integer(self.range_id, "range binding range_id", non_negative=True)
        axes = _tuple_ints(self.axis_ids, "range binding axis_ids")
        strides = _tuple_ints(self.strides, "range binding strides")
        object.__setattr__(self, "axis_ids", axes)
        object.__setattr__(self, "strides", strides)
        if not axes:
            raise ValueError("range binding must reference at least one axis")
        if len(axes) != len(strides):
            raise ValueError("range binding axis_ids and strides must have equal length")
        if len(set(axes)) != len(axes):
            raise ValueError("range binding axis_ids must be unique")
        _integer(self.offset, "range binding offset")
        _integer(self.extent, "range binding extent", non_negative=True)
        if not isinstance(self.needs_mask, bool):
            raise TypeError("range binding needs_mask must be a bool")


@dataclass(frozen=True, slots=True)
class AxisPlan:
    axes: tuple[ScheduledAxis, ...]
    bindings: tuple[RangeBinding, ...]

    def __post_init__(self) -> None:
        axes = tuple(self.axes)
        bindings = tuple(self.bindings)
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "bindings", bindings)
        if any(not isinstance(axis, ScheduledAxis) for axis in axes):
            raise TypeError("axis plan axes must contain ScheduledAxis records")
        if any(not isinstance(binding, RangeBinding) for binding in bindings):
            raise TypeError("axis plan bindings must contain RangeBinding records")


class KernelSchedulePolicy(Protocol):
    name: str

    def plan_axes(self, kernel: RangeKernel) -> AxisPlan:
        ...


class ScheduledStmt:
    """Base class for the small structured statement tree."""


@dataclass(frozen=True, slots=True)
class Block(ScheduledStmt):
    statements: tuple[ScheduledStmt, ...]

    def __post_init__(self) -> None:
        statements = tuple(self.statements)
        object.__setattr__(self, "statements", statements)
        if any(not isinstance(statement, ScheduledStmt) for statement in statements):
            raise TypeError("block statements must be ScheduledStmt records")


@dataclass(frozen=True, slots=True)
class For(ScheduledStmt):
    axis_id: int
    body: Block

    def __post_init__(self) -> None:
        _integer(self.axis_id, "for axis_id", non_negative=True)
        if not isinstance(self.body, Block):
            raise TypeError("for body must be a Block")


@dataclass(frozen=True, slots=True)
class ComputeReduction(ScheduledStmt):
    result_id: int
    expression: Expr
    axis_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        _integer(self.result_id, "reduction result_id", non_negative=True)
        if not isinstance(self.expression, Expr):
            raise TypeError("reduction expression must be an Expr")
        object.__setattr__(self, "axis_ids", _tuple_ints(self.axis_ids, "reduction axis_ids"))
        if self.expression.op not in {ExprOp.REDUCE, ExprOp.ARG_REDUCE}:
            raise ValueError("reduction expression must be REDUCE or ARG_REDUCE")


@dataclass(frozen=True, slots=True)
class WriteStore(ScheduledStmt):
    store_index: int

    def __post_init__(self) -> None:
        _integer(self.store_index, "store index", non_negative=True)


@dataclass(frozen=True, slots=True)
class ScheduledKernelIR:
    source: RangeKernel
    input_buffer_ids: tuple[int, ...]
    output_buffer_ids: tuple[int, ...]
    axes: tuple[ScheduledAxis, ...]
    bindings: tuple[RangeBinding, ...]
    body: Block

    def __post_init__(self) -> None:
        if not isinstance(self.source, RangeKernel):
            raise TypeError("scheduled kernel source must be a RangeKernel")
        object.__setattr__(
            self, "input_buffer_ids", _tuple_ints(self.input_buffer_ids, "input_buffer_ids")
        )
        object.__setattr__(
            self, "output_buffer_ids", _tuple_ints(self.output_buffer_ids, "output_buffer_ids")
        )
        axes = tuple(self.axes)
        bindings = tuple(self.bindings)
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "bindings", bindings)
        if any(not isinstance(axis, ScheduledAxis) for axis in axes):
            raise TypeError("scheduled kernel axes must contain ScheduledAxis records")
        if any(not isinstance(binding, RangeBinding) for binding in bindings):
            raise TypeError("scheduled kernel bindings must contain RangeBinding records")
        if not isinstance(self.body, Block):
            raise TypeError("scheduled kernel body must be a Block")

    def validate(self) -> None:
        validate_scheduled_kernel(self)

    def render(self) -> str:
        return render_scheduled_kernel(self)

    def __str__(self) -> str:
        return self.render()


def _walk_expr(root: Expr) -> Iterable[Expr]:
    """Yield expression nodes in stable, identity-based DFS order."""
    seen: set[int] = set()

    def visit(expr: Expr) -> Iterable[Expr]:
        if id(expr) in seen:
            return
        seen.add(id(expr))
        yield expr
        for child in expr.inputs:
            yield from visit(child)

    return visit(root)


def _kernel_roots(kernel: RangeKernel) -> tuple[Expr, ...]:
    roots: list[Expr] = list(kernel.values)
    for store in kernel.stores:
        roots.extend((store.value, *store.indices))
    return tuple(roots)


def _discover_reductions(kernel: RangeKernel) -> tuple[Expr, ...]:
    result: list[Expr] = []
    for root in _kernel_roots(kernel):
        for expr in _walk_expr(root):
            if expr.op in {ExprOp.REDUCE, ExprOp.ARG_REDUCE} and not any(
                expr is previous for previous in result
            ):
                result.append(expr)
    return tuple(result)


def _reduction_metadata(expr: Expr) -> Reduce | ArgReduce:
    metadata = expr.arg
    if expr.op is ExprOp.REDUCE and isinstance(metadata, Reduce):
        return metadata
    if expr.op is ExprOp.ARG_REDUCE and isinstance(metadata, ArgReduce):
        return metadata
    raise ValueError("reduction expression has invalid metadata")


def _reduction_dependencies(expr: Expr, reductions: tuple[Expr, ...]) -> tuple[Expr, ...]:
    found: list[Expr] = []
    for child in expr.inputs:
        for nested in _walk_expr(child):
            if nested.op in {ExprOp.REDUCE, ExprOp.ARG_REDUCE} and any(
                nested is candidate for candidate in reductions
            ) and not any(nested is previous for previous in found):
                found.append(nested)
    return tuple(found)


def _topological_reductions(reductions: tuple[Expr, ...]) -> tuple[Expr, ...]:
    dependencies = {
        id(expr): _reduction_dependencies(expr, reductions) for expr in reductions
    }
    remaining = list(reductions)
    ordered: list[Expr] = []
    while remaining:
        ready = [
            expr
            for expr in remaining
            if all(any(expr is done for done in ordered) for expr in dependencies[id(expr)])
        ]
        if not ready:
            raise ValueError("reduction dependency cycle detected")
        ordered.extend(ready)
        remaining = [expr for expr in remaining if not any(expr is item for item in ready)]
    return tuple(ordered)


def _axis_refs(root: Expr, loop_ids: set[int]) -> set[int]:
    refs: set[int] = set()

    def visit(expr: Expr, hidden: set[int]) -> None:
        if expr.op is ExprOp.AXIS:
            range_ = expr.arg
            if isinstance(range_, Range) and range_.id in loop_ids and range_.id not in hidden:
                refs.add(range_.id)
            return
        if expr.op in {ExprOp.REDUCE, ExprOp.ARG_REDUCE}:
            metadata = _reduction_metadata(expr)
            hidden = hidden | {range_.id for range_ in metadata.ranges}
        for child in expr.inputs:
            visit(child, hidden)

    visit(root, set())
    return refs


def _normalize_policy(policy: KernelSchedulePolicy | None) -> KernelSchedulePolicy:
    return SerialSchedulePolicy() if policy is None else policy


class SerialSchedulePolicy:
    """Reference policy: one serial physical axis per logical range."""

    name = "serial"

    def plan_axes(self, kernel: RangeKernel) -> AxisPlan:
        kernel.validate()
        reductions = _discover_reductions(kernel)
        logical = list(kernel.loop_ranges)
        logical.extend(
            range_
            for reduction in reductions
            for range_ in _reduction_metadata(reduction).ranges
        )
        # Range IDs are unique within a RangeKernel and provide stable IDs for
        # the reference plan.  A blocked backend may renumber when inserting
        # physical axes.
        axes = tuple(
            ScheduledAxis(range_.id, range_.extent, AxisBinding.SERIAL)
            for range_ in logical
        )
        bindings = tuple(
            RangeBinding(range_.id, (range_.id,), (1,), 0, range_.extent)
            for range_ in logical
        )
        return AxisPlan(axes, bindings)


def _range_bindings(
    kernel: RangeKernel, bindings: tuple[RangeBinding, ...]
) -> dict[int, RangeBinding]:
    return {binding.range_id: binding for binding in bindings}


def _serial_loop_axes(
    kernel: RangeKernel, axes: tuple[ScheduledAxis, ...], bindings: dict[int, RangeBinding]
) -> tuple[int, ...]:
    loop_ids = {range_.id for range_ in kernel.loop_ranges}
    used = {
        axis_id
        for range_id in loop_ids
        for axis_id in bindings[range_id].axis_ids
        if next(axis for axis in axes if axis.id == axis_id).binding is AxisBinding.SERIAL
    }
    return tuple(axis.id for axis in axes if axis.id in used)


def _scope_for_refs(
    refs: set[int],
    kernel: RangeKernel,
    bindings: dict[int, RangeBinding],
    loop_axes: tuple[int, ...],
) -> int:
    positions = {axis_id: index + 1 for index, axis_id in enumerate(loop_axes)}
    result = 0
    for range_id in refs:
        result = max(
            result,
            max((positions.get(axis_id, 0) for axis_id in bindings[range_id].axis_ids), default=0),
        )
    return result


def _reduction_placements(
    kernel: RangeKernel,
    reductions: tuple[Expr, ...],
    ordered: tuple[Expr, ...],
    bindings: dict[int, RangeBinding],
    loop_axes: tuple[int, ...],
) -> dict[int, int]:
    """Return the natural lexical scope for each reduction expression."""
    loop_ids = {range_.id for range_ in kernel.loop_ranges}
    dependencies = {
        id(expr): _reduction_dependencies(expr, reductions) for expr in reductions
    }
    placement: dict[int, int] = {}
    for expr in ordered:
        metadata = _reduction_metadata(expr)
        scope = _scope_for_refs(
            _axis_refs(metadata.value, loop_ids), kernel, bindings, loop_axes
        )
        scope = max(
            scope,
            max((placement[id(dep)] for dep in dependencies[id(expr)]), default=scope),
        )
        placement[id(expr)] = scope
    return placement


def _store_placement(
    kernel: RangeKernel,
    store_index: int,
    reductions: tuple[Expr, ...],
    placement: dict[int, int],
    bindings: dict[int, RangeBinding],
    loop_axes: tuple[int, ...],
) -> int:
    """Return a store's axis scope merged with all reduction dependencies."""
    loop_ids = {range_.id for range_ in kernel.loop_ranges}
    store = kernel.stores[store_index]
    axis_scope = _scope_for_refs(
        _axis_refs_many((store.value, *store.indices), loop_ids),
        kernel,
        bindings,
        loop_axes,
    )
    dependent_scope = max(
        (
            placement[id(expr)]
            for expr in _reductions_in_roots((store.value, *store.indices), reductions)
        ),
        default=axis_scope,
    )
    return max(axis_scope, dependent_scope)


def _make_body(
    kernel: RangeKernel,
    axes: tuple[ScheduledAxis, ...],
    bindings: tuple[RangeBinding, ...],
) -> Block:
    binding_map = _range_bindings(kernel, bindings)
    reductions = _discover_reductions(kernel)
    ordered = _topological_reductions(reductions)
    loop_axes = _serial_loop_axes(kernel, axes, binding_map)

    placement = _reduction_placements(
        kernel, reductions, ordered, binding_map, loop_axes
    )

    reduction_ids = {id(expr): index for index, expr in enumerate(ordered)}
    statements: list[list[ScheduledStmt]] = [[] for _ in range(len(loop_axes) + 1)]
    for expr in ordered:
        metadata = _reduction_metadata(expr)
        reduction_axis_ids = tuple(
            axis_id
            for range_ in metadata.ranges
            for axis_id in binding_map[range_.id].axis_ids
        )
        statements[placement[id(expr)]].append(
            ComputeReduction(reduction_ids[id(expr)], expr, reduction_axis_ids)
        )

    for store_index, store in enumerate(kernel.stores):
        scope = _store_placement(
            kernel,
            store_index,
            reductions,
            placement,
            binding_map,
            loop_axes,
        )
        statements[scope].append(WriteStore(store_index))

    def nest(depth: int) -> Block:
        current = list(statements[depth])
        if depth < len(loop_axes):
            current.append(For(loop_axes[depth], nest(depth + 1)))
        return Block(tuple(current))

    return nest(0)


def _axis_refs_many(roots: Iterable[Expr], loop_ids: set[int]) -> set[int]:
    result: set[int] = set()
    for root in roots:
        result.update(_axis_refs(root, loop_ids))
    return result


def _reductions_in_roots(roots: Iterable[Expr], reductions: tuple[Expr, ...]) -> tuple[Expr, ...]:
    result: list[Expr] = []
    for root in roots:
        for expr in _walk_expr(root):
            if expr.op in {ExprOp.REDUCE, ExprOp.ARG_REDUCE} and any(
                expr is item for item in reductions
            ) and not any(expr is item for item in result):
                result.append(expr)
    return tuple(result)


def schedule_kernel(
    kernel: RangeKernel,
    *,
    input_buffer_ids: Iterable[int],
    output_buffer_ids: Iterable[int],
    policy: KernelSchedulePolicy | None = None,
) -> ScheduledKernelIR:
    """Plan one validated ``RangeKernel`` using a backend-owned axis policy."""
    if not isinstance(kernel, RangeKernel):
        raise TypeError("kernel must be a RangeKernel")
    kernel.validate()
    selected = _normalize_policy(policy)
    if not isinstance(getattr(selected, "name", None), str):
        raise TypeError("schedule policy name must be a string")
    planner = getattr(selected, "plan_axes", None)
    if not callable(planner):
        raise TypeError("schedule policy must provide plan_axes(kernel)")
    plan = planner(kernel)
    if not isinstance(plan, AxisPlan):
        raise TypeError("schedule policy plan_axes must return an AxisPlan")
    _validate_axis_plan(kernel, plan)
    scheduled = ScheduledKernelIR(
        kernel,
        tuple(input_buffer_ids),
        tuple(output_buffer_ids),
        plan.axes,
        plan.bindings,
        _make_body(kernel, plan.axes, plan.bindings),
    )
    scheduled.validate()
    return scheduled


def _schedule_type() -> type[object]:
    """Import Schedule lazily so the per-kernel seam never imports backends."""
    from ..ir import Schedule

    return Schedule


def _buffer_ids_for_kernel(
    schedule: object, kernel: RangeKernel
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    schedule_type = _schedule_type()
    if not isinstance(schedule, schedule_type):
        raise TypeError("schedule must be a Schedule")
    owned_schedule = cast("Schedule", schedule)
    if not any(kernel is candidate for candidate in owned_schedule.kernels):
        raise ValueError("kernel is not owned by the supplied Schedule")

    def resolve(nodes: tuple[object, ...], kind: str) -> tuple[int, ...]:
        result: list[int] = []
        for node in nodes:
            matches = [
                index
                for index, buffer in enumerate(owned_schedule.buffers)
                if buffer.node is node
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"{kind} TensorNode is not represented exactly once by the Schedule buffers"
                )
            result.append(matches[0])
        return tuple(result)

    return resolve(kernel.inputs, "input"), resolve(kernel.outputs, "output")


def resolve_buffer_ids(
    schedule: object, kernel: RangeKernel
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Resolve a kernel's input/output IDs in global ``Schedule.buffers`` order.

    Matching is intentionally by ``TensorNode`` identity, not structural
    equality.  A validated global schedule contains every loaded input that
    survives lowering (external inputs and materialized values); scalar
    constants and ``ARANGE`` sources are inline expressions and consequently
    do not occur in ``RangeKernel.inputs`` or consume a buffer ID.
    """
    schedule_type = _schedule_type()
    if not isinstance(schedule, schedule_type):
        raise TypeError("schedule must be a Schedule")
    owned_schedule = cast("Schedule", schedule)
    owned_schedule.validate()
    if not isinstance(kernel, RangeKernel):
        raise TypeError("kernel must be a RangeKernel")
    return _buffer_ids_for_kernel(owned_schedule, kernel)


def schedule_global(
    schedule: object,
    *,
    policy: KernelSchedulePolicy | None = None,
) -> tuple[ScheduledKernelIR, ...]:
    """Schedule every kernel in a validated global ``Schedule``.

    ``Schedule`` is already topologically ordered, so iteration order is
    retained verbatim and its dependency records remain owned by the caller.
    This helper only creates independent per-kernel IR values.
    """
    schedule_type = _schedule_type()
    if not isinstance(schedule, schedule_type):
        raise TypeError("schedule must be a Schedule")
    owned_schedule = cast("Schedule", schedule)
    owned_schedule.validate()
    result: list[ScheduledKernelIR] = []
    for kernel in owned_schedule.kernels:
        input_ids, output_ids = _buffer_ids_for_kernel(owned_schedule, kernel)
        result.append(
            schedule_kernel(
                kernel,
                input_buffer_ids=input_ids,
                output_buffer_ids=output_ids,
                policy=policy,
            )
        )
    return tuple(result)


def _validate_binding_extent(binding: RangeBinding, axes: dict[int, ScheduledAxis]) -> None:
    if any(axes[axis_id].extent == 0 for axis_id in binding.axis_ids):
        # An empty physical iteration has no coordinate which can violate the
        # logical extent, including the useful zero-sized-kernel case.
        return
    minimum = binding.offset
    maximum = binding.offset
    for axis_id, stride in zip(binding.axis_ids, binding.strides):
        extent = axes[axis_id].extent
        if extent:
            if stride >= 0:
                maximum += (extent - 1) * stride
            else:
                minimum += (extent - 1) * stride
        else:
            minimum = maximum = binding.offset
    if (minimum < 0 or maximum >= binding.extent) and not binding.needs_mask:
        raise ValueError(
            f"binding for range r{binding.range_id} can exceed extent {binding.extent} without a mask"
        )


def _validate_axis_plan(kernel: RangeKernel, plan: AxisPlan) -> None:
    """Reject malformed policy output before constructing the common body."""
    axis_map: dict[int, ScheduledAxis] = {}
    for axis in plan.axes:
        if axis.id in axis_map:
            raise ValueError(f"duplicate scheduled axis id {axis.id}")
        axis_map[axis.id] = axis
    binding_map: dict[int, RangeBinding] = {}
    for binding in plan.bindings:
        if binding.range_id in binding_map:
            raise ValueError(f"duplicate binding for range r{binding.range_id}")
        if any(axis_id not in axis_map for axis_id in binding.axis_ids):
            raise ValueError(
                f"binding for range r{binding.range_id} references an undeclared axis"
            )
        binding_map[binding.range_id] = binding
        _validate_binding_extent(binding, axis_map)
    logical = {range_.id: range_ for range_ in kernel.loop_ranges}
    for reduction in _discover_reductions(kernel):
        for range_ in _reduction_metadata(reduction).ranges:
            logical[range_.id] = range_
    if set(binding_map) != set(logical):
        raise ValueError("policy axis plan bindings do not cover source ranges")
    for range_id, range_ in logical.items():
        if binding_map[range_id].extent != range_.extent:
            raise ValueError(f"binding extent for range r{range_id} does not match source range")
    _validate_parallel_candidates(kernel, plan.axes, binding_map)


def _validate_parallel_candidates(
    kernel: RangeKernel,
    axes: tuple[ScheduledAxis, ...],
    bindings: dict[int, RangeBinding],
) -> None:
    candidates = tuple(axis for axis in axes if axis.parallel_candidate)
    if len(candidates) > 1:
        raise ValueError("scheduled axis plan may contain at most one parallel candidate")
    if not candidates:
        return
    candidate = candidates[0]
    if candidate.binding is not AxisBinding.SERIAL:
        raise ValueError("parallel candidate must retain SERIAL coordinate binding")
    if candidate.extent <= 0:
        raise ValueError("parallel candidate extent must be positive")
    logical_ids = tuple(range_.id for range_ in kernel.loop_ranges)
    if not logical_ids or candidate.id != logical_ids[0]:
        raise ValueError("parallel candidate must be the outermost logical loop axis")
    reduction_ids = {
        range_.id
        for reduction in _discover_reductions(kernel)
        for range_ in _reduction_metadata(reduction).ranges
    }
    if candidate.id in reduction_ids:
        raise ValueError("reduction axes cannot be parallel candidates")
    binding = bindings.get(candidate.id)
    if binding is None or candidate.id not in binding.axis_ids:
        raise ValueError("parallel candidate must bind its logical loop axis")


def _flatten_statements(block: Block) -> tuple[tuple[ScheduledStmt, int], ...]:
    result: list[tuple[ScheduledStmt, int]] = []

    def visit(current: Block, depth: int) -> None:
        for statement in current.statements:
            result.append((statement, depth))
            if isinstance(statement, For):
                visit(statement.body, depth + 1)

    visit(block, 0)
    return tuple(result)


def _validate_body(
    scheduled: ScheduledKernelIR,
    source_reductions: tuple[Expr, ...],
    binding_map: dict[int, RangeBinding],
    axis_map: dict[int, ScheduledAxis],
    loop_axes: tuple[int, ...],
) -> None:
    statements = _flatten_statements(scheduled.body)
    reductions_seen: list[Expr] = []
    result_ids: set[int] = set()
    stores: list[int] = []
    for statement, _depth in statements:
        if isinstance(statement, ComputeReduction):
            if not any(statement.expression is expr for expr in source_reductions):
                raise ValueError("reduction statement does not reference a source reduction")
            if statement.result_id in result_ids:
                raise ValueError(f"duplicate reduction result id {statement.result_id}")
            metadata = _reduction_metadata(statement.expression)
            expected_axes = tuple(
                axis_id
                for range_ in metadata.ranges
                for axis_id in binding_map[range_.id].axis_ids
            )
            if statement.axis_ids != expected_axes:
                raise ValueError(
                    f"reduction result {statement.result_id} axis bindings do not match declared ranges"
                )
            dependencies = _reduction_dependencies(statement.expression, source_reductions)
            if any(not any(dep is prior for prior in reductions_seen) for dep in dependencies):
                raise ValueError("reduction statements are not topologically ordered")
            result_ids.add(statement.result_id)
            reductions_seen.append(statement.expression)
        elif isinstance(statement, WriteStore):
            if statement.store_index >= len(scheduled.source.stores):
                raise ValueError(f"store index {statement.store_index} is out of range")
            stores.append(statement.store_index)

    for_ids = [statement.axis_id for statement, _ in statements if isinstance(statement, For)]
    if for_ids != list(loop_axes):
        raise ValueError("for lexical nesting does not agree with axis order")
    if any(axis_map[axis_id].binding is not AxisBinding.SERIAL for axis_id in for_ids):
        raise ValueError("For statements may refer only to SERIAL axes")
    for statement, depth in statements:
        if isinstance(statement, For) and (
            depth >= len(loop_axes) or statement.axis_id != loop_axes[depth]
        ):
            raise ValueError("for lexical nesting does not agree with axis order")

    ordered_reductions = _topological_reductions(source_reductions)
    reduction_placements = _reduction_placements(
        scheduled.source,
        source_reductions,
        ordered_reductions,
        binding_map,
        loop_axes,
    )
    for statement, depth in statements:
        if isinstance(statement, ComputeReduction):
            expected_depth = reduction_placements[id(statement.expression)]
            if depth != expected_depth:
                raise ValueError(
                    f"reduction result {statement.result_id} is outside its computed lexical scope"
                )
        elif isinstance(statement, WriteStore):
            expected_depth = _store_placement(
                scheduled.source,
                statement.store_index,
                source_reductions,
                reduction_placements,
                binding_map,
                loop_axes,
            )
            if depth != expected_depth:
                raise ValueError(
                    f"store #{statement.store_index} is outside its computed lexical scope"
                )

    if len(reductions_seen) != len(source_reductions):
        raise ValueError("every source reduction must be computed exactly once")
    if any(
        not any(expr is seen for seen in reductions_seen) for expr in source_reductions
    ):
        raise ValueError("every source reduction must be computed exactly once")
    expected_stores = list(range(len(scheduled.source.stores)))
    if sorted(stores) != expected_stores or len(stores) != len(set(stores)):
        raise ValueError("every source store must be written exactly once")

    # The only references to reduction result IDs are the source expressions.
    # Walk each use in lexical order so a future hand-built statement tree cannot
    # silently use a reduction before its definition.
    defined: list[Expr] = []
    for statement, _depth in statements:
        if isinstance(statement, ComputeReduction):
            dependencies = _reduction_dependencies(statement.expression, source_reductions)
            if any(not any(dep is item for item in defined) for dep in dependencies):
                raise ValueError("reduction result used before definition")
            defined.append(statement.expression)
        elif isinstance(statement, WriteStore):
            store = scheduled.source.stores[statement.store_index]
            for expr in _reductions_in_roots((store.value, *store.indices), source_reductions):
                if not any(expr is item for item in defined):
                    raise ValueError("reduction result used before definition")


def validate_scheduled_kernel(scheduled: ScheduledKernelIR) -> None:
    """Validate all structural, identity, scope, and placement invariants."""
    if not isinstance(scheduled, ScheduledKernelIR):
        raise TypeError("scheduled kernel must be a ScheduledKernelIR")
    source = scheduled.source
    try:
        source.validate()
    except AttributeError as error:
        raise ValueError("source is not a valid RangeKernel") from error
    if len(scheduled.input_buffer_ids) != len(source.inputs):
        raise ValueError("input buffer ID count does not match source inputs")
    if len(scheduled.output_buffer_ids) != len(source.outputs):
        raise ValueError("output buffer ID count does not match source outputs")
    axes = scheduled.axes
    axis_map: dict[int, ScheduledAxis] = {}
    for axis in axes:
        if axis.id in axis_map:
            raise ValueError(f"duplicate scheduled axis id {axis.id}")
        axis_map[axis.id] = axis
    binding_map: dict[int, RangeBinding] = {}
    for binding in scheduled.bindings:
        if binding.range_id in binding_map:
            raise ValueError(f"duplicate binding for range r{binding.range_id}")
        if any(axis_id not in axis_map for axis_id in binding.axis_ids):
            raise ValueError(f"binding for range r{binding.range_id} references an undeclared axis")
        binding_map[binding.range_id] = binding
        _validate_binding_extent(binding, axis_map)

    reductions = _discover_reductions(source)
    logical_ranges: dict[int, Range] = {range_.id: range_ for range_ in source.loop_ranges}
    for reduction in reductions:
        for range_ in _reduction_metadata(reduction).ranges:
            logical_ranges[range_.id] = range_
    if set(binding_map) != set(logical_ranges):
        missing = sorted(set(logical_ranges) - set(binding_map))
        extra = sorted(set(binding_map) - set(logical_ranges))
        raise ValueError(f"range bindings do not match source ranges (missing={missing}, extra={extra})")
    for range_id, range_ in logical_ranges.items():
        if binding_map[range_id].extent != range_.extent:
            raise ValueError(f"binding extent for range r{range_id} does not match its logical range")
    _validate_parallel_candidates(source, axes, binding_map)

    loop_axes = _serial_loop_axes(source, axes, binding_map)
    _validate_body(scheduled, reductions, binding_map, axis_map, loop_axes)


def _binding_text(binding: RangeBinding) -> str:
    terms: list[str] = []
    if binding.offset:
        terms.append(str(binding.offset))
    for axis_id, stride in zip(binding.axis_ids, binding.strides):
        if stride == 0:
            continue
        term = f"s{axis_id}" if stride == 1 else f"{stride}*s{axis_id}"
        terms.append(term)
    return "+".join(terms) if terms else "0"


def render_scheduled_kernel(scheduled: ScheduledKernelIR) -> str:
    """Render stable compact text without object addresses."""
    scheduled.validate()
    binding_by_axis: dict[int, list[str]] = {}
    for binding in scheduled.bindings:
        text = f"r{binding.range_id}={_binding_text(binding)}"
        binding_by_axis.setdefault(binding.axis_ids[0], []).append(text)
    lines = [
        (
            f"scheduled kernel inputs=[{', '.join(map(str, scheduled.input_buffer_ids))}] "
            f"outputs=[{', '.join(map(str, scheduled.output_buffer_ids))}]"
        )
    ]
    for axis in scheduled.axes:
        binds = ""
        if axis.id in binding_by_axis:
            binds = " binds " + ", ".join(binding_by_axis[axis.id])
        lines.append(
            f"  axis s{axis.id} {axis.binding.name.lower()} extent={axis.extent}{binds}"
        )

    def render_block(block: Block, indent: str) -> None:
        for statement in block.statements:
            if isinstance(statement, For):
                lines.append(f"{indent}for s{statement.axis_id}:")
                render_block(statement.body, indent + "  ")
            elif isinstance(statement, ComputeReduction):
                metadata = _reduction_metadata(statement.expression)
                op = metadata.op.name if isinstance(metadata, Reduce) else "ARG_REDUCE"
                axes_text = ", ".join(f"s{axis_id}" for axis_id in statement.axis_ids)
                lines.append(
                    f"{indent}reduce v{statement.result_id} = {op} axes=[{axes_text}]"
                )
            else:
                assert isinstance(statement, WriteStore)
                lines.append(f"{indent}store #{statement.store_index}")

    render_block(scheduled.body, "  ")
    return "\n".join(lines)


__all__ = [
    "AxisBinding",
    "AxisPlan",
    "Block",
    "ComputeReduction",
    "For",
    "KernelSchedulePolicy",
    "RangeBinding",
    "ScheduledAxis",
    "ScheduledKernelIR",
    "ScheduledStmt",
    "SerialSchedulePolicy",
    "WriteStore",
    "render_scheduled_kernel",
    "schedule_kernel",
    "validate_scheduled_kernel",
]
