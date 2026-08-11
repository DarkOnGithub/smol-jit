"""Backend-owned axis planning for Triton."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral
from typing import Literal

from core.tensor.dtypes import is_float_dtype
from schedule.fusion.ir import (
    BoundsPolicy,
    Expr,
    ExprOp,
    Load,
    Range,
    RangeKernel,
    Reduce,
    ReduceOp,
)
from schedule.kernel.scheduled import (
    AxisBinding,
    AxisPlan,
    RangeBinding,
    ScheduledAxis,
    SerialSchedulePolicy,
)

_MAX_MAP_PROGRAM_RANK = 3
_MIN_PROFITABLE_MAP_EXTENT = 128


def _axis_range_ids(expression: Expr, result: set[int]) -> None:
    """Collect logical ranges referenced by an expression by identity."""
    if expression.op is ExprOp.AXIS and isinstance(expression.arg, Range):
        result.add(expression.arg.id)
    for child in expression.inputs:
        _axis_range_ids(child, result)


def _eligible_output_range(kernel: RangeKernel) -> int | None:
    """Return the innermost loop range used by an output index, if any."""
    indexed_ranges: set[int] = set()
    for store in kernel.stores:
        for index in store.indices:
            _axis_range_ids(index, indexed_ranges)

    # ``loop_ranges`` is already the semantic outer-to-inner order.  Selecting
    # from it, rather than iterating a set, keeps policy output deterministic.
    for range_ in reversed(kernel.loop_ranges):
        if range_.id in indexed_ranges:
            return range_.id
    return None


def _reduction_values(kernel: RangeKernel) -> tuple[Expr, ...]:
    """Discover reductions in stable DAG identity order without importing scheduling."""
    roots = tuple(kernel.values) + tuple(
        root
        for store in kernel.stores
        for root in (store.value, *store.indices, store.flat_offset)
        if root is not None
    )
    seen: set[int] = set()
    reductions: list[Expr] = []

    def visit(expression: Expr) -> None:
        identity = id(expression)
        if identity in seen:
            return
        seen.add(identity)
        if expression.op in {ExprOp.REDUCE, ExprOp.ARG_REDUCE}:
            reductions.append(expression)
        for child in expression.inputs:
            visit(child)

    for root in roots:
        visit(root)
    return tuple(reductions)


def _output_range_ids(kernel: RangeKernel) -> tuple[int, ...]:
    """Return loop ranges used by one of the kernel's output coordinates."""
    referenced: set[int] = set()
    for store in kernel.stores:
        for index in store.indices:
            _axis_range_ids(index, referenced)
    return tuple(range_.id for range_ in kernel.loop_ranges if range_.id in referenced)


def _output_store_indices_are_identity(kernel: RangeKernel) -> bool:
    """Require direct logical output coordinates for exact once-only stores."""
    for store in kernel.stores:
        for index in store.indices:
            if index.op is ExprOp.AXIS:
                continue
            if (
                index.op is ExprOp.CONST
                and index.dtype.kind in {"i", "u"}
                and index.arg == 0
            ):
                continue
            return False
    return True


def _positive_integer_constant(value: Expr) -> bool:
    """Whether ``value`` is a statically representable positive integer."""
    if value.op is not ExprOp.CONST or value.dtype.kind not in {"i", "u"}:
        return False
    return isinstance(value.arg, Integral) and int(value.arg) > 0


def _map_expression_is_status_safe(
    root: Expr,
    *,
    role: Literal["value", "index"] = "value",
    roles: dict[int, set[str]] | None = None,
) -> bool:
    """Prove that a map expression has no order-sensitive error publication.

    Load metadata is the source of truth for role provenance: load indices and
    bounds-check indices are address expressions, while load predicates are
    values.  ``roles`` is shared across kernel roots so a hash-consed DIV/MOD
    reached from both a store index and a store value is rejected by the value
    traversal.  Triton's floor DIV/MOD helpers publish only for a zero divisor;
    a direct positive integer divisor therefore proves both no publication and
    no signed-overflow case in their quotient/remainder sequence.
    """
    seen_roles = {} if roles is None else roles

    def visit(value: Expr, current_role: Literal["value", "index"]) -> bool:
        identity = id(value)
        value_roles = seen_roles.setdefault(identity, set())
        if current_role in value_roles:
            return True
        if value_roles and value.op in {ExprOp.CAST, ExprOp.DIV, ExprOp.MOD}:
            # A node shared by an address expression and a value expression
            # has ambiguous status/laziness provenance.  Do not let the
            # broader floating-point allowlist make that boundary parallel.
            return False
        value_roles.add(current_role)

        if value.op in {ExprOp.REDUCE, ExprOp.ARG_REDUCE}:
            return False
        if value.op is ExprOp.CAST and (
            len(value.inputs) != 1
            or not is_float_dtype(value.dtype)
            or not is_float_dtype(value.inputs[0].dtype)
        ):
            return False
        if value.op in {ExprOp.DIV, ExprOp.MOD}:
            if current_role == "index":
                if (
                    len(value.inputs) != 2
                    or value.dtype.kind not in {"i", "u"}
                    or value.inputs[0].dtype.kind not in {"i", "u"}
                    or not _positive_integer_constant(value.inputs[1])
                ):
                    return False
            elif not (
                value.op is ExprOp.DIV
                and len(value.inputs) == 2
                and is_float_dtype(value.dtype)
                and is_float_dtype(value.inputs[0].dtype)
                and is_float_dtype(value.inputs[1].dtype)
            ):
                return False
        if value.op is ExprOp.LOAD and isinstance(value.arg, Load):
            if any(check.policy is BoundsPolicy.ERROR for check in value.arg.bounds_checks):
                return False
            if not all(visit(index, "index") for index in value.arg.indices):
                return False
            if value.arg.flat_offset is not None and not visit(
                value.arg.flat_offset, "index"
            ):
                return False
            if value.arg.predicate is not None and not visit(
                value.arg.predicate, "value"
            ):
                return False
            return all(
                visit(check.index, "index") for check in value.arg.bounds_checks
            )
        return all(visit(child, current_role) for child in value.inputs)

    return visit(root, role)


def _reduction_free_map_plan(
    kernel: RangeKernel,
    block_size: int,
) -> AxisPlan | None:
    """Build the bounded multidimensional program plan for a pure map."""
    if len(kernel.stores) != 1 or len(kernel.outputs) != 1:
        return None
    store = kernel.stores[0]
    if store.output is not kernel.outputs[0] or _reduction_values(kernel):
        return None
    if (
        not kernel.loop_ranges
        or any(range_.extent <= 0 for range_ in kernel.loop_ranges)
        or any(dim <= 0 for dim in kernel.outputs[0].shape)
    ):
        return None
    roles: dict[int, set[str]] = {}
    for root in (*kernel.values, store.value):
        if not _map_expression_is_status_safe(root, roles=roles):
            return None
    for root in store.indices:
        if not _map_expression_is_status_safe(root, role="index", roles=roles):
            return None
    if store.flat_offset is not None and not _map_expression_is_status_safe(
        store.flat_offset, role="index", roles=roles
    ):
        return None
    if not _output_store_indices_are_identity(kernel):
        return None

    logical_ids = tuple(range_.id for range_ in kernel.loop_ranges)
    indexed_ids: list[int] = []
    for index in store.indices:
        referenced: set[int] = set()
        _axis_range_ids(index, referenced)
        if len(referenced) > 1:
            return None
        indexed_ids.extend(sorted(referenced))
    if tuple(indexed_ids) != logical_ids:
        return None
    output_ids = _output_range_ids(kernel)
    if output_ids != logical_ids:
        return None
    candidate_ranges = tuple(
        range_
        for range_ in kernel.loop_ranges
        if range_.extent >= max(block_size, _MIN_PROFITABLE_MAP_EXTENT)
    )
    if not candidate_ranges:
        return None
    # max() is stable for ties, so the later logical range wins and preserves
    # the historical preference for the innermost output dimension.
    target = max(
        enumerate(candidate_ranges), key=lambda item: (item[1].extent, item[0])
    )[1]
    target_program_extent = (target.extent + block_size - 1) // block_size
    promoted_ranges = tuple(
        range_
        for range_ in kernel.loop_ranges
        if range_.extent > 1
        and (range_.id != target.id or target_program_extent > 1)
    )
    if len(promoted_ranges) > _MAX_MAP_PROGRAM_RANK:
        return None

    axis_id_by_range: dict[int, tuple[int, ...]] = {}
    axes: list[ScheduledAxis] = []
    for range_ in kernel.loop_ranges:
        if range_.extent <= 1:
            axis_id = len(axes)
            axes.append(ScheduledAxis(axis_id, range_.extent, AxisBinding.SERIAL))
            axis_id_by_range[range_.id] = (axis_id,)
    for range_ in promoted_ranges:
        axis_id = len(axes)
        extent = target_program_extent if range_.id == target.id else range_.extent
        axes.append(ScheduledAxis(axis_id, extent, AxisBinding.PROGRAM))
        axis_id_by_range[range_.id] = (axis_id,)
    lane_id = len(axes)
    axes.append(ScheduledAxis(lane_id, block_size, AxisBinding.LANE))
    target_program_axes = axis_id_by_range.get(target.id, ())
    axis_id_by_range[target.id] = (*target_program_axes, lane_id)

    bindings: list[RangeBinding] = []
    for range_ in kernel.loop_ranges:
        mapped_axes = axis_id_by_range[range_.id]
        if range_.id == target.id:
            target_strides = (block_size, 1) if target_program_axes else (1,)
            bindings.append(
                RangeBinding(
                    range_id=range_.id,
                    axis_ids=mapped_axes,
                    strides=target_strides,
                    offset=0,
                    extent=range_.extent,
                    needs_mask=(range_.extent % block_size) != 0,
                )
            )
        else:
            bindings.append(
                RangeBinding(
                    range_id=range_.id,
                    axis_ids=mapped_axes,
                    strides=(1,),
                    offset=0,
                    extent=range_.extent,
                )
            )
    return AxisPlan(tuple(axes), tuple(bindings))


def _structural_update_shapes_supported(expression: Expr, lane_range_id: int) -> bool:
    """Prove the update has shapes representable by one physical lane axis.

    The common linearizer can broadcast a scalar branch when the other branch
    already has the lane shape, but it cannot broadcast two scalar SELECT
    branches to a lane-valued condition.  The same distinction applies to a
    lane predicate or bounds check on a scalar load offset.  Rejecting those
    cases here keeps the backend-only structural fast path fail-closed while
    leaving the exhaustive fallback untouched.
    """
    cache: dict[int, tuple[bool, bool]] = {}
    visiting: set[int] = set()

    def visit(value: Expr) -> tuple[bool, bool]:
        identity = id(value)
        cached = cache.get(identity)
        if cached is not None:
            return cached
        if identity in visiting:
            return False, False
        visiting.add(identity)

        if value.op is ExprOp.AXIS:
            result = True, isinstance(value.arg, Range) and value.arg.id == lane_range_id
        elif value.op is ExprOp.CONST:
            result = True, False
        elif value.op is ExprOp.LOAD and isinstance(value.arg, Load):
            load = value.arg
            indices = load.indices + (
                () if load.flat_offset is None else (load.flat_offset,)
            )
            index_results = tuple(visit(index) for index in indices)
            supported = all(item[0] for item in index_results)
            lane = any(item[1] for item in index_results)
            if load.predicate is not None:
                predicate_supported, predicate_lane = visit(load.predicate)
                supported = supported and predicate_supported
                if predicate_lane and not lane:
                    supported = False
            for check in load.bounds_checks:
                check_supported, check_lane = visit(check.index)
                supported = supported and check_supported
                if check_lane and not lane:
                    supported = False
            result = supported, lane
        elif value.op is ExprOp.SELECT and len(value.inputs) == 3:
            condition_supported, condition_lane = visit(value.inputs[0])
            true_supported, true_lane = visit(value.inputs[1])
            false_supported, false_lane = visit(value.inputs[2])
            supported = condition_supported and true_supported and false_supported
            # The common linearizer closes a lane predicate selecting between
            # two scalar branches by explicitly broadcasting both branches
            # to the predicate's one-dimensional shape before SELECT.
            result = supported, condition_lane or true_lane or false_lane
        elif value.op in {ExprOp.REDUCE, ExprOp.ARG_REDUCE}:
            # Nested reductions are independently rejected by the structural
            # reduction count; treating one here as unsupported is defensive.
            result = False, False
        else:
            child_results = tuple(visit(child) for child in value.inputs)
            result = all(item[0] for item in child_results), any(
                item[1] for item in child_results
            )

        visiting.remove(identity)
        cache[identity] = result
        return result

    return visit(expression)[0]


def _structural_contraction(
    kernel: RangeKernel,
) -> tuple[tuple[int, ...], int, int] | None:
    """Return ``(output ranges, K range, physical K)`` for the bounded lane.

    This is deliberately a source-IR-only proof.  The common linearizer already
    knows how to lower a single all-LANE SUM/MAX reduction, including its
    reduction identity and tail mask; the Triton policy only decides when that
    existing representation is truthful.
    """
    reductions = _reduction_values(kernel)
    if len(reductions) != 1:
        return None
    reduction = reductions[0]
    if reduction.op is not ExprOp.REDUCE:
        return None
    metadata = reduction.arg
    if not isinstance(metadata, Reduce) or metadata.op not in {ReduceOp.SUM, ReduceOp.MAX}:
        return None
    ranges = metadata.ranges
    if len(ranges) != 1:
        return None
    reduction_range = ranges[0]
    if reduction_range.extent < 128 or reduction_range.extent > 4096:
        return None
    if len(kernel.stores) != 1:
        return None

    output_ids = set(_output_range_ids(kernel))
    output_ranges = tuple(range_ for range_ in kernel.loop_ranges if range_.id in output_ids)
    if any(range_.extent <= 0 for range_ in output_ranges):
        return None
    output_range_ids = tuple(range_.id for range_ in output_ranges if range_.extent > 1)
    if not output_range_ids or len(output_range_ids) > 3:
        return None

    # A contraction update must vary with every non-singleton output
    # coordinate.  Singleton coordinates are harmless broadcast dimensions.
    update_ranges: set[int] = set()
    _axis_range_ids(metadata.value, update_ranges)
    if reduction_range.id not in update_ranges:
        return None
    if not _structural_update_shapes_supported(metadata.value, reduction_range.id):
        return None
    loop_ranges = {range_.id: range_ for range_ in kernel.loop_ranges}
    if any(
        loop_ranges[range_id].extent > 1 and range_id not in update_ranges
        for range_id in output_range_ids
    ):
        return None

    # Do not turn an unrelated loop into an implicit contraction coordinate.
    # Such kernels remain on the exhaustive serial/output-blocking path.
    if any(
        range_.extent > 1
        and range_.id in update_ranges
        and range_.id not in output_range_ids
        for range_ in kernel.loop_ranges
    ):
        return None

    physical_k = 1 << (reduction_range.extent - 1).bit_length()
    return output_range_ids, reduction_range.id, physical_k


def _contraction_plan(
    baseline: AxisPlan,
    output_range_ids: tuple[int, ...],
    reduction_range_id: int,
    lane_extent: int,
) -> AxisPlan:
    """Remap the direct serial baseline to PROGRAM outputs and one LANE K."""
    output_ids = set(output_range_ids)
    axes: list[ScheduledAxis] = []
    bindings: list[RangeBinding] = []
    for axis_id, binding in enumerate(baseline.bindings):
        if binding.range_id in output_ids:
            physical_binding = AxisBinding.PROGRAM
            physical_extent = binding.extent
        elif binding.range_id == reduction_range_id:
            physical_binding = AxisBinding.LANE
            physical_extent = lane_extent
        else:
            physical_binding = AxisBinding.SERIAL
            physical_extent = binding.extent
        axes.append(ScheduledAxis(axis_id, physical_extent, physical_binding))
        bindings.append(
            RangeBinding(
                binding.range_id,
                (axis_id,),
                (1,),
                binding.offset,
                binding.extent,
                binding.range_id == reduction_range_id
                and binding.extent != lane_extent,
            )
        )
    return AxisPlan(tuple(axes), tuple(bindings))


def _target_has_unrepresentable_reduction_shape(
    kernel: RangeKernel, target_range_id: int
) -> bool:
    """Conservatively identify reductions which cannot keep one open lane.

    Stage B supports a serial reduction over K with one non-reduced output
    lane.  A target which is itself one of a reduction's logical axes would
    require a mixed SERIAL/LANE reduction, which is intentionally rejected by
    the common linear lowering.  Other ordinary GPT/output reductions are
    representable and must not use the old PROGRAM-only plan.
    """
    for reduction in _reduction_values(kernel):
        metadata = reduction.arg
        ranges = getattr(metadata, "ranges", ())
        if target_range_id in {range_.id for range_ in ranges}:
            return True
    return False


@dataclass(frozen=True, slots=True)
class TritonSchedulePolicy:
    """Bounded map/contraction policy with exhaustive fallback.

    Eligible reduction-free maps promote independent output ranges to PROGRAM
    axes and block one large range with one padded LANE axis.  Eligible
    contractions map output coordinates to PROGRAM axes and their single
    reduction range to one padded LANE axis.  Other kernels retain the
    historical innermost-output blocking policy.  Program and lane axes are
    descriptive Scheduled IR bindings; they are not Triton launch or source
    constructs.
    """

    block_size: int = 128
    name: str = field(init=False, default="triton")

    def __post_init__(self) -> None:
        if (
            not isinstance(self.block_size, int)
            or isinstance(self.block_size, bool)
            or self.block_size <= 0
        ):
            raise ValueError("block_size must be a positive integer")

    def plan_axes(self, kernel: RangeKernel) -> AxisPlan:
        """Plan serial axes, blocking one eligible output range."""
        baseline = SerialSchedulePolicy().plan_axes(kernel)

        # Prefer the bounded contraction shape before the historical output
        # blocker.  The physical K extent is independently padded to a power
        # of two; the common linearizer consumes the resulting lane binding and
        # applies the source reduction identity to inactive lanes.
        structural = _structural_contraction(kernel)
        if structural is not None:
            output_range_ids, reduction_range_id, lane_extent = structural
            return _contraction_plan(
                baseline,
                output_range_ids,
                reduction_range_id,
                lane_extent,
            )

        map_plan = _reduction_free_map_plan(kernel, self.block_size)
        if map_plan is not None:
            return map_plan

        target_range_id = _eligible_output_range(kernel)

        # Scalar and zero-rank kernels have no output loop to map to a launch
        # grid.  Retaining the serial plan is the specified correctness path.
        if target_range_id is None:
            return baseline

        target_binding = next(
            binding
            for binding in baseline.bindings
            if binding.range_id == target_range_id
        )
        extent = target_binding.extent
        if extent <= 0:
            return baseline
        # A target which is itself a reduction axis cannot be safely blocked:
        # PROGRAM binding would leave that reduction axis in an invalid
        # partially-vectorized plan.  The common serial baseline is the only
        # honest fallback.  Ordinary output reductions use PROGRAM+LANE.
        if _target_has_unrepresentable_reduction_shape(kernel, target_range_id):
            return baseline
        program_extent = (extent + self.block_size - 1) // self.block_size

        axis_ids: dict[int, tuple[int, ...]] = {}
        axes: list[ScheduledAxis] = []
        for binding in baseline.bindings:
            if binding is target_binding:
                program_id = len(axes)
                lane_id = program_id + 1
                axes.extend(
                    (
                        ScheduledAxis(
                            program_id, program_extent, AxisBinding.PROGRAM
                        ),
                        ScheduledAxis(lane_id, self.block_size, AxisBinding.LANE),
                    )
                )
                axis_ids[binding.range_id] = (program_id, lane_id)
            else:
                axis_id = len(axes)
                axes.append(
                    ScheduledAxis(axis_id, binding.extent, AxisBinding.SERIAL)
                )
                axis_ids[binding.range_id] = (axis_id,)

        bindings: list[RangeBinding] = []
        for binding in baseline.bindings:
            if binding.range_id == target_range_id:
                bindings.append(
                    RangeBinding(
                        range_id=binding.range_id,
                        axis_ids=axis_ids[binding.range_id],
                        strides=(self.block_size, 1),
                        offset=binding.offset,
                        extent=binding.extent,
                        needs_mask=(extent % self.block_size) != 0,
                    )
                )
            else:
                bindings.append(
                    RangeBinding(
                        range_id=binding.range_id,
                        axis_ids=axis_ids[binding.range_id],
                        strides=binding.strides,
                        offset=binding.offset,
                        extent=binding.extent,
                        needs_mask=binding.needs_mask,
                    )
                )

        return AxisPlan(axes=tuple(axes), bindings=tuple(bindings))


__all__ = ["TritonSchedulePolicy"]
