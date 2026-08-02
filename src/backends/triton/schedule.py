"""Fixed-block, backend-neutral axis planning for Triton."""

from __future__ import annotations

from dataclasses import dataclass, field

from schedule.fusion.ir import Expr, ExprOp, Range, RangeKernel
from schedule.kernel.scheduled import (
    AxisBinding,
    AxisPlan,
    KernelSchedulePolicy,
    RangeBinding,
    ScheduledAxis,
    SerialSchedulePolicy,
)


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
        for root in (store.value, *store.indices)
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
    """Minimal fixed-block Triton policy.

    Only the innermost output loop is blocked.  Program and lane axes are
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
        baseline_policy: KernelSchedulePolicy = SerialSchedulePolicy()
        baseline = baseline_policy.plan_axes(kernel)
        target_range_id = _eligible_output_range(kernel)

        # Scalar and zero-rank kernels have no output loop to map to a launch
        # grid.  Retaining the serial plan is the specified correctness path.
        if target_range_id is None:
            return baseline

        target_binding = next(
            (
                binding
                for binding in baseline.bindings
                if binding.range_id == target_range_id
            ),
            None,
        )
        if target_binding is None or len(target_binding.axis_ids) != 1:
            # The baseline currently binds each range directly.  Keep this
            # fallback conservative if that common implementation evolves.
            return baseline

        old_axis_id = target_binding.axis_ids[0]
        old_axis = next(
            (axis for axis in baseline.axes if axis.id == old_axis_id), None
        )
        if old_axis is None or old_axis.binding is not AxisBinding.SERIAL:
            return baseline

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

        # Renumber in physical outer-to-inner order.  This leaves IDs compact
        # and makes the inserted PROGRAM/LANE pair stable in rendered IR.
        axis_id_map: dict[int, int] = {}
        axes: list[ScheduledAxis] = []
        program_id = -1
        lane_id = -1
        for axis in baseline.axes:
            if axis.id == old_axis_id:
                program_id = len(axes)
                axes.append(
                    ScheduledAxis(
                        id=program_id,
                        extent=program_extent,
                        binding=AxisBinding.PROGRAM,
                    )
                )
                lane_id = len(axes)
                axes.append(
                    ScheduledAxis(
                        id=lane_id,
                        extent=self.block_size,
                        binding=AxisBinding.LANE,
                    )
                )
            else:
                new_id = len(axes)
                axis_id_map[axis.id] = new_id
                axes.append(
                    ScheduledAxis(
                        id=new_id,
                        extent=axis.extent,
                        binding=axis.binding,
                    )
                )

        if program_id < 0 or lane_id < 0:
            return baseline

        bindings: list[RangeBinding] = []
        for binding in baseline.bindings:
            if binding.range_id == target_range_id:
                bindings.append(
                    RangeBinding(
                        range_id=binding.range_id,
                        axis_ids=(program_id, lane_id),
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
                        axis_ids=tuple(axis_id_map[axis_id] for axis_id in binding.axis_ids),
                        strides=binding.strides,
                        offset=binding.offset,
                        extent=binding.extent,
                        needs_mask=binding.needs_mask,
                    )
                )

        return AxisPlan(axes=tuple(axes), bindings=tuple(bindings))


__all__ = ["TritonSchedulePolicy"]
