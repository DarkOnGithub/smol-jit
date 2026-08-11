"""Axis planning for the C backend.

This module deliberately stops at the backend-neutral scheduled-kernel IR.
The C policy keeps canonical serial loops and marks the outer output loop as
an OpenMP candidate; the Linear IR proof is authoritative.
"""

from __future__ import annotations

from dataclasses import replace

from core.tensor.dtypes import is_float_dtype, is_integer_dtype
from schedule.fusion.ir import Expr, ExprOp, Load, RangeKernel
from schedule.kernel.scheduled import AxisPlan, SerialSchedulePolicy

C_OPENMP_MIN_WORK = 1_000_000


def _bounded_product(extents: tuple[int, ...]) -> int:
    result = 1
    for extent in extents:
        if type(extent) is not int or extent <= 0:
            return 0
        if result >= C_OPENMP_MIN_WORK or result > C_OPENMP_MIN_WORK // extent:
            return C_OPENMP_MIN_WORK
        result *= extent
    return result


def c_openmp_work_estimate(
    output_extents: tuple[int, ...],
    reduction_lifecycles: tuple[tuple[int, ...], ...] = (),
) -> int:
    """Return the bounded backend-owned static work estimate."""
    if any(
        not lifecycle
        or any(type(extent) is not int or extent <= 0 for extent in lifecycle)
        for lifecycle in reduction_lifecycles
    ):
        return 0
    estimate = _bounded_product(output_extents)
    if not estimate:
        return 0
    if not reduction_lifecycles:
        return estimate
    reduction_work = 0
    for lifecycle in reduction_lifecycles:
        lifecycle_work = _bounded_product(lifecycle)
        if not lifecycle_work:
            return 0
        reduction_work = min(C_OPENMP_MIN_WORK, reduction_work + lifecycle_work)
    if estimate >= C_OPENMP_MIN_WORK or estimate > C_OPENMP_MIN_WORK // reduction_work:
        return C_OPENMP_MIN_WORK
    return estimate * reduction_work

class CSchedulePolicy(SerialSchedulePolicy):
    """Canonical serial planning; OpenMP legality is proved from Linear IR."""

    name = "c"

    def plan_axes(self, kernel: RangeKernel) -> AxisPlan:
        plan = super().plan_axes(kernel)
        output_extents = tuple(range_.extent for range_ in kernel.loop_ranges)
        if not 1 <= len(output_extents) <= 3:
            return plan
        reduction_lifecycles = _reduction_lifecycles(kernel)
        if (
            reduction_lifecycles is None
            or c_openmp_work_estimate(output_extents, reduction_lifecycles)
            < C_OPENMP_MIN_WORK
        ):
            return plan
        outer = kernel.loop_ranges[0].id
        return AxisPlan(
            tuple(
                replace(axis, parallel_candidate=axis.id == outer)
                for axis in plan.axes
            ),
            plan.bindings,
        )


def _reduction_lifecycles(
    kernel: RangeKernel,
) -> tuple[tuple[int, ...], ...] | None:
    seen: set[int] = set()
    reductions: list[tuple[int, ...]] = []

    def visit(expression: Expr) -> bool:
        identity = id(expression)
        if identity in seen:
            return True
        seen.add(identity)
        if expression.op is ExprOp.ARG_REDUCE:
            return False
        if expression.op is ExprOp.LOAD:
            load = expression.arg
            if not isinstance(load, Load) or load.predicate is not None or load.bounds_checks:
                return False
        if (
            expression.op is ExprOp.CAST
            and expression.inputs
            and is_float_dtype(expression.inputs[0].dtype)
            and is_integer_dtype(expression.dtype)
        ):
            return False
        if expression.op in {ExprOp.DIV, ExprOp.MOD} and is_integer_dtype(
            expression.dtype
        ):
            return False
        if expression.op is ExprOp.MOD and is_float_dtype(expression.dtype):
            return False
        if expression.op is ExprOp.REDUCE:
            ranges = tuple(getattr(expression.arg, "ranges", ()))
            lifecycle = tuple(getattr(range_, "extent", 0) for range_ in ranges)
            if not lifecycle or any(type(extent) is not int or extent <= 0 for extent in lifecycle):
                return False
            reductions.append(lifecycle)
        return all(visit(child) for child in expression.inputs)

    roots = tuple(kernel.values) + tuple(
        root
        for store in kernel.stores
        for root in (store.value, *store.indices, store.flat_offset)
        if root is not None
    )
    return tuple(reductions) if all(visit(root) for root in roots) else None


__all__ = ["C_OPENMP_MIN_WORK", "CSchedulePolicy", "c_openmp_work_estimate"]
