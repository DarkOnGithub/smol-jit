"""Axis planning for the C backend.

This module deliberately stops at the backend-neutral scheduled-kernel IR.
The C policy is the serial reference shape: canonical serial loops leave
legal inner loops available for the C compiler's autovectorizer.
"""

from __future__ import annotations

from dataclasses import replace

from schedule.fusion.ir import Expr, ExprOp, Load, RangeKernel
from schedule.kernel.scheduled import (
    AxisPlan,
    KernelSchedulePolicy,
    SerialSchedulePolicy,
)


class CSchedulePolicy:
    """Deterministic serial policy used by the C backend."""

    name = "c"

    def plan_axes(self, kernel: RangeKernel) -> AxisPlan:
        """Plan canonical serial axes and direct logical range bindings."""
        # Keep the common baseline as the single source of truth for the
        # reduction-range discovery and ordering rules.  No C syntax or
        # compiler-specific vector binding belongs in this pass.
        baseline: KernelSchedulePolicy = SerialSchedulePolicy()
        plan = baseline.plan_axes(kernel)
        if not _is_parallel_candidate(kernel):
            return plan
        range_ = kernel.loop_ranges[0]
        axes = tuple(
            replace(axis, parallel_candidate=axis.id == range_.id) for axis in plan.axes
        )
        return AxisPlan(axes, plan.bindings)


def _walk_expr(root: Expr):
    seen: set[int] = set()

    def visit(value: Expr):
        if id(value) in seen:
            return
        seen.add(id(value))
        yield value
        for child in value.inputs:
            yield from visit(child)

    yield from visit(root)


def _is_direct_axis(value: Expr, range_id: int, range_: object) -> bool:
    return value.op is ExprOp.AXIS and getattr(value.arg, "id", None) == range_id and value.arg is range_


def _is_parallel_candidate(kernel: RangeKernel) -> bool:
    """Recognize only the closed, direct one-dimensional output-loop subset."""
    kernel.validate()
    if len(kernel.loop_ranges) != 1 or len(kernel.outputs) != 1 or len(kernel.stores) != 1:
        return False
    range_ = kernel.loop_ranges[0]
    if range_.extent <= 0:
        return False
    store = kernel.stores[0]
    if tuple(getattr(store.output, "shape", ())) != (range_.extent,):
        return False
    if len(store.indices) != 1 or not _is_direct_axis(store.indices[0], range_.id, range_):
        return False

    roots = [*kernel.values, store.value, *store.indices]
    for root in roots:
        for expression in _walk_expr(root):
            if expression.op in {
                ExprOp.REDUCE,
                ExprOp.ARG_REDUCE,
                ExprOp.SELECT,
                ExprOp.CAST,
                ExprOp.DIV,
                ExprOp.MOD,
            }:
                return False
            if expression.op is ExprOp.LOAD:
                metadata = expression.arg
                if not isinstance(metadata, Load):
                    return False
                if (
                    metadata.predicate is not None
                    or metadata.bounds_checks
                    or len(metadata.indices) != 1
                    or tuple(getattr(metadata.buffer, "shape", ())) != (range_.extent,)
                    or not _is_direct_axis(metadata.indices[0], range_.id, range_)
                ):
                    return False
    return True


__all__ = ["CSchedulePolicy"]
