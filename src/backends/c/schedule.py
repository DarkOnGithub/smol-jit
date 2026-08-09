"""Axis planning for the C backend.

This module deliberately stops at the backend-neutral scheduled-kernel IR.
The C policy keeps canonical serial loops and marks only a narrowly proven
outer output loop as an OpenMP candidate; the Linear IR proof is authoritative.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from schedule.fusion.ir import Expr, ExprOp, Load, Range, RangeKernel, Store
from schedule.kernel.scheduled import (
    AxisPlan,
    KernelSchedulePolicy,
    SerialSchedulePolicy,
)

C_OPENMP_MIN_WORK = 1_000_000
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1


def c_openmp_work_estimate(
    output_extents: tuple[int, ...],
    reduction_lifecycles: tuple[tuple[int, ...], ...] = (),
) -> int:
    """Return the bounded backend-owned static work estimate."""
    if any(
        not lifecycle or any(type(extent) is not int or extent <= 0 for extent in lifecycle)
        for lifecycle in reduction_lifecycles
    ):
        return 0
    estimate = 1
    for extent in output_extents:
        if type(extent) is not int or extent <= 0:
            return 0
        if estimate >= C_OPENMP_MIN_WORK or estimate > C_OPENMP_MIN_WORK // extent:
            return C_OPENMP_MIN_WORK
        estimate *= extent
    if not reduction_lifecycles:
        return estimate
    reduction_work = 0
    for lifecycle in reduction_lifecycles:
        lifecycle_work = 1
        for extent in lifecycle:
            if type(extent) is not int or extent <= 0:
                return 0
            if lifecycle_work >= C_OPENMP_MIN_WORK or lifecycle_work > C_OPENMP_MIN_WORK // extent:
                lifecycle_work = C_OPENMP_MIN_WORK
                break
            lifecycle_work *= extent
        reduction_work = min(C_OPENMP_MIN_WORK, reduction_work + lifecycle_work)
    if reduction_work == 0 or estimate >= C_OPENMP_MIN_WORK or estimate > C_OPENMP_MIN_WORK // reduction_work:
        return C_OPENMP_MIN_WORK if reduction_work else 0
    return estimate * reduction_work



class CSchedulePolicy:
    """Deterministic C policy with a conservative OpenMP prefilter."""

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


def _affine_index(
    value: Expr, ranges: tuple[Range, ...]
) -> tuple[dict[int, int], int] | None:
    """Return a small, checked affine form for an input coordinate.

    The source IR deliberately has no general index language.  Keeping this
    recognizer equally small means that a candidate cannot be widened merely
    because an unfamiliar expression happens to look index-like.  In
    particular, multiplication is only accepted by a literal and division
    and modulo are never accepted in coordinates.
    """
    if value.dtype.kind not in "iu":
        return None
    range_by_id = {item.id: item for item in ranges}

    def visit(expression: Expr) -> tuple[dict[int, int], int] | None:
        if expression.dtype.kind not in "iu":
            return None
        if expression.op is ExprOp.CONST:
            if isinstance(expression.arg, (bool, np.bool_)):
                return None
            if not isinstance(expression.arg, (int, np.integer)):
                return None
            return {}, int(expression.arg)
        if expression.op is ExprOp.AXIS:
            axis = expression.arg
            if not isinstance(axis, Range) or range_by_id.get(axis.id) is not axis:
                return None
            return {axis.id: 1}, 0
        if expression.op is ExprOp.REF:
            return visit(expression.inputs[0]) if len(expression.inputs) == 1 else None
        if expression.op is ExprOp.NEG:
            if len(expression.inputs) != 1:
                return None
            form = visit(expression.inputs[0])
            if form is None:
                return None
            coefficients, constant = form
            return {key: -item for key, item in coefficients.items()}, -constant
        if expression.op in {ExprOp.ADD, ExprOp.SUB}:
            if len(expression.inputs) != 2:
                return None
            left = visit(expression.inputs[0])
            right = visit(expression.inputs[1])
            if left is None or right is None:
                return None
            left_coefficients, left_constant = left
            right_coefficients, right_constant = right
            sign = 1 if expression.op is ExprOp.ADD else -1
            coefficients = dict(left_coefficients)
            for key, item in right_coefficients.items():
                coefficients[key] = coefficients.get(key, 0) + sign * item
                if coefficients[key] == 0:
                    del coefficients[key]
            return coefficients, left_constant + sign * right_constant
        if expression.op is ExprOp.MUL:
            if len(expression.inputs) != 2:
                return None
            left, right = expression.inputs
            left_form = visit(left)
            right_form = visit(right)
            if left_form is None or right_form is None:
                return None
            left_coefficients, left_constant = left_form
            right_coefficients, right_constant = right_form
            if left_coefficients and right_coefficients:
                return None
            if right_coefficients:
                coefficients, constant, scale = right_coefficients, right_constant, left_constant
            else:
                coefficients, constant, scale = left_coefficients, left_constant, right_constant
            return (
                {key: item * scale for key, item in coefficients.items() if item * scale},
                constant * scale,
            )
        if expression.op in {ExprOp.DIV, ExprOp.MOD} and len(expression.inputs) == 2:
            divisor = expression.inputs[1]
            if (
                divisor.op is not ExprOp.CONST
                or not isinstance(divisor.arg, (int, np.integer))
                or int(divisor.arg) <= 0
            ):
                return None
            form = visit(expression.inputs[0])
            if form is None:
                return None
            coefficients, constant = form
            divisor_value = int(divisor.arg)
            quotient = {
                key: value // divisor_value for key, value in coefficients.items()
            }
            quotient_constant = constant // divisor_value
            remainder = {
                key: value - quotient.get(key, 0) * divisor_value
                for key, value in coefficients.items()
            }
            remainder_constant = constant - quotient_constant * divisor_value
            low = high = remainder_constant
            for range_ in ranges:
                coefficient = remainder.get(range_.id, 0)
                end = range_.extent - 1
                low += min(0, coefficient * end)
                high += max(0, coefficient * end)
            if low < 0 or high >= divisor_value:
                return None
            if expression.op is ExprOp.DIV:
                return {key: value for key, value in quotient.items() if value}, quotient_constant
            return {key: value for key, value in remainder.items() if value}, remainder_constant
        return None

    return visit(value)


def _source_affine_emission_safe(
    form: tuple[dict[int, int], int], ranges: tuple[Range, ...]
) -> bool:
    coefficients, constant = form
    if not _I64_MIN <= constant <= _I64_MAX:
        return False
    minimum = maximum = constant
    for range_ in ranges:
        coefficient = coefficients.get(range_.id, 0)
        if not _I64_MIN <= coefficient <= _I64_MAX:
            return False
        product_a = coefficient * 0
        product_b = coefficient * (range_.extent - 1)
        product_min = min(product_a, product_b)
        product_max = max(product_a, product_b)
        if not _I64_MIN <= product_min <= _I64_MAX or not _I64_MIN <= product_max <= _I64_MAX:
            return False
        minimum += product_min
        maximum += product_max
        if not _I64_MIN <= minimum <= _I64_MAX or not _I64_MIN <= maximum <= _I64_MAX:
            return False
    return True


def _safe_load_indices(load: Load, ranges: tuple[Range, ...]) -> bool:
    """Prove that every affine load coordinate stays in its input buffer."""
    shape = getattr(load.buffer, "shape", None)
    if shape is None:
        return False
    shape = tuple(shape)
    if len(shape) != len(load.indices) or any(int(extent) <= 0 for extent in shape):
        return False
    for index, extent in zip(load.indices, shape):
        form = _affine_index(index, ranges)
        if form is None or not _source_affine_emission_safe(form, ranges):
            return False
        if any(
            expression.dtype.kind in "iu"
            and (
                (node_form := _affine_index(expression, ranges)) is None
                or not _source_affine_emission_safe(node_form, ranges)
            )
            for expression in _walk_expr(index)
        ):
            return False
        coefficients, constant = form
        low = high = constant
        for range_ in ranges:
            coefficient = coefficients.get(range_.id, 0)
            end = range_.extent - 1
            low += min(0, coefficient * end)
            high += max(0, coefficient * end)
        if low < 0 or high >= int(extent):
            return False
    return True


def _is_integer_divmod(expression: Expr) -> bool:
    if expression.op not in {ExprOp.DIV, ExprOp.MOD}:
        return False
    if expression.dtype.kind not in "iu" or len(expression.inputs) != 2:
        return False
    divisor = expression.inputs[1]
    return not (
        divisor.op is ExprOp.CONST
        and isinstance(divisor.arg, (int, np.integer))
        and int(divisor.arg) > 0
    )


def _is_float_to_integer_cast(expression: Expr) -> bool:
    return (
        expression.op is ExprOp.CAST
        and len(expression.inputs) == 1
        and expression.inputs[0].dtype.kind == "f"
        and expression.dtype.kind in "iu"
    )


def _is_proven_total_eager_select(
    expression: Expr, offset_expression_ids: set[int]
) -> bool:
    """Prove that an eager SELECT has no status-producing dependency.

    Linear SELECT values are formed before the scalar C renderer stores the
    result.  The proof therefore admits only branches whose complete source
    subgraph is already total: unmasked loads, non-checked casts, floating
    division, and the ordinary pure arithmetic operations.  Integer
    DIV/MOD remain an offset-only privilege, and floating modulo is kept out
    of this Phase 4 subset.
    """
    if expression.op is not ExprOp.SELECT or len(expression.inputs) != 3:
        return False
    for value in _walk_expr(expression):
        if value.op in {ExprOp.REDUCE, ExprOp.ARG_REDUCE}:
            return False
        if _is_float_to_integer_cast(value) or _is_integer_divmod(value):
            return False
        if value.op in {ExprOp.DIV, ExprOp.MOD}:
            if value.dtype.kind != "f" and id(value) not in offset_expression_ids:
                return False
            if (
                value.dtype.kind == "f"
                and value.op is ExprOp.MOD
                and id(value) not in offset_expression_ids
            ):
                return False
        if value.op is ExprOp.LOAD:
            metadata = value.arg
            if not isinstance(metadata, Load) or metadata.predicate is not None or metadata.bounds_checks:
                return False
    return True


def _is_zero_constant(expression: Expr) -> bool:
    return expression.op is ExprOp.CONST and isinstance(expression.arg, (int, np.integer)) and int(expression.arg) == 0


def _non_singleton_shape(shape: object) -> tuple[int, ...]:
    return tuple(int(extent) for extent in getattr(shape, "__iter__", lambda: ())() if int(extent) != 1)


def _is_parallel_candidate(kernel: RangeKernel) -> bool:
    """Recognize the first staged, structurally closed OpenMP subset.

    This is intentionally only a source-level prefilter.  The linear IR's
    ``parallel_access_facts`` remains the authoritative proof before OpenMP is
    emitted; this pass only marks the outermost source range when the simple
    shape, store, expression, and affine-index checks below all succeed.
    """
    kernel.validate()
    ranges = kernel.loop_ranges
    if not 1 <= len(ranges) <= 3 or any(range_.extent <= 0 for range_ in ranges):
        return False
    if not kernel.outputs or len(kernel.stores) != len(kernel.outputs):
        return False
    domain = tuple(range_.extent for range_ in ranges)
    outputs = tuple(kernel.outputs)
    if len({id(output) for output in outputs}) != len(outputs):
        return False
    if any(_non_singleton_shape(getattr(output, "shape", ())) != domain for output in outputs):
        return False
    if any(any(output is input_ for input_ in kernel.inputs) for output in outputs):
        return False

    stores_by_output: dict[int, list[Store]] = {id(output): [] for output in outputs}
    for store in kernel.stores:
        stores_by_output.setdefault(id(store.output), []).append(store)
    if any(len(stores_by_output[id(output)]) != 1 for output in outputs):
        return False
    for output in outputs:
        store = stores_by_output[id(output)][0]
        meaningful_indices = []
        for index in store.indices:
            if index.op is ExprOp.CONST:
                if not _is_zero_constant(index):
                    return False
                continue
            meaningful_indices.append(index)
        if len(meaningful_indices) != len(ranges) or any(
            not _is_direct_axis(index, range_.id, range_)
            for index, range_ in zip(meaningful_indices, ranges)
        ):
            return False

    offset_expression_ids: set[int] = set()
    for store in kernel.stores:
        for index in store.indices:
            offset_expression_ids.update(id(expression) for expression in _walk_expr(index))
    for root in (*kernel.values, *(store.value for store in kernel.stores)):
        for expression in _walk_expr(root):
            if expression.op is ExprOp.LOAD:
                metadata = expression.arg
                if isinstance(metadata, Load):
                    for index in metadata.indices:
                        offset_expression_ids.update(id(item) for item in _walk_expr(index))

    reduction_ranges: list[Range] = []
    reduction_lifecycles: list[tuple[int, ...]] = []
    seen_reductions: set[int] = set()
    for root in (*kernel.values, *(store.value for store in kernel.stores)):
        for expression in _walk_expr(root):
            if expression.op is ExprOp.ARG_REDUCE:
                return False
            if expression.op is ExprOp.REDUCE:
                if id(expression) in seen_reductions:
                    continue
                seen_reductions.add(id(expression))
                lifecycle = tuple(
                    int(range_.extent)
                    for range_ in getattr(expression.arg, "ranges", ())
                    if isinstance(range_, Range)
                )
                if not lifecycle:
                    return False
                reduction_lifecycles.append(lifecycle)
                for range_ in getattr(expression.arg, "ranges", ()):
                    if isinstance(range_, Range) and range_ not in reduction_ranges:
                        reduction_ranges.append(range_)
                metadata = expression.arg
                if any(
                    child.op in {ExprOp.REDUCE, ExprOp.ARG_REDUCE}
                    for child in _walk_expr(getattr(metadata, "value", expression))
                ):
                    return False
    all_ranges = (*ranges, *reduction_ranges)
    if c_openmp_work_estimate(domain, tuple(reduction_lifecycles)) < C_OPENMP_MIN_WORK:
        return False
    roots = [*kernel.values]
    roots.extend(store.value for store in kernel.stores)
    for root in roots:
        for expression in _walk_expr(root):
            if expression.op is ExprOp.SELECT and not _is_proven_total_eager_select(
                expression, offset_expression_ids
            ):
                return False
            if expression.op is ExprOp.REDUCE and getattr(getattr(expression.arg, "op", None), "name", None) not in {"SUM", "MAX"}:
                return False
            if _is_integer_divmod(expression) or (
                expression.op in {ExprOp.DIV, ExprOp.MOD}
                and expression.dtype.kind != "f"
                and id(expression) not in offset_expression_ids
            ):
                return False
            # IEEE floating-point division is a total, status-free value
            # operation in the scalar renderer.  Floating modulo remains on
            # the conservative path; integer DIV/MOD remain legal only for
            # proven offset projections above.
            if (
                expression.op is ExprOp.MOD
                and expression.dtype.kind == "f"
                and id(expression) not in offset_expression_ids
            ):
                return False
            if _is_float_to_integer_cast(expression):
                return False
            if expression.op is ExprOp.AXIS and not any(
                isinstance(expression.arg, Range) and expression.arg is range_
                for range_ in all_ranges
            ):
                return False
            if expression.op is ExprOp.LOAD:
                metadata = expression.arg
                if not isinstance(metadata, Load):
                    return False
                if (
                    metadata.predicate is not None
                    or metadata.bounds_checks
                    or not _safe_load_indices(metadata, all_ranges)
                ):
                    return False
    return True


__all__ = ["CSchedulePolicy"]
