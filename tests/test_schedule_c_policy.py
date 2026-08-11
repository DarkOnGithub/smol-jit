"""Tests for the backend-owned C axis policy."""

from __future__ import annotations

from dataclasses import replace

import pytest
from _schedule_kernel_helpers import (
    lexical_statements,
    nested_for_axis_ids,
    schedule_one,
    scheduled,
    single_kernel,
    statements_of_type,
)

from core import Tensor
from core.tensor import where
from schedule.fusion.ir import ExprFactory, ExprOp, Store
from schedule.fusion.lower import lower_rangeified
from schedule.fusion.rangeify import rangeify

c_schedule = pytest.importorskip("backends.c.schedule")
CSchedulePolicy = c_schedule.CSchedulePolicy


def test_c_policy_is_serial_and_feeds_the_common_body_scheduler() -> None:
    source = Tensor.input("c_policy_source", (2, 3, 4), dtype="float32")
    kernel = single_kernel((source + 1).exp())
    policy = CSchedulePolicy()
    plan = policy.plan_axes(kernel)
    assert policy.name
    assert all(axis.binding is scheduled.AxisBinding.SERIAL for axis in plan.axes)
    assert tuple(axis.extent for axis in plan.axes) == (2, 3, 4)
    assert tuple(binding.axis_ids for binding in plan.bindings) == tuple(
        (axis.id,) for axis in plan.axes
    )

    ir = schedule_one(kernel, policy)
    scheduled.validate_scheduled_kernel(ir)
    assert nested_for_axis_ids(ir.body) == tuple(axis.id for axis in plan.axes)
    assert statements_of_type(ir, scheduled.WriteStore) == (scheduled.WriteStore(0),)


def test_c_policy_marks_only_a_direct_positive_one_dimensional_output_loop() -> None:
    source = Tensor.input("c_policy_candidate", (1_000_000,), dtype="float32")
    plan = CSchedulePolicy().plan_axes(single_kernel(source + 1))
    assert tuple(axis.parallel_candidate for axis in plan.axes) == (True,)
    assert plan.axes[0].binding is scheduled.AxisBinding.SERIAL


def test_c_policy_keeps_work_below_the_compiler_threshold_serial() -> None:
    source = Tensor.input("c_policy_below_threshold", (c_schedule.C_OPENMP_MIN_WORK - 1,), dtype="float32")
    plan = CSchedulePolicy().plan_axes(single_kernel(source + 1))
    assert all(not axis.parallel_candidate for axis in plan.axes)


def test_c_policy_work_estimate_multiplies_output_and_private_reduction_extents() -> None:
    estimate = c_schedule.c_openmp_work_estimate
    assert estimate((999,), ((1_000,),)) == 999_000
    assert estimate((1_000,), ((1_000,),)) == c_schedule.C_OPENMP_MIN_WORK
    assert estimate((1_000_000_000,), ((1_000_000_000,),)) == c_schedule.C_OPENMP_MIN_WORK


def test_c_policy_sibling_reduction_lifecycles_sum_their_private_work() -> None:
    estimate = c_schedule.c_openmp_work_estimate
    assert estimate((499,), ((1_000,), (1_000,))) == 998_000
    assert estimate((500,), ((1_000,), (1_000,))) == c_schedule.C_OPENMP_MIN_WORK
    assert estimate((100,), ((10, 10), (10, 10))) == 20_000


@pytest.mark.parametrize(("output_extent", "selected"), [(499, False), (500, True)])
def test_c_policy_sibling_reduction_boundary_is_structural(output_extent: int, selected: bool) -> None:
    source = Tensor.input(
        f"c_policy_sibling_{output_extent}", (output_extent, 1_000), dtype="float32"
    )
    value = source.sum(1) + source.max(1)
    plan = CSchedulePolicy().plan_axes(single_kernel(value))
    assert plan.axes[0].parallel_candidate is selected


@pytest.mark.parametrize("shape", [(1_000, 1_000), (100, 100, 100)])
def test_c_policy_marks_only_the_outermost_axis_for_positive_2d_and_3d_domains(shape) -> None:
    value = Tensor.input(f"c_policy_{len(shape)}d", shape, dtype="float32") + 1
    plan = CSchedulePolicy().plan_axes(single_kernel(value))
    assert tuple(axis.parallel_candidate for axis in plan.axes) == (True,) + (False,) * (len(shape) - 1)


@pytest.mark.parametrize("value", [
    Tensor.input("c_policy_unsafe_scalar", (), dtype="float32") + 1,
    Tensor.input("c_policy_unsafe_reduce", (2, 8), dtype="float32").sum(1),
    Tensor.input("c_policy_unsafe_4d", (2, 2, 2, 2), dtype="float32") + 1,
    Tensor.input("c_policy_unsafe_extent_one", (2, 1, 3), dtype="float32") + 1,
    Tensor.input("c_policy_unsafe_empty", (0, 3), dtype="float32") + 1,
])
def test_c_policy_keeps_noncanonical_domains_and_reductions_serial(value) -> None:
    plan = CSchedulePolicy().plan_axes(single_kernel(value))
    assert all(not axis.parallel_candidate for axis in plan.axes)


def test_c_policy_rejects_predicated_and_gathered_accesses_as_candidates() -> None:
    left = Tensor.input("c_policy_predicate_left", (8,), dtype="float32")
    right = Tensor.input("c_policy_predicate_right", (8,), dtype="float32")
    predicate = Tensor.input("c_policy_predicate_mask", (8,), dtype="bool")
    assert all(
        not axis.parallel_candidate
        for axis in CSchedulePolicy().plan_axes(single_kernel(where(predicate, left, right))).axes
    )
    data = Tensor.input("c_policy_gather_data", (8, 4), dtype="float32")
    indices = Tensor.input("c_policy_gather_indices", (8,), dtype="int64")
    assert all(
        not axis.parallel_candidate
        for axis in CSchedulePolicy().plan_axes(single_kernel(data.gather(1, indices))).axes
    )


def test_c_policy_accepts_canonical_multi_output_elementwise_fanout() -> None:
    source = Tensor.input("c_policy_fanout", (1_000, 1_000), dtype="float32")
    left, right = source + 1, source * 2
    kernel = lower_rangeified(rangeify((left.node, right.node))).kernels[0]
    plan = CSchedulePolicy().plan_axes(kernel)
    assert tuple(axis.parallel_candidate for axis in plan.axes) == (True, False)


@pytest.mark.parametrize(
    "value",
    [
        Tensor.input("c_policy_broadcast", (1, 500_000), dtype="float32").expand((2, 500_000)) + 1,
        Tensor.input("c_policy_permutation", (1_000, 1_000), dtype="float32").permute(1, 0) + 1,
    ],
)
def test_c_policy_accepts_simple_broadcast_and_permutation_loads(value) -> None:
    plan = CSchedulePolicy().plan_axes(single_kernel(value))
    assert plan.axes[0].parallel_candidate
    assert all(not axis.parallel_candidate for axis in plan.axes[1:])


@pytest.mark.parametrize("method", ["sum", "max", "argmax"])
def test_c_policy_rejects_reductions_and_arg_reductions(method) -> None:
    source = Tensor.input(f"c_policy_{method}_reject", (999, 999), dtype="float32")
    value = getattr(source, method)(1)
    assert all(not axis.parallel_candidate for axis in CSchedulePolicy().plan_axes(single_kernel(value)).axes)


def test_c_policy_rejects_casts_and_integer_division_or_modulo() -> None:
    cast_value = Tensor.input(
        "c_policy_cast", (c_schedule.C_OPENMP_MIN_WORK,), dtype="float32"
    ).cast("int64")
    assert not CSchedulePolicy().plan_axes(single_kernel(cast_value)).axes[0].parallel_candidate

    source = Tensor.input("c_policy_integer_ops", (8,), dtype="int64")
    kernel = single_kernel(source + 1)
    factory = ExprFactory()
    load = kernel.stores[0].value.inputs[1]
    divisor = factory.constant(3, dtype="int64")
    for operation in (ExprOp.DIV, ExprOp.MOD):
        value = factory.binary(operation, load, divisor, dtype="int64")
        candidate = replace(kernel, stores=(Store(kernel.outputs[0], kernel.stores[0].indices, value),))
        assert not CSchedulePolicy().plan_axes(candidate).axes[0].parallel_candidate


def test_c_policy_keeps_reduction_ranges_serial_and_store_after_reduction() -> None:
    source = Tensor.input("c_policy_reduce", (2, 5), dtype="float32")
    kernel = single_kernel(source.sum(1) + 3)
    ir = schedule_one(kernel, CSchedulePolicy())
    assert all(axis.binding is scheduled.AxisBinding.SERIAL for axis in ir.axes)
    reduction = statements_of_type(ir, scheduled.ComputeReduction)
    store = statements_of_type(ir, scheduled.WriteStore)
    assert len(reduction) == 1
    assert len(store) == 1
    assert reduction[0].expression is kernel.stores[0].value.inputs[0]
    lexical = lexical_statements(ir)
    assert lexical.index(reduction[0]) < lexical.index(store[0])


def test_c_policy_is_deterministic_for_contiguous_inner_output_traversal() -> None:
    source = Tensor.input("c_contiguous", (3, 7), dtype="float32")
    kernel = single_kernel(source + 1)
    first = schedule_one(kernel, CSchedulePolicy())
    second = schedule_one(kernel, CSchedulePolicy())
    assert first.axes == second.axes
    assert first.bindings == second.bindings
    assert nested_for_axis_ids(first.body) == nested_for_axis_ids(second.body)
    assert nested_for_axis_ids(first.body)[-1] == first.axes[-1].id


def test_c_policy_does_not_emit_backend_intrinsics_or_lane_bindings() -> None:
    source = Tensor.input("c_no_intrinsics", (9,), dtype="float32")
    ir = schedule_one(single_kernel(source + 1), CSchedulePolicy())
    text = ir.render() if hasattr(ir, "render") else c_schedule.render_scheduled_kernel(ir)
    assert all(
        axis.binding not in {scheduled.AxisBinding.PROGRAM, scheduled.AxisBinding.LANE}
        for axis in ir.axes
    )
    assert "program_id" not in text
    assert "arange" not in text
    assert "tl." not in text
