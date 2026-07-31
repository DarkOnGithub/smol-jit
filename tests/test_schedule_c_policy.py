"""Tests for the backend-owned C axis policy."""

from __future__ import annotations

import pytest

from core import Tensor
from core.tensor import where

from _schedule_kernel_helpers import (
    nested_for_axis_ids,
    lexical_statements,
    schedule_one,
    scheduled,
    single_kernel,
    statements_of_type,
)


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
    source = Tensor.input("c_policy_candidate", (16,), dtype="float32")
    plan = CSchedulePolicy().plan_axes(single_kernel(source + 1))
    assert tuple(axis.parallel_candidate for axis in plan.axes) == (True,)
    assert plan.axes[0].binding is scheduled.AxisBinding.SERIAL


@pytest.mark.parametrize("value", [
    Tensor.input("c_policy_unsafe_2d", (2, 8), dtype="float32") + 1,
    Tensor.input("c_policy_unsafe_scalar", (), dtype="float32") + 1,
    Tensor.input("c_policy_unsafe_reduce", (2, 8), dtype="float32").sum(1),
])
def test_c_policy_keeps_unsafe_shapes_and_reductions_serial(value) -> None:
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
