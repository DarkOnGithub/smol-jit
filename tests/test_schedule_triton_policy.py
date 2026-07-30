"""Tests for the minimal fixed-block Triton axis policy."""

from __future__ import annotations

import pytest

from core import Tensor
from schedule.fusion.ir import Reduce

from _schedule_kernel_helpers import schedule_one, scheduled, single_kernel


triton_schedule = pytest.importorskip("backends.triton.schedule")
TritonSchedulePolicy = triton_schedule.TritonSchedulePolicy


def _binding_for(ir, range_id):
    return next(binding for binding in ir.bindings if binding.range_id == range_id)


def test_triton_policy_splits_innermost_output_into_program_and_lane_axes() -> None:
    source = Tensor.input("triton_divisible", (2, 8), dtype="float32")
    kernel = single_kernel(source + 1)
    ir = schedule_one(kernel, TritonSchedulePolicy(block_size=4))
    scheduled.validate_scheduled_kernel(ir)

    assert [axis.binding for axis in ir.axes] == [
        scheduled.AxisBinding.SERIAL,
        scheduled.AxisBinding.PROGRAM,
        scheduled.AxisBinding.LANE,
    ]
    assert [axis.extent for axis in ir.axes] == [2, 2, 4]
    output_range = kernel.loop_ranges[-1]
    output_binding = _binding_for(ir, output_range.id)
    assert output_binding.axis_ids == (ir.axes[-2].id, ir.axes[-1].id)
    assert output_binding.strides == (4, 1)
    assert output_binding.offset == 0
    assert output_binding.extent == 8
    assert output_binding.needs_mask is False


def test_triton_policy_requires_tail_mask_for_non_divisible_extent() -> None:
    source = Tensor.input("triton_tail", (2, 10), dtype="float32")
    kernel = single_kernel(source + 1)
    ir = schedule_one(kernel, TritonSchedulePolicy(block_size=4))
    scheduled.validate_scheduled_kernel(ir)
    binding = _binding_for(ir, kernel.loop_ranges[-1].id)
    assert binding.axis_ids == (ir.axes[-2].id, ir.axes[-1].id)
    assert tuple(axis.extent for axis in ir.axes[-2:]) == (3, 4)
    assert binding.strides == (4, 1)
    assert binding.needs_mask is True


def test_triton_leaves_other_ranges_and_reductions_serial() -> None:
    source = Tensor.input("triton_reduction", (3, 10), dtype="float32")
    kernel = single_kernel(source.sum(1))
    ir = schedule_one(kernel, TritonSchedulePolicy(block_size=4))
    scheduled.validate_scheduled_kernel(ir)
    bindings = {binding.range_id: binding for binding in ir.bindings}
    assert bindings[kernel.loop_ranges[0].id].axis_ids == (ir.axes[0].id, ir.axes[1].id)
    metadata = kernel.stores[0].value.arg
    assert isinstance(metadata, Reduce)
    reduction_range = metadata.ranges[0]
    assert bindings[reduction_range.id].axis_ids == (ir.axes[2].id,)
    assert ir.axes[0].binding is scheduled.AxisBinding.PROGRAM
    assert ir.axes[1].binding is scheduled.AxisBinding.LANE
    assert ir.axes[2].binding is scheduled.AxisBinding.SERIAL


@pytest.mark.parametrize(
    "value",
    [Tensor.scalar(3, dtype="float32") + 1, Tensor.input("zero_rank", (), dtype="float32") + 1],
    ids=["scalar", "zero-rank-input"],
)
def test_triton_scalar_and_zero_rank_use_serial_fallback(value) -> None:
    kernel = single_kernel(value)
    ir = schedule_one(kernel, TritonSchedulePolicy(block_size=8))
    scheduled.validate_scheduled_kernel(ir)
    assert all(axis.binding is scheduled.AxisBinding.SERIAL for axis in ir.axes)
    assert all(axis.binding not in {scheduled.AxisBinding.PROGRAM, scheduled.AxisBinding.LANE} for axis in ir.axes)
    assert ir.bindings == ()
    assert len(ir.output_buffer_ids) == len(kernel.outputs)


def test_triton_block_size_is_validated_and_source_exprs_remain_unchanged() -> None:
    with pytest.raises((ValueError, TypeError), match="block_size"):
        TritonSchedulePolicy(block_size=0)
    with pytest.raises((ValueError, TypeError), match="block_size"):
        TritonSchedulePolicy(block_size=-4)

    source = Tensor.input("triton_view", (1, 5), dtype="float32")
    value = source.expand(3, 5) + Tensor.input("triton_rhs", (3, 1), dtype="float32")
    kernel = single_kernel(value)
    original = kernel.stores[0].value
    ir = schedule_one(kernel, TritonSchedulePolicy(block_size=4))
    assert ir.source.stores[0].value is original
    assert ir.source.stores[0].indices is kernel.stores[0].indices
    assert ir.bindings[-1].needs_mask is True
