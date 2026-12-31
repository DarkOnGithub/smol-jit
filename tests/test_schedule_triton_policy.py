"""Tests for the minimal fixed-block Triton axis policy."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _schedule_kernel_helpers import schedule_one, scheduled, single_kernel

from core import Tensor
from nn.models._runner_core import _replace_parameter_inputs
from nn.models.gpt2 import Block, GPTConfig
from nn.models.qwen import Qwen35Config, _Qwen35LinearBlock
from schedule import create_schedule
from schedule.fusion.ir import (
    BoundsCheck,
    BoundsPolicy,
    Expr,
    ExprFactory,
    ExprOp,
    Range,
    RangeKernel,
    RangeKind,
    Reduce,
    Store,
)
from schedule.ir import KernelLimits
from schedule.kernel.linear import LinearOp, ReduceAxisAttrs, ReduceInitAttrs, linearize

triton_schedule = pytest.importorskip("backends.triton.schedule")
TritonSchedulePolicy = triton_schedule.TritonSchedulePolicy
render_triton_kernel = pytest.importorskip("backends.triton.render").render_triton_kernel


def _binding_for(ir, range_id):
    return next(binding for binding in ir.bindings if binding.range_id == range_id)


def _synthetic_index_mod_kernel(
    divisor: str | float,
    *,
    shared_index_value: bool = False,
    value_only: bool = False,
    error_bounds: bool = False,
) -> RangeKernel:
    factory = ExprFactory()
    source = Tensor.input(f"phase3a_index_source_{divisor}", (256,), dtype="int64")
    output = Tensor.input(f"phase3a_index_output_{divisor}", (256,), dtype="int64")
    divisor_inputs = (source.node,)
    if divisor == "dynamic":
        dynamic = Tensor.input("phase3a_index_divisor", (1,), dtype="int64")
        rhs = factory.load(dynamic.node, (factory.constant(0),), dtype=np.int64)
        divisor_inputs += (dynamic.node,)
    else:
        dtype = np.int64 if isinstance(divisor, int) else np.float32
        rhs = factory.constant(divisor, dtype=dtype)
    loop = Range(0, 256, RangeKind.LOOP)
    axis = factory.axis(loop)
    indexed = factory.mod(axis, rhs)
    checks = (
        (BoundsCheck(indexed, 256, BoundsPolicy.ERROR),)
        if error_bounds
        else ()
    )
    loaded = factory.load(
        source.node,
        (indexed,),
        dtype=np.int64,
        bounds_checks=checks,
    )
    if shared_index_value:
        value = factory.add(loaded, indexed)
    else:
        value = indexed if value_only else loaded
    kernel = RangeKernel(
        (loop,),
        divisor_inputs,
        (output.node,),
        (Store(output.node, (axis,), value),),
    )
    kernel.validate()
    return kernel


def _synthetic_float_math_kernel(
    operation: str,
    *,
    source_dtype: Any = np.float32,
    output_dtype: Any = np.float32,
) -> RangeKernel:
    factory = ExprFactory()
    source = Tensor.input(
        f"phase3a_{operation}_{np.dtype(source_dtype).name}",
        (256,),
        dtype=source_dtype,
    )
    output = Tensor.input(
        f"phase3a_{operation}_output_{np.dtype(output_dtype).name}",
        (256,),
        dtype=output_dtype,
    )
    loop = Range(0, 256, RangeKind.LOOP)
    axis = factory.axis(loop)
    loaded = factory.load(source.node, (axis,), dtype=source_dtype)
    if operation == "cast":
        value = factory.cast(loaded, output_dtype)
    elif operation == "div":
        value = factory.div(loaded, factory.constant(2.0, dtype=source_dtype))
    elif operation == "mod":
        value = factory.mod(loaded, factory.constant(2.0, dtype=source_dtype))
    else:  # pragma: no cover - test helper contract
        raise AssertionError(operation)
    kernel = RangeKernel(
        (loop,),
        (source.node,),
        (output.node,),
        (Store(output.node, (axis,), value),),
    )
    kernel.validate()
    return kernel


def _phase3a_map_plan(kernel: RangeKernel):
    return triton_schedule._reduction_free_map_plan(kernel, 128)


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


@pytest.mark.parametrize(
    ("shape", "expected_grid", "expected_bindings"),
    [
        ((1, 6144, 3), (48, 3), ((0, 2), (1,))),
        ((1, 16, 128, 128), (16, 128), ((0,), (1,), (2,))),
        ((2, 257, 3), (2, 3, 3), ((0,), (1, 3), (2,))),
    ],
)
def test_reduction_free_map_promotes_output_ranges_and_lanes_one_target(
    shape: tuple[int, ...],
    expected_grid: tuple[int, ...],
    expected_bindings: tuple[tuple[int, ...], ...],
) -> None:
    source = Tensor.input(f"triton_phase3a_{shape}", shape, dtype="float32")
    kernel = single_kernel(source + 1)
    policy = TritonSchedulePolicy(block_size=128)
    ir = schedule_one(kernel, policy)
    scheduled.validate_scheduled_kernel(ir)
    linear = linearize(ir)
    rendered = render_triton_kernel(linear)

    assert rendered.grid == expected_grid
    assert linear.program_extents == expected_grid
    assert [axis.binding for axis in ir.axes] == [
        scheduled.AxisBinding.PROGRAM
    ] * (len(expected_grid)) + [scheduled.AxisBinding.LANE]
    assert [axis.extent for axis in ir.axes] == [
        *expected_grid,
        128,
    ]
    output_bindings = tuple(
        _binding_for(ir, range_.id) for range_ in kernel.loop_ranges
    )
    assert tuple(binding.axis_ids for binding in output_bindings) == expected_bindings
    assert sum(axis.binding is scheduled.AxisBinding.LANE for axis in ir.axes) == 1
    assert not any(instruction.op is LinearOp.LOOP_BEGIN for instruction in linear.instructions)
    assert "tl.program_id(0)" in rendered.source
    if len(expected_grid) > 1:
        assert "tl.program_id(1)" in rendered.source
    if len(expected_grid) > 2:
        assert "tl.program_id(2)" in rendered.source
    if shape == (2, 257, 3):
        assert _binding_for(ir, kernel.loop_ranges[1].id).needs_mask is True
        assert "mask=" in rendered.source

    # Enumerate physical program/lane coordinates and prove exact once-only
    # logical coverage for the output ranges represented by the plan.
    logical_extents = tuple(range_.extent for range_ in kernel.loop_ranges)
    covered: set[tuple[int, ...]] = set()
    for program in np.ndindex(expected_grid):
        for lane in range(128):
            coordinates: list[int] = []
            for range_, binding in zip(kernel.loop_ranges, output_bindings, strict=True):
                value = binding.offset
                for axis_id, stride in zip(binding.axis_ids, binding.strides, strict=True):
                    axis = ir.axes[axis_id]
                    coordinate = lane if axis.binding is scheduled.AxisBinding.LANE else program[axis_id]
                    value += coordinate * stride
                coordinates.append(value)
            if all(value < extent for value, extent in zip(coordinates, logical_extents, strict=True)):
                covered.add(tuple(coordinates))
    assert len(covered) == math.prod(logical_extents)


def test_triton_reduction_program_axis_covers_odd_output_extent_exactly() -> None:
    source = Tensor.input("triton_reduction_odd", (5, 10), dtype="float32")
    kernel = single_kernel(source.sum(1))
    ir = schedule_one(kernel, TritonSchedulePolicy(block_size=4))
    scheduled.validate_scheduled_kernel(ir)

    binding = _binding_for(ir, kernel.loop_ranges[0].id)
    assert [axis.binding for axis in ir.axes] == [
        scheduled.AxisBinding.PROGRAM,
        scheduled.AxisBinding.LANE,
        scheduled.AxisBinding.SERIAL,
    ]
    assert ir.axes[0].extent == 2
    assert ir.axes[1].extent == 4
    assert binding.axis_ids == (ir.axes[0].id, ir.axes[1].id)
    assert binding.strides == (4, 1)
    assert binding.needs_mask is True


def test_triton_reduction_detection_is_value_expression_specific() -> None:
    source = Tensor.input("triton_unrelated_reduction", (5, 10), dtype="float32")
    kernel = single_kernel(source + source.sum())
    ir = schedule_one(kernel, TritonSchedulePolicy(block_size=4))
    scheduled.validate_scheduled_kernel(ir)

    output_range = kernel.loop_ranges[-1]
    binding = _binding_for(ir, output_range.id)
    assert binding.axis_ids == (ir.axes[-4].id, ir.axes[-3].id)
    assert binding.strides == (4, 1)
    assert binding.needs_mask is True


def test_triton_multiple_reductions_keep_all_reduction_axes_serial() -> None:
    left = Tensor.input("triton_multiple_left", (5, 10), dtype="float32")
    right = Tensor.input("triton_multiple_right", (5, 10), dtype="float32")
    kernel = single_kernel(left.sum(1) + right.sum(1))
    ir = schedule_one(kernel, TritonSchedulePolicy(block_size=4))
    scheduled.validate_scheduled_kernel(ir)

    assert ir.axes[0].binding is scheduled.AxisBinding.PROGRAM
    assert ir.axes[0].extent == 2
    assert ir.axes[1].binding is scheduled.AxisBinding.LANE
    assert all(axis.binding is scheduled.AxisBinding.SERIAL for axis in ir.axes[2:])


def test_phase3a_scalar_tiny_and_excessive_rank_keep_historical_fallback() -> None:
    scalar = single_kernel(Tensor.scalar(3, dtype="float32") + 1)
    scalar_ir = schedule_one(scalar, TritonSchedulePolicy(block_size=128))
    assert all(axis.binding is scheduled.AxisBinding.SERIAL for axis in scalar_ir.axes)

    tiny = single_kernel(
        Tensor.input("triton_phase3a_tiny", (2, 10), dtype="float32") + 1
    )
    tiny_ir = schedule_one(tiny, TritonSchedulePolicy(block_size=128))
    assert [axis.binding for axis in tiny_ir.axes] == [
        scheduled.AxisBinding.SERIAL,
        scheduled.AxisBinding.PROGRAM,
        scheduled.AxisBinding.LANE,
    ]

    excessive = single_kernel(
        Tensor.input("triton_phase3a_rank", (2, 2, 2, 2, 128), dtype="float32") + 1
    )
    excessive_ir = schedule_one(excessive, TritonSchedulePolicy(block_size=128))
    assert sum(
        axis.binding is scheduled.AxisBinding.PROGRAM for axis in excessive_ir.axes
    ) == 1
    assert sum(
        axis.binding is scheduled.AxisBinding.LANE for axis in excessive_ir.axes
    ) == 1
    assert sum(
        axis.binding is scheduled.AxisBinding.SERIAL for axis in excessive_ir.axes
    ) == 4


def test_phase3a_reduction_multi_output_and_status_maps_fallback() -> None:
    reduction = single_kernel(
        Tensor.input("triton_phase3a_reduction", (2, 128), dtype="float32").sum(1)
    )
    reduction_ir = schedule_one(reduction, TritonSchedulePolicy(block_size=128))
    assert triton_schedule._structural_contraction(reduction) is not None
    assert any(
        axis.binding is scheduled.AxisBinding.LANE for axis in reduction_ir.axes
    )

    multi_source = Tensor.input("triton_phase3a_multi", (1, 128), dtype="float32")
    multi_schedule = create_schedule(
        (multi_source + 1, multi_source * 2)
    )
    assert len(multi_schedule.kernels) == 1
    multi_ir = schedule_one(
        multi_schedule.kernels[0], TritonSchedulePolicy(block_size=128)
    )
    assert len(multi_ir.output_buffer_ids) == 2
    assert sum(
        axis.binding is scheduled.AxisBinding.PROGRAM for axis in multi_ir.axes
    ) == 1

    status_source = Tensor.input(
        "triton_phase3a_status", (2, 128), dtype="float32"
    )
    status_kernel = single_kernel(status_source.cast("int32") + 1)
    status_ir = schedule_one(status_kernel, TritonSchedulePolicy(block_size=128))
    assert status_ir.axes[0].binding is scheduled.AxisBinding.SERIAL
    assert sum(
        axis.binding is scheduled.AxisBinding.PROGRAM for axis in status_ir.axes
    ) == 1
    assert sum(
        axis.binding is scheduled.AxisBinding.LANE for axis in status_ir.axes
    ) == 1


def test_phase3a_positive_index_mod_is_status_safe_and_plannable() -> None:
    kernel = _synthetic_index_mod_kernel(128)
    plan = _phase3a_map_plan(kernel)
    assert plan is not None
    assert [axis.binding for axis in plan.axes] == [
        scheduled.AxisBinding.PROGRAM,
        scheduled.AxisBinding.LANE,
    ]
    scheduled_ir = schedule_one(kernel, TritonSchedulePolicy(block_size=128))
    rendered = render_triton_kernel(linearize(scheduled_ir))
    assert rendered.grid == (2,)
    assert "_smol_jit_floor_mod" in rendered.source
    assert "for v_" not in rendered.source


@pytest.mark.parametrize("divisor", ["dynamic", 0, -3, 2.5])
def test_phase3a_nonpositive_or_dynamic_index_divisors_fallback(divisor) -> None:
    kernel = _synthetic_index_mod_kernel(divisor)
    assert _phase3a_map_plan(kernel) is None


def test_phase3a_value_and_shared_index_value_modulo_fallback() -> None:
    value_kernel = _synthetic_index_mod_kernel(128, value_only=True)
    assert _phase3a_map_plan(value_kernel) is None

    shared_kernel = _synthetic_index_mod_kernel(128, shared_index_value=True)
    assert _phase3a_map_plan(shared_kernel) is None


@pytest.mark.parametrize(
    ("operation", "source_dtype", "output_dtype"),
    [
        ("cast", np.float16, np.float32),
        ("cast", np.float32, np.float16),
        ("div", np.float32, np.float32),
    ],
)
def test_phase3a_float_casts_and_division_are_status_safe(
    operation: str, source_dtype: Any, output_dtype: Any
) -> None:
    assert _phase3a_map_plan(
        _synthetic_float_math_kernel(
            operation, source_dtype=source_dtype, output_dtype=output_dtype
        )
    ) is not None


@pytest.mark.parametrize(
    ("operation", "source_dtype", "output_dtype"),
    [
        ("cast", np.float32, np.int32),
        ("cast", np.int32, np.float32),
        ("cast", np.int32, np.int64),
        ("div", np.int32, np.int32),
        ("mod", np.float32, np.float32),
    ],
)
def test_phase3a_non_float_casts_and_division_or_modulo_fallback(
    operation: str, source_dtype: Any, output_dtype: Any
) -> None:
    assert _phase3a_map_plan(
        _synthetic_float_math_kernel(
            operation, source_dtype=source_dtype, output_dtype=output_dtype
        )
    ) is None


def test_phase3a_float_cast_shared_between_index_and_value_fallback() -> None:
    factory = ExprFactory()
    source = Tensor.input("phase3a_shared_float_cast", (256,), dtype=np.float32)
    loop = Range(0, 256, RangeKind.LOOP)
    axis = factory.axis(loop)
    loaded = factory.load(source.node, (axis,), dtype=np.float32)
    shared = factory.cast(loaded, np.float16)
    roles: dict[int, set[str]] = {}
    assert triton_schedule._map_expression_is_status_safe(shared, roles=roles)
    assert not triton_schedule._map_expression_is_status_safe(
        shared, role="index", roles=roles
    )


def test_phase3a_error_bounds_and_cast_remain_fallback() -> None:
    assert _phase3a_map_plan(_synthetic_index_mod_kernel(128, error_bounds=True)) is None
    cast_kernel = single_kernel(
        Tensor.input("phase3a_cast", (2, 128), dtype="float32").cast("int32")
    )
    assert _phase3a_map_plan(cast_kernel) is None


def test_colliding_store_flat_offset_is_rejected_before_triton_planning() -> None:
    factory = ExprFactory()
    source = Tensor.input("triton_flat_proof", (256,), dtype="float32")
    kernel = single_kernel(source + 1)
    store = kernel.stores[0]
    colliding = replace(
        kernel,
        stores=(replace(store, flat_offset=factory.constant(0, np.int64)),),
    )
    with pytest.raises(ValueError, match="canonical row-major"):
        colliding.validate()
    with pytest.raises(ValueError, match="canonical row-major"):
        TritonSchedulePolicy().plan_axes(colliding)


def test_load_flat_offset_is_an_index_and_lane_shape_input() -> None:
    factory = ExprFactory()
    source = Tensor.input("triton_load_flat", (256,), dtype="int64")
    divisor = Tensor.input("triton_load_flat_divisor", (1,), dtype="int64")
    loop = Range(0, 256, RangeKind.LOOP)
    axis = factory.axis(loop)
    dynamic = factory.load(divisor.node, (factory.constant(0),), dtype=np.int64)
    unsafe_offset = factory.mod(axis, dynamic)
    unsafe_load = factory.load(
        source.node,
        (axis,),
        dtype=np.int64,
        flat_offset=unsafe_offset,
    )
    assert not triton_schedule._map_expression_is_status_safe(unsafe_load)

    predicate = factory.lt(axis, factory.constant(128))
    lane_load = factory.load(
        source.node,
        (factory.constant(0),),
        dtype=np.int64,
        predicate=predicate,
        flat_offset=axis,
    )
    assert triton_schedule._structural_update_shapes_supported(lane_load, loop.id)


def test_phase3a_actual_qwen_delta_targets_use_structural_identity_not_ids() -> None:
    config = Qwen35Config.from_config_file(
        Path(__file__).parent / "fixtures" / "qwen35_0.8b_config.json"
    )
    block = _Qwen35LinearBlock(config, dtype=np.float16, device="gpu")
    _replace_parameter_inputs(block, np.dtype(np.float16), "gpu", model_name="Qwen")
    hidden = Tensor.input("hidden", (1, config.hidden_size), dtype=np.float16, device="gpu")
    state = Tensor.input(
        "state", config.delta_state_shape_for(), dtype=np.float32, device="gpu"
    )
    history = Tensor.input(
        "history", config.conv_history_shape_for(), dtype=np.float16, device="gpu"
    )
    outputs = block.forward_step(hidden, state, history)
    graph = create_schedule(
        outputs,
        limits=KernelLimits(max_complexity=100),
    )
    assert len(graph.kernels) == 77

    def matches(shape: tuple[int, ...], op_name: str):
        return tuple(
            (index, kernel)
            for index, kernel in enumerate(graph.kernels)
            if len(kernel.outputs) == 1
            and tuple(kernel.outputs[0].shape) == shape
            and kernel.stores[0].value.op.name == op_name
        )

    history_matches = matches((1, 6144, 3), "SELECT")
    decay_matches = matches((1, 16, 128, 128), "MUL")
    update_matches = matches((1, 16, 128, 128), "ADD")
    assert len(history_matches) == len(decay_matches) == len(update_matches) == 1
    targets = {
        "history": history_matches[0],
        "decay": decay_matches[0],
        "update": update_matches[0],
    }
    assert targets["history"][0] == 27
    assert targets["decay"][0] == 49
    assert targets["update"][0] == 58
    assert targets["history"][1].outputs[0].op.name == "SLICE"
    assert targets["decay"][1].outputs[0].op.name == "MUL"
    assert targets["update"][1].outputs[0].op.name == "ADD"

    history_ir = schedule_one(targets["history"][1], TritonSchedulePolicy(block_size=128))
    decay_ir = schedule_one(targets["decay"][1], TritonSchedulePolicy(block_size=128))
    update_ir = schedule_one(targets["update"][1], TritonSchedulePolicy(block_size=128))
    history_source = render_triton_kernel(linearize(history_ir))
    decay_source = render_triton_kernel(linearize(decay_ir))
    update_source = render_triton_kernel(linearize(update_ir))

    assert history_source.grid == (48, 3)
    assert decay_source.grid == (16, 128)
    assert "for v_" not in history_source.source
    assert "for v_" not in decay_source.source
    assert update_source.grid == (16, 128)
    assert "for v_" not in update_source.source
    assert "range(0, 16" not in update_source.source
    assert "_smol_jit_floor_div" in update_source.source
    assert "_smol_jit_checked_cast(v_" not in update_source.source


def test_tiny_gpu_gpt2_block_schedules_and_linearizes_all_kernels() -> None:
    config = GPTConfig(
        vocab_size=32,
        context_length=8,
        num_layers=1,
        embd_size=8,
        num_heads=2,
    )
    block = Block(config, device="gpu")
    hidden = Tensor.input("triton_gpt_hidden", (1, 8), dtype="float32", device="gpu")
    position = Tensor.input("triton_gpt_position", (1,), dtype="int64", device="gpu")
    key_cache = Tensor.input("triton_gpt_key_cache", (1, 2, 8, 4), dtype="float32", device="gpu")
    value_cache = Tensor.input("triton_gpt_value_cache", (1, 2, 8, 4), dtype="float32", device="gpu")
    output = block.forward_step(hidden, position, key_cache, value_cache)[0]
    schedule = create_schedule(output)
    schedule.validate()

    assert schedule.kernels
    affected = 0
    for kernel in schedule.kernels:
        planned = schedule_one(kernel, TritonSchedulePolicy(block_size=128))
        planned.validate()
        linear = linearize(planned)
        reduction_kernel = "reduce(" in kernel.render()
        has_program = any(axis.binding is scheduled.AxisBinding.PROGRAM for axis in planned.axes)
        has_lane = any(axis.binding is scheduled.AxisBinding.LANE for axis in planned.axes)
        if reduction_kernel and has_program:
            affected += 1
            assert has_lane is True
            assert any(
                instruction.op is LinearOp.REDUCE_INIT
                and isinstance(instruction.attrs, ReduceInitAttrs)
                and instruction.attrs.value_type.shape == (128,)
                for instruction in linear.instructions
            )
            program_axis = next(axis for axis in planned.axes if axis.binding is scheduled.AxisBinding.PROGRAM)
            assert program_axis.extent > 0
            assert any(
                binding.axis_ids[:1] == (program_axis.id,)
                and len(binding.axis_ids) == 2
                and binding.strides[-1] == 1
                for binding in planned.bindings
            )
    assert affected > 0


def test_structural_preflight_closes_scalar_select_in_block_update() -> None:
    config = GPTConfig(
        vocab_size=32,
        context_length=1024,
        num_layers=1,
        embd_size=768,
        num_heads=12,
    )
    block = Block(config, device="gpu")
    hidden = Tensor.input("triton_full_block_hidden", (1, 768), dtype="float32", device="gpu")
    position = Tensor.input("triton_full_block_position", (1,), dtype="int64", device="gpu")
    key_cache = Tensor.input(
        "triton_full_block_key_cache", (1, 12, 1024, 64), dtype="float32", device="gpu"
    )
    value_cache = Tensor.input(
        "triton_full_block_value_cache", (1, 12, 1024, 64), dtype="float32", device="gpu"
    )
    schedule = create_schedule(
        block.forward_step(hidden, position, key_cache, value_cache)[0]
    )
    selected = sum(
        triton_schedule._structural_contraction(kernel) is not None
        for kernel in schedule.kernels
    )
    assert (selected, len(schedule.kernels) - selected) == (7, 20)

    def contains_select(expression) -> bool:
        seen: set[int] = set()
        pending = [expression]
        while pending:
            value = pending.pop()
            if id(value) in seen:
                continue
            seen.add(id(value))
            if value.op is ExprOp.SELECT:
                return True
            pending.extend(value.inputs)
        return False

    failing_shape = next(
        kernel
        for kernel in schedule.kernels
        if any(
            isinstance(reduction.arg, Reduce)
            and any(range_.extent == 3072 for range_ in reduction.arg.ranges)
            and contains_select(reduction.arg.value)
            for reduction in triton_schedule._reduction_values(kernel)
        )
    )
    assert triton_schedule._structural_contraction(failing_shape) is not None

    planned = schedule_one(failing_shape, TritonSchedulePolicy())
    reduction_expr = next(
        reduction
        for reduction in triton_schedule._reduction_values(failing_shape)
        if isinstance(reduction.arg, Reduce) and any(
            range_.extent == 3072 for range_ in reduction.arg.ranges
        )
    )
    reduction_range = reduction_expr.arg.ranges[0]
    reduction_binding = _binding_for(planned, reduction_range.id)
    assert tuple(
        axis.binding for axis in planned.axes if axis.id in reduction_binding.axis_ids
    ) == (scheduled.AxisBinding.LANE,)
    linear = linearize(planned)
    assert not any(instruction.op is LinearOp.REDUCE_INIT for instruction in linear.instructions)
    assert sum(instruction.op is LinearOp.REDUCE_AXIS for instruction in linear.instructions) == 1
    select = next(instruction for instruction in linear.instructions if instruction.op is LinearOp.SELECT)
    branch_producers = {
        result.id: instruction
        for instruction in linear.instructions
        if instruction.result is not None
        for result in (instruction.result,)
    }
    for operand in select.operands[1:]:
        producer = branch_producers[operand]
        assert producer.op is LinearOp.BROADCAST
        assert producer.result is not None
        assert producer.result.type.shape == (4096,)


def test_triton_uses_program_and_lane_for_reduction_output_coordinates() -> None:
    source = Tensor.input("triton_reduction", (3, 10), dtype="float32")
    kernel = single_kernel(source.sum(1))
    ir = schedule_one(kernel, TritonSchedulePolicy(block_size=4))
    scheduled.validate_scheduled_kernel(ir)
    bindings = {binding.range_id: binding for binding in ir.bindings}
    output_binding = bindings[kernel.loop_ranges[0].id]
    assert output_binding.axis_ids == (ir.axes[0].id, ir.axes[1].id)
    assert output_binding.strides == (4, 1)
    assert output_binding.needs_mask is True
    metadata = kernel.stores[0].value.arg
    assert isinstance(metadata, Reduce)
    reduction_range = metadata.ranges[0]
    assert bindings[reduction_range.id].axis_ids == (ir.axes[2].id,)
    assert ir.axes[0].binding is scheduled.AxisBinding.PROGRAM
    assert ir.axes[0].extent == 1
    assert ir.axes[1].binding is scheduled.AxisBinding.LANE
    assert ir.axes[2].binding is scheduled.AxisBinding.SERIAL


@pytest.mark.parametrize(
    ("logical_k", "physical_k"),
    [(128, 128), (768, 1024), (4096, 4096)],
)
def test_triton_structural_contraction_maps_outputs_to_program_and_k_to_lane(
    logical_k: int, physical_k: int
) -> None:
    left = Tensor.input(f"triton_structural_left_{logical_k}", (2, logical_k), dtype="float32")
    right = Tensor.input(f"triton_structural_right_{logical_k}", (logical_k, 3), dtype="float32")
    kernel = single_kernel(left.matmul(right))
    ir = schedule_one(kernel, TritonSchedulePolicy(block_size=4))
    scheduled.validate_scheduled_kernel(ir)

    assert [axis.binding for axis in ir.axes] == [
        scheduled.AxisBinding.PROGRAM,
        scheduled.AxisBinding.PROGRAM,
        scheduled.AxisBinding.LANE,
    ]
    assert [axis.extent for axis in ir.axes] == [2, 3, physical_k]
    output_bindings = [
        binding
        for binding in ir.bindings
        if binding.range_id in {range_.id for range_ in kernel.loop_ranges}
    ]
    assert all(len(binding.axis_ids) == 1 and not binding.needs_mask for binding in output_bindings)
    reduction = kernel.stores[0].value.arg
    assert isinstance(reduction, Reduce)
    reduction_range = reduction.ranges[0]
    reduction_binding = _binding_for(ir, reduction_range.id)
    assert reduction_binding.axis_ids == (ir.axes[-1].id,)
    assert reduction_binding.extent == logical_k
    assert reduction_binding.needs_mask is (logical_k != physical_k)

    linear = linearize(ir)
    reduce_axis = next(
        instruction
        for instruction in linear.instructions
        if instruction.op is LinearOp.REDUCE_AXIS
    )
    assert isinstance(reduce_axis.attrs, ReduceAxisAttrs)
    assert reduce_axis.attrs.op.name == "SUM"
    assert not any(
        instruction.op is LinearOp.REDUCE_INIT for instruction in linear.instructions
    )


def test_triton_structural_contraction_supports_max_with_the_source_identity() -> None:
    source = Tensor.input("triton_structural_max", (2, 768), dtype="float32")
    kernel = single_kernel(source.max(1))
    ir = schedule_one(kernel, TritonSchedulePolicy())
    scheduled.validate_scheduled_kernel(ir)

    reduction = next(
        instruction
        for instruction in linearize(ir).instructions
        if instruction.op is LinearOp.REDUCE_AXIS
    )
    assert isinstance(reduction.attrs, ReduceAxisAttrs)
    assert reduction.attrs.op.name == "MAX"
    source_reduction = kernel.stores[0].value.arg
    assert isinstance(source_reduction, Reduce)
    assert reduction.attrs.identity == source_reduction.identity.arg


def test_triton_k64_and_unsupported_structures_keep_exhaustive_fallback() -> None:
    k64 = single_kernel(
        Tensor.input("triton_k64_fallback", (2, 64), dtype="float32").sum(1)
    )
    k64_ir = schedule_one(k64, TritonSchedulePolicy())
    k64_output = _binding_for(k64_ir, k64.loop_ranges[0].id)
    assert len(k64_output.axis_ids) == 2
    assert sum(axis.binding is scheduled.AxisBinding.PROGRAM for axis in k64_ir.axes) == 1
    assert sum(axis.binding is scheduled.AxisBinding.LANE for axis in k64_ir.axes) == 1
    k64_reduction_expr = k64.stores[0].value.arg
    assert isinstance(k64_reduction_expr, Reduce)
    k64_reduction = k64_reduction_expr.ranges[0]
    assert all(
        axis.binding is scheduled.AxisBinding.SERIAL
        for axis in k64_ir.axes
        if axis.id in _binding_for(k64_ir, k64_reduction.id).axis_ids
    )
    assert not any(
        instruction.op is LinearOp.REDUCE_AXIS
        for instruction in linearize(k64_ir).instructions
    )

    left = Tensor.input("triton_multiple_structural_left", (2, 128), dtype="float32")
    right = Tensor.input("triton_multiple_structural_right", (2, 128), dtype="float32")
    multiple = single_kernel(left.sum(1) + right.sum(1))
    multiple_ir = schedule_one(multiple, TritonSchedulePolicy())
    assert sum(axis.binding is scheduled.AxisBinding.PROGRAM for axis in multiple_ir.axes) == 1
    assert sum(axis.binding is scheduled.AxisBinding.LANE for axis in multiple_ir.axes) == 1
    assert not any(
        instruction.op is LinearOp.REDUCE_AXIS
        for instruction in linearize(multiple_ir).instructions
    )

    argmax = single_kernel(
        Tensor.input("triton_argmax_structural_fallback", (2, 128), dtype="float32").argmax(1)
    )
    argmax_ir = schedule_one(argmax, TritonSchedulePolicy())
    assert sum(axis.binding is scheduled.AxisBinding.PROGRAM for axis in argmax_ir.axes) == 1
    assert sum(axis.binding is scheduled.AxisBinding.LANE for axis in argmax_ir.axes) == 1
    assert not any(
        instruction.op is LinearOp.ARG_REDUCE_AXIS
        for instruction in linearize(argmax_ir).instructions
    )

    four_dimensional = single_kernel(
        Tensor.input("triton_four_output_ranges", (2, 2, 2, 2, 128), dtype="float32").sum(4)
    )
    four_ir = schedule_one(four_dimensional, TritonSchedulePolicy())
    assert sum(axis.binding is scheduled.AxisBinding.PROGRAM for axis in four_ir.axes) == 1
    assert sum(axis.binding is scheduled.AxisBinding.LANE for axis in four_ir.axes) == 1


def test_unrepresentable_target_shape_is_marked_for_serial_baseline_fallback() -> None:
    # A validated Reduce cannot reuse a LOOP range as its reduction range, so
    # exercise the closed-policy helper directly with adversarial metadata.
    target = Range(0, 4, RangeKind.LOOP)
    reduction = Expr(
        ExprOp.REDUCE,
        np.dtype("float32"),
        arg=SimpleNamespace(ranges=(target,)),
    )
    kernel = RangeKernel((target,), (), (), (), (reduction,))
    assert triton_schedule._target_has_unrepresentable_reduction_shape(kernel, target.id)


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


def test_triton_full_reduction_keeps_the_serial_baseline() -> None:
    source = Tensor.input("triton_full_reduction", (5, 10), dtype="float32")
    kernel = single_kernel(source.sum())
    ir = schedule_one(kernel, TritonSchedulePolicy(block_size=4))
    scheduled.validate_scheduled_kernel(ir)
    assert all(axis.binding is scheduled.AxisBinding.SERIAL for axis in ir.axes)
    assert all(axis.binding not in {scheduled.AxisBinding.PROGRAM, scheduled.AxisBinding.LANE} for axis in ir.axes)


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
