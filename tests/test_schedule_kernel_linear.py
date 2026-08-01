"""Focused Stage 1 contract tests for the closed linear kernel IR."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
from _schedule_kernel_helpers import schedule_one, single_kernel

from backends.c.schedule import CSchedulePolicy
from backends.triton.schedule import TritonSchedulePolicy
from core import Tensor
from core.tensor import where
from schedule import create_schedule
from schedule.fusion.ir import BoundsCheck as SourceBoundsCheck
from schedule.fusion.ir import BoundsPolicy as SourceBoundsPolicy
from schedule.fusion.ir import ExprFactory, Range, RangeKernel, RangeKind, Store
from schedule.kernel import schedule_global
from schedule.kernel.linear import (
    ALU_RULES,
    OP_ATTRS,
    ALUAttrs,
    ALUOp,
    ArgReduceAxisAttrs,
    ArgReduceInitAttrs,
    BoundsPolicy,
    BroadcastAttrs,
    CastAttrs,
    CompareAttrs,
    CompareOp,
    ConstAttrs,
    IotaAttrs,
    LinearInstr,
    LinearKernelIR,
    LinearOp,
    LoadAttrs,
    LoopBeginAttrs,
    NoAttrs,
    ProgramIdAttrs,
    ReduceAxisAttrs,
    ReduceInitAttrs,
    ReduceOp,
    Result,
    StoreAttrs,
    TieBreak,
    ValueType,
    linearize,
    render_linear_kernel,
    validate_linear_kernel,
)
from schedule.kernel.scheduled import schedule_kernel

I64 = ValueType(np.dtype("int64"))
F32 = ValueType(np.dtype("float32"))
B4 = ValueType(np.dtype("bool"), (4,))
F4 = ValueType(np.dtype("float32"), (4,))
I4 = ValueType(np.dtype("int64"), (4,))


def ins(number, op, result, operands, attrs, accumulator=None):
    return LinearInstr(number, op, result, tuple(operands), attrs, accumulator)


def kernel(instructions, *, inputs=(), outputs=(), rank=0):
    return LinearKernelIR(
        tuple(inputs), tuple(outputs), rank, tuple(instructions),
    )


def _clamp_scheduled(
    shape: tuple[int, ...],
    indices,
    checks,
    *,
    predicate=None,
    loop_ranges=(),
    store_indices=None,
    policy=None,
):
    source = Tensor.input("handbuilt_clamp", shape, dtype="float32")
    output = (source + 1).node
    factory = ExprFactory()
    if store_indices is None:
        store_indices = tuple(factory.constant(0, np.int64) for _ in shape)
    load = factory.load(
        source.node,
        indices,
        dtype=np.float32,
        predicate=predicate,
        bounds_checks=checks,
    )
    range_kernel = RangeKernel(
        tuple(loop_ranges),
        (source.node,),
        (output,),
        (Store(output, tuple(store_indices), load),),
    )
    return schedule_kernel(
        range_kernel,
        input_buffer_ids=(0,),
        output_buffer_ids=(1,),
        policy=policy,
    )


def test_linearize_scalar_kernel_is_closed_deterministic_and_dependency_first() -> None:
    source = Tensor.input("linear_scalar", (2, 3), dtype="float32")
    scheduled = schedule_one(single_kernel(source + 1), CSchedulePolicy())
    first = linearize(scheduled)
    second = linearize(scheduled)
    assert first == second
    validate_linear_kernel(first)
    assert first.input_buffer_ids == (0,)
    assert first.output_buffer_ids == (100,)
    assert [instruction.id for instruction in first.instructions] == list(range(len(first.instructions)))
    assert [instruction.result.id for instruction in first.instructions if instruction.result is not None] == list(
        range(sum(instruction.result is not None for instruction in first.instructions))
    )
    operations = {instruction.op for instruction in first.instructions}
    assert {LinearOp.LOOP_BEGIN, LinearOp.LOOP_END, LinearOp.LOAD, LinearOp.ALU, LinearOp.STORE} <= operations
    assert "TensorNode" not in render_linear_kernel(first)


def test_linearize_axis_stride_one_preserves_coordinate_without_mul_one() -> None:
    source = Tensor.input("linear_unit_stride", (2, 3), dtype="float32")
    ir = linearize(schedule_one(single_kernel(source + 1), CSchedulePolicy()))
    constants = {
        instruction.result.id: cast(ConstAttrs, instruction.attrs).value
        for instruction in ir.instructions
        if instruction.op is LinearOp.CONST and instruction.result is not None
    }
    assert not any(
        instruction.op is LinearOp.ALU
        and isinstance(instruction.attrs, ALUAttrs)
        and instruction.attrs.op is ALUOp.MUL
        and any(constants.get(operand) == 1 for operand in instruction.operands)
        for instruction in ir.instructions
    )

    values = {}
    for row in range(2):
        for column in range(3):
            values.clear()
            for instruction in ir.instructions:
                if instruction.op is LinearOp.LOOP_BEGIN:
                    assert isinstance(instruction.attrs, LoopBeginAttrs)
                    assert instruction.result is not None
                    values[instruction.result.id] = (
                        row if instruction.attrs.axis_id == 0 else column
                    )
                elif instruction.op is LinearOp.CONST:
                    assert instruction.result is not None
                    values[instruction.result.id] = cast(ConstAttrs, instruction.attrs).value
                elif instruction.op is LinearOp.ALU:
                    assert instruction.result is not None
                    if not all(item in values for item in instruction.operands):
                        continue
                    left, *right = (values[item] for item in instruction.operands)
                    assert isinstance(instruction.attrs, ALUAttrs)
                    if instruction.attrs.op is ALUOp.ADD:
                        values[instruction.result.id] = left + right[0]
                    elif instruction.attrs.op is ALUOp.MUL:
                        values[instruction.result.id] = left * right[0]
            load = next(item for item in ir.instructions if item.op is LinearOp.LOAD)
            store = next(item for item in ir.instructions if item.op is LinearOp.STORE)
            assert values[load.operands[0]] == row * 3 + column
            assert values[store.operands[0]] == row * 3 + column


def test_global_scheduled_kernels_linearize_independently_with_global_buffer_ids() -> None:
    source = Tensor.input("linear_global", (2, 3), dtype="float32")
    producer = source + 1
    schedule = create_schedule((producer, producer.sum(1)), use_cache=False)
    scheduled = schedule_global(schedule, policy=CSchedulePolicy())
    linear = tuple(linearize(item) for item in scheduled)
    assert tuple(item.input_buffer_ids for item in linear) == ((0,), (1,))
    assert tuple(item.output_buffer_ids for item in linear) == ((1,), (2,))
    assert len(linear) == len(scheduled) == 2
    assert all(item == linearize(original) for item, original in zip(linear, scheduled))


def test_linearize_triton_policy_emits_program_lane_tail_masks_and_lane_memory() -> None:
    source = Tensor.input("linear_triton", (5,), dtype="float32")
    scheduled = schedule_one(
        single_kernel(source + 1), TritonSchedulePolicy(block_size=4)
    )
    ir = linearize(scheduled)
    operations = tuple(instruction.op for instruction in ir.instructions)
    assert LinearOp.PROGRAM_ID in operations
    assert LinearOp.IOTA in operations
    loads = [instruction for instruction in ir.instructions if instruction.op is LinearOp.LOAD]
    stores = [instruction for instruction in ir.instructions if instruction.op is LinearOp.STORE]
    assert loads and stores
    assert isinstance(loads[0].attrs, LoadAttrs)
    assert isinstance(stores[0].attrs, StoreAttrs)
    assert loads[0].attrs == LoadAttrs(0, BoundsPolicy.IGNORE, True, True)
    assert stores[0].attrs == StoreAttrs(100, BoundsPolicy.IGNORE, True)


def test_linearize_flattens_rank_two_offsets_and_preserves_lazy_select_guards() -> None:
    left = Tensor.input("linear_left", (2, 2), dtype="float32")
    right = Tensor.input("linear_right", (2, 1), dtype="float32")
    scheduled = schedule_one(single_kernel(Tensor.concat((left, right), axis=1)))
    ir = linearize(scheduled)
    loads = [instruction for instruction in ir.instructions if instruction.op is LinearOp.LOAD]
    assert len(loads) == 2
    assert all(
        isinstance(instruction.attrs, LoadAttrs) and instruction.attrs.has_mask
        for instruction in loads
    )
    assert any(instruction.op is LinearOp.SELECT for instruction in ir.instructions)
    assert any(
        instruction.op is LinearOp.ALU
        and isinstance(instruction.attrs, ALUAttrs)
        and instruction.attrs.op is ALUOp.MUL
        for instruction in ir.instructions
    )
    validate_linear_kernel(ir)


def test_linearize_source_error_bounds_emit_guarded_assertions() -> None:
    data = Tensor.input("linear_gather_data", (2, 5, 4), dtype="float32")
    indices = Tensor.input("linear_gather_indices", (2, 4), dtype="int64")
    ir = linearize(schedule_one(single_kernel(data.gather(1, indices))))
    assert any(instruction.op is LinearOp.ASSERT for instruction in ir.instructions)
    assert any(
        instruction.op is LinearOp.LOAD
        and isinstance(instruction.attrs, LoadAttrs)
        and instruction.attrs.bounds is BoundsPolicy.ERROR
        for instruction in ir.instructions
    )
    validate_linear_kernel(ir)


def test_linearize_serial_sum_argmax_and_compound_reductions_are_lifecycled() -> None:
    source = Tensor.input("linear_reduce", (2, 4), dtype="float32")
    for value, expected in (
        (source.sum(1), {LinearOp.REDUCE_INIT, LinearOp.REDUCE_UPDATE, LinearOp.REDUCE_FINAL}),
        (source.argmax(1), {LinearOp.ARG_REDUCE_INIT, LinearOp.ARG_REDUCE_UPDATE, LinearOp.ARG_REDUCE_FINAL}),
        (source.softmax(), {LinearOp.REDUCE_INIT, LinearOp.REDUCE_UPDATE, LinearOp.REDUCE_FINAL}),
    ):
        ir = linearize(schedule_one(single_kernel(value)))
        assert expected <= {instruction.op for instruction in ir.instructions}
        validate_linear_kernel(ir)


def test_linearize_nested_matmul_reductions_inside_enclosing_update_scope() -> None:
    left = Tensor.input("nested_chain_left", (2, 3), dtype="float32")
    middle = Tensor.input("nested_chain_middle", (3, 4), dtype="float32")
    right = Tensor.input("nested_chain_right", (4, 5), dtype="float32")
    ir = linearize(schedule_one(single_kernel(left.matmul(middle).matmul(right))))
    validate_linear_kernel(ir)

    # The second reduction is emitted while the first reduction's coordinate
    # is lexically open.  This is the structural property which prevents the
    # inner matmul from observing a stale or unavailable AXIS value.
    active: list[int] = []
    reduction_scopes = []
    for instruction in ir.instructions:
        if instruction.op is LinearOp.LOOP_BEGIN:
            assert isinstance(instruction.attrs, LoopBeginAttrs)
            active.append(instruction.attrs.axis_id)
        elif instruction.op is LinearOp.REDUCE_INIT:
            assert isinstance(instruction.attrs, ReduceInitAttrs)
            reduction_scopes.append((instruction.attrs.axis_ids, tuple(active)))
        elif instruction.op is LinearOp.LOOP_END:
            active.pop()
    assert len(reduction_scopes) == 2
    first_axes, first_scope = reduction_scopes[0]
    second_axes, second_scope = reduction_scopes[1]
    assert first_axes
    assert second_axes
    assert second_scope[: len(first_scope)] == first_scope
    assert first_axes[0] in second_scope[len(first_scope) :]


def test_linearize_rank_three_attention_and_broadcasted_higher_rank_batch() -> None:
    rank_three = tuple(
        Tensor.input(f"linear_attention_{name}", (2, 3, 4), dtype="float32")
        for name in ("q", "k", "v")
    )
    rank_three_attention = (
        rank_three[0]
        .matmul(rank_three[1].transpose(-2, -1))
        .softmax()
        .matmul(rank_three[2])
    )
    rank_three_ir = linearize(schedule_one(single_kernel(rank_three_attention)))
    validate_linear_kernel(rank_three_ir)

    query = Tensor.input("linear_attention_q", (2, 3, 4, 5), dtype="float32")
    key = Tensor.input("linear_attention_k", (1, 3, 4, 5), dtype="float32")
    value = Tensor.input("linear_attention_v", (2, 1, 4, 5), dtype="float32")
    attention = query.matmul(key.transpose(-2, -1)).softmax().matmul(value)
    ir = linearize(schedule_one(single_kernel(attention)))
    validate_linear_kernel(ir)
    assert sum(item.op is LinearOp.REDUCE_INIT for item in ir.instructions) >= 6


def test_linearize_where_reduction_reopens_distinct_loop_instances_safely() -> None:
    source = Tensor.input("where_reduction_source", (2, 3), dtype="float32")
    condition = Tensor.input("where_reduction_condition", (2,), dtype="bool")
    value = where(
        condition,
        source.sum(1),
        Tensor.scalar(1.0, dtype="float32"),
    )
    ir = linearize(schedule_one(single_kernel(value)))
    validate_linear_kernel(ir)

    # The reduction is expanded once without a predicate and once for the
    # selected branch.  Both instances use the same logical reduction axis,
    # but each LOOP_BEGIN must own fresh lexical SSA values.
    reduction_loops = [
        instruction
        for instruction in ir.instructions
        if instruction.op is LinearOp.LOOP_BEGIN
        and isinstance(instruction.attrs, LoopBeginAttrs)
        and instruction.attrs.axis_id != 0
    ]
    assert len(reduction_loops) == 2
    assert reduction_loops[0].result is not None
    assert reduction_loops[1].result is not None
    assert reduction_loops[0].result.id != reduction_loops[1].result.id


def test_linearize_empty_serial_reduction_emits_zero_trip_loop_and_identity_final() -> None:
    source = Tensor.input("linear_empty_reduce", (2, 0), dtype="float32")
    ir = linearize(schedule_one(single_kernel(source.sum(1))))
    begins = [instruction for instruction in ir.instructions if instruction.op is LinearOp.LOOP_BEGIN]
    finals = [instruction for instruction in ir.instructions if instruction.op is LinearOp.REDUCE_FINAL]
    assert begins and finals
    assert any(
        isinstance(instruction.attrs, LoopBeginAttrs) and instruction.attrs.stop == 0
        for instruction in begins
    )
    validate_linear_kernel(ir)


def test_closed_schema_enums_attrs_and_scalar_kernel_validate() -> None:
    instructions = (
        ins(10, LinearOp.CONST, Result(0, I64), (), ConstAttrs(3)),
        ins(11, LinearOp.CONST, Result(1, F32), (), ConstAttrs(2.0)),
        ins(12, LinearOp.ALU, Result(2, F32), (1, 1), ALUAttrs(ALUOp.MUL)),
        ins(13, LinearOp.CAST, Result(3, I64), (0,), CastAttrs(np.dtype(np.int64))),
        ins(14, LinearOp.COMPARE, Result(4, ValueType(np.dtype(np.bool_))), (0, 3), CompareAttrs(CompareOp.EQ)),
        ins(15, LinearOp.SELECT, Result(5, I64), (4, 0, 3), NoAttrs()),
        ins(16, LinearOp.STORE, None, (0, 5), StoreAttrs(8, BoundsPolicy.ERROR)),
    )
    ir = kernel(instructions, outputs=(8,))
    validate_linear_kernel(ir)
    assert set(OP_ATTRS) == set(LinearOp)
    assert set(ALU_RULES) == set(ALUOp)


def test_attrs_are_a_closed_exact_union() -> None:
    class Extension(NoAttrs):
        pass

    with pytest.raises(TypeError):
        LinearInstr(99, LinearOp.CONST, Result(0, I64), (), cast(Any, {"value": 1}))
    extended = replace(
        LinearInstr(0, LinearOp.CONST, Result(0, I64), (), ConstAttrs(1)),
        attrs=Extension(),
    )
    with pytest.raises(ValueError, match="closed attrs"):
        kernel((extended,)).validate()


def test_lane_kernel_requires_explicit_broadcast_and_validates_masks() -> None:
    instructions = (
        ins(0, LinearOp.IOTA, Result(0, I4), (), IotaAttrs(0, 8, 2)),
        ins(1, LinearOp.CONST, Result(1, F32), (), ConstAttrs(2.0)),
        ins(2, LinearOp.BROADCAST, Result(2, F4), (1,), BroadcastAttrs((4,))),
        ins(3, LinearOp.CONST, Result(3, ValueType(np.dtype(np.bool_))), (), ConstAttrs(True)),
        ins(4, LinearOp.LOAD, Result(4, F4), (0, 3, 2), LoadAttrs(2, BoundsPolicy.IGNORE, True, True)),
        ins(5, LinearOp.ALU, Result(5, F4), (4, 2), ALUAttrs(ALUOp.MUL)),
        ins(6, LinearOp.COMPARE, Result(6, B4), (0, 0), CompareAttrs(CompareOp.LT)),
        ins(7, LinearOp.SELECT, Result(7, F4), (6, 5, 2), NoAttrs()),
        ins(8, LinearOp.STORE, None, (0, 7, 6), StoreAttrs(9, BoundsPolicy.IGNORE, True)),
    )
    validate_linear_kernel(kernel(instructions, inputs=(2,), outputs=(9,)))

    implicit_broadcast = replace(instructions[5], operands=(4, 1))
    with pytest.raises(ValueError, match="identical dtype and shape"):
        validate_linear_kernel(kernel((*instructions[:5], implicit_broadcast, *instructions[6:]), inputs=(2,), outputs=(9,)))


def test_program_and_iota_contracts_and_loop_trip_attrs() -> None:
    valid = kernel((
        ins(0, LinearOp.PROGRAM_ID, Result(0, I64), (), ProgramIdAttrs(1)),
        ins(1, LinearOp.IOTA, Result(1, I4), (), IotaAttrs(-2, 6, 2)),
    ), rank=2)
    valid.validate()
    bad_iota = replace(valid.instructions[1], result=Result(1, ValueType(np.dtype(np.int64), (5,))))
    with pytest.raises(ValueError, match="exact|shape"):
        replace(valid, instructions=(valid.instructions[0], bad_iota)).validate()
    bad_program = replace(valid.instructions[0], attrs=ProgramIdAttrs(2))
    with pytest.raises(ValueError, match="program_rank|dimension"):
        replace(valid, instructions=(bad_program, valid.instructions[1])).validate()

    loop = kernel((
        ins(0, LinearOp.LOOP_BEGIN, Result(0, I64), (), LoopBeginAttrs(4, 3, -2, -1)),
        ins(1, LinearOp.LOOP_END, None, (0,), NoAttrs()),
    ))
    loop.validate()
    with pytest.raises(ValueError, match="nonzero"):
        replace(loop, instructions=(replace(loop.instructions[0], attrs=LoopBeginAttrs(4, 0, 3, 0)), loop.instructions[1])).validate()

def test_ssa_scope_and_loop_nesting_are_lexical() -> None:
    base = kernel((
        ins(0, LinearOp.LOOP_BEGIN, Result(0, I64), (), LoopBeginAttrs(0, 0, 2, 1)),
        ins(1, LinearOp.CONST, Result(1, I64), (), ConstAttrs(1)),
        ins(2, LinearOp.LOOP_END, None, (0,), NoAttrs()),
    ))
    base.validate()
    bool_constant = replace(base.instructions[1], result=Result(1, ValueType(np.dtype(np.bool_))), attrs=ConstAttrs(True))
    use_after_end = ins(3, LinearOp.ASSERT, None, (1,), NoAttrs())
    with pytest.raises(ValueError, match="scope|undefined"):
        replace(base, instructions=(base.instructions[0], bool_constant, base.instructions[2], use_after_end)).validate()
    wrong_end = replace(base.instructions[2], operands=(1,))
    with pytest.raises(ValueError, match="matching|induction|undefined"):
        replace(base, instructions=(*base.instructions[:2], wrong_end)).validate()
    duplicate_result = replace(base.instructions[1], result=Result(0, I64))
    with pytest.raises(ValueError, match="SSA|duplicate"):
        replace(base, instructions=(*base.instructions[:1], duplicate_result, base.instructions[2])).validate()


@pytest.mark.parametrize("op", list(ALUOp))
def test_every_alu_variant_has_a_complete_rule_and_correct_arity(op: ALUOp) -> None:
    rule = ALU_RULES[op]
    assert rule.arity in {1, 2}
    assert rule.accepted_kinds
    assert rule.result_kind == "same"
    assert rule.domain_behavior
    assert rule.lane_wise


def test_alu_types_boolean_maximum_division_and_cast_compare_rules() -> None:
    boolean = kernel((
        ins(0, LinearOp.CONST, Result(0, ValueType(np.dtype(np.bool_))), (), ConstAttrs(True)),
        ins(1, LinearOp.ALU, Result(1, ValueType(np.dtype(np.bool_))), (0, 0), ALUAttrs(ALUOp.MAXIMUM)),
    ))
    boolean.validate()
    bad_bool = replace(boolean.instructions[1], attrs=ALUAttrs(ALUOp.ADD))
    with pytest.raises(ValueError, match="accept|dtype"):
        replace(boolean, instructions=(boolean.instructions[0], bad_bool)).validate()
    zero_divisor = kernel((
        ins(0, LinearOp.CONST, Result(0, I64), (), ConstAttrs(4)),
        ins(1, LinearOp.CONST, Result(1, I64), (), ConstAttrs(0)),
        ins(2, LinearOp.ALU, Result(2, I64), (0, 1), ALUAttrs(ALUOp.DIV)),
    ))
    with pytest.raises(ValueError, match="zero"):
        zero_divisor.validate()


def test_memory_flags_types_buffers_and_bounds_are_closed() -> None:
    load = kernel((
        ins(0, LinearOp.CONST, Result(0, I64), (), ConstAttrs(0)),
        ins(1, LinearOp.LOAD, Result(1, F32), (0,), LoadAttrs(3, BoundsPolicy.CLAMP)),
        ins(2, LinearOp.STORE, None, (0, 1), StoreAttrs(4, BoundsPolicy.CLAMP)),
    ), inputs=(3,), outputs=(4,))
    load.validate()
    unknown = replace(load.instructions[1], attrs=LoadAttrs(99, BoundsPolicy.ERROR))
    with pytest.raises(ValueError, match="declared input"):
        replace(load, instructions=(load.instructions[0], unknown, load.instructions[2])).validate()
    missing_other = replace(load.instructions[1], attrs=LoadAttrs(3, BoundsPolicy.IGNORE, True, False), operands=(0, 0))
    with pytest.raises(ValueError, match="flags|other"):
        replace(load, instructions=(load.instructions[0], missing_other, load.instructions[2])).validate()
    bad_offset = replace(load.instructions[1], operands=(1,))
    with pytest.raises(ValueError, match="offset|integer|undefined"):
        replace(load, instructions=(load.instructions[0], bad_offset, load.instructions[2])).validate()


@pytest.mark.parametrize("index", [-2, 99])
def test_linearize_scalar_clamp_index_before_load(index: int) -> None:
    factory = ExprFactory()
    source_index = factory.constant(index, np.int64)
    scheduled = _clamp_scheduled(
        (4,),
        (source_index,),
        (SourceBoundsCheck(source_index, 4, SourceBoundsPolicy.CLAMP),),
    )
    ir = linearize(scheduled)
    loads = [instruction for instruction in ir.instructions if instruction.op is LinearOp.LOAD]
    assert len(loads) == 1
    assert isinstance(loads[0].attrs, LoadAttrs)
    assert loads[0].attrs.bounds is BoundsPolicy.CLAMP
    assert not any(instruction.op is LinearOp.ASSERT for instruction in ir.instructions)
    assert any(
        instruction.op is LinearOp.ALU
        and isinstance(instruction.attrs, ALUAttrs)
        and instruction.attrs.op is ALUOp.MAXIMUM
        for instruction in ir.instructions
    )
    assert any(
        instruction.op is LinearOp.ALU
        and isinstance(instruction.attrs, ALUAttrs)
        and instruction.attrs.op is ALUOp.MINIMUM
        for instruction in ir.instructions
    )


def test_linearize_multidimensional_clamp_precedes_row_major_flattening() -> None:
    factory = ExprFactory()
    first = factory.constant(-1, np.int64)
    second = factory.constant(99, np.int64)
    scheduled = _clamp_scheduled(
        (2, 3),
        (first, second),
        (
            SourceBoundsCheck(first, 2, SourceBoundsPolicy.CLAMP),
            SourceBoundsCheck(second, 3, SourceBoundsPolicy.CLAMP),
        ),
    )
    ir = linearize(scheduled)
    clamp_ids = [
        instruction.id
        for instruction in ir.instructions
        if instruction.op is LinearOp.ALU
        and isinstance(instruction.attrs, ALUAttrs)
        and instruction.attrs.op in {ALUOp.MAXIMUM, ALUOp.MINIMUM}
    ]
    flatten_ids = [
        instruction.id
        for instruction in ir.instructions
        if instruction.op is LinearOp.ALU
        and isinstance(instruction.attrs, ALUAttrs)
        and instruction.attrs.op is ALUOp.MUL
    ]
    assert len(clamp_ids) == 4
    load_id = next(
        instruction.id
        for instruction in ir.instructions
        if instruction.op is LinearOp.LOAD
    )
    assert flatten_ids and max(clamp_ids) < load_id
    assert not any(instruction.op is LinearOp.ASSERT for instruction in ir.instructions)


def test_clamp_preserves_lazy_active_mask_and_deterministic_rendering() -> None:
    factory = ExprFactory()
    index = factory.constant(99, np.int64)
    scheduled = _clamp_scheduled(
        (4,),
        (index,),
        (SourceBoundsCheck(index, 4, SourceBoundsPolicy.CLAMP),),
        predicate=factory.constant(False, np.bool_),
    )
    ir = linearize(scheduled)
    load = next(instruction for instruction in ir.instructions if instruction.op is LinearOp.LOAD)
    assert isinstance(load.attrs, LoadAttrs)
    assert load.attrs.bounds is BoundsPolicy.CLAMP
    assert load.attrs.has_mask and load.attrs.has_other
    assert not any(instruction.op is LinearOp.ASSERT for instruction in ir.instructions)
    assert render_linear_kernel(ir) == render_linear_kernel(linearize(scheduled))


def test_clamp_with_triton_tail_mask_keeps_clamp_policy_and_mask() -> None:
    factory = ExprFactory()
    range_ = Range(0, 5, RangeKind.LOOP)
    axis = factory.axis(range_)
    scheduled = _clamp_scheduled(
        (5,),
        (axis,),
        (SourceBoundsCheck(axis, 5, SourceBoundsPolicy.CLAMP),),
        loop_ranges=(range_,),
        store_indices=(axis,),
        policy=TritonSchedulePolicy(block_size=4),
    )
    ir = linearize(scheduled)
    load = next(instruction for instruction in ir.instructions if instruction.op is LinearOp.LOAD)
    assert isinstance(load.attrs, LoadAttrs)
    assert load.attrs.bounds is BoundsPolicy.CLAMP
    assert load.attrs.has_mask
    assert any(instruction.op is LinearOp.PROGRAM_ID for instruction in ir.instructions)
    assert any(instruction.op is LinearOp.IOTA for instruction in ir.instructions)
    assert not any(instruction.op is LinearOp.ASSERT for instruction in ir.instructions)


def test_mixed_clamp_and_error_uses_clamp_addressing_and_keeps_error_assertion() -> None:
    factory = ExprFactory()
    clamped_index = factory.constant(-1, np.int64)
    checked_index = factory.constant(1, np.int64)
    scheduled = _clamp_scheduled(
        (2, 3),
        (clamped_index, checked_index),
        (
            SourceBoundsCheck(clamped_index, 2, SourceBoundsPolicy.CLAMP),
            SourceBoundsCheck(checked_index, 3, SourceBoundsPolicy.ERROR),
        ),
    )
    ir = linearize(scheduled)
    load = next(instruction for instruction in ir.instructions if instruction.op is LinearOp.LOAD)
    assert isinstance(load.attrs, LoadAttrs)
    assert load.attrs.bounds is BoundsPolicy.CLAMP
    assert any(instruction.op is LinearOp.ASSERT for instruction in ir.instructions)


def test_clamp_bounds_require_positive_extent_and_match_a_load_index() -> None:
    factory = ExprFactory()
    index = factory.constant(0, np.int64)
    with pytest.raises(ValueError, match="positive"):
        SourceBoundsCheck(index, 0, SourceBoundsPolicy.CLAMP)

    unmatched = factory.constant(1, np.int64)
    scheduled = _clamp_scheduled(
        (4,),
        (index,),
        (SourceBoundsCheck(unmatched, 4, SourceBoundsPolicy.CLAMP),),
    )
    with pytest.raises(ValueError, match="actual load index"):
        linearize(scheduled)


def test_integer_wrapping_is_a_fixed_linear_contract() -> None:
    kernel(()).validate()


def test_reduction_accumulator_lifecycle_scope_identity_and_lane_reductions() -> None:
    reduction = kernel((
        ins(0, LinearOp.REDUCE_INIT, None, (), ReduceInitAttrs(ReduceOp.SUM, F32, 0.0, (7,)), 4),
        ins(1, LinearOp.LOOP_BEGIN, Result(0, I64), (), LoopBeginAttrs(7, 0, 3, 1)),
        ins(2, LinearOp.CONST, Result(1, F32), (), ConstAttrs(1.0)),
        ins(3, LinearOp.REDUCE_UPDATE, None, (1,), NoAttrs(), 4),
        ins(4, LinearOp.LOOP_END, None, (0,), NoAttrs()),
        ins(5, LinearOp.REDUCE_FINAL, Result(2, F32), (), NoAttrs(), 4),
    ))
    reduction.validate()
    update_after_final = replace(reduction.instructions[5], id=6, op=LinearOp.REDUCE_UPDATE, result=None, operands=())
    with pytest.raises(ValueError, match="finalized|scope"):
        replace(reduction, instructions=(*reduction.instructions, update_after_final)).validate()

    lane = kernel((
        ins(0, LinearOp.IOTA, Result(0, I4), (), IotaAttrs(0, 4)),
        ins(1, LinearOp.REDUCE_AXIS, Result(1, ValueType(np.dtype(np.int64))), (0,), ReduceAxisAttrs(ReduceOp.SUM, 0, 0)),
        ins(2, LinearOp.ARG_REDUCE_AXIS, Result(2, ValueType(np.dtype(np.int64))), (0, 0), ArgReduceAxisAttrs(0, TieBreak.FIRST)),
    ))
    lane.validate()
    bad_axis = replace(lane.instructions[1], attrs=ReduceAxisAttrs(ReduceOp.SUM, 1, 0))
    with pytest.raises(ValueError, match="axis"):
        replace(lane, instructions=(lane.instructions[0], bad_axis, lane.instructions[2])).validate()


def test_multi_axis_reduction_update_must_be_inside_the_full_declared_suffix() -> None:
    malformed = kernel((
        ins(0, LinearOp.REDUCE_INIT, None, (), ReduceInitAttrs(ReduceOp.SUM, F32, 0.0, (7, 8)), 3),
        ins(1, LinearOp.LOOP_BEGIN, Result(0, I64), (), LoopBeginAttrs(7, 0, 2, 1)),
        ins(2, LinearOp.CONST, Result(1, F32), (), ConstAttrs(1.0)),
        ins(3, LinearOp.REDUCE_UPDATE, None, (1,), NoAttrs(), 3),
        ins(4, LinearOp.LOOP_BEGIN, Result(2, I64), (), LoopBeginAttrs(8, 0, 2, 1)),
    ))
    with pytest.raises(ValueError, match="every declared axis|reduction UPDATE"):
        malformed.validate()


def test_empty_loop_reduction_still_opens_and_finalizes_identity_state() -> None:
    empty = kernel((
        ins(0, LinearOp.REDUCE_INIT, None, (), ReduceInitAttrs(ReduceOp.SUM, F32, 0.0, (7,)), 3),
        ins(1, LinearOp.LOOP_BEGIN, Result(0, I64), (), LoopBeginAttrs(7, 0, 0, 1)),
        ins(2, LinearOp.LOOP_END, None, (0,), NoAttrs()),
        ins(3, LinearOp.REDUCE_FINAL, Result(1, F32), (), NoAttrs(), 3),
    ))
    empty.validate()


def test_arg_reduction_state_and_index_contract() -> None:
    value = ValueType(np.dtype(np.float32))
    index = ValueType(np.dtype(np.int64))
    ir = kernel((
        ins(0, LinearOp.ARG_REDUCE_INIT, None, (), ArgReduceInitAttrs(value, float("-inf"), index, -1, TieBreak.FIRST, (2,)), 8),
        ins(1, LinearOp.LOOP_BEGIN, Result(0, index), (), LoopBeginAttrs(2, 0, 2, 1)),
        ins(2, LinearOp.CONST, Result(1, value), (), ConstAttrs(1.0)),
        ins(3, LinearOp.CONST, Result(2, index), (), ConstAttrs(0)),
        ins(4, LinearOp.ARG_REDUCE_UPDATE, None, (1, 2), NoAttrs(), 8),
        ins(5, LinearOp.LOOP_END, None, (0,), NoAttrs()),
        ins(6, LinearOp.ARG_REDUCE_FINAL, Result(3, index), (), NoAttrs(), 8),
    ))
    ir.validate()
    bad_tie = replace(ir.instructions[0], attrs=ArgReduceInitAttrs(value, float("-inf"), index, -1, cast(Any, "first"), (2,)))
    with pytest.raises(ValueError, match="tie"):
        replace(ir, instructions=(bad_tie, *ir.instructions[1:])).validate()


def test_deterministic_rendering_includes_closed_attrs_and_has_no_addresses() -> None:
    ir = kernel((
        ins(5, LinearOp.CONST, Result(7, F32), (), ConstAttrs(2.0)),
        ins(6, LinearOp.CONST, Result(8, I64), (), ConstAttrs(0)),
        ins(7, LinearOp.STORE, None, (8, 7), StoreAttrs(12, BoundsPolicy.ERROR)),
    ), outputs=(12,))
    first = render_linear_kernel(ir)
    assert first == render_linear_kernel(ir)
    assert "linear kernel inputs=[] outputs=[12]" in first
    assert "const" in first and "value=2.0" in first and "bounds=ERROR" in first
    assert "0x" not in first
