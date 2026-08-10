"""Host-side contracts for the ordinary Triton Linear IR renderer."""

from __future__ import annotations

import ast
import importlib.util
import re
import subprocess
import sys
import tempfile
from dataclasses import replace
from typing import Any

import ml_dtypes
import numpy as np
import pytest
from _schedule_kernel_helpers import schedule_one, single_kernel

from backends.c.schedule import CSchedulePolicy
from backends.triton.compiler import TritonOptions
from backends.triton.render import (
    ALU_RENDERERS,
    COMPARE_RENDERERS,
    LINEAR_OP_RENDERERS,
    RenderedTritonKernel,
    TritonCapabilityError,
    _Renderer,
    render_triton_kernel,
)
from backends.triton.schedule import TritonSchedulePolicy
from core import Tensor
from core.tensor import where
from nn.models.gpt2 import Block, GPTConfig
from schedule import create_schedule
from schedule.kernel.linear import (
    ALU_RULES,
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
    LinearMemoryProof,
    LinearOp,
    LoadAttrs,
    LoopBeginAttrs,
    MemoryProofKind,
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
)


def _render(value, *, block_size: int = 4) -> RenderedTritonKernel:
    scheduled = schedule_one(
        single_kernel(value), TritonSchedulePolicy(block_size=block_size)
    )
    return render_triton_kernel(linearize(scheduled))


def _nonselected_trap_kernel() -> LinearKernelIR:
    integer = ValueType(np.dtype("int32"))
    lane_integer = ValueType(np.dtype("int32"), (4,))
    boolean = ValueType(np.dtype("bool"))
    lane_boolean = ValueType(np.dtype("bool"), (4,))
    instructions = (
        LinearInstr(0, LinearOp.IOTA, Result(0, ValueType(np.dtype("int64"), (4,))), (), IotaAttrs(0, 4)),
        LinearInstr(1, LinearOp.CONST, Result(1, boolean), (), ConstAttrs(False)),
        LinearInstr(2, LinearOp.BROADCAST, Result(2, lane_boolean), (1,), BroadcastAttrs((4,))),
        LinearInstr(3, LinearOp.LOAD, Result(3, lane_integer), (0,), LoadAttrs(0, BoundsPolicy.ERROR)),
        LinearInstr(4, LinearOp.CONST, Result(4, integer), (), ConstAttrs(1)),
        LinearInstr(5, LinearOp.BROADCAST, Result(5, lane_integer), (4,), BroadcastAttrs((4,))),
        LinearInstr(6, LinearOp.ALU, Result(6, lane_integer), (5, 3), ALUAttrs(ALUOp.DIV)),
        LinearInstr(7, LinearOp.CONST, Result(7, integer), (), ConstAttrs(-1)),
        LinearInstr(8, LinearOp.BROADCAST, Result(8, lane_integer), (7,), BroadcastAttrs((4,))),
        LinearInstr(9, LinearOp.LOAD, Result(9, lane_integer), (8,), LoadAttrs(0, BoundsPolicy.ERROR)),
        LinearInstr(10, LinearOp.ALU, Result(10, lane_integer), (6, 9), ALUAttrs(ALUOp.ADD)),
        LinearInstr(11, LinearOp.CONST, Result(11, integer), (), ConstAttrs(7)),
        LinearInstr(12, LinearOp.BROADCAST, Result(12, lane_integer), (11,), BroadcastAttrs((4,))),
        LinearInstr(13, LinearOp.SELECT, Result(13, lane_integer), (2, 10, 12), NoAttrs()),
        LinearInstr(14, LinearOp.STORE, None, (0, 13), StoreAttrs(1, BoundsPolicy.ERROR)),
    )
    proofs = (
        LinearMemoryProof(3, 0, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4),
        LinearMemoryProof(9, 0, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4),
        LinearMemoryProof(14, 1, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4),
    )
    return LinearKernelIR((0,), (1,), 0, instructions, (), proofs)


def _direct_dot_kernel(
    dtype: np.dtype | str,
    *,
    k: int = 16,
    output_dtype: np.dtype | str | None = None,
    with_accumulator_casts: bool = True,
) -> LinearKernelIR:
    dtype = np.dtype(dtype)
    output_dtype = dtype if output_dtype is None else np.dtype(output_dtype)
    index = ValueType(np.dtype("int64"), (k,))
    lane = ValueType(dtype, (k,))
    accumulator_lane = ValueType(np.dtype("float32"), (k,))
    accumulator = ValueType(np.dtype("float32"))
    scalar_index = ValueType(np.dtype("int64"))
    instructions: list[LinearInstr] = [
        LinearInstr(0, LinearOp.IOTA, Result(0, index), (), IotaAttrs(0, k)),
        LinearInstr(1, LinearOp.LOAD, Result(1, lane), (0,), LoadAttrs(0, BoundsPolicy.ERROR)),
        LinearInstr(2, LinearOp.LOAD, Result(2, lane), (0,), LoadAttrs(1, BoundsPolicy.ERROR)),
    ]
    next_id = 3
    if dtype.name in {"float16", "bfloat16"} and with_accumulator_casts:
        instructions.extend((
            LinearInstr(next_id, LinearOp.CAST, Result(next_id, accumulator_lane), (1,), CastAttrs(np.dtype("float32"))),
            LinearInstr(next_id + 1, LinearOp.CAST, Result(next_id + 1, accumulator_lane), (2,), CastAttrs(np.dtype("float32"))),
        ))
        left_id, right_id = next_id, next_id + 1
        next_id += 2
        product_type = accumulator_lane
    else:
        left_id, right_id = 1, 2
        product_type = lane
    instructions.append(LinearInstr(next_id, LinearOp.ALU, Result(next_id, product_type), (left_id, right_id), ALUAttrs(ALUOp.MUL)))
    product_id = next_id
    next_id += 1
    reduction_type = accumulator if product_type.dtype == np.dtype("float32") else ValueType(dtype)
    instructions.append(LinearInstr(next_id, LinearOp.REDUCE_AXIS, Result(next_id, reduction_type), (product_id,), ReduceAxisAttrs(ReduceOp.SUM, 0, 0.0)))
    reduction_id = next_id
    next_id += 1
    stored_id = reduction_id
    if output_dtype != np.dtype("float32"):
        output_type = ValueType(output_dtype)
        instructions.append(LinearInstr(next_id, LinearOp.CAST, Result(next_id, output_type), (reduction_id,), CastAttrs(output_dtype)))
        stored_id = next_id
        next_id += 1
    instructions.extend((
        LinearInstr(next_id, LinearOp.CONST, Result(next_id, scalar_index), (), ConstAttrs(0)),
        LinearInstr(next_id + 1, LinearOp.STORE, None, (next_id, stored_id), StoreAttrs(2, BoundsPolicy.ERROR)),
    ))
    proofs = (
        LinearMemoryProof(1, 0, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, k),
        LinearMemoryProof(2, 1, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, k),
        LinearMemoryProof(next_id + 1, 2, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),
    )
    return LinearKernelIR((0, 1), (2,), 0, tuple(instructions), (), proofs)


def _condition_load_select_kernel() -> LinearKernelIR:
    index = ValueType(np.dtype("int64"), (4,))
    condition = ValueType(np.dtype("bool"), (4,))
    value = ValueType(np.dtype("int32"), (4,))
    scalar = ValueType(np.dtype("int32"))
    instructions = (
        LinearInstr(0, LinearOp.IOTA, Result(0, index), (), IotaAttrs(0, 4)),
        LinearInstr(1, LinearOp.LOAD, Result(1, condition), (0,), LoadAttrs(0, BoundsPolicy.ERROR)),
        LinearInstr(2, LinearOp.CONST, Result(2, scalar), (), ConstAttrs(1)),
        LinearInstr(3, LinearOp.BROADCAST, Result(3, value), (2,), BroadcastAttrs((4,))),
        LinearInstr(4, LinearOp.CONST, Result(4, scalar), (), ConstAttrs(0)),
        LinearInstr(5, LinearOp.BROADCAST, Result(5, value), (4,), BroadcastAttrs((4,))),
        LinearInstr(6, LinearOp.SELECT, Result(6, value), (1, 3, 5), NoAttrs()),
        LinearInstr(7, LinearOp.STORE, None, (0, 6), StoreAttrs(1, BoundsPolicy.ERROR)),
    )
    proofs = (
        LinearMemoryProof(1, 0, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4),
        LinearMemoryProof(7, 1, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4),
    )
    return LinearKernelIR((0,), (1,), 0, instructions, (), proofs)


def _upstream_condition_guard_kernel() -> LinearKernelIR:
    index = ValueType(np.dtype("int64"), (4,))
    integer = ValueType(np.dtype("int32"), (4,))
    condition = ValueType(np.dtype("bool"), (4,))
    scalar = ValueType(np.dtype("int32"))
    instructions = (
        LinearInstr(0, LinearOp.IOTA, Result(0, index), (), IotaAttrs(0, 4)),
        LinearInstr(1, LinearOp.LOAD, Result(1, integer), (0,), LoadAttrs(0, BoundsPolicy.ERROR)),
        LinearInstr(2, LinearOp.CONST, Result(2, scalar), (), ConstAttrs(0)),
        LinearInstr(3, LinearOp.BROADCAST, Result(3, integer), (2,), BroadcastAttrs((4,))),
        LinearInstr(4, LinearOp.COMPARE, Result(4, condition), (1, 3), CompareAttrs(CompareOp.GT)),
        LinearInstr(5, LinearOp.LOAD, Result(5, integer), (0,), LoadAttrs(1, BoundsPolicy.ERROR)),
        LinearInstr(6, LinearOp.CONST, Result(6, scalar), (), ConstAttrs(1)),
        LinearInstr(7, LinearOp.BROADCAST, Result(7, integer), (6,), BroadcastAttrs((4,))),
        LinearInstr(8, LinearOp.ALU, Result(8, integer), (7, 5), ALUAttrs(ALUOp.DIV)),
        LinearInstr(9, LinearOp.CONST, Result(9, scalar), (), ConstAttrs(7)),
        LinearInstr(10, LinearOp.BROADCAST, Result(10, integer), (9,), BroadcastAttrs((4,))),
        LinearInstr(11, LinearOp.SELECT, Result(11, integer), (4, 8, 10), NoAttrs()),
        LinearInstr(12, LinearOp.STORE, None, (0, 11), StoreAttrs(2, BoundsPolicy.ERROR)),
    )
    proofs = (
        LinearMemoryProof(1, 0, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4),
        LinearMemoryProof(5, 1, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4),
        LinearMemoryProof(12, 2, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4),
    )
    return LinearKernelIR((0, 1), (2,), 0, instructions, (), proofs)


def _nested_select_guard_kernel() -> LinearKernelIR:
    index = ValueType(np.dtype("int64"), (4,))
    condition = ValueType(np.dtype("bool"), (4,))
    value = ValueType(np.dtype("int32"), (4,))
    instructions = (
        LinearInstr(0, LinearOp.IOTA, Result(0, index), (), IotaAttrs(0, 4)),
        LinearInstr(1, LinearOp.LOAD, Result(1, condition), (0,), LoadAttrs(0, BoundsPolicy.ERROR)),
        LinearInstr(2, LinearOp.LOAD, Result(2, condition), (0,), LoadAttrs(1, BoundsPolicy.ERROR)),
        LinearInstr(3, LinearOp.LOAD, Result(3, value), (0,), LoadAttrs(2, BoundsPolicy.ERROR)),
        LinearInstr(4, LinearOp.CONST, Result(4, ValueType(np.dtype("int32"))), (), ConstAttrs(0)),
        LinearInstr(5, LinearOp.BROADCAST, Result(5, value), (4,), BroadcastAttrs((4,))),
        LinearInstr(6, LinearOp.SELECT, Result(6, value), (2, 3, 5), NoAttrs()),
        LinearInstr(7, LinearOp.SELECT, Result(7, value), (1, 6, 5), NoAttrs()),
        LinearInstr(8, LinearOp.STORE, None, (0, 7), StoreAttrs(3, BoundsPolicy.ERROR)),
    )
    proofs = tuple(
        LinearMemoryProof(instruction_id, buffer_id, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4)
        for instruction_id, buffer_id in ((1, 0), (2, 1), (3, 2))
    ) + (LinearMemoryProof(8, 3, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4),)
    return LinearKernelIR((0, 1, 2), (3,), 0, instructions, (), proofs)


def test_render_is_deterministic_and_reports_ordered_static_abi() -> None:
    source = Tensor.input("triton_render_source", (5,), dtype="float32")
    first = _render(source + 1)
    second = _render(source + 1)

    assert first == second
    assert first.symbol == "kernel"
    assert first.grid == (2,)
    assert first.lane_block == 4
    assert tuple(item.buffer_id for item in first.input_buffers) == (0,)
    assert tuple(item.buffer_id for item in first.output_buffers) == (100,)
    assert first.input_buffers[0].extent == 5
    assert first.output_buffers[0].extent == 5
    assert first.dot_selected is False
    assert first.dot_reason == "not-yet-recognized"
    assert "@triton.jit" in first.source
    assert "def kernel(in_0, out_100, error_ptr):" in first.source
    assert "tl.program_id(0)" in first.source
    assert "tl.arange(0, 4)" in first.source


def test_scalar_kernel_uses_the_singleton_grid() -> None:
    rendered = _render(Tensor.scalar(3.0, dtype="float32") + 1)
    assert rendered.grid == (1,)
    assert rendered.program_extents == ()
    assert rendered.lane_block == 1


def test_direct_dot_selection_is_structural_and_precision_stable() -> None:
    fast = render_triton_kernel(_direct_dot_kernel("float32"), options=TritonOptions(precision="fast"))
    strict = render_triton_kernel(_direct_dot_kernel("float32"), options=TritonOptions(precision="strict"))
    assert fast.dot_selected is True
    assert fast.dot_reason == "direct-vector-dot"
    assert fast.recognized_matmul == "direct-vector-dot:m=1,n=1,k=16,dtype=float32,out=float32"
    assert "tl.dot" in fast.source and "input_precision='tf32'" in fast.source
    assert "input_precision='ieee'" in strict.source
    assert fast.source != strict.source
    assert fast.precision == "fast"


def test_direct_dot_rejects_non_power_of_two_k() -> None:
    rendered = render_triton_kernel(_direct_dot_kernel("float32", k=768))
    assert rendered.dot_selected is False
    assert rendered.dot_reason == "non-power-of-two-k"
    assert "tl.dot" not in rendered.source


def test_dot_options_and_structural_fallback_reasons() -> None:
    direct = _direct_dot_kernel("float16")
    disabled = render_triton_kernel(direct, options=TritonOptions(enable_dot=False))
    assert disabled.dot_selected is False
    assert disabled.dot_reason == "dot-disabled-by-options"
    assert "tl.dot" not in disabled.source
    fallback_fast = render_triton_kernel(direct, options=TritonOptions(enable_dot=False, precision="fast"))
    fallback_strict = render_triton_kernel(direct, options=TritonOptions(enable_dot=False, precision="strict"))
    assert fallback_fast.source == fallback_strict.source
    assert fallback_fast.precision == "fast" and fallback_strict.precision == "strict"

    assert render_triton_kernel(_direct_dot_kernel("float16", k=8)).dot_reason == "k<16"
    assert render_triton_kernel(_direct_dot_kernel("float16", k=24)).dot_reason == "non-tensorcore-tile"
    assert render_triton_kernel(
        _direct_dot_kernel("float16", with_accumulator_casts=False)
    ).dot_reason == "reduction-semantics-not-proven"

    mixed = _direct_dot_kernel("float16")
    mixed_instructions = list(mixed.instructions)
    mixed_instructions[2] = replace(
        mixed_instructions[2],
        result=Result(2, ValueType(np.dtype("float32"), (16,))),
    )
    mixed = replace(mixed, instructions=tuple(mixed_instructions))
    assert render_triton_kernel(mixed).dot_reason == "mixed-dtype"

    flat = linearize(
        schedule_one(
            single_kernel(
                Tensor.input("flat_a", (16, 16), dtype="float16").matmul(
                    Tensor.input("flat_b", (16, 16), dtype="float16")
                )
            ),
            CSchedulePolicy(),
        )
    )
    assert render_triton_kernel(flat).dot_reason == "unrecognized-flat-index"


def test_bfloat16_dot_accumulates_fp32_and_casts_output() -> None:
    rendered = render_triton_kernel(_direct_dot_kernel(np.dtype(ml_dtypes.bfloat16)))
    assert rendered.dot_selected is True
    assert "tl.bfloat16" in rendered.source
    assert "out_dtype=tl.bfloat16" not in rendered.source
    assert ".to(tl.bfloat16)" in rendered.source


def test_generated_module_is_real_python_and_importable_without_compilation(tmp_path) -> None:
    rendered = _render(Tensor.input("triton_importable", (4,), dtype="float32") + 1)
    ast.parse(rendered.source)
    path = tmp_path / "generated_triton_kernel.py"
    path.write_text(rendered.source, encoding="utf-8")
    check = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import importlib.util; "
                f"spec=importlib.util.spec_from_file_location('generated_triton_kernel', {str(path)!r}); "
                "module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); "
                "assert module.kernel is not None"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stderr


def test_dispatch_tables_are_closed_over_current_enums() -> None:
    from schedule.kernel.linear import ALUOp, CompareOp, LinearOp

    assert set(LINEAR_OP_RENDERERS) == set(LinearOp)
    assert set(ALU_RENDERERS) == set(ALUOp)
    assert set(COMPARE_RENDERERS) == set(CompareOp)


@pytest.mark.parametrize("op", tuple(ALUOp))
def test_every_alu_form_emits_a_triton_source_case(op: ALUOp) -> None:
    dtype = np.dtype("float32") if op in {
        ALUOp.EXP, ALUOp.LOG, ALUOp.RSQRT, ALUOp.SIN, ALUOp.COS,
    } else np.dtype("int32")
    value_type = ValueType(dtype)
    left = 2.0 if dtype.kind == "f" else 2
    instructions = [LinearInstr(0, LinearOp.CONST, Result(0, value_type), (), ConstAttrs(left))]
    operands = (0,)
    if ALU_RULES[op].arity == 2:
        right = 3.0 if dtype.kind == "f" else 3
        instructions.append(LinearInstr(1, LinearOp.CONST, Result(1, value_type), (), ConstAttrs(right)))
        operands = (0, 1)
    instructions.append(LinearInstr(2, LinearOp.ALU, Result(2, value_type), operands, ALUAttrs(op)))
    rendered = render_triton_kernel(LinearKernelIR((), (), 0, tuple(instructions)))
    assert "def kernel(error_ptr):" in rendered.source
    assert "v_2" in rendered.source


@pytest.mark.parametrize(
    ("dtype", "operand_cast", "result_token"),
    [
        (np.dtype("float16"), "(v_0).to(tl.float32)", "tl.float16"),
        (np.dtype(ml_dtypes.bfloat16), "(v_0).to(tl.float32)", "tl.bfloat16"),
        (np.dtype("float32"), "v_0", "tl.float32"),
    ],
)
@pytest.mark.parametrize(
    "op", [ALUOp.EXP, ALUOp.LOG, ALUOp.RSQRT, ALUOp.SIN, ALUOp.COS]
)
def test_low_precision_unary_intrinsics_widen_only_the_operand(
    dtype: np.dtype,
    operand_cast: str,
    result_token: str,
    op: ALUOp,
) -> None:
    value_type = ValueType(dtype)
    rendered = render_triton_kernel(
        LinearKernelIR(
            (),
            (),
            0,
            (
                LinearInstr(0, LinearOp.CONST, Result(0, value_type), (), ConstAttrs(1.0)),
                LinearInstr(1, LinearOp.ALU, Result(1, value_type), (0,), ALUAttrs(op)),
            ),
        )
    )

    intrinsic = f"tl.{op.name.lower()}"
    assert f"v_1 = ({intrinsic}({operand_cast})).to({result_token})" in rendered.source


@pytest.mark.parametrize("op", tuple(CompareOp))
def test_every_compare_form_emits_a_triton_source_case(op: CompareOp) -> None:
    value_type = ValueType(np.dtype("int32"))
    boolean = ValueType(np.dtype("bool"))
    instructions = (
        LinearInstr(0, LinearOp.CONST, Result(0, value_type), (), ConstAttrs(1)),
        LinearInstr(1, LinearOp.CONST, Result(1, value_type), (), ConstAttrs(2)),
        LinearInstr(2, LinearOp.COMPARE, Result(2, boolean), (0, 1), CompareAttrs(op)),
    )
    rendered = render_triton_kernel(LinearKernelIR((), (), 0, instructions))
    assert "v_2" in rendered.source and ".to(tl.int1)" in rendered.source


def test_every_linear_op_has_a_bounded_generated_case() -> None:
    integer = ValueType(np.dtype("int64"))
    floating = ValueType(np.dtype("float32"))
    lane_integer = ValueType(np.dtype("int64"), (4,))
    lane_floating = ValueType(np.dtype("float32"), (4,))
    cases: dict[LinearOp, LinearKernelIR] = {
        LinearOp.LOOP_BEGIN: LinearKernelIR(
            (), (), 0,
            (LinearInstr(0, LinearOp.LOOP_BEGIN, Result(0, integer), (), LoopBeginAttrs(1, 0, 1, 1)),
             LinearInstr(1, LinearOp.LOOP_END, None, (0,), NoAttrs())),
        ),
        LinearOp.PROGRAM_ID: LinearKernelIR(
            (), (), 1,
            (LinearInstr(0, LinearOp.PROGRAM_ID, Result(0, integer), (), ProgramIdAttrs(0)),),
            (1,),
        ),
        LinearOp.IOTA: LinearKernelIR(
            (), (), 0,
            (LinearInstr(0, LinearOp.IOTA, Result(0, lane_integer), (), IotaAttrs(0, 4)),),
        ),
        LinearOp.CONST: LinearKernelIR(
            (), (), 0,
            (LinearInstr(0, LinearOp.CONST, Result(0, integer), (), ConstAttrs(1)),),
        ),
        LinearOp.BROADCAST: LinearKernelIR(
            (), (), 0,
            (LinearInstr(0, LinearOp.CONST, Result(0, integer), (), ConstAttrs(1)),
             LinearInstr(1, LinearOp.BROADCAST, Result(1, lane_integer), (0,), BroadcastAttrs((4,)))),
        ),
        LinearOp.ALU: LinearKernelIR(
            (), (), 0,
            (LinearInstr(0, LinearOp.CONST, Result(0, integer), (), ConstAttrs(1)),
             LinearInstr(1, LinearOp.CONST, Result(1, integer), (), ConstAttrs(2)),
             LinearInstr(2, LinearOp.ALU, Result(2, integer), (0, 1), ALUAttrs(ALUOp.ADD))),
        ),
        LinearOp.CAST: LinearKernelIR(
            (), (), 0,
            (LinearInstr(0, LinearOp.CONST, Result(0, integer), (), ConstAttrs(1)),
             LinearInstr(1, LinearOp.CAST, Result(1, floating), (0,), CastAttrs(np.dtype("float32")))),
        ),
        LinearOp.COMPARE: LinearKernelIR(
            (), (), 0,
            (LinearInstr(0, LinearOp.CONST, Result(0, integer), (), ConstAttrs(1)),
             LinearInstr(1, LinearOp.CONST, Result(1, integer), (), ConstAttrs(2)),
             LinearInstr(2, LinearOp.COMPARE, Result(2, ValueType(np.dtype("bool"))), (0, 1), CompareAttrs(CompareOp.EQ))),
        ),
        LinearOp.SELECT: LinearKernelIR(
            (), (), 0,
            (LinearInstr(0, LinearOp.CONST, Result(0, ValueType(np.dtype("bool"))), (), ConstAttrs(True)),
             LinearInstr(1, LinearOp.CONST, Result(1, integer), (), ConstAttrs(1)),
             LinearInstr(2, LinearOp.CONST, Result(2, integer), (), ConstAttrs(2)),
             LinearInstr(3, LinearOp.SELECT, Result(3, integer), (0, 1, 2), NoAttrs())),
        ),
        LinearOp.LOAD: LinearKernelIR(
            (0,), (), 0,
            (LinearInstr(0, LinearOp.CONST, Result(0, integer), (), ConstAttrs(0)),
             LinearInstr(1, LinearOp.LOAD, Result(1, floating), (0,), LoadAttrs(0, BoundsPolicy.ERROR)),),
            (), (LinearMemoryProof(1, 0, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),),
        ),
        LinearOp.STORE: LinearKernelIR(
            (), (1,), 0,
            (LinearInstr(0, LinearOp.CONST, Result(0, integer), (), ConstAttrs(0)),
             LinearInstr(1, LinearOp.CONST, Result(1, floating), (), ConstAttrs(1.0)),
             LinearInstr(2, LinearOp.STORE, None, (0, 1), StoreAttrs(1, BoundsPolicy.ERROR)),),
            (), (LinearMemoryProof(2, 1, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),),
        ),
        LinearOp.ASSERT: LinearKernelIR(
            (), (), 0,
            (LinearInstr(0, LinearOp.CONST, Result(0, ValueType(np.dtype("bool"))), (), ConstAttrs(True)),
             LinearInstr(1, LinearOp.ASSERT, None, (0,), NoAttrs())),
        ),
        LinearOp.REDUCE_INIT: LinearKernelIR(
            (), (), 0,
            (LinearInstr(0, LinearOp.REDUCE_INIT, None, (), ReduceInitAttrs(ReduceOp.SUM, floating, 0.0, (1,)), 0),
             LinearInstr(1, LinearOp.LOOP_BEGIN, Result(1, integer), (), LoopBeginAttrs(1, 0, 1, 1)),
             LinearInstr(2, LinearOp.CONST, Result(2, floating), (), ConstAttrs(1.0)),
             LinearInstr(3, LinearOp.REDUCE_UPDATE, None, (2,), NoAttrs(), 0),
             LinearInstr(4, LinearOp.LOOP_END, None, (1,), NoAttrs()),
             LinearInstr(5, LinearOp.REDUCE_FINAL, Result(3, floating), (), NoAttrs(), 0)),
        ),
        LinearOp.REDUCE_UPDATE: LinearKernelIR(
            (), (), 0,
            (LinearInstr(0, LinearOp.REDUCE_INIT, None, (), ReduceInitAttrs(ReduceOp.SUM, floating, 0.0, (1,)), 0),
             LinearInstr(1, LinearOp.LOOP_BEGIN, Result(1, integer), (), LoopBeginAttrs(1, 0, 1, 1)),
             LinearInstr(2, LinearOp.CONST, Result(2, floating), (), ConstAttrs(1.0)),
             LinearInstr(3, LinearOp.REDUCE_UPDATE, None, (2,), NoAttrs(), 0),
             LinearInstr(4, LinearOp.LOOP_END, None, (1,), NoAttrs()),
             LinearInstr(5, LinearOp.REDUCE_FINAL, Result(3, floating), (), NoAttrs(), 0)),
        ),
        LinearOp.REDUCE_FINAL: LinearKernelIR(
            (), (), 0,
            (LinearInstr(0, LinearOp.REDUCE_INIT, None, (), ReduceInitAttrs(ReduceOp.SUM, floating, 0.0, (1,)), 0),
             LinearInstr(1, LinearOp.LOOP_BEGIN, Result(1, integer), (), LoopBeginAttrs(1, 0, 1, 1)),
             LinearInstr(2, LinearOp.CONST, Result(2, floating), (), ConstAttrs(1.0)),
             LinearInstr(3, LinearOp.REDUCE_UPDATE, None, (2,), NoAttrs(), 0),
             LinearInstr(4, LinearOp.LOOP_END, None, (1,), NoAttrs()),
             LinearInstr(5, LinearOp.REDUCE_FINAL, Result(3, floating), (), NoAttrs(), 0)),
        ),
        LinearOp.ARG_REDUCE_INIT: LinearKernelIR(
            (), (), 0,
            (LinearInstr(0, LinearOp.ARG_REDUCE_INIT, None, (), ArgReduceInitAttrs(floating, float("-inf"), integer, 0, TieBreak.FIRST, (1,)), 0),
             LinearInstr(1, LinearOp.LOOP_BEGIN, Result(1, integer), (), LoopBeginAttrs(1, 0, 1, 1)),
             LinearInstr(2, LinearOp.CONST, Result(2, floating), (), ConstAttrs(1.0)),
             LinearInstr(3, LinearOp.CONST, Result(3, integer), (), ConstAttrs(0)),
             LinearInstr(4, LinearOp.ARG_REDUCE_UPDATE, None, (2, 3), NoAttrs(), 0),
             LinearInstr(5, LinearOp.LOOP_END, None, (1,), NoAttrs()),
             LinearInstr(6, LinearOp.ARG_REDUCE_FINAL, Result(4, integer), (), NoAttrs(), 0)),
        ),
        LinearOp.ARG_REDUCE_UPDATE: LinearKernelIR(
            (), (), 0,
            (LinearInstr(0, LinearOp.ARG_REDUCE_INIT, None, (), ArgReduceInitAttrs(floating, float("-inf"), integer, 0, TieBreak.FIRST, (1,)), 0),
             LinearInstr(1, LinearOp.LOOP_BEGIN, Result(1, integer), (), LoopBeginAttrs(1, 0, 1, 1)),
             LinearInstr(2, LinearOp.CONST, Result(2, floating), (), ConstAttrs(1.0)),
             LinearInstr(3, LinearOp.CONST, Result(3, integer), (), ConstAttrs(0)),
             LinearInstr(4, LinearOp.ARG_REDUCE_UPDATE, None, (2, 3), NoAttrs(), 0),
             LinearInstr(5, LinearOp.LOOP_END, None, (1,), NoAttrs()),
             LinearInstr(6, LinearOp.ARG_REDUCE_FINAL, Result(4, integer), (), NoAttrs(), 0)),
        ),
        LinearOp.ARG_REDUCE_FINAL: LinearKernelIR(
            (), (), 0,
            (LinearInstr(0, LinearOp.ARG_REDUCE_INIT, None, (), ArgReduceInitAttrs(floating, float("-inf"), integer, 0, TieBreak.FIRST, (1,)), 0),
             LinearInstr(1, LinearOp.LOOP_BEGIN, Result(1, integer), (), LoopBeginAttrs(1, 0, 1, 1)),
             LinearInstr(2, LinearOp.CONST, Result(2, floating), (), ConstAttrs(1.0)),
             LinearInstr(3, LinearOp.CONST, Result(3, integer), (), ConstAttrs(0)),
             LinearInstr(4, LinearOp.ARG_REDUCE_UPDATE, None, (2, 3), NoAttrs(), 0),
             LinearInstr(5, LinearOp.LOOP_END, None, (1,), NoAttrs()),
             LinearInstr(6, LinearOp.ARG_REDUCE_FINAL, Result(4, integer), (), NoAttrs(), 0)),
        ),
        LinearOp.REDUCE_AXIS: LinearKernelIR(
            (), (), 0,
            (LinearInstr(0, LinearOp.CONST, Result(0, floating), (), ConstAttrs(1.0)),
             LinearInstr(1, LinearOp.BROADCAST, Result(1, lane_floating), (0,), BroadcastAttrs((4,))),
             LinearInstr(2, LinearOp.REDUCE_AXIS, Result(2, floating), (1,), ReduceAxisAttrs(ReduceOp.MAX, 0, float("-inf")))),
        ),
        LinearOp.ARG_REDUCE_AXIS: LinearKernelIR(
            (), (), 0,
            (LinearInstr(0, LinearOp.CONST, Result(0, floating), (), ConstAttrs(1.0)),
             LinearInstr(1, LinearOp.BROADCAST, Result(1, lane_floating), (0,), BroadcastAttrs((4,))),
             LinearInstr(2, LinearOp.IOTA, Result(2, ValueType(np.dtype("int64"), (4,))), (), IotaAttrs(0, 4)),
             LinearInstr(3, LinearOp.ARG_REDUCE_AXIS, Result(3, integer), (1, 2), ArgReduceAxisAttrs(0, TieBreak.FIRST))),
        ),
    }
    cases[LinearOp.LOOP_END] = cases[LinearOp.LOOP_BEGIN]
    assert set(cases) == set(LinearOp)
    for op, kernel in cases.items():
        rendered = render_triton_kernel(kernel)
        assert rendered.source.startswith("# Generated by smol-infer")
        assert rendered.symbol in rendered.source, op
    assert "combine_fn=_smol_reduce_max_nan" in render_triton_kernel(cases[LinearOp.REDUCE_AXIS]).source
    arg_source = render_triton_kernel(cases[LinearOp.ARG_REDUCE_AXIS]).source
    assert "combine_fn=_smol_argmax_first" in arg_source
    assert "tl.argmax" not in arg_source


def test_bfloat16_tokens_and_explicit_low_precision_accumulation() -> None:
    dtype = np.dtype(ml_dtypes.bfloat16)
    value_type = ValueType(dtype)
    index_type = ValueType(np.dtype("int64"))
    instructions = (
        LinearInstr(0, LinearOp.CONST, Result(0, value_type), (), ConstAttrs(1.5)),
        LinearInstr(1, LinearOp.CAST, Result(1, ValueType(np.dtype("float32"))), (0,), CastAttrs(np.dtype("float32"))),
        LinearInstr(2, LinearOp.CONST, Result(2, index_type), (), ConstAttrs(0)),
        LinearInstr(3, LinearOp.STORE, None, (2, 0), StoreAttrs(7, BoundsPolicy.ERROR)),
    )
    proof = LinearMemoryProof(3, 7, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1)
    rendered = render_triton_kernel(LinearKernelIR((), (7,), 0, instructions, (), (proof,)))
    assert "tl.bfloat16" in rendered.source
    assert "tl.float32" in rendered.source
    assert rendered.output_buffers[0].dtype == dtype


def test_masks_and_exact_memory_proofs_are_consumed() -> None:
    rendered = _render(Tensor.input("triton_masked", (5,), dtype="float32") + 1)
    assert "tl.load(in_0 +" in rendered.source
    assert "mask=" in rendered.source
    assert "tl.store(out_100 +" in rendered.source
    assert "other=" in rendered.source


def test_inherited_masks_parenthesize_each_boolean_term() -> None:
    renderer = _Renderer(LinearKernelIR((), (), 0, ()), (), ())
    renderer.value_masks[1] = "(v_left | v_branch)"
    renderer.value_masks[2] = "v_tail"
    instruction = LinearInstr(
        0,
        LinearOp.CONST,
        Result(3, ValueType(np.dtype("float32"))),
        (1, 2),
        ConstAttrs(0.0),
    )

    renderer._inherit_mask(instruction)

    assert renderer.value_masks[3] == "(((v_left | v_branch)) & (v_tail))"


@pytest.mark.parametrize("operation", ["sum", "max"])
def test_structural_contraction_render_uses_power_of_two_lane_and_tail_identity(
    operation: str,
) -> None:
    source = Tensor.input(f"triton_structural_render_{operation}", (2, 768), dtype="float32")
    value = getattr(source, operation)(1)
    rendered = _render(value, block_size=4)

    assert rendered.dot_selected is False
    assert rendered.program_extents == (2,)
    assert rendered.grid == (2,)
    assert rendered.lane_block == 1024
    assert "tl.arange(0, 1024)" in rendered.source
    assert "v_1 < v_" in rendered.source or "v_1) <" in rendered.source
    if operation == "sum":
        assert "tl.sum(" in rendered.source
        assert "dtype=tl.float32)" in rendered.source
    else:
        assert "combine_fn=_smol_reduce_max_nan" in rendered.source
        assert "_smol_maximum(" in rendered.source


def test_serial_output_reductions_render_open_vector_accumulators() -> None:
    source = Tensor.input("triton_vector_reduce", (3, 10), dtype="float32")
    numeric = render_triton_kernel(
        linearize(
            schedule_one(
                single_kernel(source.sum(1)), TritonSchedulePolicy(block_size=4)
            )
        )
    )
    assert "acc_0 = tl.full((4,), 0.0, dtype=tl.float32)" in numeric.source
    assert "acc_0 = (acc_0) + (" in numeric.source
    assert "v_" in numeric.source and "= acc_0" in numeric.source
    assert "tl.sum(" not in numeric.source
    assert "tl.store(out_100 +" in numeric.source and "mask=" in numeric.source

    argmax = render_triton_kernel(
        linearize(
            schedule_one(
                single_kernel(source.argmax(1)), TritonSchedulePolicy(block_size=4)
            )
        )
    )
    assert "arg_0_value = tl.full((4,), float('-inf')" in argmax.source
    assert "arg_0_index = tl.full((4,), 0" in argmax.source
    assert "_smol_argmax_first(arg_0_value" in argmax.source
    # The only tl.reduce is the helper's scalarization of an error mask; the
    # serial arg update itself is a pointwise combine, not a cross-lane reduce.
    assert argmax.source.count("tl.reduce(") == 1


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_shaped_fp32_reduce_final_cast_preserves_explicit_result_shape(dtype: str) -> None:
    lane_index = ValueType(np.dtype("int64"), (4,))
    lane_f32 = ValueType(np.dtype("float32"), (4,))
    lane_result = ValueType(np.dtype(dtype), (4,))
    scalar_index = ValueType(np.dtype("int64"))
    scalar_f32 = ValueType(np.dtype("float32"))
    instructions = (
        LinearInstr(0, LinearOp.IOTA, Result(0, lane_index), (), IotaAttrs(0, 4)),
        LinearInstr(
            1,
            LinearOp.REDUCE_INIT,
            None,
            (),
            ReduceInitAttrs(ReduceOp.SUM, lane_f32, 0.0, (7,)),
            0,
        ),
        LinearInstr(2, LinearOp.LOOP_BEGIN, Result(1, scalar_index), (), LoopBeginAttrs(7, 0, 1, 1)),
        LinearInstr(3, LinearOp.CONST, Result(2, scalar_f32), (), ConstAttrs(1.0)),
        LinearInstr(4, LinearOp.BROADCAST, Result(3, lane_f32), (2,), BroadcastAttrs((4,))),
        LinearInstr(5, LinearOp.REDUCE_UPDATE, None, (3,), NoAttrs(), 0),
        LinearInstr(6, LinearOp.LOOP_END, None, (1,), NoAttrs()),
        LinearInstr(7, LinearOp.REDUCE_FINAL, Result(4, lane_f32), (), NoAttrs(), 0),
        LinearInstr(8, LinearOp.CAST, Result(5, lane_result), (4,), CastAttrs(np.dtype(dtype))),
        LinearInstr(9, LinearOp.CONST, Result(6, scalar_index), (), ConstAttrs(0)),
        LinearInstr(10, LinearOp.STORE, None, (0, 5), StoreAttrs(7, BoundsPolicy.ERROR)),
    )
    proof = LinearMemoryProof(10, 7, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4)
    rendered = render_triton_kernel(
        LinearKernelIR((), (7,), 0, instructions, (), (proof,))
    )
    assert f"(v_4).to(tl.{dtype})" in rendered.source

    with pytest.raises(TritonCapabilityError, match="proof"):
        render_triton_kernel(
            replace(
                linearize(
                    schedule_one(
                        single_kernel(Tensor.input("triton_bad_proof", (4,), dtype="float32") + 1),
                        TritonSchedulePolicy(block_size=4),
                    )
                ),
                memory_proofs=(),
            )
        )


def test_select_emits_one_direct_where_after_dependency_safety() -> None:
    source = render_triton_kernel(_nonselected_trap_kernel()).source
    assert "true_safe" not in source
    assert "false_safe" not in source
    assert "tl.where(v_2, v_10, v_12)" in source
    assert "active=((v_2))" in source


@pytest.mark.parametrize("operation", ["sum", "max"])
def test_lane_select_tail_validity_includes_condition_and_selected_branch(
    operation: str,
) -> None:
    source = Tensor.input(f"triton_select_tail_{operation}", (2, 3072), dtype="float32")
    value = where(source >= 0, 1.0, -1.0)
    rendered = _render(getattr(value, operation)(1), block_size=128)

    select_line = next(
        line
        for line in rendered.source.splitlines()
        if line.strip().startswith("v_") and " = tl.where(" in line
    )
    select_name = select_line.split(" = ", 1)[0].strip()
    condition_name = select_line.split("tl.where(", 1)[1].split(",", 1)[0]
    load_line = next(line for line in rendered.source.splitlines() if "tl.load(in_0" in line)
    condition_mask = load_line.split("mask=", 1)[1].split(",", 1)[0]
    validity_line = next(
        line
        for line in rendered.source.splitlines()
        if f"{select_name}, tl.full" in line
    )
    assert condition_mask in validity_line
    assert f"tl.where({condition_name}, True, True)" in validity_line
    assert "tl.where(" in validity_line
    assert "True, True" in validity_line
    assert "tl.sum(" in validity_line or "_smol_maximum(" in validity_line
    assert rendered.lane_block == 4096
    assert "tl.full((), 3072, dtype=tl.int64)" in rendered.source


def _assignment_rhs(source: str, value_id: int) -> str:
    prefix = f"v_{value_id} = "
    line = next(line for line in source.splitlines() if line.strip().startswith(prefix))
    return line.split("=", 1)[1]


def test_select_condition_load_has_no_self_or_prerequisite_guard() -> None:
    source = render_triton_kernel(_condition_load_select_kernel()).source
    assert "v_1" not in _assignment_rhs(source, 1)
    assert "tl.where(v_1, v_3, v_5)" in source


def test_select_guards_branch_dependencies_but_not_condition_prerequisites() -> None:
    source = render_triton_kernel(_upstream_condition_guard_kernel()).source
    for value_id in (0, 1, 2, 3, 4):
        assert f"v_{value_id}" not in _assignment_rhs(source, value_id)
    assert "v_4" in _assignment_rhs(source, 5)
    assert "active=((v_4))" in source
    assert "v_8" not in _assignment_rhs(source, 8)


def test_nested_select_guards_conjoin_outer_and_inner_conditions() -> None:
    source = render_triton_kernel(_nested_select_guard_kernel()).source
    for value_id in range(8):
        assert f"v_{value_id}" not in _assignment_rhs(source, value_id)
    assert "v_1" in _assignment_rhs(source, 2)
    assert "v_2" in _assignment_rhs(source, 3)
    assert "v_1" in _assignment_rhs(source, 3)


def test_tiny_gpu_gpt2_generated_sources_have_no_self_referential_ssa_masks() -> None:
    config = GPTConfig(vocab_size=32, context_length=8, num_layers=1, embd_size=8, num_heads=2)
    block = Block(config, device="gpu")
    hidden = Tensor.input("render_gpt_hidden", (1, 8), dtype="float32", device="gpu")
    position = Tensor.input("render_gpt_position", (1,), dtype="int64", device="gpu")
    key_cache = Tensor.input("render_gpt_key_cache", (1, 2, 8, 4), dtype="float32", device="gpu")
    value_cache = Tensor.input("render_gpt_value_cache", (1, 2, 8, 4), dtype="float32", device="gpu")
    schedule = create_schedule(block.forward_step(hidden, position, key_cache, value_cache)[0], use_cache=False)
    for kernel in schedule.kernels:
        planned = schedule_one(kernel, TritonSchedulePolicy(block_size=128))
        rendered = render_triton_kernel(linearize(planned)).source
        for match in re.finditer(r"^\s+(v_\d+) = (.*)$", rendered, re.MULTILINE):
            assert match.group(1) not in match.group(2), rendered


@pytest.mark.parametrize("bounds", tuple(BoundsPolicy))
def test_zero_extent_memory_is_masked_without_rejecting_metadata(bounds: BoundsPolicy) -> None:
    integer = ValueType(np.dtype("int64"))
    floating = ValueType(np.dtype("float32"))
    boolean = ValueType(np.dtype("bool"))
    if bounds is BoundsPolicy.IGNORE:
        instructions = (
            LinearInstr(0, LinearOp.CONST, Result(0, integer), (), ConstAttrs(0)),
            LinearInstr(1, LinearOp.CONST, Result(1, boolean), (), ConstAttrs(False)),
            LinearInstr(2, LinearOp.CONST, Result(2, floating), (), ConstAttrs(0.0)),
            LinearInstr(3, LinearOp.LOAD, Result(3, floating), (0, 1, 2), LoadAttrs(0, bounds, True, True)),
            LinearInstr(4, LinearOp.STORE, None, (0, 3, 1), StoreAttrs(1, bounds, True)),
        )
        proof_kind = MemoryProofKind.IGNORE_MASK
    else:
        instructions = (
            LinearInstr(0, LinearOp.CONST, Result(0, integer), (), ConstAttrs(0)),
            LinearInstr(1, LinearOp.LOAD, Result(1, floating), (0,), LoadAttrs(0, bounds)),
            LinearInstr(2, LinearOp.STORE, None, (0, 1), StoreAttrs(1, bounds)),
        )
        proof_kind = (
            MemoryProofKind.SCHEDULE_BOUNDS
            if bounds is BoundsPolicy.ERROR
            else MemoryProofKind.CLAMP_OFFSET
        )
    proofs = (
        LinearMemoryProof(3 if bounds is BoundsPolicy.IGNORE else 1, 0, bounds, proof_kind, 0),
        LinearMemoryProof(4 if bounds is BoundsPolicy.IGNORE else 2, 1, bounds, proof_kind, 0),
    )
    rendered = render_triton_kernel(LinearKernelIR((0,), (1,), 0, instructions, (), proofs))
    assert rendered.input_buffers[0].extent == 0
    assert rendered.output_buffers[0].extent == 0
    assert "tl.full((), 0, dtype=tl.int64)" in rendered.source
    assert "mask=False" in rendered.source
    if bounds is BoundsPolicy.IGNORE:
        assert "_smol_error(error_ptr, 4" not in rendered.source
    else:
        assert "_smol_error(error_ptr, 4" in rendered.source


def test_checked_float_integer_boundaries_are_explicit() -> None:
    float4 = ValueType(np.dtype("float32"), (4,))
    uint8 = ValueType(np.dtype("uint8"), (4,))
    int8 = ValueType(np.dtype("int8"), (4,))
    indices = ValueType(np.dtype("int64"), (4,))

    def cast_kernel(destination: ValueType) -> RenderedTritonKernel:
        instructions = (
            LinearInstr(0, LinearOp.IOTA, Result(0, indices), (), IotaAttrs(0, 4)),
            LinearInstr(1, LinearOp.LOAD, Result(1, float4), (0,), LoadAttrs(0, BoundsPolicy.ERROR)),
            LinearInstr(2, LinearOp.CAST, Result(2, destination), (1,), CastAttrs(destination.dtype)),
            LinearInstr(3, LinearOp.STORE, None, (0, 2), StoreAttrs(1, BoundsPolicy.ERROR)),
        )
        proofs = (
            LinearMemoryProof(1, 0, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4),
            LinearMemoryProof(3, 1, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4),
        )
        return render_triton_kernel(LinearKernelIR((0,), (1,), 0, instructions, (), proofs))

    unsigned_source = cast_kernel(uint8).source
    assert ">= 0" in unsigned_source
    assert "< 256.0" in unsigned_source
    assert "float('inf')" in unsigned_source
    assert "== (v_1).to(tl.float32)" in unsigned_source
    signed_source = cast_kernel(int8).source
    assert "> -129.0" in signed_source
    assert "< 128.0" in signed_source


def test_sm86_representative_differential_matrix() -> None:
    torch = pytest.importorskip("torch", reason="torch is unavailable off-machine")
    if not torch.cuda.is_available():
        pytest.skip("cuda:0 RTX3070 SM86 target unavailable off-machine")
    if (
        torch.cuda.device_count() < 1
        or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3070 Laptop GPU"
        or torch.cuda.get_device_capability(0) != (8, 6)
    ):
        pytest.skip("requires cuda:0 NVIDIA GeForce RTX 3070 Laptop GPU SM86")
    device = "cuda:0"

    def execute(rendered: RenderedTritonKernel, inputs: tuple[object, ...], output):
        with tempfile.NamedTemporaryFile("w", suffix=".py") as file:
            file.write(rendered.source)
            file.flush()
            spec = importlib.util.spec_from_file_location("smol_triton_gpu_matrix", file.name)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            error = torch.zeros(1, dtype=torch.int32, device=device)
            module.kernel[rendered.grid](*inputs, output, error)
            torch.cuda.synchronize()
            return output.cpu(), error.cpu()

    # Float elementwise tail masking.
    float_input = Tensor.input("gpu_matrix_float", (5,), dtype="float32")
    float_rendered = _render(float_input + 1)
    float_output, float_error = execute(
        float_rendered,
        (torch.arange(5, dtype=torch.float32, device=device),),
        torch.empty(5, dtype=torch.float32, device=device),
    )
    assert torch.equal(float_output, torch.arange(1, 6, dtype=torch.float32))
    assert int(float_error[0]) == 0

    # Boolean compare/select semantics and a serial reduction path.
    bool_input = Tensor.input("gpu_matrix_bool", (5,), dtype="bool")
    bool_rendered = _render(bool_input == True)
    bool_output, bool_error = execute(
        bool_rendered,
        (torch.tensor([True, False, True, False, True], device=device),),
        torch.empty(5, dtype=torch.bool, device=device),
    )
    assert torch.equal(bool_output, torch.tensor([True, False, True, False, True]))
    assert int(bool_error[0]) == 0

    trap_rendered = render_triton_kernel(_nonselected_trap_kernel())
    trap_output, trap_error = execute(
        trap_rendered,
        (torch.zeros(4, dtype=torch.int32, device=device),),
        torch.empty(4, dtype=torch.int32, device=device),
    )
    assert torch.equal(trap_output, torch.full((4,), 7, dtype=torch.int32))
    assert int(trap_error[0]) == 0

    reduce_input = Tensor.input("gpu_matrix_serial_reduce", (2, 5), dtype="float32")
    reduce_rendered = render_triton_kernel(
        linearize(schedule_one(single_kernel(reduce_input.sum(1)), CSchedulePolicy()))
    )
    reduce_output, reduce_error = execute(
        reduce_rendered,
        (torch.arange(10, dtype=torch.float32, device=device).reshape(2, 5),),
        torch.empty(2, dtype=torch.float32, device=device),
    )
    assert torch.equal(reduce_output, torch.tensor([10.0, 35.0]))
    assert int(reduce_error[0]) == 0

    dot_a = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device=device)
    dot_b = torch.linspace(0.25, 1.25, 16, dtype=torch.float32, device=device)
    dot_reference = torch.sum(dot_a * dot_b)
    for dtype, torch_dtype in (("float16", torch.float16), ("float32", torch.float32), ("bfloat16", torch.bfloat16)):
        for precision in ("fast", "strict"):
            rendered_dot = render_triton_kernel(
                _direct_dot_kernel(dtype), options=TritonOptions(precision=precision)
            )
            assert rendered_dot.dot_selected is True
            dot_output, dot_error = execute(
                rendered_dot,
                (dot_a.to(torch_dtype), dot_b.to(torch_dtype)),
                torch.empty(1, dtype=torch_dtype, device=device),
            )
            expected = dot_reference.to(torch_dtype).cpu()
            torch.testing.assert_close(dot_output[0], expected, rtol=2e-2, atol=2e-2)
            assert int(dot_error[0]) == 0

    # CLAMP proofs consume clamped offsets for both loads and stores.
    clamp_i4 = ValueType(np.dtype("int64"), (4,))
    clamp_f4 = ValueType(np.dtype("float32"), (4,))
    clamp_instructions = (
        LinearInstr(0, LinearOp.IOTA, Result(0, clamp_i4), (), IotaAttrs(0, 4)),
        LinearInstr(1, LinearOp.LOAD, Result(1, clamp_i4), (0,), LoadAttrs(0, BoundsPolicy.ERROR)),
        LinearInstr(2, LinearOp.LOAD, Result(2, clamp_f4), (1,), LoadAttrs(1, BoundsPolicy.CLAMP)),
        LinearInstr(3, LinearOp.STORE, None, (1, 2), StoreAttrs(2, BoundsPolicy.CLAMP)),
    )
    clamp_proofs = (
        LinearMemoryProof(1, 0, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4),
        LinearMemoryProof(2, 1, BoundsPolicy.CLAMP, MemoryProofKind.CLAMP_OFFSET, 4),
        LinearMemoryProof(3, 2, BoundsPolicy.CLAMP, MemoryProofKind.CLAMP_OFFSET, 4),
    )
    clamp_rendered = render_triton_kernel(
        LinearKernelIR((0, 1), (2,), 0, clamp_instructions, (), clamp_proofs)
    )
    assert "tl.minimum(tl.maximum(v_1, 0), 3)" in clamp_rendered.source
    clamp_output, clamp_error = execute(
        clamp_rendered,
        (
            torch.tensor([-1, 1, 2, 4], dtype=torch.int64, device=device),
            torch.tensor([10.0, 20.0, 30.0, 40.0], device=device),
        ),
        torch.empty(4, dtype=torch.float32, device=device),
    )
    assert torch.equal(clamp_output, torch.tensor([10.0, 20.0, 30.0, 40.0]))
    assert int(clamp_error[0]) == 0

    # Checked float-to-unsigned edges: zero is valid; 256, NaN are not.
    float4 = ValueType(np.dtype("float32"), (4,))
    uint8 = ValueType(np.dtype("uint8"), (4,))
    indices = ValueType(np.dtype("int64"), (4,))
    cast_instructions = (
        LinearInstr(0, LinearOp.IOTA, Result(0, indices), (), IotaAttrs(0, 4)),
        LinearInstr(1, LinearOp.LOAD, Result(1, float4), (0,), LoadAttrs(0, BoundsPolicy.ERROR)),
        LinearInstr(2, LinearOp.CAST, Result(2, uint8), (1,), CastAttrs(np.dtype("uint8"))),
        LinearInstr(3, LinearOp.STORE, None, (0, 2), StoreAttrs(1, BoundsPolicy.ERROR)),
    )
    cast_proofs = (
        LinearMemoryProof(1, 0, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4),
        LinearMemoryProof(3, 1, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4),
    )
    cast_rendered = render_triton_kernel(LinearKernelIR((0,), (1,), 0, cast_instructions, (), cast_proofs))
    cast_output, cast_error = execute(
        cast_rendered,
        (torch.tensor([0.0, 255.9, 256.0, float("nan")], device=device),),
        torch.empty(4, dtype=torch.uint8, device=device),
    )
    assert torch.equal(cast_output, torch.tensor([0, 255, 0, 0], dtype=torch.uint8))
    assert int(cast_error[0]) == 3

    signed8 = ValueType(np.dtype("int8"), (4,))
    signed_instructions = (
        LinearInstr(0, LinearOp.IOTA, Result(0, indices), (), IotaAttrs(0, 4)),
        LinearInstr(1, LinearOp.LOAD, Result(1, float4), (0,), LoadAttrs(0, BoundsPolicy.ERROR)),
        LinearInstr(2, LinearOp.CAST, Result(2, signed8), (1,), CastAttrs(np.dtype("int8"))),
        LinearInstr(3, LinearOp.STORE, None, (0, 2), StoreAttrs(1, BoundsPolicy.ERROR)),
    )
    signed_rendered = render_triton_kernel(LinearKernelIR((0,), (1,), 0, signed_instructions, (), cast_proofs))
    signed_output, signed_error = execute(
        signed_rendered,
        (torch.tensor([-128.9, -129.0, -0.1, 127.9], device=device),),
        torch.empty(4, dtype=torch.int8, device=device),
    )
    assert torch.equal(signed_output, torch.tensor([-128, 0, 0, 127], dtype=torch.int8))
    assert int(signed_error[0]) == 3

    def wrap_kernel(dtype: str, op: ALUOp) -> RenderedTritonKernel:
        lane_index = ValueType(np.dtype("int64"), (4,))
        lane_value = ValueType(np.dtype(dtype), (4,))
        scalar_value = ValueType(np.dtype(dtype))
        instructions = (
            LinearInstr(0, LinearOp.IOTA, Result(0, lane_index), (), IotaAttrs(0, 4)),
            LinearInstr(1, LinearOp.LOAD, Result(1, lane_value), (0,), LoadAttrs(0, BoundsPolicy.ERROR)),
            LinearInstr(2, LinearOp.CONST, Result(2, scalar_value), (), ConstAttrs(1)),
            LinearInstr(3, LinearOp.BROADCAST, Result(3, lane_value), (2,), BroadcastAttrs((4,))),
            LinearInstr(4, LinearOp.ALU, Result(4, lane_value), (1, 3), ALUAttrs(op)),
            LinearInstr(5, LinearOp.STORE, None, (0, 4), StoreAttrs(1, BoundsPolicy.ERROR)),
        )
        proofs = (
            LinearMemoryProof(1, 0, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4),
            LinearMemoryProof(5, 1, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4),
        )
        return render_triton_kernel(LinearKernelIR((0,), (1,), 0, instructions, (), proofs))

    signed_wrap_output, signed_wrap_error = execute(
        wrap_kernel("int8", ALUOp.ADD),
        (torch.tensor([127, 0, 0, 0], dtype=torch.int8, device=device),),
        torch.empty(4, dtype=torch.int8, device=device),
    )
    assert torch.equal(signed_wrap_output, torch.tensor([-128, 1, 1, 1], dtype=torch.int8))
    assert int(signed_wrap_error[0]) == 0
    unsigned_wrap_output, unsigned_wrap_error = execute(
        wrap_kernel("uint8", ALUOp.SUB),
        (torch.zeros(4, dtype=torch.uint8, device=device),),
        torch.empty(4, dtype=torch.uint8, device=device),
    )
    assert torch.equal(unsigned_wrap_output, torch.full((4,), 255, dtype=torch.uint8))
    assert int(unsigned_wrap_error[0]) == 0

    # float64 -> uint64: nextafter(2**64, 0) is valid, 2**64 is not.
    float8 = ValueType(np.dtype("float64"), (8,))
    uint64 = ValueType(np.dtype("uint64"), (8,))
    indices8 = ValueType(np.dtype("int64"), (8,))
    uint64_instructions = (
        LinearInstr(0, LinearOp.IOTA, Result(0, indices8), (), IotaAttrs(0, 8)),
        LinearInstr(1, LinearOp.LOAD, Result(1, float8), (0,), LoadAttrs(0, BoundsPolicy.ERROR)),
        LinearInstr(2, LinearOp.CAST, Result(2, uint64), (1,), CastAttrs(np.dtype("uint64"))),
        LinearInstr(3, LinearOp.STORE, None, (0, 2), StoreAttrs(1, BoundsPolicy.ERROR)),
    )
    uint64_proofs = (
        LinearMemoryProof(1, 0, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 8),
        LinearMemoryProof(3, 1, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 8),
    )
    uint64_rendered = render_triton_kernel(
        LinearKernelIR((0,), (1,), 0, uint64_instructions, (), uint64_proofs)
    )
    below_limit = np.nextafter(np.float64(2**64), np.float64(0))
    uint64_values = torch.tensor(
        [0.0, below_limit, float(2**64), -1.0, float("nan"), float("inf"), float("-inf"), 1.0],
        dtype=torch.float64,
        device=device,
    )
    uint64_output, uint64_error = execute(
        uint64_rendered,
        (uint64_values,),
        torch.empty(8, dtype=torch.uint64, device=device),
    )
    expected_below = int(below_limit)
    expected_uint64 = torch.tensor(
        [0, expected_below, 0, 0, 0, 0, 0, 1], dtype=torch.uint64
    )
    assert torch.equal(uint64_output, expected_uint64)
    assert int(uint64_error[0]) == 3

    # Custom lane max/arg combines NaN propagation and first duplicate ties.
    f4 = ValueType(np.dtype("float32"), (4,))
    i4 = ValueType(np.dtype("int64"), (4,))
    scalar_f = ValueType(np.dtype("float32"))
    scalar_i = ValueType(np.dtype("int64"))

    def lane_kernel(arg: bool) -> LinearKernelIR:
        instructions = [
            LinearInstr(0, LinearOp.IOTA, Result(0, i4), (), IotaAttrs(0, 4)),
            LinearInstr(1, LinearOp.LOAD, Result(1, f4), (0,), LoadAttrs(0, BoundsPolicy.ERROR)),
            LinearInstr(2, LinearOp.IOTA, Result(2, i4), (), IotaAttrs(0, 4)),
        ]
        if arg:
            instructions.extend((
                LinearInstr(3, LinearOp.ARG_REDUCE_AXIS, Result(3, scalar_i), (1, 2), ArgReduceAxisAttrs(0, TieBreak.FIRST)),
                LinearInstr(4, LinearOp.CONST, Result(4, scalar_i), (), ConstAttrs(0)),
                LinearInstr(5, LinearOp.STORE, None, (4, 3), StoreAttrs(1, BoundsPolicy.ERROR)),
            ))
        else:
            instructions.extend((
                LinearInstr(3, LinearOp.REDUCE_AXIS, Result(3, scalar_f), (1,), ReduceAxisAttrs(ReduceOp.MAX, 0, float("-inf"))),
                LinearInstr(4, LinearOp.CONST, Result(4, scalar_i), (), ConstAttrs(0)),
                LinearInstr(5, LinearOp.STORE, None, (4, 3), StoreAttrs(1, BoundsPolicy.ERROR)),
            ))
        proofs = (
            LinearMemoryProof(1, 0, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 4),
            LinearMemoryProof(5, 1, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),
        )
        return LinearKernelIR((0,), (1,), 0, tuple(instructions), (), proofs)

    max_output, max_error = execute(
        render_triton_kernel(lane_kernel(False)),
        (torch.tensor([1.0, float("nan"), 3.0, 2.0], device=device),),
        torch.empty(1, dtype=torch.float32, device=device),
    )
    assert torch.isnan(max_output[0])
    assert int(max_error[0]) == 0
    arg_output, arg_error = execute(
        render_triton_kernel(lane_kernel(True)),
        (torch.tensor([float("nan"), 5.0, 5.0, 2.0], device=device),),
        torch.empty(1, dtype=torch.int64, device=device),
    )
    assert int(arg_output[0]) == 1
    assert int(arg_error[0]) == 0

    # Zero extent is a safe no-op for IGNORE and a deterministic bounds status
    # for ERROR; both retain truthful zero-sized metadata.
    zero_instructions = (
        LinearInstr(0, LinearOp.CONST, Result(0, scalar_i), (), ConstAttrs(0)),
        LinearInstr(1, LinearOp.LOAD, Result(1, scalar_f), (0,), LoadAttrs(0, BoundsPolicy.ERROR)),
        LinearInstr(2, LinearOp.STORE, None, (0, 1), StoreAttrs(1, BoundsPolicy.ERROR)),
    )
    zero_proofs = (
        LinearMemoryProof(1, 0, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 0),
        LinearMemoryProof(2, 1, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 0),
    )
    zero_rendered = render_triton_kernel(LinearKernelIR((0,), (1,), 0, zero_instructions, (), zero_proofs))
    zero_output, zero_error = execute(
        zero_rendered,
        (torch.empty(0, dtype=torch.float32, device=device),),
        torch.empty(0, dtype=torch.float32, device=device),
    )
    assert zero_output.numel() == 0
    assert int(zero_error[0]) == 4

    ignore_instructions = (
        LinearInstr(0, LinearOp.CONST, Result(0, scalar_i), (), ConstAttrs(0)),
        LinearInstr(1, LinearOp.CONST, Result(1, ValueType(np.dtype("bool"))), (), ConstAttrs(False)),
        LinearInstr(2, LinearOp.CONST, Result(2, scalar_f), (), ConstAttrs(0.0)),
        LinearInstr(3, LinearOp.LOAD, Result(3, scalar_f), (0, 1, 2), LoadAttrs(0, BoundsPolicy.IGNORE, True, True)),
        LinearInstr(4, LinearOp.STORE, None, (0, 3, 1), StoreAttrs(1, BoundsPolicy.IGNORE, True)),
    )
    ignore_proofs = (
        LinearMemoryProof(3, 0, BoundsPolicy.IGNORE, MemoryProofKind.IGNORE_MASK, 0),
        LinearMemoryProof(4, 1, BoundsPolicy.IGNORE, MemoryProofKind.IGNORE_MASK, 0),
    )
    ignore_rendered = render_triton_kernel(LinearKernelIR((0,), (1,), 0, ignore_instructions, (), ignore_proofs))
    ignore_output, ignore_error = execute(
        ignore_rendered,
        (torch.empty(0, dtype=torch.float32, device=device),),
        torch.empty(0, dtype=torch.float32, device=device),
    )
    assert ignore_output.numel() == 0
    assert int(ignore_error[0]) == 0


def test_sm86_vector_accumulator_output_reductions_differential() -> None:
    torch = pytest.importorskip("torch", reason="torch is unavailable off-machine")
    if not torch.cuda.is_available():
        pytest.skip("cuda:0 RTX3070 SM86 target unavailable off-machine")
    if (
        torch.cuda.device_count() < 1
        or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3070 Laptop GPU"
        or torch.cuda.get_device_capability(0) != (8, 6)
    ):
        pytest.skip("requires cuda:0 NVIDIA GeForce RTX 3070 Laptop GPU SM86")

    device = "cuda:0"
    values = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0, 5.0], [7.0, 7.0, 1.0, 0.0, -1.0], [float("nan")] * 5],
        dtype=torch.float32,
        device=device,
    )

    def execute(value, output_dtype):
        rendered = render_triton_kernel(
            linearize(
                schedule_one(
                    single_kernel(value), TritonSchedulePolicy(block_size=4)
                )
            )
        )
        assert rendered.lane_block == 4
        with tempfile.NamedTemporaryFile("w", suffix=".py") as file:
            file.write(rendered.source)
            file.flush()
            spec = importlib.util.spec_from_file_location("smol_triton_vector", file.name)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            output = torch.empty(3, dtype=output_dtype, device=device)
            error = torch.zeros(1, dtype=torch.int32, device=device)
            module.kernel[rendered.grid](values, output, error)
            torch.cuda.synchronize()
        return rendered, output.cpu(), error.cpu()

    sum_rendered, sum_output, sum_error = execute(
        Tensor.input("gpu_vector_sum", (3, 5), dtype="float32").sum(1),
        torch.float32,
    )
    assert any(
        instruction.op is LinearOp.REDUCE_INIT
        and isinstance(instruction.attrs, ReduceInitAttrs)
        and instruction.attrs.value_type.shape == (4,)
        for instruction in linearize(
            schedule_one(
                single_kernel(
                    Tensor.input("gpu_vector_sum_check", (3, 5), dtype="float32").sum(1)
                ),
                TritonSchedulePolicy(block_size=4),
            )
        ).instructions
    )
    np.testing.assert_allclose(
        sum_output.numpy(), values.cpu().numpy().sum(axis=1), equal_nan=True
    )
    assert int(sum_error[0]) == 0
    assert sum_rendered.grid == (1,)

    arg_rendered, arg_output, arg_error = execute(
        Tensor.input("gpu_vector_argmax", (3, 5), dtype="float32").argmax(1),
        torch.int64,
    )
    np.testing.assert_array_equal(arg_output.numpy(), np.argmax(values.cpu().numpy(), axis=1))
    assert int(arg_error[0]) == 0
    assert "_smol_argmax_first" in arg_rendered.source


def test_sm86_structural_contraction_sum_max_and_fallback_differential() -> None:
    torch = pytest.importorskip("torch", reason="torch is unavailable off-machine")
    if not torch.cuda.is_available():
        pytest.skip("cuda:0 RTX3070 SM86 target unavailable off-machine")
    if (
        torch.cuda.device_count() < 1
        or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3070 Laptop GPU"
        or torch.cuda.get_device_capability(0) != (8, 6)
    ):
        pytest.skip("requires cuda:0 NVIDIA GeForce RTX 3070 Laptop GPU SM86")

    device = "cuda:0"

    def execute(
        rendered: RenderedTritonKernel, inputs: tuple[Any, ...], output: Any
    ) -> tuple[Any, Any]:
        with tempfile.NamedTemporaryFile("w", suffix=".py") as file:
            file.write(rendered.source)
            file.flush()
            spec = importlib.util.spec_from_file_location("smol_triton_structural", file.name)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            error = torch.zeros(1, dtype=torch.int32, device=device)
            module.kernel[rendered.grid](*inputs, output, error)
            torch.cuda.synchronize()
        return output.cpu(), error.cpu()

    left = torch.linspace(-1.0, 1.0, 2 * 768, dtype=torch.float32, device=device).reshape(2, 768)
    right = torch.linspace(0.25, 1.25, 768 * 3, dtype=torch.float32, device=device).reshape(768, 3)
    sum_value = Tensor.input("gpu_structural_sum_left", (2, 768), dtype="float32").matmul(
        Tensor.input("gpu_structural_sum_right", (768, 3), dtype="float32")
    )
    sum_rendered = _render(sum_value, block_size=4)
    assert sum_rendered.lane_block == 1024
    sum_output, sum_error = execute(
        sum_rendered,
        (left, right),
        torch.empty((2, 3), dtype=torch.float32, device=device),
    )
    torch.testing.assert_close(sum_output, left.cpu() @ right.cpu(), rtol=2e-3, atol=2e-3)
    assert int(sum_error[0]) == 0

    max_input = torch.linspace(-2.0, 2.0, 2 * 768, dtype=torch.float32, device=device).reshape(2, 768)
    max_value = Tensor.input("gpu_structural_max", (2, 768), dtype="float32").max(1)
    max_rendered = _render(max_value, block_size=4)
    assert max_rendered.lane_block == 1024
    max_output, max_error = execute(
        max_rendered,
        (max_input,),
        torch.empty(2, dtype=torch.float32, device=device),
    )
    torch.testing.assert_close(max_output, max_input.cpu().amax(dim=1))
    assert int(max_error[0]) == 0

    fallback_input = torch.arange(2 * 64, dtype=torch.float32, device=device).reshape(2, 64)
    fallback_value = Tensor.input("gpu_structural_k64", (2, 64), dtype="float32").sum(1)
    fallback_rendered = _render(fallback_value, block_size=128)
    assert fallback_rendered.lane_block == 128
    fallback_output, fallback_error = execute(
        fallback_rendered,
        (fallback_input,),
        torch.empty(2, dtype=torch.float32, device=device),
    )
    torch.testing.assert_close(fallback_output, fallback_input.cpu().sum(dim=1))
    assert int(fallback_error[0]) == 0


def test_checked_cast_and_reduction_emit_error_and_accumulator_paths() -> None:
    float_type = ValueType(np.dtype("float64"))
    integer_type = ValueType(np.dtype("int8"))
    index_type = ValueType(np.dtype("int64"))
    instructions = (
        LinearInstr(0, LinearOp.CONST, Result(0, float_type), (), ConstAttrs(float("nan"))),
        LinearInstr(1, LinearOp.CAST, Result(1, integer_type), (0,), CastAttrs(np.dtype("int8"))),
        LinearInstr(2, LinearOp.CONST, Result(2, index_type), (), ConstAttrs(0)),
        LinearInstr(3, LinearOp.STORE, None, (2, 1), StoreAttrs(9, BoundsPolicy.ERROR)),
    )
    proof = LinearMemoryProof(3, 9, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1)
    rendered = render_triton_kernel(LinearKernelIR((), (9,), 0, instructions, (), (proof,)))
    assert rendered.error_capable
    assert "_smol_checked_cast" in rendered.source
    assert "STATUS_CAST = 3" in rendered.source
    assert "error_ptr" in rendered.source

    reduced = render_triton_kernel(
        linearize(
            schedule_one(
                single_kernel(Tensor.input("triton_reduce", (2, 5), dtype="float32").sum(1)),
                CSchedulePolicy(),
            )
        )
    )
    assert "acc_" in reduced.source
    assert "for v_" in reduced.source


def test_program_extent_and_program_id_validation_happens_before_emission() -> None:
    source = Tensor.input("triton_extent_validation", (5,), dtype="float32")
    ir = linearize(
        schedule_one(single_kernel(source + 1), TritonSchedulePolicy(block_size=4))
    )
    with pytest.raises(ValueError, match="program_extents"):
        render_triton_kernel(replace(ir, program_extents=(0,)))
