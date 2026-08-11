"""Focused pure-renderer contract tests for the scalar C lane."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from _schedule_kernel_helpers import schedule_one, single_kernel

from backends.c.render import (
    ABI_VERSION,
    C_STATUS_ASSERT,
    C_STATUS_BOUNDS,
    C_STATUS_CAST,
    C_STATUS_DIVIDE_BY_ZERO,
    CBufferMetadata,
    CCapabilityError,
    RenderedCKernel,
    render_c_kernel,
)
from backends.c.schedule import C_OPENMP_MIN_WORK, CSchedulePolicy
from core import Tensor
from nn.models.gpt2 import Block, GPTConfig
from schedule import create_schedule
from schedule.kernel import schedule_global
from schedule.kernel.linear import (
    ALUAttrs,
    ALUOp,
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
    ReduceInitAttrs,
    ReduceOp,
    Result,
    StoreAttrs,
    TieBreak,
    ValueType,
    linearize,
    parallel_access_facts,
)
from schedule.kernel.linear.schema import LinearMemoryProof, MemoryProofKind

CLANG = shutil.which("clang")
OBJDUMP = shutil.which("objdump")


def _kernel(instructions, *, inputs=(), outputs=(), rank=0, proofs=()):
    return LinearKernelIR(
        tuple(inputs),
        tuple(outputs),
        rank,
        tuple(instructions),
        (1,) * rank,
        tuple(proofs),
    )


def _offset_chain_kernel(expression) -> LinearKernelIR:
    index = ValueType(np.dtype("int64"))
    value = ValueType(np.dtype("float32"))
    instructions = [
        LinearInstr(0, LinearOp.LOOP_BEGIN, Result(0, index), (), LoopBeginAttrs(0, 1, 2, 1))
    ]
    next_id = 1

    def emit(node) -> int:
        nonlocal next_id
        if node == ("loop",):
            return 0
        if node[0] == "const":
            result = next_id
            next_id += 1
            instructions.append(
                LinearInstr(result, LinearOp.CONST, Result(result, index), (), ConstAttrs(node[1]))
            )
            return result
        left = emit(node[1])
        right = emit(node[2])
        result = next_id
        next_id += 1
        instructions.append(
            LinearInstr(
                result,
                LinearOp.ALU,
                Result(result, index),
                (left, right),
                ALUAttrs({"add": ALUOp.ADD, "sub": ALUOp.SUB, "mul": ALUOp.MUL}[node[0]]),
            )
        )
        return result

    root = emit(expression)
    divisor = emit(("const", 3))
    modulo = next_id
    next_id += 1
    instructions.append(
        LinearInstr(modulo, LinearOp.ALU, Result(modulo, index), (root, divisor), ALUAttrs(ALUOp.MOD))
    )
    offset = emit(("const", 0))
    load = next_id
    next_id += 1
    instructions.append(
        LinearInstr(load, LinearOp.LOAD, Result(load, value), (modulo,), LoadAttrs(10, BoundsPolicy.ERROR))
    )
    store = next_id
    next_id += 1
    instructions.append(
        LinearInstr(store, LinearOp.STORE, None, (offset, load), StoreAttrs(20, BoundsPolicy.ERROR))
    )
    instructions.append(LinearInstr(next_id, LinearOp.LOOP_END, None, (0,), NoAttrs()))
    return _kernel(
        instructions,
        inputs=(10,),
        outputs=(20,),
        proofs=(
            LinearMemoryProof(load, 10, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),
            LinearMemoryProof(store, 20, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),
        ),
    )


def test_render_is_byte_stable_and_has_ordered_immutable_metadata() -> None:
    i64 = ValueType(np.dtype("int64"))
    f32 = ValueType(np.dtype("float32"))
    kernel = _kernel(
        [
            LinearInstr(0, LinearOp.CONST, Result(0, i64), (), ConstAttrs(0)),
            LinearInstr(1, LinearOp.CONST, Result(1, f32), (), ConstAttrs(2.5)),
            LinearInstr(2, LinearOp.STORE, None, (0, 1), StoreAttrs(8, BoundsPolicy.ERROR)),
        ],
        outputs=(8,),
        proofs=(LinearMemoryProof(2, 8, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),),
    )
    first, second = render_c_kernel(kernel), render_c_kernel(kernel)
    assert isinstance(first, RenderedCKernel)
    assert first.source == second.source
    assert first.symbol == second.symbol
    assert first.source_identity == second.source_identity
    assert first.abi_version == ABI_VERSION
    assert first.output_buffers == (
        CBufferMetadata(8, np.dtype("float32"), extent=1),
    )
    assert first.input_buffers == ()
    assert not hasattr(first, "input_buffer_ids")
    assert not hasattr(first, "output_buffer_ids")
    assert "-ffast-math" not in first.source
    with pytest.raises(AttributeError):
        first.__setattr__("symbol", "changed")


def test_scalar_source_keeps_pointer_abi_without_unused_status_definitions() -> None:
    i64 = ValueType(np.dtype("int64"))
    f32 = ValueType(np.dtype("float32"))
    kernel = _kernel(
        [
            LinearInstr(0, LinearOp.CONST, Result(0, i64), (), ConstAttrs(0)),
            LinearInstr(1, LinearOp.CONST, Result(1, f32), (), ConstAttrs(1.0)),
            LinearInstr(2, LinearOp.STORE, None, (0, 1), StoreAttrs(3, BoundsPolicy.ERROR)),
        ],
        outputs=(3,),
        proofs=(LinearMemoryProof(2, 3, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),),
    )
    rendered = render_c_kernel(kernel)
    assert f"int32_t {rendered.symbol}(void *const buffers[])" in rendered.source
    assert f"return {C_STATUS_ASSERT}" not in rendered.source
    assert "STATUS_ASSERT" not in rendered.source
    assert "STATUS_BOUNDS" not in rendered.source
    assert "#include <math.h>" not in rendered.source
    assert "out_3" in rendered.source
    assert "smol_" not in rendered.source and "SMOL_" not in rendered.source
    assert "_Static_assert" not in rendered.source


@pytest.mark.parametrize(
    ("value", "literal"),
    [
        (float("inf"), "INFINITY"),
        (float("-inf"), "(-INFINITY)"),
        (float("nan"), "NAN"),
    ],
)
def test_scalar_constants_using_math_literals_include_math_header(value, literal) -> None:
    floating = ValueType(np.dtype("float32"))
    index = ValueType(np.dtype("int64"))
    kernel = _kernel(
        [
            LinearInstr(0, LinearOp.CONST, Result(0, floating), (), ConstAttrs(value)),
            LinearInstr(1, LinearOp.CONST, Result(1, index), (), ConstAttrs(0)),
            LinearInstr(2, LinearOp.STORE, None, (1, 0), StoreAttrs(1, BoundsPolicy.ERROR)),
        ],
        outputs=(1,),
        proofs=(LinearMemoryProof(2, 1, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),),
    )

    source = render_c_kernel(kernel).source
    assert "#include <math.h>" in source
    assert f"float c_0 = {literal};" in source


def test_simple_add_emits_no_unused_arithmetic_helpers() -> None:
    source = render_c_kernel(_constant_op(np.float32, ALUOp.ADD, 1.0, 2.0)).source
    assert "f32_mod(" not in source
    assert "f32_min(" not in source
    assert "f32_max(" not in source
    assert "float_to_i" not in source
    assert "floor_i64(" not in source
    assert "int32_t status" not in source
    assert "if (status != 0)" not in source
    assert "smol_" not in source and "SMOL_" not in source


def test_common_integer_and_loop_output_omits_identity_casts() -> None:
    wide = render_c_kernel(_constant_op(np.int64, ALUOp.ADD, 1, 2)).source
    assert "int64_t v_3 = ((c_0) + (c_2));" in wide
    assert "((int64_t)" not in wide

    narrow = render_c_kernel(_constant_op(np.int8, ALUOp.ADD, 1, 2)).source
    assert "int8_t v_3 = ((int8_t)((c_0) + (c_2)));" in narrow

    index = ValueType(np.dtype("int64"))
    unit = _kernel(
        [
            LinearInstr(0, LinearOp.LOOP_BEGIN, Result(0, index), (), LoopBeginAttrs(0, 0, 4, 1)),
            LinearInstr(1, LinearOp.LOOP_END, None, (0,), NoAttrs()),
        ]
    )
    unit_source = render_c_kernel(unit).source
    assert "loop_0++)" in unit_source
    assert "((int64_t)loop_0)" not in unit_source

    generic = _kernel(
        [
            LinearInstr(0, LinearOp.LOOP_BEGIN, Result(0, index), (), LoopBeginAttrs(0, 4, 0, -2)),
            LinearInstr(1, LinearOp.LOOP_END, None, (0,), NoAttrs()),
        ]
    )
    generic_source = render_c_kernel(generic).source
    assert "INT64_MIN" in generic_source
    assert "loop_0 = (" in generic_source


def test_openmp_renderer_parallelizes_only_independently_proven_candidate() -> None:
    source = Tensor.input("render_openmp_candidate", (1_000_000,), dtype="float32")
    scheduled = schedule_global(
        create_schedule(source + 1),
        policy=CSchedulePolicy(),
    )[0]
    linear = linearize(scheduled)
    parallel = render_c_kernel(linear)
    automatic = render_c_kernel(linear)
    assert parallel.parallelized
    assert "#pragma omp parallel for" in parallel.source
    assert "return STATUS_BOUNDS" not in parallel.source
    assert automatic.parallelized
    assert "#pragma omp parallel for" in automatic.source
    assert "#include <omp.h>" in parallel.source
    assert "#include <omp.h>" in automatic.source
    assert "const float *restrict in_0" in parallel.source
    assert "float *restrict out_1" in parallel.source
    assert "&status" not in parallel.source
    assert "int32_t status" not in parallel.source
    assert "if (status != 0)" not in parallel.source
    assert "restrict" not in render_c_kernel(_constant_op(np.float32, ALUOp.ADD, 1.0, 2.0)).source

    instructions = list(linear.instructions)
    arithmetic = next(index for index, item in enumerate(instructions) if item.op is LinearOp.ALU)
    instructions[arithmetic] = replace(instructions[arithmetic], attrs=ALUAttrs(ALUOp.DIV))
    float_division = render_c_kernel(replace(linear, instructions=tuple(instructions)))
    assert "float" in float_division.source and "status" not in float_division.source

    checked_cast = list(linear.instructions)
    arithmetic_instruction = checked_cast[arithmetic]
    assert arithmetic_instruction.result is not None
    checked_cast[arithmetic] = replace(
        arithmetic_instruction,
        op=LinearOp.CAST,
        operands=(arithmetic_instruction.operands[0],),
        attrs=CastAttrs(np.dtype("int32")),
        result=replace(
            arithmetic_instruction.result,
            type=ValueType(np.dtype("int32"), arithmetic_instruction.result.type.shape),
        ),
    )
    checked_cast_kernel = replace(linear, instructions=tuple(checked_cast))
    with pytest.raises(ValueError, match="cast"):
        parallel_access_facts(checked_cast_kernel)
    assert not render_c_kernel(checked_cast_kernel).parallelized


def test_openmp_proof_rejects_forged_offsets_proofs_and_scope() -> None:
    source = Tensor.input("render_openmp_adversarial", (1_000_000,), dtype="float32")
    scheduled = schedule_global(
        create_schedule(source + 1), policy=CSchedulePolicy()
    )[0]
    linear = linearize(scheduled)
    store_position = next(
        index for index, instruction in enumerate(linear.instructions) if instruction.op is LinearOp.STORE
    )
    store = linear.instructions[store_position]
    store_proof_position = next(
        index for index, proof in enumerate(linear.memory_proofs) if proof.instruction_id == store.id
    )
    store_proof = linear.memory_proofs[store_proof_position]

    offset_id = max(instruction.id for instruction in linear.instructions) + 1
    offset_value = max(
        result.id for instruction in linear.instructions if (result := instruction.result) is not None
    ) + 1
    forged_offset = list(linear.instructions)
    forged_offset.insert(
        store_position,
        LinearInstr(
            offset_id,
            LinearOp.CONST,
            Result(offset_value, ValueType(np.dtype("int64"))),
            (),
            ConstAttrs(store_proof.extent),
        ),
    )
    forged_offset[store_position + 1] = replace(
        store, operands=(offset_value, store.operands[1])
    )

    bad_cases = (
        replace(linear, instructions=tuple(forged_offset)),
        replace(
            linear,
            memory_proofs=tuple(
                replace(store_proof, kind=MemoryProofKind.ERROR_ASSERT)
                if index == store_proof_position
                else proof
                for index, proof in enumerate(linear.memory_proofs)
            ),
        ),
        replace(
            linear,
            memory_proofs=tuple(
                replace(store_proof, extent=store_proof.extent + 1)
                if index == store_proof_position
                else proof
                for index, proof in enumerate(linear.memory_proofs)
            ),
        ),
        replace(
            linear,
            memory_proofs=tuple(
                proof for index, proof in enumerate(linear.memory_proofs)
                if index != store_proof_position
            ),
        ),
        replace(
            linear,
            memory_proofs=linear.memory_proofs
            + (LinearMemoryProof(999, store_proof.buffer_id, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 8),),
        ),
        replace(
            linear,
            memory_proofs=tuple(
                replace(store_proof, guard_instruction_id=linear.instructions[0].id)
                if index == store_proof_position
                else proof
                for index, proof in enumerate(linear.memory_proofs)
            ),
        ),
        replace(
            linear,
            instructions=tuple(
                (*linear.instructions[:store_position], linear.instructions[store_position + 1], store)
                + linear.instructions[store_position + 2 :]
            ),
        ),
    )
    for bad in bad_cases:
        with pytest.raises(ValueError):
            parallel_access_facts(bad)

    guarded = render_c_kernel(bad_cases[0])
    assert not guarded.parallelized
    assert "return STATUS_BOUNDS" in guarded.source


@pytest.mark.parametrize(
    ("op", "attrs", "result", "rank", "reason"),
    [
        (LinearOp.PROGRAM_ID, ProgramIdAttrs(0), Result(0, ValueType(np.dtype("int64"))), 1, "PROGRAM_ID"),
        (LinearOp.IOTA, IotaAttrs(0, 2, 1), Result(0, ValueType(np.dtype("int64"), (2,))), 0, "IOTA"),
        (LinearOp.BROADCAST, BroadcastAttrs((2,)), Result(1, ValueType(np.dtype("int64"), (2,))), 0, "BROADCAST"),
    ],
)
def test_named_scalar_capability_rejections(op, attrs, result, rank, reason) -> None:
    if op is LinearOp.BROADCAST:
        instructions = [
            LinearInstr(0, LinearOp.CONST, Result(0, ValueType(np.dtype("int64"))), (), ConstAttrs(1)),
            LinearInstr(1, op, result, (0,), attrs),
        ]
    else:
        instructions = [LinearInstr(0, op, result, (), attrs)]
    with pytest.raises(CCapabilityError, match=reason):
        render_c_kernel(_kernel(instructions, rank=rank))


@pytest.mark.parametrize("arg", [False, True])
def test_c_defensively_rejects_shaped_reduction_accumulators(arg: bool) -> None:
    scalar = ValueType(np.dtype("float32"))
    lane = ValueType(np.dtype("float32"), (4,))
    index = ValueType(np.dtype("int64"))
    lane_index = ValueType(np.dtype("int64"), (4,))
    if not arg:
        instructions = (
            LinearInstr(0, LinearOp.REDUCE_INIT, None, (), ReduceInitAttrs(ReduceOp.SUM, lane, 0.0, (7,)), 0),
            LinearInstr(1, LinearOp.IOTA, Result(0, lane_index), (), IotaAttrs(0, 4)),
            LinearInstr(2, LinearOp.CONST, Result(1, scalar), (), ConstAttrs(1.0)),
            LinearInstr(3, LinearOp.BROADCAST, Result(2, lane), (1,), BroadcastAttrs((4,))),
            LinearInstr(4, LinearOp.LOOP_BEGIN, Result(3, index), (), LoopBeginAttrs(7, 0, 1, 1)),
            LinearInstr(5, LinearOp.REDUCE_UPDATE, None, (2,), NoAttrs(), 0),
            LinearInstr(6, LinearOp.LOOP_END, None, (3,), NoAttrs()),
            LinearInstr(7, LinearOp.REDUCE_FINAL, Result(4, lane), (), NoAttrs(), 0),
        )
    else:
        instructions = (
            LinearInstr(0, LinearOp.ARG_REDUCE_INIT, None, (), ArgReduceInitAttrs(lane, float("-inf"), lane_index, 0, TieBreak.FIRST, (7,)), 0),
            LinearInstr(1, LinearOp.IOTA, Result(0, lane_index), (), IotaAttrs(0, 4)),
            LinearInstr(2, LinearOp.CONST, Result(1, scalar), (), ConstAttrs(1.0)),
            LinearInstr(3, LinearOp.BROADCAST, Result(2, lane), (1,), BroadcastAttrs((4,))),
            LinearInstr(4, LinearOp.LOOP_BEGIN, Result(3, index), (), LoopBeginAttrs(7, 0, 1, 1)),
            LinearInstr(5, LinearOp.ARG_REDUCE_UPDATE, None, (2, 0), NoAttrs(), 0),
            LinearInstr(6, LinearOp.LOOP_END, None, (3,), NoAttrs()),
            LinearInstr(7, LinearOp.ARG_REDUCE_FINAL, Result(4, lane_index), (), NoAttrs(), 0),
        )
    with pytest.raises(CCapabilityError, match="lane-shaped accumulator"):
        render_c_kernel(_kernel(instructions))


def test_raw_memory_access_without_producer_proof_is_rejected() -> None:
    i64 = ValueType(np.dtype("int64"))
    f32 = ValueType(np.dtype("float32"))
    kernel = _kernel(
        [
            LinearInstr(0, LinearOp.CONST, Result(0, i64), (), ConstAttrs(0)),
            LinearInstr(1, LinearOp.CONST, Result(1, f32), (), ConstAttrs(1.0)),
            LinearInstr(2, LinearOp.STORE, None, (0, 1), StoreAttrs(3, BoundsPolicy.ERROR)),
        ],
        outputs=(3,),
    )
    with pytest.raises(ValueError, match="memory proofs must cover"):
        render_c_kernel(kernel)


def test_duplicate_error_assert_guard_is_rejected_deterministically() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    floating = ValueType(np.dtype("float32"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(True)),
        LinearInstr(1, LinearOp.ASSERT, None, (0,), NoAttrs()),
        LinearInstr(2, LinearOp.CONST, Result(1, integer), (), ConstAttrs(0)),
        LinearInstr(3, LinearOp.LOAD, Result(2, floating), (1,), LoadAttrs(9, BoundsPolicy.ERROR)),
        LinearInstr(4, LinearOp.LOAD, Result(3, floating), (1,), LoadAttrs(10, BoundsPolicy.ERROR)),
    ]
    proofs = (
        LinearMemoryProof(3, 9, BoundsPolicy.ERROR, MemoryProofKind.ERROR_ASSERT, 1, 1),
        LinearMemoryProof(4, 10, BoundsPolicy.ERROR, MemoryProofKind.ERROR_ASSERT, 1, 1),
    )
    with pytest.raises(ValueError, match="duplicate ERROR_ASSERT guard instruction 1"):
        render_c_kernel(_kernel(instructions, inputs=(9, 10), proofs=proofs))


def test_shared_guarded_inner_select_result_is_rejected() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(False)),
        LinearInstr(1, LinearOp.CONST, Result(1, boolean), (), ConstAttrs(True)),
        LinearInstr(2, LinearOp.CONST, Result(2, integer), (), ConstAttrs(1)),
        LinearInstr(3, LinearOp.CONST, Result(3, integer), (), ConstAttrs(0)),
        LinearInstr(4, LinearOp.ALU, Result(4, integer), (3, 3), ALUAttrs(ALUOp.ADD)),
        LinearInstr(5, LinearOp.ALU, Result(5, integer), (2, 4), ALUAttrs(ALUOp.DIV)),
        LinearInstr(6, LinearOp.CONST, Result(6, integer), (), ConstAttrs(7)),
        LinearInstr(7, LinearOp.SELECT, Result(7, integer), (1, 5, 6), NoAttrs()),
        LinearInstr(8, LinearOp.CONST, Result(8, integer), (), ConstAttrs(9)),
        LinearInstr(9, LinearOp.SELECT, Result(9, integer), (0, 7, 8), NoAttrs()),
        LinearInstr(10, LinearOp.CONST, Result(10, integer), (), ConstAttrs(1)),
        LinearInstr(11, LinearOp.ALU, Result(11, integer), (7, 10), ALUAttrs(ALUOp.ADD)),
    ]
    with pytest.raises(CCapabilityError, match="SELECT.*shared SELECT result"):
        render_c_kernel(_kernel(instructions))


@pytest.mark.parametrize("trap", ["div", "cast"])
def test_shared_pure_lazy_chain_result_is_rejected(trap: str) -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    if trap == "div":
        trap_instructions = [
            LinearInstr(2, LinearOp.CONST, Result(2, integer), (), ConstAttrs(1)),
            LinearInstr(3, LinearOp.CONST, Result(3, integer), (), ConstAttrs(0)),
            LinearInstr(4, LinearOp.ALU, Result(4, integer), (3, 3), ALUAttrs(ALUOp.ADD)),
            LinearInstr(5, LinearOp.ALU, Result(5, integer), (2, 4), ALUAttrs(ALUOp.DIV)),
        ]
        trap_value = 5
    else:
        floating = ValueType(np.dtype("float64"))
        trap_instructions = [
            LinearInstr(2, LinearOp.CONST, Result(2, floating), (), ConstAttrs(float("nan"))),
            LinearInstr(3, LinearOp.CAST, Result(3, integer), (2,), CastAttrs(np.dtype("int64"))),
        ]
        trap_value = 3
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(False)),
        LinearInstr(1, LinearOp.CONST, Result(1, boolean), (), ConstAttrs(True)),
        *trap_instructions,
        LinearInstr(6, LinearOp.CONST, Result(6, integer), (), ConstAttrs(7)),
        LinearInstr(7, LinearOp.ALU, Result(7, integer), (trap_value, 6), ALUAttrs(ALUOp.ADD)),
        LinearInstr(8, LinearOp.SELECT, Result(8, integer), (1, 7, 6), NoAttrs()),
        LinearInstr(9, LinearOp.SELECT, Result(9, integer), (0, 8, 6), NoAttrs()),
        LinearInstr(10, LinearOp.CONST, Result(10, integer), (), ConstAttrs(1)),
        LinearInstr(11, LinearOp.ALU, Result(11, integer), (7, 10), ALUAttrs(ALUOp.ADD)),
    ]
    with pytest.raises(CCapabilityError, match="SELECT.*shared intermediate"):
        render_c_kernel(_kernel(instructions))


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_schedule_bounds_proof_is_trusted_in_serial_kernel() -> None:
    output = np.zeros(1, dtype=np.float32)
    rendered = render_c_kernel(
        _constant_op(np.float32, ALUOp.ADD, 1.0, 2.0)
    )
    assert "if (!" not in rendered.source
    assert "bounds=" not in rendered.source
    assert "offset_" not in rendered.source
    assert "STATUS_BOUNDS" not in rendered.source
    assert _compile_and_call(rendered, output) == 0
    assert output[0] == 3.0


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_error_assert_proof_retains_dynamic_bounds_check() -> None:
    integer = ValueType(np.dtype("int64"))
    floating = ValueType(np.dtype("float32"))
    boolean = ValueType(np.dtype("bool"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, integer), (), ConstAttrs(-1)),
        LinearInstr(1, LinearOp.CONST, Result(1, floating), (), ConstAttrs(3.0)),
        LinearInstr(2, LinearOp.CONST, Result(2, boolean), (), ConstAttrs(True)),
        LinearInstr(3, LinearOp.ASSERT, None, (2,), NoAttrs()),
        LinearInstr(4, LinearOp.STORE, None, (0, 1), StoreAttrs(2, BoundsPolicy.ERROR)),
    ]
    kernel = _kernel(
        instructions,
        outputs=(2,),
        proofs=(LinearMemoryProof(4, 2, BoundsPolicy.ERROR, MemoryProofKind.ERROR_ASSERT, 1, 3),),
    )
    rendered = render_c_kernel(kernel)
    assert "STATUS_ASSERT" in rendered.source
    assert "STATUS_BOUNDS" in rendered.source
    assert "if (!" in rendered.source
    assert _compile_and_call(rendered, np.zeros(1, dtype=np.float32)) == C_STATUS_BOUNDS


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_native_clamp_and_ignore_policies_use_extent_safely() -> None:
    integer = ValueType(np.dtype("int64"))
    value = ValueType(np.dtype("float32"))
    clamp_instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, integer), (), ConstAttrs(-1)),
        LinearInstr(1, LinearOp.CONST, Result(1, value), (), ConstAttrs(3.0)),
        LinearInstr(2, LinearOp.STORE, None, (0, 1), StoreAttrs(2, BoundsPolicy.CLAMP)),
    ]
    clamp = _kernel(
        clamp_instructions,
        outputs=(2,),
        proofs=(LinearMemoryProof(2, 2, BoundsPolicy.CLAMP, MemoryProofKind.CLAMP_OFFSET, 1),),
    )
    clamp_output = np.zeros(1, dtype=np.float32)
    assert _compile_and_call(render_c_kernel(clamp), clamp_output) == 0
    assert clamp_output[0] == 3.0

    ignore_instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, integer), (), ConstAttrs(-1)),
        LinearInstr(1, LinearOp.CONST, Result(1, value), (), ConstAttrs(3.0)),
        LinearInstr(2, LinearOp.CONST, Result(2, ValueType(np.dtype("bool"))), (), ConstAttrs(True)),
        LinearInstr(3, LinearOp.STORE, None, (0, 1, 2), StoreAttrs(3, BoundsPolicy.IGNORE, True)),
    ]
    ignore = _kernel(
        ignore_instructions,
        outputs=(3,),
        proofs=(LinearMemoryProof(3, 3, BoundsPolicy.IGNORE, MemoryProofKind.IGNORE_MASK, 1),),
    )
    ignore_output = np.zeros(1, dtype=np.float32)
    assert _compile_and_call(render_c_kernel(ignore), ignore_output) == 0
    assert ignore_output[0] == 0.0


def _compile_object_and_disassemble(rendered: RenderedCKernel) -> str:
    if CLANG is None or OBJDUMP is None:
        pytest.skip("requires clang and objdump")
    with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix=".c-object-") as directory:
        root = Path(directory)
        source = root / "kernel.c"
        object_file = root / "kernel.o"
        source.write_text(rendered.source, encoding="utf-8")
        subprocess.run(
            [CLANG, "-std=c23", "-fopenmp", "-c", str(source), "-o", str(object_file)],
            check=True,
            capture_output=True,
            text=True,
        )
        return subprocess.run(
            [OBJDUMP, "-d", str(object_file)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout


def _compile_and_call(rendered: RenderedCKernel, *arrays: np.ndarray) -> int:
    if CLANG is None:
        pytest.skip("requires clang")
    with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix=".c-test-") as directory:
        root = Path(directory)
        source = root / "kernel.c"
        library = root / "kernel.so"
        source.write_text(rendered.source, encoding="utf-8")
        subprocess.run(
            [CLANG, "-std=c23", "-shared", "-fPIC", str(source), "-o", str(library)],
            check=True,
            capture_output=True,
            text=True,
        )
        native = ctypes.CDLL(str(library))
        function = getattr(native, rendered.symbol)
        function.restype = ctypes.c_int32
        function.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        pointers = (ctypes.c_void_p * len(arrays))(
            *(ctypes.c_void_p(int(array.ctypes.data)) for array in arrays)
        )
        return int(function(pointers))


def _constant_op(dtype, op, left, right=None, *, output_dtype=None, offset=0):
    dtype = np.dtype(dtype)
    output_dtype = dtype if output_dtype is None else np.dtype(output_dtype)
    value_type = ValueType(dtype)
    index_type = ValueType(np.dtype("int64"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, value_type), (), ConstAttrs(left)),
    ]
    operands = (0,)
    next_id = 2
    if right is not None:
        instructions.append(LinearInstr(next_id, LinearOp.CONST, Result(next_id, value_type), (), ConstAttrs(right)))
        operands = (0, next_id)
        next_id += 1
    instructions.append(LinearInstr(next_id, LinearOp.ALU, Result(next_id, value_type), operands, ALUAttrs(op)))
    value_id = next_id
    next_id += 1
    instructions.append(LinearInstr(next_id, LinearOp.CONST, Result(next_id, index_type), (), ConstAttrs(offset)))
    offset_id = next_id
    next_id += 1
    instructions.append(LinearInstr(next_id, LinearOp.STORE, None, (offset_id, value_id), StoreAttrs(1, BoundsPolicy.ERROR)))
    proof = LinearMemoryProof(next_id, 1, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1)
    return _kernel(instructions, outputs=(1,), proofs=(proof,))


@pytest.mark.skipif(CLANG is None, reason="requires clang")
@pytest.mark.parametrize(
    ("dtype", "left", "right", "op", "expected"),
    [
        (np.int8, -128, -1, ALUOp.DIV, -128),
        (np.int16, -32768, 3, ALUOp.MOD, 1),
        (np.int32, -7, 3, ALUOp.DIV, -3),
        (np.int64, -7, 3, ALUOp.MOD, 2),
        (np.uint8, 255, 2, ALUOp.ADD, 1),
        (np.uint16, 65535, 2, ALUOp.MUL, (65535 * 2) & 0xFFFF),
        (np.uint32, 0, 1, ALUOp.SUB, 0xFFFFFFFF),
        (np.uint64, 0, 1, ALUOp.SUB, 0xFFFFFFFFFFFFFFFF),
    ],
)
def test_native_integer_widths_and_floor_edges(dtype, left, right, op, expected) -> None:
    output = np.zeros(1, dtype=dtype)
    status = _compile_and_call(render_c_kernel(_constant_op(dtype, op, left, right)), output)
    assert status == 0
    assert int(output[0]) == expected


@pytest.mark.skipif(CLANG is None, reason="requires clang")
@pytest.mark.parametrize("op", [ALUOp.DIV, ALUOp.MOD])
def test_native_integer_divide_and_modulo_zero_return_exact_status(op) -> None:
    integer = ValueType(np.dtype("int64"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, integer), (), ConstAttrs(7)),
        LinearInstr(1, LinearOp.CONST, Result(1, integer), (), ConstAttrs(0)),
        LinearInstr(2, LinearOp.LOAD, Result(2, integer), (1,), LoadAttrs(9, BoundsPolicy.ERROR)),
        LinearInstr(3, LinearOp.ALU, Result(3, integer), (0, 2), ALUAttrs(op)),
        LinearInstr(4, LinearOp.CONST, Result(4, integer), (), ConstAttrs(0)),
        LinearInstr(5, LinearOp.STORE, None, (4, 3), StoreAttrs(4, BoundsPolicy.ERROR)),
    ]
    rendered = render_c_kernel(
        _kernel(
            instructions,
            inputs=(9,),
            outputs=(4,),
            proofs=(
                LinearMemoryProof(2, 9, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),
                LinearMemoryProof(5, 4, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),
            ),
        )
    )
    assert "int32_t status = 0;" in rendered.source
    assert "STATUS_OK" not in rendered.source
    assert rendered.source.count("if (status != 0) return status;") == 1
    assert _compile_and_call(rendered, np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64)) == C_STATUS_DIVIDE_BY_ZERO
    assert "floor_i64(c_0, v_2, &status)" in rendered.source or "mod_i64(c_0, v_2, &status)" in rendered.source


def test_integer_helper_casts_widen_only_narrow_operands() -> None:
    wide = render_c_kernel(_constant_op(np.int64, ALUOp.DIV, 7, 2)).source
    assert "floor_i64_const(c_0, c_2)" in wide
    assert "(int64_t)(c_0)" not in wide

    narrow = render_c_kernel(_constant_op(np.int32, ALUOp.DIV, 7, 2)).source
    assert "floor_i64_const((int64_t)(c_0), (int64_t)(c_2))" in narrow


@pytest.mark.skipif(CLANG is None, reason="requires clang")
@pytest.mark.parametrize(
    ("left", "right", "op", "expected"),
    [
        (-7, 3, ALUOp.DIV, -3),
        (-7, 3, ALUOp.MOD, 2),
        (-7, -3, ALUOp.DIV, 2),
        (-7, -3, ALUOp.MOD, -1),
        (-(1 << 63), -1, ALUOp.DIV, -(1 << 63)),
        (-(1 << 63), -1, ALUOp.MOD, 0),
    ],
)
def test_native_nonzero_constant_divisor_is_status_free(left, right, op, expected) -> None:
    rendered = render_c_kernel(_constant_op(np.int64, op, left, right))
    assert "&status" not in rendered.source
    assert "int32_t status" not in rendered.source
    assert "STATUS_DIV0" not in rendered.source
    output = np.zeros(1, dtype=np.int64)
    assert _compile_and_call(rendered, output) == 0
    assert int(output[0]) == expected


def test_constants_are_function_scoped_and_deduplicated() -> None:
    integer = ValueType(np.dtype("int64"))
    floating = ValueType(np.dtype("float32"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, integer), (), ConstAttrs(0)),
        LinearInstr(1, LinearOp.CONST, Result(1, integer), (), ConstAttrs(0)),
        LinearInstr(2, LinearOp.LOOP_BEGIN, Result(2, integer), (), LoopBeginAttrs(4, 0, 1, 1)),
        LinearInstr(3, LinearOp.CONST, Result(3, floating), (), ConstAttrs(3.0)),
        LinearInstr(4, LinearOp.STORE, None, (0, 3), StoreAttrs(7, BoundsPolicy.ERROR)),
        LinearInstr(5, LinearOp.LOOP_END, None, (2,), NoAttrs()),
    ]
    rendered = render_c_kernel(
        _kernel(
            instructions,
            outputs=(7,),
            proofs=(LinearMemoryProof(4, 7, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),),
        )
    )
    source = rendered.source
    assert source.count("int64_t c_0 = 0;") == 1
    assert "int64_t c_1" not in source
    assert source.index("float c_3 =") < source.index("for (int64_t loop_0")
    assert "out_7[c_0] = c_3;" in source


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_native_int64_boundary_literal_and_negation() -> None:
    minimum = -(1 << 63)
    rendered = render_c_kernel(_constant_op(np.int64, ALUOp.NEG, minimum))
    assert "INT64_MIN" in rendered.source
    output = np.zeros(1, dtype=np.int64)
    assert _compile_and_call(rendered, output) == 0
    assert int(output[0]) == minimum


@pytest.mark.skipif(CLANG is None, reason="requires clang")
@pytest.mark.parametrize(
    ("left", "right", "expected_sign"),
    [(-0.0, 2.0, False), (0.0, -2.0, True), (-3.0, 2.0, False), (3.0, -2.0, True)],
)
def test_native_float_remainder_matches_numpy_signed_zero(left, right, expected_sign) -> None:
    output = np.zeros(1, dtype=np.float64)
    status = _compile_and_call(
        render_c_kernel(_constant_op(np.float64, ALUOp.MOD, left, right)), output
    )
    assert status == 0
    expected = np.remainder(left, right)
    assert output[0] == expected
    assert bool(np.signbit(output[0])) is bool(expected_sign)


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_native_ordered_nan_and_signed_zero_maximum() -> None:
    output = np.zeros(1, dtype=np.float64)
    status = _compile_and_call(
        render_c_kernel(_constant_op(np.float64, ALUOp.MAXIMUM, -0.0, 0.0)), output
    )
    assert status == 0 and output[0] == 0.0 and not np.signbit(output[0])
    status = _compile_and_call(
        render_c_kernel(_constant_op(np.float64, ALUOp.MAXIMUM, float("nan"), 2.0)), output
    )
    assert status == 0 and np.isnan(output[0])


@pytest.mark.skipif(CLANG is None, reason="requires clang")
@pytest.mark.parametrize("op", tuple(CompareOp))
def test_native_compare_forms(op: CompareOp) -> None:
    integer = ValueType(np.dtype("int32"))
    boolean = ValueType(np.dtype("bool"))
    index = ValueType(np.dtype("int64"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, integer), (), ConstAttrs(2)),
        LinearInstr(1, LinearOp.CONST, Result(1, integer), (), ConstAttrs(3)),
        LinearInstr(2, LinearOp.COMPARE, Result(2, boolean), (0, 1), CompareAttrs(op)),
        LinearInstr(3, LinearOp.CONST, Result(3, index), (), ConstAttrs(0)),
        LinearInstr(4, LinearOp.STORE, None, (3, 2), StoreAttrs(11, BoundsPolicy.ERROR)),
    ]
    proof = LinearMemoryProof(4, 11, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1)
    output = np.zeros(1, dtype=np.bool_)
    assert _compile_and_call(render_c_kernel(_kernel(instructions, outputs=(11,), proofs=(proof,))), output) == 0
    assert bool(output[0]) is (op is CompareOp.LT or op is CompareOp.LE)


@pytest.mark.skipif(CLANG is None, reason="requires clang")
@pytest.mark.parametrize(("value", "dtype", "expected"), [(-128.9, np.int8, -128), (127.9, np.int8, 127), (255.9, np.uint8, 255)])
def test_native_float_to_int_cast_is_destination_width_checked(value, dtype, expected) -> None:
    source_type = ValueType(np.dtype("float64"))
    destination_type = ValueType(np.dtype(dtype))
    index_type = ValueType(np.dtype("int64"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, source_type), (), ConstAttrs(value)),
        LinearInstr(1, LinearOp.CAST, Result(1, destination_type), (0,), CastAttrs(np.dtype(dtype))),
        LinearInstr(2, LinearOp.CONST, Result(2, index_type), (), ConstAttrs(0)),
        LinearInstr(3, LinearOp.STORE, None, (2, 1), StoreAttrs(4, BoundsPolicy.ERROR)),
    ]
    kernel = _kernel(
        instructions,
        outputs=(4,),
        proofs=(LinearMemoryProof(3, 4, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),),
    )
    output = np.zeros(1, dtype=dtype)
    assert _compile_and_call(render_c_kernel(kernel), output) == 0
    assert int(output[0]) == expected


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_native_float_to_int_out_of_range_returns_stable_cast_status() -> None:
    source_type = ValueType(np.dtype("float64"))
    destination_type = ValueType(np.dtype("int8"))
    index_type = ValueType(np.dtype("int64"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, source_type), (), ConstAttrs(1000.0)),
        LinearInstr(1, LinearOp.CAST, Result(1, destination_type), (0,), CastAttrs(np.dtype("int8"))),
        LinearInstr(2, LinearOp.CONST, Result(2, index_type), (), ConstAttrs(0)),
        LinearInstr(3, LinearOp.STORE, None, (2, 1), StoreAttrs(4, BoundsPolicy.ERROR)),
    ]
    rendered = render_c_kernel(
        _kernel(
            instructions,
            outputs=(4,),
            proofs=(LinearMemoryProof(3, 4, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),),
        )
    )
    output = np.zeros(1, dtype=np.int8)
    assert "int32_t status = 0;" in rendered.source
    assert "STATUS_OK" not in rendered.source
    assert rendered.source.count("if (status != 0) return status;") == 1
    assert _compile_and_call(rendered, output) == C_STATUS_CAST


def test_float16_is_rendered_without_a_capability_probe() -> None:
    rendered = render_c_kernel(_constant_op(np.float16, ALUOp.ADD, 1.0, 2.0))
    assert "_Float16" in rendered.source


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_float16_maximum_uses_one_widened_math_cast() -> None:
    rendered = render_c_kernel(_constant_op(np.float16, ALUOp.MAXIMUM, 1.0, 2.0))
    output = np.zeros(1, dtype=np.float16)
    assert _compile_and_call(rendered, output) == 0
    assert float(output[0]) == 2.0
    assert "((_Float16)f32_max" in rendered.source


def test_strict_math_uses_the_assumed_native_toolchain() -> None:
    kernel = _constant_op(np.float64, ALUOp.EXP, 1.0)
    rendered = render_c_kernel(kernel)
    output = np.zeros(1, dtype=np.float64)
    assert _compile_and_call(rendered, output) == 0
    assert output[0] == pytest.approx(np.exp(1.0))


def test_non_native_endian_linear_dtype_is_rejected() -> None:
    dtype = np.dtype(">i4") if np.little_endian else np.dtype("<i4")
    value_type = ValueType(dtype)
    kernel = _kernel(
        [LinearInstr(0, LinearOp.CONST, Result(0, value_type), (), ConstAttrs(1))]
    )
    with pytest.raises(ValueError, match="native byte order"):
        render_c_kernel(kernel)


def test_linearizer_proofs_carry_scheduled_buffer_element_extents() -> None:
    source = Tensor.input("proof_extent", (2, 3), dtype="float32")
    kernel = linearize(schedule_one(single_kernel(source + 1), CSchedulePolicy()))
    assert {proof.buffer_id: proof.extent for proof in kernel.memory_proofs} == {0: 6, 100: 6}
    rendered = render_c_kernel(kernel)
    assert all(item.dtype == np.dtype("float32") for item in (*rendered.input_buffers, *rendered.output_buffers))


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_reshape_flat_offset_provenance_is_divide_free() -> None:
    source = Tensor.input("reshape_projection", (4, 6), dtype="float32")
    value = source.reshape((2, 3, 4))
    linear = linearize(schedule_one(single_kernel(value), CSchedulePolicy()))
    assert not any(
        instruction.op is LinearOp.ALU
        and isinstance(instruction.attrs, ALUAttrs)
        and instruction.attrs.op in {ALUOp.DIV, ALUOp.MOD}
        for instruction in linear.instructions
    )
    assert parallel_access_facts(linear) is None
    rendered = render_c_kernel(linear)
    assert "floor_i64" not in rendered.source
    assert "mod_i64" not in rendered.source
    input_values = np.arange(24, dtype=np.float32).reshape(4, 6)
    output = np.zeros((2, 3, 4), dtype=np.float32)
    assert _compile_and_call(rendered, input_values, output) == 0
    assert np.array_equal(output, input_values.reshape(2, 3, 4))


@pytest.mark.parametrize(
    "expression",
    [
        (
            "mul",
            ("mul", ("sub", ("loop",), ("const", 1)), ("const", (1 << 63) - 1)),
            ("const", 2),
        ),
        (
            "sub",
            ("add", ("mul", ("loop",), ("const", (1 << 63) - 1)), ("const", 1)),
            ("mul", ("loop",), ("const", (1 << 63) - 1)),
        ),
        (
            "mul",
            (
                "add",
                ("mul", ("loop",), ("const", (1 << 63) - 1)),
                ("const", -(1 << 63) + 1),
            ),
            ("const", 2),
        ),
    ],
)
def test_unproven_offset_arithmetic_keeps_the_checked_renderer_path(expression) -> None:
    kernel = _offset_chain_kernel(expression)
    source = render_c_kernel(kernel).source
    assert "mod_i64_const" in source


@pytest.mark.skipif(CLANG is None or OBJDUMP is None, reason="requires clang and objdump")
def test_real_transposed_projection_is_parallel_divide_free_and_native_exact() -> None:
    x = Tensor.input("projection_x", (1, 768), dtype="float32")
    weights = Tensor.input("projection_weights", (3072, 768), dtype="float32")
    scheduled = schedule_global(
        create_schedule(x.matmul(weights.transpose(1, 0))),
        policy=CSchedulePolicy(),
    )[0]
    linear = linearize(scheduled)
    rendered = render_c_kernel(linear)
    assert rendered.parallelized
    assert rendered.source.count("#pragma omp parallel for") == 1
    assert "omp reduction" not in rendered.source
    assert "floor_i64" not in rendered.source
    assert "mod_i64" not in rendered.source
    assert "idiv" not in rendered.source
    object_text = _compile_object_and_disassemble(rendered)
    assert "idiv" not in object_text.lower()

    rng = np.random.default_rng(2026)
    x_values = rng.normal(size=(1, 768)).astype(np.float32)
    weight_values = rng.normal(size=(3072, 768)).astype(np.float32)
    output = np.zeros((1, 3072), dtype=np.float32)
    assert _compile_and_call(rendered, x_values, weight_values, output) == 0
    np.testing.assert_allclose(output, x_values @ weight_values.T, rtol=5e-5, atol=5e-5)


def test_gpt_block_hot_address_projections_are_divide_free() -> None:
    config = GPTConfig(
        vocab_size=32,
        context_length=1024,
        num_layers=1,
        embd_size=768,
        num_heads=12,
    )
    block = Block(config)
    hidden = Tensor.input("c_hot_hidden", (1, 768), dtype="float32")
    position = Tensor.input("c_hot_position", (1,), dtype="int64")
    key_cache = Tensor.input("c_hot_key_cache", (1, 12, 1024, 64), dtype="float32")
    value_cache = Tensor.input("c_hot_value_cache", (1, 12, 1024, 64), dtype="float32")
    schedule = create_schedule(
        block.forward_step(hidden, position, key_cache, value_cache)
    )
    rendered = tuple(
        render_c_kernel(linearize(kernel))
        for kernel in schedule_global(schedule, policy=CSchedulePolicy())
    )
    source = "\n".join(kernel.source for kernel in rendered)

    assert len(rendered) == 28
    assert sum(kernel.parallelized for kernel in rendered) == 3
    assert "floor_i64" not in source
    assert "mod_i64" not in source


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_gpt_block_program_28_select_and_float_div_are_status_free_native() -> None:
    config = GPTConfig(
        vocab_size=32,
        context_length=1024,
        num_layers=1,
        embd_size=768,
        num_heads=12,
    )
    block = Block(config)
    hidden = Tensor.input("c_program_28_hidden", (1, 768), dtype="float32")
    position = Tensor.input("c_program_28_position", (1,), dtype="int64")
    key_cache = Tensor.input("c_program_28_key_cache", (1, 12, 1024, 64), dtype="float32")
    value_cache = Tensor.input("c_program_28_value_cache", (1, 12, 1024, 64), dtype="float32")
    schedule = create_schedule(
        block.forward_step(hidden, position, key_cache, value_cache)[0]
    )
    linear = linearize(schedule_one(schedule.kernels[26], CSchedulePolicy()))
    facts = parallel_access_facts(linear)
    assert facts is not None
    assert sum(item.op is LinearOp.SELECT for item in linear.instructions) == 1
    assert sum(item.op is LinearOp.REDUCE_INIT for item in linear.instructions) == 1
    assert any(
        item.op is LinearOp.ALU
        and isinstance(item.attrs, ALUAttrs)
        and item.attrs.op is ALUOp.DIV
        and item.result is not None
        and item.result.type.dtype.kind == "f"
        for item in linear.instructions
    )
    assert not any(item.op is LinearOp.ASSERT for item in linear.instructions)

    rendered = render_c_kernel(linear)
    assert rendered.parallelized
    assert rendered.source.count("#pragma omp parallel for") == 1
    assert "omp reduction" not in rendered.source
    assert "int32_t status" not in rendered.source
    assert "STATUS_" not in rendered.source
    inputs = [
        np.zeros(metadata.extent or 1, dtype=metadata.dtype)
        for metadata in rendered.input_buffers
    ]
    outputs = [
        np.zeros(metadata.extent or 1, dtype=metadata.dtype)
        for metadata in rendered.output_buffers
    ]
    assert _compile_and_call(rendered, *inputs, *outputs) == 0


def test_parallel_proof_separates_outer_output_work_from_private_sum_and_max() -> None:
    for operation in ("sum", "max"):
        source = Tensor.input(f"private_{operation}", (1_000, 1_000, 2), dtype="float32")
        linear = linearize(schedule_one(single_kernel(getattr(source, operation)(2)), CSchedulePolicy()))
        facts = parallel_access_facts(linear)
        assert facts is not None
        rendered = render_c_kernel(linear)
        assert rendered.parallelized
        assert rendered.source.count("#pragma omp parallel for") == 1
        assert "omp reduction" not in rendered.source
        assert "float acc_" in rendered.source


def test_compiler_work_threshold_controls_generated_pragma_boundary() -> None:
    small = Tensor.input("threshold_small_render", (C_OPENMP_MIN_WORK - 1,), dtype="float32")
    small_ir = linearize(schedule_one(single_kernel(small + 1), CSchedulePolicy()))
    small_source = render_c_kernel(small_ir)
    assert not small_source.parallelized
    assert "#pragma omp parallel for" not in small_source.source

    large = Tensor.input("threshold_large_render", (1_000, 1_000), dtype="float32")
    large_ir = linearize(schedule_one(single_kernel(large + 1), CSchedulePolicy()))
    large_source = render_c_kernel(large_ir)
    assert large_source.parallelized
    assert large_source.source.count("#pragma omp parallel for") == 1

    small_reduction = Tensor.input("threshold_small_reduction", (999, 1_000), dtype="float32").sum(1)
    small_reduction_ir = linearize(
        schedule_one(single_kernel(small_reduction), CSchedulePolicy())
    )
    assert not render_c_kernel(small_reduction_ir).parallelized

    large_reduction = Tensor.input("threshold_large_reduction", (1_000, 1_000), dtype="float32").sum(1)
    large_reduction_ir = linearize(
        schedule_one(single_kernel(large_reduction), CSchedulePolicy())
    )
    assert render_c_kernel(large_reduction_ir).parallelized


def test_ineligible_parallel_hint_falls_back_to_compiled_serial_c() -> None:
    source = Tensor.input(
        "parallel_hint_cast_fallback", (C_OPENMP_MIN_WORK,), dtype="float32"
    )
    unmarked = linearize(
        schedule_one(single_kernel(source.cast("int64")), CSchedulePolicy())
    )
    assert not any(
        instruction.op is LinearOp.LOOP_BEGIN
        and isinstance(instruction.attrs, LoopBeginAttrs)
        and instruction.attrs.parallel_candidate
        for instruction in unmarked.instructions
    )
    direct = render_c_kernel(unmarked)
    assert "return STATUS_BOUNDS" not in direct.source

    first_loop = next(
        item for item in unmarked.instructions if item.op is LinearOp.LOOP_BEGIN
    )
    linear = replace(
        unmarked,
        instructions=tuple(
            replace(
                instruction,
                attrs=replace(instruction.attrs, parallel_candidate=True),
            )
            if instruction.op is LinearOp.LOOP_BEGIN
            and isinstance(instruction.attrs, LoopBeginAttrs)
            and instruction is first_loop
            else instruction
            for instruction in unmarked.instructions
        ),
    )
    with pytest.raises(ValueError, match="float-to-integer"):
        parallel_access_facts(linear)

    rendered = render_c_kernel(linear)
    assert not rendered.parallelized
    assert "#pragma omp parallel for" not in rendered.source

    input_values = np.arange(C_OPENMP_MIN_WORK, dtype=np.float32)
    output = np.zeros(C_OPENMP_MIN_WORK, dtype=np.int64)
    assert _compile_and_call(rendered, input_values, output) == 0
    assert np.array_equal(output, input_values.astype(np.int64))


def test_unmarked_eligible_loop_remains_serial() -> None:
    source = Tensor.input(
        "unmarked_parallel_hint", (C_OPENMP_MIN_WORK,), dtype="float32"
    )
    marked = linearize(schedule_one(single_kernel(source + 1), CSchedulePolicy()))
    unmarked = replace(
        marked,
        instructions=tuple(
            replace(
                instruction,
                attrs=replace(instruction.attrs, parallel_candidate=False),
            )
            if instruction.op is LinearOp.LOOP_BEGIN
            and isinstance(instruction.attrs, LoopBeginAttrs)
            else instruction
            for instruction in marked.instructions
        ),
    )
    assert parallel_access_facts(unmarked) is None

    rendered = render_c_kernel(unmarked)
    assert not rendered.parallelized
    assert "#pragma omp parallel for" not in rendered.source


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_assumed_float16_support_enables_storage_and_f32_reduction_promotion() -> None:
    direct = render_c_kernel(_constant_op(np.float16, ALUOp.ADD, 1.0, 2.0))
    direct_output = np.zeros(1, dtype=np.float16)
    assert _compile_and_call(direct, direct_output) == 0
    assert float(direct_output[0]) == 3.0
    assert "_Float16" in direct.source and "_Float16 *out_1" in direct.source
    assert "memcpy" not in direct.source

    value = ValueType(np.dtype("float16"))
    index = ValueType(np.dtype("int64"))
    instructions = [
        LinearInstr(0, LinearOp.REDUCE_INIT, None, (), ReduceInitAttrs(ReduceOp.SUM, value, 0.0, (12,)), 0),
        LinearInstr(1, LinearOp.LOOP_BEGIN, Result(0, index), (), LoopBeginAttrs(12, 0, 2, 1)),
        LinearInstr(2, LinearOp.CONST, Result(1, value), (), ConstAttrs(1.5)),
        LinearInstr(3, LinearOp.REDUCE_UPDATE, None, (1,), NoAttrs(), 0),
        LinearInstr(4, LinearOp.LOOP_END, None, (0,), NoAttrs()),
        LinearInstr(5, LinearOp.REDUCE_FINAL, Result(2, value), (), NoAttrs(), 0),
        LinearInstr(6, LinearOp.CONST, Result(3, index), (), ConstAttrs(0)),
        LinearInstr(7, LinearOp.STORE, None, (3, 2), StoreAttrs(13, BoundsPolicy.ERROR)),
    ]
    proof = LinearMemoryProof(7, 13, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1)
    reduced = render_c_kernel(
        _kernel(instructions, outputs=(13,), proofs=(proof,))
    )
    reduced_output = np.zeros(1, dtype=np.float16)
    assert _compile_and_call(reduced, reduced_output) == 0
    assert float(reduced_output[0]) == 3.0
    assert "float acc_0" in reduced.source


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_select_lazily_evaluates_dynamic_integer_division() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    for condition, expected_status, expected_value in ((False, 0, 7), (True, C_STATUS_DIVIDE_BY_ZERO, 0)):
        instructions = [
            LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(condition)),
            LinearInstr(1, LinearOp.CONST, Result(1, integer), (), ConstAttrs(1)),
            LinearInstr(2, LinearOp.CONST, Result(2, integer), (), ConstAttrs(0)),
            LinearInstr(3, LinearOp.ALU, Result(3, integer), (2, 2), ALUAttrs(ALUOp.ADD)),
            LinearInstr(4, LinearOp.ALU, Result(4, integer), (1, 3), ALUAttrs(ALUOp.DIV)),
            LinearInstr(5, LinearOp.CONST, Result(5, integer), (), ConstAttrs(7)),
            LinearInstr(6, LinearOp.SELECT, Result(6, integer), (0, 4, 5), NoAttrs()),
            LinearInstr(7, LinearOp.CONST, Result(7, integer), (), ConstAttrs(0)),
            LinearInstr(8, LinearOp.STORE, None, (7, 6), StoreAttrs(10, BoundsPolicy.ERROR)),
        ]
        rendered = render_c_kernel(
            _kernel(
                instructions,
                outputs=(10,),
                proofs=(LinearMemoryProof(8, 10, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),),
            )
        )
        assert "floor_i64(" in rendered.source
        assert "int64_t v_4 =" not in rendered.source
        output = np.zeros(1, dtype=np.int64)
        assert _compile_and_call(rendered, output) == expected_status
        assert int(output[0]) == expected_value


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_lazy_status_barrier_precedes_store_offset() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(True)),
        LinearInstr(1, LinearOp.CONST, Result(1, integer), (), ConstAttrs(1)),
        LinearInstr(2, LinearOp.CONST, Result(2, integer), (), ConstAttrs(0)),
        LinearInstr(3, LinearOp.ALU, Result(3, integer), (2, 2), ALUAttrs(ALUOp.ADD)),
        LinearInstr(4, LinearOp.ALU, Result(4, integer), (1, 3), ALUAttrs(ALUOp.DIV)),
        LinearInstr(5, LinearOp.CONST, Result(5, integer), (), ConstAttrs(0)),
        LinearInstr(6, LinearOp.SELECT, Result(6, integer), (0, 4, 5), NoAttrs()),
        LinearInstr(7, LinearOp.CONST, Result(7, integer), (), ConstAttrs(3)),
        LinearInstr(8, LinearOp.STORE, None, (6, 7), StoreAttrs(10, BoundsPolicy.ERROR)),
    ]
    rendered = render_c_kernel(
        _kernel(
            instructions,
            outputs=(10,),
            proofs=(LinearMemoryProof(8, 10, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),),
        )
    )
    output = np.array([55], dtype=np.int64)
    assert _compile_and_call(rendered, output) == C_STATUS_DIVIDE_BY_ZERO
    assert output[0] == 55


def test_select_keeps_constant_zero_division_rejected() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(False)),
        LinearInstr(1, LinearOp.CONST, Result(1, integer), (), ConstAttrs(1)),
        LinearInstr(2, LinearOp.CONST, Result(2, integer), (), ConstAttrs(0)),
        LinearInstr(3, LinearOp.ALU, Result(3, integer), (1, 2), ALUAttrs(ALUOp.DIV)),
        LinearInstr(4, LinearOp.CONST, Result(4, integer), (), ConstAttrs(7)),
        LinearInstr(5, LinearOp.SELECT, Result(5, integer), (0, 3, 4), NoAttrs()),
    ]
    with pytest.raises(ValueError, match="divisor is provably zero"):
        render_c_kernel(_kernel(instructions))


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_nested_select_laziness_preserves_guard_polarity() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    for outer_condition, expected_status, expected_value in (
        (False, 0, 9),
        (True, C_STATUS_DIVIDE_BY_ZERO, 0),
    ):
        instructions = [
            LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(outer_condition)),
            LinearInstr(1, LinearOp.CONST, Result(1, boolean), (), ConstAttrs(True)),
            LinearInstr(2, LinearOp.CONST, Result(2, integer), (), ConstAttrs(1)),
            LinearInstr(3, LinearOp.CONST, Result(3, integer), (), ConstAttrs(0)),
            LinearInstr(4, LinearOp.ALU, Result(4, integer), (3, 3), ALUAttrs(ALUOp.ADD)),
            LinearInstr(5, LinearOp.ALU, Result(5, integer), (2, 4), ALUAttrs(ALUOp.DIV)),
            LinearInstr(6, LinearOp.CONST, Result(6, integer), (), ConstAttrs(7)),
            LinearInstr(7, LinearOp.SELECT, Result(7, integer), (1, 5, 6), NoAttrs()),
            LinearInstr(8, LinearOp.CONST, Result(8, integer), (), ConstAttrs(9)),
            LinearInstr(9, LinearOp.SELECT, Result(9, integer), (0, 7, 8), NoAttrs()),
            LinearInstr(10, LinearOp.CONST, Result(10, integer), (), ConstAttrs(0)),
            LinearInstr(11, LinearOp.STORE, None, (10, 9), StoreAttrs(12, BoundsPolicy.ERROR)),
        ]
        rendered = render_c_kernel(
            _kernel(
                instructions,
                outputs=(12,),
                proofs=(LinearMemoryProof(11, 12, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),),
            )
        )
        output = np.zeros(1, dtype=np.int64)
        assert _compile_and_call(rendered, output) == expected_status
        assert int(output[0]) == expected_value


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_nested_statusful_select_condition_is_checked_inside_outer_guard() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    for outer, expected_status, expected_value in ((False, 0, 9), (True, C_STATUS_DIVIDE_BY_ZERO, 55)):
        instructions = [
            LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(outer)),
            LinearInstr(1, LinearOp.CONST, Result(1, integer), (), ConstAttrs(1)),
            LinearInstr(2, LinearOp.CONST, Result(2, integer), (), ConstAttrs(0)),
            LinearInstr(3, LinearOp.ALU, Result(3, integer), (2, 2), ALUAttrs(ALUOp.ADD)),
            LinearInstr(4, LinearOp.ALU, Result(4, integer), (1, 3), ALUAttrs(ALUOp.DIV)),
            LinearInstr(5, LinearOp.COMPARE, Result(5, boolean), (4, 2), CompareAttrs(CompareOp.EQ)),
            LinearInstr(6, LinearOp.CONST, Result(6, integer), (), ConstAttrs(7)),
            LinearInstr(7, LinearOp.SELECT, Result(7, integer), (5, 6, 6), NoAttrs()),
            LinearInstr(8, LinearOp.CONST, Result(8, integer), (), ConstAttrs(9)),
            LinearInstr(9, LinearOp.SELECT, Result(9, integer), (0, 7, 8), NoAttrs()),
            LinearInstr(10, LinearOp.CONST, Result(10, integer), (), ConstAttrs(0)),
            LinearInstr(11, LinearOp.STORE, None, (10, 9), StoreAttrs(12, BoundsPolicy.ERROR)),
        ]
        rendered = render_c_kernel(
            _kernel(
                instructions,
                outputs=(12,),
                proofs=(LinearMemoryProof(11, 12, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),),
            )
        )
        output = np.array([55], dtype=np.int64)
        assert _compile_and_call(rendered, output) == expected_status
        assert int(output[0]) == expected_value


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_select_lazily_evaluates_checked_float_cast() -> None:
    boolean = ValueType(np.dtype("bool"))
    floating = ValueType(np.dtype("float64"))
    integer = ValueType(np.dtype("int8"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(False)),
        LinearInstr(1, LinearOp.CONST, Result(1, floating), (), ConstAttrs(float("nan"))),
        LinearInstr(2, LinearOp.CAST, Result(2, integer), (1,), CastAttrs(np.dtype("int8"))),
        LinearInstr(3, LinearOp.CONST, Result(3, integer), (), ConstAttrs(4)),
        LinearInstr(4, LinearOp.SELECT, Result(4, integer), (0, 2, 3), NoAttrs()),
        LinearInstr(5, LinearOp.CONST, Result(5, ValueType(np.dtype("int64"))), (), ConstAttrs(0)),
        LinearInstr(6, LinearOp.STORE, None, (5, 4), StoreAttrs(10, BoundsPolicy.ERROR)),
    ]
    rendered = render_c_kernel(
        _kernel(
            instructions,
            outputs=(10,),
            proofs=(LinearMemoryProof(6, 10, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),),
        )
    )
    assert "float_to_i8" in rendered.source
    assert "int8_t v_2 =" not in rendered.source
    output = np.zeros(1, dtype=np.int8)
    assert _compile_and_call(rendered, output) == 0
    assert int(output[0]) == 4


@pytest.mark.skipif(CLANG is None, reason="requires clang")
@pytest.mark.parametrize("trap", ["div", "cast"])
def test_lazy_status_barrier_precedes_branch_load_offset(trap: str) -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    floating = ValueType(np.dtype("float32"))
    floating64 = ValueType(np.dtype("float64"))
    if trap == "div":
        instructions = [
            LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(True)),
            LinearInstr(1, LinearOp.CONST, Result(1, integer), (), ConstAttrs(1)),
            LinearInstr(2, LinearOp.CONST, Result(2, integer), (), ConstAttrs(0)),
            LinearInstr(3, LinearOp.ALU, Result(3, integer), (2, 2), ALUAttrs(ALUOp.ADD)),
            LinearInstr(4, LinearOp.ALU, Result(4, integer), (1, 3), ALUAttrs(ALUOp.DIV)),
            LinearInstr(5, LinearOp.LOAD, Result(5, floating), (4,), LoadAttrs(9, BoundsPolicy.ERROR)),
            LinearInstr(6, LinearOp.CONST, Result(6, floating), (), ConstAttrs(7.0)),
            LinearInstr(7, LinearOp.SELECT, Result(7, floating), (0, 5, 6), NoAttrs()),
            LinearInstr(8, LinearOp.CONST, Result(8, integer), (), ConstAttrs(0)),
            LinearInstr(9, LinearOp.STORE, None, (8, 7), StoreAttrs(10, BoundsPolicy.ERROR)),
        ]
        load_id, store_id, expected_status = 5, 9, C_STATUS_DIVIDE_BY_ZERO
    else:
        instructions = [
            LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(True)),
            LinearInstr(1, LinearOp.CONST, Result(1, floating64), (), ConstAttrs(float("nan"))),
            LinearInstr(2, LinearOp.CAST, Result(2, integer), (1,), CastAttrs(np.dtype("int64"))),
            LinearInstr(3, LinearOp.LOAD, Result(3, floating), (2,), LoadAttrs(9, BoundsPolicy.ERROR)),
            LinearInstr(4, LinearOp.CONST, Result(4, floating), (), ConstAttrs(7.0)),
            LinearInstr(5, LinearOp.SELECT, Result(5, floating), (0, 3, 4), NoAttrs()),
            LinearInstr(6, LinearOp.CONST, Result(6, integer), (), ConstAttrs(0)),
            LinearInstr(7, LinearOp.STORE, None, (6, 5), StoreAttrs(10, BoundsPolicy.ERROR)),
        ]
        load_id, store_id, expected_status = 3, 7, C_STATUS_CAST
    proofs = (
        LinearMemoryProof(load_id, 9, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),
        LinearMemoryProof(store_id, 10, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),
    )
    rendered = render_c_kernel(_kernel(instructions, inputs=(9,), outputs=(10,), proofs=proofs))
    source = np.array([123.0], dtype=np.float32)
    output = np.array([55.0], dtype=np.float32)
    assert _compile_and_call(rendered, source, output) == expected_status
    assert output[0] == 55.0


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_lazy_status_barriers_preserve_mask_branch_order() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    floating = ValueType(np.dtype("float32"))
    for outer, expected_status, expected_value in ((False, 0, 7), (True, C_STATUS_DIVIDE_BY_ZERO, 55)):
        instructions = [
            LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(outer)),
            LinearInstr(1, LinearOp.CONST, Result(1, integer), (), ConstAttrs(1)),
            LinearInstr(2, LinearOp.CONST, Result(2, integer), (), ConstAttrs(0)),
            LinearInstr(3, LinearOp.ALU, Result(3, integer), (2, 2), ALUAttrs(ALUOp.ADD)),
            LinearInstr(4, LinearOp.ALU, Result(4, integer), (1, 3), ALUAttrs(ALUOp.DIV)),
            LinearInstr(5, LinearOp.COMPARE, Result(5, boolean), (4, 2), CompareAttrs(CompareOp.EQ)),
            LinearInstr(6, LinearOp.CONST, Result(6, integer), (), ConstAttrs(0)),
            LinearInstr(7, LinearOp.CONST, Result(7, floating), (), ConstAttrs(7.0)),
            LinearInstr(8, LinearOp.LOAD, Result(8, floating), (6, 5, 7), LoadAttrs(9, BoundsPolicy.ERROR, True, True)),
            LinearInstr(9, LinearOp.SELECT, Result(9, floating), (0, 8, 7), NoAttrs()),
            LinearInstr(10, LinearOp.CONST, Result(10, integer), (), ConstAttrs(0)),
            LinearInstr(11, LinearOp.STORE, None, (10, 9), StoreAttrs(10, BoundsPolicy.ERROR)),
        ]
        rendered = render_c_kernel(
            _kernel(
                instructions,
                inputs=(9,),
                outputs=(10,),
                proofs=(
                    LinearMemoryProof(8, 9, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),
                    LinearMemoryProof(11, 10, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),
                ),
            )
        )
        output = np.array([55.0], dtype=np.float32)
        assert _compile_and_call(rendered, np.empty(0, dtype=np.float32), output) == expected_status
        assert output[0] == expected_value


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_lazy_statusful_masked_other_is_only_evaluated_inactive_mask_branch() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    floating = ValueType(np.dtype("float64"))
    for outer, mask, expected_status, expected_value in (
        (False, False, 0, 7),
        (True, False, C_STATUS_CAST, 55),
        (True, True, 0, 11),
    ):
        instructions = [
            LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(outer)),
            LinearInstr(1, LinearOp.CONST, Result(1, boolean), (), ConstAttrs(mask)),
            LinearInstr(2, LinearOp.CONST, Result(2, floating), (), ConstAttrs(float("nan"))),
            LinearInstr(3, LinearOp.CAST, Result(3, integer), (2,), CastAttrs(np.dtype("int64"))),
            LinearInstr(4, LinearOp.CONST, Result(4, integer), (), ConstAttrs(0)),
            LinearInstr(5, LinearOp.LOAD, Result(5, integer), (4, 1, 3), LoadAttrs(9, BoundsPolicy.ERROR, True, True)),
            LinearInstr(6, LinearOp.CONST, Result(6, integer), (), ConstAttrs(7)),
            LinearInstr(7, LinearOp.SELECT, Result(7, integer), (0, 5, 6), NoAttrs()),
            LinearInstr(8, LinearOp.CONST, Result(8, integer), (), ConstAttrs(0)),
            LinearInstr(9, LinearOp.STORE, None, (8, 7), StoreAttrs(10, BoundsPolicy.ERROR)),
        ]
        rendered = render_c_kernel(
            _kernel(
                instructions,
                inputs=(9,),
                outputs=(10,),
                proofs=(
                    LinearMemoryProof(5, 9, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),
                    LinearMemoryProof(9, 10, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),
                ),
            )
        )
        source = np.array([11], dtype=np.int64)
        output = np.array([55], dtype=np.int64)
        assert _compile_and_call(rendered, source, output) == expected_status
        assert output[0] == expected_value


@pytest.mark.skipif(CLANG is None, reason="requires clang")
@pytest.mark.parametrize("arg_reduce", [False, True])
def test_lazy_select_status_barrier_precedes_reduction_mutation(arg_reduce: bool) -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int8"))
    index = ValueType(np.dtype("int64"))
    for condition, expected_status, expected_value in (
        (False, 0, 0 if arg_reduce else 4),
        (True, C_STATUS_CAST, 55),
    ):
        if arg_reduce:
            instructions = [
                LinearInstr(0, LinearOp.ARG_REDUCE_INIT, None, (), ArgReduceInitAttrs(integer, -128, index, 99, TieBreak.FIRST, (7,)), 0),
                LinearInstr(1, LinearOp.LOOP_BEGIN, Result(0, index), (), LoopBeginAttrs(7, 0, 1, 1)),
                LinearInstr(2, LinearOp.CONST, Result(1, boolean), (), ConstAttrs(condition)),
                LinearInstr(3, LinearOp.CONST, Result(2, ValueType(np.dtype("float64"))), (), ConstAttrs(float("nan"))),
                LinearInstr(4, LinearOp.CAST, Result(3, integer), (2,), CastAttrs(np.dtype("int8"))),
                LinearInstr(5, LinearOp.CONST, Result(4, integer), (), ConstAttrs(4)),
                LinearInstr(6, LinearOp.SELECT, Result(5, integer), (1, 3, 4), NoAttrs()),
                LinearInstr(7, LinearOp.CONST, Result(6, index), (), ConstAttrs(0)),
                LinearInstr(8, LinearOp.ARG_REDUCE_UPDATE, None, (5, 6), NoAttrs(), 0),
                LinearInstr(9, LinearOp.LOOP_END, None, (0,), NoAttrs()),
                LinearInstr(10, LinearOp.ARG_REDUCE_FINAL, Result(7, index), (), NoAttrs(), 0),
                LinearInstr(11, LinearOp.CONST, Result(8, index), (), ConstAttrs(0)),
                LinearInstr(12, LinearOp.STORE, None, (8, 7), StoreAttrs(12, BoundsPolicy.ERROR)),
            ]
            output_dtype = np.dtype("int64")
            store_id = 12
        else:
            instructions = [
                LinearInstr(0, LinearOp.REDUCE_INIT, None, (), ReduceInitAttrs(ReduceOp.SUM, integer, 0, (7,)), 0),
                LinearInstr(1, LinearOp.LOOP_BEGIN, Result(0, index), (), LoopBeginAttrs(7, 0, 1, 1)),
                LinearInstr(2, LinearOp.CONST, Result(1, boolean), (), ConstAttrs(condition)),
                LinearInstr(3, LinearOp.CONST, Result(2, ValueType(np.dtype("float64"))), (), ConstAttrs(float("nan"))),
                LinearInstr(4, LinearOp.CAST, Result(3, integer), (2,), CastAttrs(np.dtype("int8"))),
                LinearInstr(5, LinearOp.CONST, Result(4, integer), (), ConstAttrs(4)),
                LinearInstr(6, LinearOp.SELECT, Result(5, integer), (1, 3, 4), NoAttrs()),
                LinearInstr(7, LinearOp.REDUCE_UPDATE, None, (5,), NoAttrs(), 0),
                LinearInstr(8, LinearOp.LOOP_END, None, (0,), NoAttrs()),
                LinearInstr(9, LinearOp.REDUCE_FINAL, Result(6, integer), (), NoAttrs(), 0),
                LinearInstr(10, LinearOp.CONST, Result(7, index), (), ConstAttrs(0)),
                LinearInstr(11, LinearOp.STORE, None, (7, 6), StoreAttrs(12, BoundsPolicy.ERROR)),
            ]
            output_dtype = np.dtype("int8")
            store_id = 11
        rendered = render_c_kernel(
            _kernel(
                instructions,
                outputs=(12,),
                proofs=(LinearMemoryProof(store_id, 12, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),),
            )
        )
        output = np.array([55], dtype=output_dtype)
        assert _compile_and_call(rendered, output) == expected_status
        assert int(output[0]) == expected_value


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_statusful_arg_reduction_index_barriers_both_assignments() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int8"))
    index = ValueType(np.dtype("int64"))
    for condition, expected_status, expected_value in ((False, 0, 0), (True, C_STATUS_CAST, 55)):
        instructions = [
            LinearInstr(0, LinearOp.ARG_REDUCE_INIT, None, (), ArgReduceInitAttrs(integer, -128, index, 99, TieBreak.FIRST, (7,)), 0),
            LinearInstr(1, LinearOp.LOOP_BEGIN, Result(0, index), (), LoopBeginAttrs(7, 0, 1, 1)),
            LinearInstr(2, LinearOp.CONST, Result(1, integer), (), ConstAttrs(4)),
            LinearInstr(3, LinearOp.CONST, Result(2, boolean), (), ConstAttrs(condition)),
            LinearInstr(4, LinearOp.CONST, Result(3, ValueType(np.dtype("float64"))), (), ConstAttrs(float("nan"))),
            LinearInstr(5, LinearOp.CAST, Result(4, index), (3,), CastAttrs(np.dtype("int64"))),
            LinearInstr(6, LinearOp.CONST, Result(5, index), (), ConstAttrs(0)),
            LinearInstr(7, LinearOp.SELECT, Result(6, index), (2, 4, 5), NoAttrs()),
            LinearInstr(8, LinearOp.ARG_REDUCE_UPDATE, None, (1, 6), NoAttrs(), 0),
            LinearInstr(9, LinearOp.LOOP_END, None, (0,), NoAttrs()),
            LinearInstr(10, LinearOp.ARG_REDUCE_FINAL, Result(7, index), (), NoAttrs(), 0),
            LinearInstr(11, LinearOp.CONST, Result(8, index), (), ConstAttrs(0)),
            LinearInstr(12, LinearOp.STORE, None, (8, 7), StoreAttrs(12, BoundsPolicy.ERROR)),
        ]
        rendered = render_c_kernel(
            _kernel(
                instructions,
                outputs=(12,),
                proofs=(LinearMemoryProof(12, 12, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),),
            )
        )
        output = np.array([55], dtype=np.int64)
        assert _compile_and_call(rendered, output) == expected_status
        assert int(output[0]) == expected_value
        body = rendered.source[rendered.source.index(f"int32_t {rendered.symbol}") :]
        status_position = body.index("if (status != 0) return status;")
        assert status_position < body.rindex("arg_0_index = v_6;")
        assert status_position < body.rindex("arg_0_value =")


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_select_guards_branch_only_unpredicated_load() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    floating = ValueType(np.dtype("float32"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(False)),
        LinearInstr(1, LinearOp.CONST, Result(1, integer), (), ConstAttrs(0)),
        LinearInstr(2, LinearOp.LOAD, Result(2, floating), (1,), LoadAttrs(9, BoundsPolicy.ERROR)),
        LinearInstr(3, LinearOp.CONST, Result(3, floating), (), ConstAttrs(4.0)),
        LinearInstr(4, LinearOp.SELECT, Result(4, floating), (0, 2, 3), NoAttrs()),
        LinearInstr(5, LinearOp.CONST, Result(5, integer), (), ConstAttrs(0)),
        LinearInstr(6, LinearOp.STORE, None, (5, 4), StoreAttrs(10, BoundsPolicy.ERROR)),
    ]
    proof = LinearMemoryProof(2, 9, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1)
    store_proof = LinearMemoryProof(6, 10, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1)
    rendered = render_c_kernel(_kernel(instructions, inputs=(9,), outputs=(10,), proofs=(proof, store_proof)))
    output = np.zeros(1, dtype=np.float32)
    assert _compile_and_call(rendered, np.empty(0, dtype=np.float32), output) == 0
    assert output[0] == 4.0


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_select_guards_error_masked_load_and_preserves_active_status() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    floating = ValueType(np.dtype("float32"))
    for condition, expected_status, expected_value in ((False, 0, 1.0), (True, C_STATUS_BOUNDS, 0.0)):
        instructions = [
            LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(condition)),
            LinearInstr(1, LinearOp.CONST, Result(1, integer), (), ConstAttrs(-1)),
            LinearInstr(2, LinearOp.CONST, Result(2, boolean), (), ConstAttrs(True)),
            LinearInstr(3, LinearOp.CONST, Result(3, floating), (), ConstAttrs(7.0)),
            LinearInstr(4, LinearOp.LOAD, Result(4, floating), (1, 2, 3), LoadAttrs(9, BoundsPolicy.ERROR, True, True)),
            LinearInstr(5, LinearOp.CONST, Result(5, floating), (), ConstAttrs(1.0)),
            LinearInstr(6, LinearOp.SELECT, Result(6, floating), (0, 4, 5), NoAttrs()),
            LinearInstr(7, LinearOp.CONST, Result(7, integer), (), ConstAttrs(0)),
            LinearInstr(8, LinearOp.STORE, None, (7, 6), StoreAttrs(10, BoundsPolicy.ERROR)),
        ]
        proof = LinearMemoryProof(4, 9, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1)
        rendered = render_c_kernel(
            _kernel(instructions, inputs=(9,), outputs=(10,), proofs=(proof, LinearMemoryProof(8, 10, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1)))
        )
        output = np.zeros(1, dtype=np.float32)
        assert _compile_and_call(rendered, np.empty(0, dtype=np.float32), output) == expected_status
        assert output[0] == expected_value


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_select_guards_error_assert_load_and_preserves_assert_status() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    floating = ValueType(np.dtype("float32"))
    for condition, expected_status, expected_value in ((False, 0, 4.0), (True, C_STATUS_ASSERT, 0.0)):
        instructions = [
            LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(condition)),
            LinearInstr(1, LinearOp.CONST, Result(1, integer), (), ConstAttrs(-1)),
            LinearInstr(2, LinearOp.CONST, Result(2, boolean), (), ConstAttrs(False)),
            LinearInstr(3, LinearOp.ASSERT, None, (2,), NoAttrs()),
            LinearInstr(4, LinearOp.LOAD, Result(4, floating), (1,), LoadAttrs(9, BoundsPolicy.ERROR)),
            LinearInstr(5, LinearOp.CONST, Result(5, floating), (), ConstAttrs(4.0)),
            LinearInstr(6, LinearOp.SELECT, Result(6, floating), (0, 4, 5), NoAttrs()),
            LinearInstr(7, LinearOp.CONST, Result(7, integer), (), ConstAttrs(0)),
            LinearInstr(8, LinearOp.STORE, None, (7, 6), StoreAttrs(10, BoundsPolicy.ERROR)),
        ]
        rendered = render_c_kernel(
            _kernel(
                instructions,
                inputs=(9,),
                outputs=(10,),
                proofs=(
                    LinearMemoryProof(4, 9, BoundsPolicy.ERROR, MemoryProofKind.ERROR_ASSERT, 1, 3),
                    LinearMemoryProof(8, 10, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),
                ),
            )
        )
        output = np.zeros(1, dtype=np.float32)
        assert _compile_and_call(rendered, np.empty(0, dtype=np.float32), output) == expected_status
        assert output[0] == expected_value


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_exact_false_guard_allows_inactive_error_load_without_trap() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    floating = ValueType(np.dtype("float32"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(True)),
        LinearInstr(1, LinearOp.CONST, Result(1, integer), (), ConstAttrs(-1)),
        LinearInstr(2, LinearOp.CONST, Result(2, boolean), (), ConstAttrs(False)),
        LinearInstr(3, LinearOp.COMPARE, Result(3, boolean), (0, 2), CompareAttrs(CompareOp.EQ)),
        LinearInstr(4, LinearOp.CONST, Result(4, floating), (), ConstAttrs(7.0)),
        LinearInstr(5, LinearOp.LOAD, Result(5, floating), (1, 3, 4), LoadAttrs(9, BoundsPolicy.ERROR, True, True)),
        LinearInstr(6, LinearOp.CONST, Result(6, floating), (), ConstAttrs(1.0)),
        LinearInstr(7, LinearOp.SELECT, Result(7, floating), (0, 6, 5), NoAttrs()),
        LinearInstr(8, LinearOp.CONST, Result(8, integer), (), ConstAttrs(0)),
        LinearInstr(9, LinearOp.STORE, None, (8, 7), StoreAttrs(10, BoundsPolicy.ERROR)),
    ]
    proofs = (
        LinearMemoryProof(5, 9, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),
        LinearMemoryProof(9, 10, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),
    )
    output = np.zeros(1, dtype=np.float32)
    rendered = render_c_kernel(_kernel(instructions, inputs=(9,), outputs=(10,), proofs=proofs))
    assert _compile_and_call(rendered, np.empty(0, dtype=np.float32), output) == 0
    assert output[0] == 1.0


@pytest.mark.skipif(CLANG is None, reason="requires clang")
@pytest.mark.parametrize("offset", [-1, 1])
def test_serial_masked_schedule_error_load_checks_bounds_before_read(offset: int) -> None:
    integer = ValueType(np.dtype("int64"))
    boolean = ValueType(np.dtype("bool"))
    floating = ValueType(np.dtype("float32"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, integer), (), ConstAttrs(offset)),
        LinearInstr(1, LinearOp.CONST, Result(1, boolean), (), ConstAttrs(True)),
        LinearInstr(2, LinearOp.CONST, Result(2, floating), (), ConstAttrs(7.0)),
        LinearInstr(
            3,
            LinearOp.LOAD,
            Result(3, floating),
            (0, 1, 2),
            LoadAttrs(9, BoundsPolicy.ERROR, True, True),
        ),
        LinearInstr(4, LinearOp.CONST, Result(4, integer), (), ConstAttrs(0)),
        LinearInstr(5, LinearOp.STORE, None, (4, 3), StoreAttrs(10, BoundsPolicy.ERROR)),
    ]
    rendered = render_c_kernel(
        _kernel(
            instructions,
            inputs=(9,),
            outputs=(10,),
            proofs=(
                LinearMemoryProof(3, 9, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),
                LinearMemoryProof(5, 10, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),
            ),
        )
    )
    assert "STATUS_BOUNDS" in rendered.source
    assert "if (!(offset_3 >= INT64_C(0) && offset_3 < INT64_C(1)))" in rendered.source
    output = np.zeros(1, dtype=np.float32)
    assert _compile_and_call(rendered, np.empty(0, dtype=np.float32), output) == C_STATUS_BOUNDS
    assert output[0] == 0.0


def test_masked_error_load_accepts_recursive_conjunction_of_branch_guards() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    floating = ValueType(np.dtype("float32"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(True)),
        LinearInstr(1, LinearOp.CONST, Result(1, boolean), (), ConstAttrs(True)),
        LinearInstr(2, LinearOp.ALU, Result(2, boolean), (0, 1), ALUAttrs(ALUOp.MINIMUM)),
        LinearInstr(3, LinearOp.CONST, Result(3, integer), (), ConstAttrs(0)),
        LinearInstr(4, LinearOp.CONST, Result(4, floating), (), ConstAttrs(7.0)),
        LinearInstr(5, LinearOp.LOAD, Result(5, floating), (3, 2, 4), LoadAttrs(9, BoundsPolicy.ERROR, True, True)),
        LinearInstr(6, LinearOp.CONST, Result(6, floating), (), ConstAttrs(1.0)),
        LinearInstr(7, LinearOp.SELECT, Result(7, floating), (0, 5, 6), NoAttrs()),
    ]
    proof = LinearMemoryProof(5, 9, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1)
    render_c_kernel(_kernel(instructions, inputs=(9,), proofs=(proof,)))


def test_nested_select_dependencies_accumulate_branch_guards() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    floating = ValueType(np.dtype("float32"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(True)),
        LinearInstr(1, LinearOp.CONST, Result(1, boolean), (), ConstAttrs(True)),
        LinearInstr(2, LinearOp.ALU, Result(2, boolean), (0, 1), ALUAttrs(ALUOp.MINIMUM)),
        LinearInstr(3, LinearOp.CONST, Result(3, integer), (), ConstAttrs(0)),
        LinearInstr(4, LinearOp.CONST, Result(4, floating), (), ConstAttrs(7.0)),
        LinearInstr(5, LinearOp.LOAD, Result(5, floating), (3, 2, 4), LoadAttrs(9, BoundsPolicy.CLAMP, True, True)),
        LinearInstr(6, LinearOp.CONST, Result(6, floating), (), ConstAttrs(2.0)),
        LinearInstr(7, LinearOp.SELECT, Result(7, floating), (2, 5, 6), NoAttrs()),
        LinearInstr(8, LinearOp.CONST, Result(8, floating), (), ConstAttrs(3.0)),
        LinearInstr(9, LinearOp.SELECT, Result(9, floating), (0, 7, 8), NoAttrs()),
    ]
    proof = LinearMemoryProof(5, 9, BoundsPolicy.CLAMP, MemoryProofKind.CLAMP_OFFSET, 1)
    render_c_kernel(_kernel(instructions, inputs=(9,), proofs=(proof,)))


def test_shared_select_dependency_is_checked_under_each_guard_context() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    floating = ValueType(np.dtype("float32"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(True)),
        LinearInstr(1, LinearOp.CONST, Result(1, integer), (), ConstAttrs(-1)),
        LinearInstr(2, LinearOp.CONST, Result(2, floating), (), ConstAttrs(7.0)),
        LinearInstr(3, LinearOp.LOAD, Result(3, floating), (1, 0, 2), LoadAttrs(9, BoundsPolicy.ERROR, True, True)),
        LinearInstr(4, LinearOp.SELECT, Result(4, floating), (0, 3, 3), NoAttrs()),
    ]
    proof = LinearMemoryProof(3, 9, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1)
    with pytest.raises(CCapabilityError, match="SELECT.*ERROR/CLAMP masked LOAD"):
        render_c_kernel(_kernel(instructions, inputs=(9,), proofs=(proof,)))


def test_select_keeps_unrelated_assert_outside_branch_dependency() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int32"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, boolean), (), ConstAttrs(True)),
        LinearInstr(1, LinearOp.ASSERT, None, (0,), NoAttrs()),
        LinearInstr(2, LinearOp.CONST, Result(1, integer), (), ConstAttrs(1)),
        LinearInstr(3, LinearOp.CONST, Result(2, integer), (), ConstAttrs(2)),
        LinearInstr(4, LinearOp.SELECT, Result(3, integer), (0, 1, 2), NoAttrs()),
    ]
    rendered = render_c_kernel(_kernel(instructions))
    assert "STATUS_ASSERT" in rendered.source


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_inactive_masked_load_has_no_pointer_effect() -> None:
    boolean = ValueType(np.dtype("bool"))
    integer = ValueType(np.dtype("int64"))
    floating = ValueType(np.dtype("float32"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, integer), (), ConstAttrs(0)),
        LinearInstr(1, LinearOp.CONST, Result(1, boolean), (), ConstAttrs(False)),
        LinearInstr(2, LinearOp.CONST, Result(2, floating), (), ConstAttrs(7.0)),
        LinearInstr(3, LinearOp.LOAD, Result(3, floating), (0, 1, 2), LoadAttrs(9, BoundsPolicy.IGNORE, True, True)),
        LinearInstr(4, LinearOp.CONST, Result(4, integer), (), ConstAttrs(0)),
        LinearInstr(5, LinearOp.STORE, None, (4, 3), StoreAttrs(10, BoundsPolicy.ERROR)),
    ]
    proofs = (
        LinearMemoryProof(3, 9, BoundsPolicy.IGNORE, MemoryProofKind.IGNORE_MASK, 1),
        LinearMemoryProof(5, 10, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1),
    )
    output = np.zeros(1, dtype=np.float32)
    rendered = render_c_kernel(_kernel(instructions, inputs=(9,), outputs=(10,), proofs=proofs))
    assert "bounds=" in rendered.source
    assert "offset_3" in rendered.source
    assert _compile_and_call(rendered, np.empty(0, dtype=np.float32), output) == 0
    assert output[0] == 7.0


@pytest.mark.skipif(CLANG is None, reason="requires clang")
@pytest.mark.parametrize(
    ("source_dtype", "value", "destination_dtype", "expected"),
    [
        (np.int16, -129, np.int8, 127),
        (np.uint16, 65535, np.int16, -1),
        (np.int8, -1, np.int16, -1),
        (np.uint64, 2**64 - 1, np.int64, -1),
    ],
)
def test_native_integer_narrowing_is_bit_defined(source_dtype, value, destination_dtype, expected) -> None:
    source = ValueType(np.dtype(source_dtype))
    destination = ValueType(np.dtype(destination_dtype))
    index = ValueType(np.dtype("int64"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, source), (), ConstAttrs(value)),
        LinearInstr(1, LinearOp.CAST, Result(1, destination), (0,), CastAttrs(np.dtype(destination_dtype))),
        LinearInstr(2, LinearOp.CONST, Result(2, index), (), ConstAttrs(0)),
        LinearInstr(3, LinearOp.STORE, None, (2, 1), StoreAttrs(4, BoundsPolicy.ERROR)),
    ]
    proof = LinearMemoryProof(3, 4, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1)
    output = np.zeros(1, dtype=destination_dtype)
    assert _compile_and_call(render_c_kernel(_kernel(instructions, outputs=(4,), proofs=(proof,))), output) == 0
    assert int(output[0]) == expected


@pytest.mark.skipif(CLANG is None, reason="requires clang")
@pytest.mark.parametrize(
    ("op", "value_type", "identity", "candidates", "expected"),
    [
        (ReduceOp.SUM, np.int8, 0, (100, 100), -112),
        (ReduceOp.MAX, np.float64, float("-inf"), (2.0, 2.0), 2.0),
        (ReduceOp.SUM, np.float32, 0.0, (), 0.0),
    ],
)
def test_native_serial_reduction_lifecycle_and_empty_identity(op, value_type, identity, candidates, expected) -> None:
    value = ValueType(np.dtype(value_type))
    index = ValueType(np.dtype("int64"))
    instructions = [
        LinearInstr(0, LinearOp.REDUCE_INIT, None, (), ReduceInitAttrs(op, value, identity, (7,)), 0),
        LinearInstr(1, LinearOp.LOOP_BEGIN, Result(0, index), (), LoopBeginAttrs(7, 0, len(candidates), 1)),
    ]
    next_id = 2
    for candidate in candidates:
        instructions.append(LinearInstr(next_id, LinearOp.CONST, Result(next_id, value), (), ConstAttrs(candidate)))
        instructions.append(LinearInstr(next_id + 1, LinearOp.REDUCE_UPDATE, None, (next_id,), NoAttrs(), 0))
        next_id += 2
    instructions.extend(
        [
            LinearInstr(next_id, LinearOp.LOOP_END, None, (0,), NoAttrs()),
            LinearInstr(next_id + 1, LinearOp.REDUCE_FINAL, Result(next_id + 1, value), (), NoAttrs(), 0),
            LinearInstr(next_id + 2, LinearOp.CONST, Result(next_id + 2, index), (), ConstAttrs(0)),
            LinearInstr(next_id + 3, LinearOp.STORE, None, (next_id + 2, next_id + 1), StoreAttrs(5, BoundsPolicy.ERROR)),
        ]
    )
    proof = LinearMemoryProof(next_id + 3, 5, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1)
    output = np.zeros(1, dtype=value_type)
    rendered = render_c_kernel(_kernel(instructions, outputs=(5,), proofs=(proof,)))
    assert _compile_and_call(rendered, output) == 0
    if np.dtype(value_type) in {np.dtype("float32"), np.dtype("float64")}:
        assert f"v_{next_id + 1} =" not in rendered.source
        assert f"out_5[c_{next_id + 2}] = acc_0;" in rendered.source
    if np.dtype(value_type).kind == "f":
        assert float(output[0]) == expected
    else:
        assert int(output[0]) == expected


@pytest.mark.skipif(CLANG is None, reason="requires clang")
@pytest.mark.parametrize("empty", [False, True])
def test_native_argmax_preserves_first_tie_and_empty_identity(empty: bool) -> None:
    value = ValueType(np.dtype("float32"))
    index = ValueType(np.dtype("int64"))
    count = 0 if empty else 3
    instructions = [
        LinearInstr(
            0,
            LinearOp.ARG_REDUCE_INIT,
            None,
            (),
            ArgReduceInitAttrs(value, float("-inf"), index, 99, TieBreak.FIRST, (8,)),
            0,
        ),
        LinearInstr(1, LinearOp.LOOP_BEGIN, Result(0, index), (), LoopBeginAttrs(8, 0, count, 1)),
    ]
    next_id = 2
    if not empty:
        instructions.append(LinearInstr(2, LinearOp.CONST, Result(1, value), (), ConstAttrs(4.0)))
        instructions.append(LinearInstr(3, LinearOp.ARG_REDUCE_UPDATE, None, (1, 0), NoAttrs(), 0))
        next_id = 4
    instructions.extend(
        [
            LinearInstr(next_id, LinearOp.LOOP_END, None, (0,), NoAttrs()),
            LinearInstr(next_id + 1, LinearOp.ARG_REDUCE_FINAL, Result(next_id + 1, index), (), NoAttrs(), 0),
            LinearInstr(next_id + 2, LinearOp.CONST, Result(next_id + 2, index), (), ConstAttrs(0)),
            LinearInstr(next_id + 3, LinearOp.STORE, None, (next_id + 2, next_id + 1), StoreAttrs(6, BoundsPolicy.ERROR)),
        ]
    )
    proof = LinearMemoryProof(next_id + 3, 6, BoundsPolicy.ERROR, MemoryProofKind.SCHEDULE_BOUNDS, 1)
    output = np.zeros(1, dtype=np.int64)
    assert _compile_and_call(render_c_kernel(_kernel(instructions, outputs=(6,), proofs=(proof,))), output) == 0
    assert int(output[0]) == (99 if empty else 0)
