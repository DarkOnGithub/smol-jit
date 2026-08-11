"""Exhaustive capability checks for the scalar C renderer."""

from __future__ import annotations

import numpy as np
import pytest

from backends.c.render import render_c_kernel
from schedule.kernel.linear import (
    ALU_RULES,
    ALUAttrs,
    ALUOp,
    BoundsPolicy,
    CompareAttrs,
    CompareOp,
    ConstAttrs,
    LinearInstr,
    LinearKernelIR,
    LinearOp,
    Result,
    StoreAttrs,
    ValueType,
)


@pytest.mark.parametrize("op", tuple(ALUOp))
def test_every_alu_form_has_a_scalar_rendering_path(op: ALUOp) -> None:
    dtype = np.dtype("float64") if op in {
        ALUOp.EXP, ALUOp.LOG, ALUOp.RSQRT, ALUOp.SIN, ALUOp.COS,
    } else np.dtype("int32")
    value_type = ValueType(dtype)
    instructions = [LinearInstr(0, LinearOp.CONST, Result(0, value_type), (), ConstAttrs(2))]
    operands = (0,)
    if ALU_RULES[op].arity == 2:
        instructions.append(LinearInstr(1, LinearOp.CONST, Result(1, value_type), (), ConstAttrs(3)))
        operands = (0, 1)
    instructions.append(LinearInstr(2, LinearOp.ALU, Result(2, value_type), operands, ALUAttrs(op)))
    rendered = render_c_kernel(LinearKernelIR((), (), 0, tuple(instructions)))
    assert rendered.symbol in rendered.source


@pytest.mark.parametrize("op", tuple(CompareOp))
def test_every_compare_form_has_a_scalar_rendering_path(op: CompareOp) -> None:
    value_type = ValueType(np.dtype("int32"))
    boolean = ValueType(np.dtype("bool"))
    instructions = (
        LinearInstr(0, LinearOp.CONST, Result(0, value_type), (), ConstAttrs(1)),
        LinearInstr(1, LinearOp.CONST, Result(1, value_type), (), ConstAttrs(2)),
        LinearInstr(2, LinearOp.COMPARE, Result(2, boolean), (0, 1), CompareAttrs(op)),
    )
    rendered = render_c_kernel(LinearKernelIR((), (), 0, instructions))
    assert rendered.symbol in rendered.source


@pytest.mark.parametrize("bounds", tuple(BoundsPolicy))
def test_structurally_valid_unproven_memory_is_never_emitted(bounds: BoundsPolicy) -> None:
    integer = ValueType(np.dtype("int64"))
    value = ValueType(np.dtype("float32"))
    instructions = [
        LinearInstr(0, LinearOp.CONST, Result(0, integer), (), ConstAttrs(0)),
        LinearInstr(1, LinearOp.CONST, Result(1, value), (), ConstAttrs(1.0)),
    ]
    operands = (0, 1)
    attrs = StoreAttrs(5, bounds, bounds is BoundsPolicy.IGNORE)
    if bounds is BoundsPolicy.IGNORE:
        instructions.append(LinearInstr(2, LinearOp.CONST, Result(2, ValueType(np.dtype("bool"))), (), ConstAttrs(False)))
        operands = (0, 1, 2)
    instructions.append(LinearInstr(3, LinearOp.STORE, None, operands, attrs))
    kernel = LinearKernelIR((), (5,), 0, tuple(instructions))
    with pytest.raises(ValueError, match="memory proofs must cover"):
        render_c_kernel(kernel)
