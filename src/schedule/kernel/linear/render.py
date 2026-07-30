"""Deterministic diagnostic rendering for Linear IR."""

from __future__ import annotations

from dataclasses import fields
from enum import Enum
from typing import Any, cast

import numpy as np

from .schema import ALUAttrs, LinearAttrs, LinearKernelIR, LinearOp, ValueType
from .validate import validate_linear_kernel


def _type_text(value_type: ValueType) -> str:
    shape = "" if not value_type.shape else f" shape={value_type.shape}"
    return f"{value_type.dtype.name}{shape}"

def _render_value(value_type: ValueType) -> str:
    return _type_text(value_type)


def _render_attr(value: object) -> str:
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, np.dtype):
        return value.name
    if isinstance(value, ValueType):
        return _render_value(value)
    if isinstance(value, tuple):
        return "(" + ", ".join(_render_attr(item) for item in value) + ("," if len(value) == 1 else "") + ")"
    return repr(value)


def _render_attrs(attrs: LinearAttrs) -> str:
    return " ".join(
        f"{field.name}={_render_attr(getattr(attrs, field.name))}"
        for field in fields(cast(Any, attrs))
    )


def render_linear_kernel(kernel: LinearKernelIR) -> str:
    """Render stable diagnostic text; this is neither C nor Triton syntax."""
    validate_linear_kernel(kernel)
    lines = [
        f"linear kernel inputs=[{', '.join(map(str, kernel.input_buffer_ids))}] outputs=[{', '.join(map(str, kernel.output_buffer_ids))}] program_rank={kernel.program_rank}",
        f"  semantics integer_overflow={kernel.semantics.integer_overflow.name} floating_point={kernel.semantics.floating_point.name}",
    ]
    for instr in kernel.instructions:
        result = "" if instr.result is None else f"%{instr.result.id}:{_render_value(instr.result.type)} = "
        op_name = instr.op.name.lower()
        if instr.op is LinearOp.ALU:
            alu_attrs = instr.attrs
            assert isinstance(alu_attrs, ALUAttrs)
            op_name = f"alu.{alu_attrs.op.name.lower()}"
        operands = ", ".join(f"%{item}" for item in instr.operands)
        attrs = _render_attrs(instr.attrs)
        suffix = (" " + attrs) if attrs else ""
        accumulator = "" if instr.accumulator is None else f" acc={instr.accumulator}"
        if instr.op is LinearOp.STORE:
            attrs_text = _render_attrs(instr.attrs)
            lines.append(f"  i{instr.id}: store {operands}{accumulator} {attrs_text}".rstrip())
        elif instr.op is LinearOp.LOOP_END:
            lines.append(f"  i{instr.id}: loop_end {operands}")
        else:
            pieces = [f"  i{instr.id}:", f"{result}{op_name}{accumulator}"]
            if operands:
                pieces.append(operands)
            if suffix:
                pieces.append(suffix.lstrip())
            lines.append(" ".join(pieces).rstrip())
    return "\n".join(lines)
