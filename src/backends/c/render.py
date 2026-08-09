"""Deterministic scalar C lowering for :mod:`schedule.kernel.linear`.

This module intentionally has no compiler or runtime dependency.  The object
returned by :func:`render_c_kernel` is the complete, immutable identity of a
rendered kernel and is suitable for the compiler/resource boundary.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from math import isinf, isnan
from typing import Any, cast

import numpy as np

from backends._shared import json_identity
from core.tensor.dtypes import reduction_accumulator_dtype
from schedule.kernel.linear.schema import (
    ALUAttrs,
    ALUOp,
    ArgReduceInitAttrs,
    BoundsPolicy,
    CastAttrs,
    CompareAttrs,
    CompareOp,
    ConstAttrs,
    LinearInstr,
    LinearKernelIR,
    LinearMemoryProof,
    LinearOp,
    LoadAttrs,
    LoopBeginAttrs,
    MemoryProofKind,
    NoAttrs,
    ReduceInitAttrs,
    ReduceOp,
    Result,
    StoreAttrs,
    ValueType,
)
from schedule.kernel.linear.validate import (
    LinearOffsetNormalization,
    memory_offset_normalizations,
    parallel_access_facts,
    validate_linear_kernel,
)

ABI_VERSION = "smol-c-scalar-v1"
F16 = np.dtype(np.float16)
F32 = np.dtype(np.float32)
F64 = np.dtype(np.float64)
C_STATUS_OK = 0
C_STATUS_ASSERT = 1
C_STATUS_DIVIDE_BY_ZERO = 2
C_STATUS_CAST = 3
C_STATUS_BOUNDS = 4
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
_BINARY_SYMBOLS = {
    ALUOp.ADD: "+", ALUOp.SUB: "-", ALUOp.MUL: "*", ALUOp.DIV: "/",
}
_FLOAT_FUNCTIONS = {
    4: {ALUOp.EXP: "expf", ALUOp.LOG: "logf", ALUOp.SIN: "sinf", ALUOp.COS: "cosf"},
    8: {ALUOp.EXP: "exp", ALUOp.LOG: "log", ALUOp.SIN: "sin", ALUOp.COS: "cos"},
}
_FLOAT_HELPERS = {
    4: {ALUOp.MOD: "f32_mod", ALUOp.MAXIMUM: "f32_max", ALUOp.MINIMUM: "f32_min"},
    8: {ALUOp.MOD: "f64_mod", ALUOp.MAXIMUM: "f64_max", ALUOp.MINIMUM: "f64_min"},
}


class _CWriter:
    """Private deterministic C formatter; it is not an IR or public API."""

    def __init__(self) -> None:
        self.preamble: list[str] = []
        self.includes: list[str] = []
        self._include_set: set[str] = set()
        self.declarations: list[str] = []
        self.helpers: dict[str, str] = {}
        self.lines: list[str] = []
        self.indent = 0

    def preamble_line(self, text: str) -> None:
        self.preamble.append(text)

    def include(self, header: str) -> None:
        line = f"#include <{header}>"
        if line not in self._include_set:
            self._include_set.add(line)
            self.includes.append(line)

    def declaration(self, text: str) -> None:
        self.declarations.append(text)

    def helper(self, name: str, source: str) -> None:
        self.helpers.setdefault(name, source.rstrip("\n"))

    def line(self, text: str = "") -> None:
        self.lines.append("  " * self.indent + text)

    def extend(self, lines: list[str]) -> None:
        self.lines.extend(lines)

    @contextmanager
    def block(self, header: str):
        self.line(f"{header} {{")
        self.indent += 1
        try:
            yield
        finally:
            self.indent -= 1
            self.line("}")

    def render(self) -> str:
        sections: list[str] = [*self.preamble, *self.includes, "", *self.declarations, ""]
        for helper in self.helpers.values():
            sections.extend([helper, ""])
        sections.extend(self.lines)
        return "\n".join(sections).rstrip("\n") + "\n"


class CCapabilityError(RuntimeError):
    """A validated Linear IR feature which the scalar C lane cannot lower."""

    def __init__(self, opcode: str, reason: str) -> None:
        self.opcode = opcode
        self.reason = reason
        super().__init__(f"C renderer cannot lower {opcode}: {reason}")


@dataclass(frozen=True, slots=True)
class CBufferMetadata:
    """The ordered, logical buffer facts needed by a C resource."""

    buffer_id: int
    dtype: np.dtype
    extent: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", np.dtype(self.dtype))
        if self.extent is not None and (type(self.extent) is not int or self.extent < 0):
            raise ValueError("buffer metadata extent must be a non-negative integer")

@dataclass(frozen=True, slots=True)
class RenderedCKernel:
    """Immutable source and ABI metadata for one rendered Linear kernel."""

    source: str
    symbol: str
    abi_version: str
    input_buffers: tuple[CBufferMetadata, ...]
    output_buffers: tuple[CBufferMetadata, ...]
    source_identity: str
    parallelized: bool = False

# These are deliberately explicit and exhaustive.  They are tables, rather
# than fallback chains, so adding an IR enum member makes the renderer tests
# fail until its capability is consciously decided.
LINEAR_OP_RENDERERS: dict[LinearOp, str] = {
    LinearOp.LOOP_BEGIN: "loop_begin",
    LinearOp.LOOP_END: "loop_end",
    LinearOp.PROGRAM_ID: "reject_program_id",
    LinearOp.IOTA: "reject_iota",
    LinearOp.CONST: "const",
    LinearOp.BROADCAST: "reject_broadcast",
    LinearOp.ALU: "alu",
    LinearOp.CAST: "cast",
    LinearOp.COMPARE: "compare",
    LinearOp.SELECT: "select",
    LinearOp.LOAD: "load",
    LinearOp.STORE: "store",
    LinearOp.ASSERT: "assert",
    LinearOp.REDUCE_INIT: "reduce_init",
    LinearOp.REDUCE_UPDATE: "reduce_update",
    LinearOp.REDUCE_FINAL: "reduce_final",
    LinearOp.ARG_REDUCE_INIT: "arg_reduce_init",
    LinearOp.ARG_REDUCE_UPDATE: "arg_reduce_update",
    LinearOp.ARG_REDUCE_FINAL: "arg_reduce_final",
    LinearOp.REDUCE_AXIS: "reject_reduce_axis",
    LinearOp.ARG_REDUCE_AXIS: "reject_arg_reduce_axis",
}
C_ALU_DISPATCH: dict[ALUOp, str] = {op: op.name.lower() for op in ALUOp}
C_COMPARE_DISPATCH: dict[CompareOp, str] = {op: op.name.lower() for op in CompareOp}
def _cap(op: LinearOp | ALUOp | CompareOp | str, reason: str) -> None:
    name = op if isinstance(op, str) else op.name
    raise CCapabilityError(name, reason)


def _ctype(dtype: np.dtype) -> str:
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        return "uint8_t"
    if dtype.kind == "i":
        return f"int{dtype.itemsize * 8}_t"
    if dtype.kind == "u":
        return f"uint{dtype.itemsize * 8}_t"
    if dtype == F16:
        return "_Float16"
    if dtype == F32:
        return "float"
    if dtype == F64:
        return "double"
    _cap(f"dtype {dtype.name}", "no safe scalar C representation")
    raise AssertionError  # _cap always raises


def _check_dtype(dtype: np.dtype, where: str) -> None:
    dtype = np.dtype(dtype)
    if not dtype.isnative and dtype.itemsize > 1:
        _cap(where, f"dtype {dtype.name} has non-native byte order")
    if dtype.kind not in {"b", "i", "u", "f"}:
        _cap(where, f"dtype {dtype.name} is not numeric")
    if dtype.kind in {"i", "u"} and dtype.itemsize not in {1, 2, 4, 8}:
        _cap(where, f"integer dtype {dtype.name} has no exact C mapping")
    if dtype.kind == "f" and dtype.itemsize not in {2, 4, 8}:
        _cap(where, f"floating dtype {dtype.name} has no exact C mapping")
    _ctype(dtype)


def _scalar_type(value_type: ValueType, op: LinearOp | str) -> str:
    if value_type.shape:
        _cap(op, f"lane-shaped value {value_type.shape} has no scalar representation")
    _check_dtype(value_type.dtype, str(op))
    return _ctype(value_type.dtype)


def _literal(value: object, dtype: np.dtype) -> str:
    """Return a C literal whose declaration conversion is exact."""
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        return "1" if bool(value) else "0"
    if dtype.kind in {"i", "u"}:
        number = int(cast(Any, value))
        info = np.iinfo(dtype)
        prefix = f"{'INT' if dtype.kind == 'i' else 'UINT'}{dtype.itemsize * 8}"
        if number == int(info.min) and dtype.kind == "i":
            token = f"{prefix}_MIN"
        elif number == int(info.max):
            token = f"{prefix}_MAX"
        elif number < 0:
            token = (
                str(number)
                if number >= -(1 << 31)
                else f"(-{prefix}_C({-number}))"
            )
        else:
            token = str(number) if number < (1 << 31) else f"{prefix}_C({number})"
        return token
    converted = np.asarray(value, dtype=dtype)[()].item()
    if isnan(float(converted)):
        token = "NAN"
    elif isinf(float(converted)):
        token = "INFINITY" if float(converted) > 0 else "(-INFINITY)"
    else:
        token = float(converted).hex()
    return token


def _c_i64_literal(value: int) -> str:
    """Emit a boundary-safe C int64 literal without overflowing a token."""
    if value == _I64_MIN:
        return "INT64_MIN"
    if value == _I64_MAX:
        return "INT64_MAX"
    if value < 0:
        return f"(-INT64_C({-value}))"
    return f"INT64_C({value})"


def _neutral_helper_sources() -> dict[str, str]:
    """Definitions for helpers selected while lowering individual expressions."""
    helpers = {
        "floor_i64": """static inline int64_t floor_i64(int64_t a, int64_t b, int32_t *status) {
  if (b == 0) { *status = STATUS_DIV0; return 0; }
  if (a == INT64_MIN && b == -1) return INT64_MIN;
  int64_t q = a / b, r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) --q;
  return q;
}""",
        "mod_i64": """static inline int64_t mod_i64(int64_t a, int64_t b, int32_t *status) {
  if (b == 0) { *status = STATUS_DIV0; return 0; }
  if (a == INT64_MIN && b == -1) return 0;
  int64_t r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) r += b;
  return r;
}""",
        "floor_i64_const": """static inline int64_t floor_i64_const(int64_t a, int64_t b) {
  if (a == INT64_MIN && b == -1) return INT64_MIN;
  int64_t q = a / b, r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) --q;
  return q;
}""",
        "mod_i64_const": """static inline int64_t mod_i64_const(int64_t a, int64_t b) {
  if (a == INT64_MIN && b == -1) return 0;
  int64_t r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) r += b;
  return r;
}""",
        "udiv_u64": """static inline uint64_t udiv_u64(uint64_t a, uint64_t b, int32_t *status) {
  if (b == 0) { *status = STATUS_DIV0; return 0; }
  return a / b;
}""",
        "umod_u64": """static inline uint64_t umod_u64(uint64_t a, uint64_t b, int32_t *status) {
  if (b == 0) { *status = STATUS_DIV0; return 0; }
  return a % b;
}""",
        "udiv_u64_const": """static inline uint64_t udiv_u64_const(uint64_t a, uint64_t b) {
  return a / b;
}""",
        "umod_u64_const": """static inline uint64_t umod_u64_const(uint64_t a, uint64_t b) {
  return a % b;
}""",
        "f32_mod": """static inline float f32_mod(float a, float b) {
  float r = fmodf(a, b);
  if (r == 0.0f) return copysignf(0.0f, b);
  if (r != 0.0f && ((signbit(r) != 0) != (signbit(b) != 0))) r += b;
  return r;
}""",
        "f64_mod": """static inline double f64_mod(double a, double b) {
  double r = fmod(a, b);
  if (r == 0.0) return copysign(0.0, b);
  if (r != 0.0 && ((signbit(r) != 0) != (signbit(b) != 0))) r += b;
  return r;
}""",
        "f32_max": """static inline float f32_max(float a, float b) {
  if (isnan(a)) return a; if (isnan(b)) return b;
  if (a < b) return b; if (a > b) return a; return b;
}""",
        "f32_min": """static inline float f32_min(float a, float b) {
  if (isnan(a)) return a; if (isnan(b)) return b;
  if (a < b) return a; if (a > b) return b; return b;
}""",
        "f64_max": """static inline double f64_max(double a, double b) {
  if (isnan(a)) return a; if (isnan(b)) return b;
  if (a < b) return b; if (a > b) return a; return b;
}""",
        "f64_min": """static inline double f64_min(double a, double b) {
  if (isnan(a)) return a; if (isnan(b)) return b;
  if (a < b) return a; if (a > b) return b; return b;
}""",
    }
    for bits in (8, 16, 32, 64):
        signed, unsigned = f"int{bits}_t", f"uint{bits}_t"
        lower = f"x < -0x1p{bits - 1}" if bits == 64 else f"x <= -0x1p{bits - 1} - 1.0"
        helpers[f"float_to_i{bits}"] = f"""static inline {signed} float_to_i{bits}(double x, int32_t *status) {{
  if (!isfinite(x) || {lower} || x >= 0x1p{bits - 1}) {{ *status = STATUS_CAST; return 0; }}
  return ({signed})x;
}}"""
        helpers[f"float_to_u{bits}"] = f"""static inline {unsigned} float_to_u{bits}(double x, int32_t *status) {{
  if (!isfinite(x) || x < 0.0 || x >= 0x1p{bits}) {{ *status = STATUS_CAST; return 0; }}
  return ({unsigned})x;
}}"""
    return helpers


HELPER_SOURCES = _neutral_helper_sources()


class _Renderer:
    def __init__(self, kernel: LinearKernelIR) -> None:
        self.kernel = kernel
        self.writer = _CWriter()
        self.writer.indent = 1
        self.values: dict[int, str] = {}
        self.types: dict[int, np.dtype] = {}
        self.buffers: dict[int, np.dtype | None] = {}
        self.buffer_extents: dict[int, int] = {}
        self.loop_counter = 0
        self.accumulators: dict[int, tuple[str, ...]] = {}
        self.proofs = {proof.instruction_id: proof for proof in kernel.memory_proofs}
        self.parallel_facts = parallel_access_facts(kernel)
        self.parallelized = self.parallel_facts is not None
        self.offset_normalizations = {
            item.instruction_id: item for item in memory_offset_normalizations(kernel)
        }
        self.normalized_values = {
            value_id
            for item in self.offset_normalizations.values()
            for value_id in item.value_ids
        }
        self.normalized_by_value = {
            item.offset_value_id: item for item in self.offset_normalizations.values()
        }
        self.producers: dict[int, LinearInstr] = {}
        self.constants: dict[int, object] = {}
        self.constant_names: dict[tuple[str, bytes], str] = {}
        self.constant_declarations: list[str] = []
        self.status_uses = 0
        self.temp_counter = 0
        self.users: dict[int, list[LinearInstr]] = {}
        self.lazy_values: set[int] = set()
        self.guarded_selects: dict[int, tuple[tuple[int, bool], ...]] = {}
        self.guarded_loads: dict[int, tuple[tuple[int, bool], ...]] = {}
        self.guarded_asserts: dict[int, tuple[tuple[int, bool], ...]] = {}
        for instr in kernel.instructions:
            for operand in instr.operands:
                self.users.setdefault(operand, []).append(instr)
            if instr.result is not None:
                self.producers[instr.result.id] = instr
            if instr.op is LinearOp.CONST and instr.result is not None and isinstance(instr.attrs, ConstAttrs):
                self.constants[instr.result.id] = instr.attrs.value
        self.reduce_defs = {
            instr.accumulator: instr
            for instr in kernel.instructions
            if instr.op is LinearOp.REDUCE_INIT and instr.accumulator is not None
        }
        self.handlers = {
            LinearOp.LOOP_BEGIN: self._render_loop_begin,
            LinearOp.LOOP_END: self._render_loop_end,
            LinearOp.CONST: self._render_const,
            LinearOp.CAST: self._render_cast,
            LinearOp.ALU: self._render_alu,
            LinearOp.COMPARE: self._render_compare,
            LinearOp.SELECT: self._render_select,
            LinearOp.LOAD: self._render_load,
            LinearOp.STORE: self._render_store,
            LinearOp.ASSERT: self._render_assert,
            LinearOp.REDUCE_INIT: self._render_reduce_init,
            LinearOp.REDUCE_UPDATE: self._render_reduce_update,
            LinearOp.REDUCE_FINAL: self._render_reduce_final,
            LinearOp.ARG_REDUCE_INIT: self._render_arg_reduce_init,
            LinearOp.ARG_REDUCE_UPDATE: self._render_arg_reduce_update,
            LinearOp.ARG_REDUCE_FINAL: self._render_arg_reduce_final,
        }
        self.rejected = {
            LinearOp.PROGRAM_ID: "scalar ABI has no program-grid argument",
            LinearOp.IOTA: "lane-shaped values have no scalar representation",
            LinearOp.BROADCAST: "scalar backend has no lane value",
            LinearOp.REDUCE_AXIS: "lane-axis reduction has no scalar representation",
            LinearOp.ARG_REDUCE_AXIS: "lane-axis reduction has no scalar representation",
        }

    def _helper(self, name: str) -> None:
        self.writer.helper(name, HELPER_SOURCES[name])

    def line(self, text: str = "") -> None:
        self.writer.line(text)

    def _expr(self, value_id: int) -> str:
        normalization = self.normalized_by_value.get(value_id)
        if normalization is not None:
            return self._normalized_affine_expression(normalization)
        if value_id in self.lazy_values:
            return self._lazy_expression(value_id)
        return self.values[value_id]

    def _normalized_affine_expression(self, normalization: LinearOffsetNormalization) -> str:
        terms: list[str] = []
        if normalization.affine.constant:
            terms.append(_c_i64_literal(normalization.affine.constant))
        for value_id, coefficient in zip(
            normalization.loop_value_ids, normalization.affine.coefficients
        ):
            if not coefficient:
                continue
            variable = self._expr(value_id)
            if coefficient == 1:
                terms.append(variable)
            elif coefficient == -1:
                terms.append(f"(-({variable}))")
            else:
                terms.append(f"(({variable}) * ({_c_i64_literal(coefficient)}))")
        if not terms:
            return "INT64_C(0)"
        return terms[0] if len(terms) == 1 else "(" + " + ".join(terms) + ")"

    def _dtype(self, value_id: int) -> np.dtype:
        return self.types[value_id]

    def _materialize_expression(
        self, expression: str, dtype: np.dtype, status_before: int
    ) -> str:
        if self.status_uses == status_before:
            return expression
        name = f"tmp_{self.temp_counter}"
        self.temp_counter += 1
        self.line(f"{_ctype(dtype)} {name} = {expression};")
        self.line("if (status != 0) return status;")
        return name

    def _materialize(self, value_id: int) -> str:
        status_before = self.status_uses
        expression = self._expr(value_id)
        return self._materialize_expression(expression, self._dtype(value_id), status_before)

    @contextmanager
    def _guard_scope(self, guards: tuple[tuple[int, bool], ...]):
        if not guards:
            yield
            return
        condition, true_branch = guards[0]
        expression = self._materialize(condition)
        header = f"if ({expression})" if true_branch else f"if (!({expression}))"
        with self.writer.block(header), self._guard_scope(guards[1:]):
            yield

    def _register_buffer(self, buffer_id: int, dtype: np.dtype) -> None:
        previous = self.buffers.get(buffer_id)
        if previous is not None and previous != dtype:
            _cap(f"buffer {buffer_id}", "inconsistent access dtypes")
        self.buffers[buffer_id] = np.dtype(dtype)

    def _memory_proof(self, instr: LinearInstr, attrs: LoadAttrs | StoreAttrs) -> LinearMemoryProof:
        proof = self.proofs.get(instr.id)
        if proof is None:
            _cap(instr.op, "memory access has no conservative producer bounds proof")
        assert proof is not None
        if proof.buffer_id != attrs.buffer_id or proof.bounds is not attrs.bounds:
            _cap(instr.op, "memory access proof does not match buffer or bounds policy")
        if proof.extent > _I64_MAX:
            _cap(instr.op, "buffer element extent does not fit the scalar pointer ABI")
        previous_extent = self.buffer_extents.get(proof.buffer_id)
        if previous_extent is not None and previous_extent != proof.extent:
            _cap(instr.op, "buffer has inconsistent producer extents")
        self.buffer_extents[proof.buffer_id] = proof.extent
        if attrs.bounds.name == "ERROR" and proof.kind not in {
            MemoryProofKind.ERROR_ASSERT,
            MemoryProofKind.SCHEDULE_BOUNDS,
        }:
            _cap(instr.op, "ERROR access proof is not an assert or schedule proof")
        if attrs.bounds.name == "CLAMP" and proof.kind is not MemoryProofKind.CLAMP_OFFSET:
            _cap(instr.op, "CLAMP access lacks a producer-clamped offset proof")
        if attrs.bounds.name == "IGNORE" and (
            proof.kind is not MemoryProofKind.IGNORE_MASK or not attrs.has_mask
        ):
            _cap(instr.op, "IGNORE access lacks a producer mask proof")
        return proof

    def _memory_offset(self, instr: LinearInstr, value_id: int) -> tuple[str, np.dtype]:
        dtype = self._validate_memory_offset(instr, value_id)
        name = f"offset_{instr.id}"
        ctype = "uint64_t" if dtype.kind == "u" else "int64_t"
        expression = self._materialize(value_id)
        # Exact-width values already have the pointer-offset type.  Narrower
        # values still need an explicit widening conversion so signedness and
        # C integer promotions cannot change the offset's meaning.
        casted = expression if self._dtype(value_id).itemsize == 8 else f"({ctype})({expression})"
        self.line(f"{ctype} {name} = {casted};")
        return name, dtype

    def _validate_memory_offset(self, instr: LinearInstr, value_id: int) -> np.dtype:
        dtype = self._dtype(value_id)
        if dtype.kind not in {"i", "u"}:
            _cap(instr.op, "memory offset must be an integer scalar")
        return dtype

    def _parallel_memory(self, instr: LinearInstr) -> bool:
        return self.parallelized and self.parallel_facts is not None and instr.id in self.parallel_facts.memory_instruction_ids

    @staticmethod
    def _memory_valid(offset: str, dtype: np.dtype, extent: str) -> str:
        if dtype.kind == "u":
            return f"({offset} < {extent})"
        return f"({offset} >= INT64_C(0) && {offset} < {extent})"

    def _check_select_dependencies(self) -> None:
        """Reject trapping work which linear SSA would otherwise evaluate eagerly."""
        # A value can be harmless under one branch predicate and trapping under
        # another.  Do not collapse those cases into one value-only visit.
        visited: set[tuple[int, tuple[tuple[int, bool], ...]]] = set()
        contexts: dict[int, set[tuple[tuple[int, bool], ...]]] = {}
        trapping_values: dict[int, str] = {}
        non_lazy_values: set[int] = set()
        trapping_loads: dict[int, tuple[LinearInstr, tuple[tuple[int, bool], ...], str]] = {}

        def conjunction_leaves(value_id: int) -> set[int]:
            instr = self.producers.get(value_id)
            if (
                instr is not None
                and instr.op is LinearOp.ALU
                and isinstance(instr.attrs, ALUAttrs)
                and instr.attrs.op is ALUOp.MINIMUM
                and instr.result is not None
                and instr.result.type.dtype.kind == "b"
            ):
                leaves: set[int] = set()
                for operand in instr.operands:
                    leaves.update(conjunction_leaves(operand))
                return leaves
            return {value_id}

        def is_generated_negation(value_id: int, condition_id: int) -> bool:
            instr = self.producers.get(value_id)
            if (
                instr is None
                or instr.op is not LinearOp.COMPARE
                or not isinstance(instr.attrs, CompareAttrs)
                or instr.attrs.op is not CompareOp.EQ
                or len(instr.operands) != 2
                or instr.operands[0] != condition_id
            ):
                return False
            false_value = self.constants.get(instr.operands[1])
            return false_value is False

        def mask_implies(mask_id: int, guards: tuple[tuple[int, bool], ...]) -> bool:
            mask_leaves = conjunction_leaves(mask_id)
            for condition_id, true_branch in guards:
                if true_branch:
                    if mask_id == condition_id:
                        continue
                    required = conjunction_leaves(condition_id)
                    if not required.issubset(mask_leaves):
                        return False
                elif not is_generated_negation(mask_id, condition_id) and not any(
                    is_generated_negation(leaf, condition_id) for leaf in mask_leaves
                ):
                    return False
            return True

        def is_active_guard_value(value_id: int, guards: tuple[tuple[int, bool], ...]) -> bool:
            return any(
                value_id == condition_id if true_branch else is_generated_negation(value_id, condition_id)
                for condition_id, true_branch in guards
            )

        def walk(value_id: int, guards: tuple[tuple[int, bool], ...]) -> None:
            key = (value_id, guards)
            if key in visited:
                return
            visited.add(key)
            if guards:
                contexts.setdefault(value_id, set()).add(guards)
            # The branch predicate itself is evaluated eagerly as the SELECT
            # condition.  It must not become an inactive dependency merely
            # because a masked load reuses that exact SSA value.
            if is_active_guard_value(value_id, guards):
                return
            instr = self.producers.get(value_id)
            if instr is None:
                return
            if guards and instr.op is LinearOp.ALU and isinstance(instr.attrs, ALUAttrs):
                dtype = instr.result.type.dtype if instr.result is not None else np.dtype(np.int64)
                if instr.attrs.op in {ALUOp.DIV, ALUOp.MOD} and dtype.kind in {"i", "u"}:
                    divisor = self.constants.get(instr.operands[1]) if len(instr.operands) > 1 else None
                    if divisor is None or int(cast(Any, divisor)) == 0:
                        trapping_values[value_id] = "inactive branch depends on dynamic integer DIV/MOD"
                        if divisor is not None:
                            non_lazy_values.add(value_id)
            if guards and instr.op is LinearOp.CAST and instr.result is not None and instr.operands:
                source = self.producers.get(instr.operands[0])
                source_dtype = source.result.type.dtype if source and source.result else None
                if source_dtype is not None and source_dtype.kind == "f" and instr.result.type.dtype.kind in {"i", "u"}:
                    trapping_values[value_id] = "inactive branch depends on a checked floating-to-integer CAST"
            if guards and instr.op is LinearOp.LOAD and isinstance(instr.attrs, LoadAttrs):
                self._memory_proof(instr, instr.attrs)
                mask_id = tuple(instr.operands)[1] if instr.attrs.has_mask else None
                mask_guarded = (
                    instr.attrs.has_mask and mask_id is not None and mask_implies(mask_id, guards)
                )
                if not mask_guarded:
                    reason = (
                        "inactive branch depends on an unpredicated LOAD"
                        if not instr.attrs.has_mask
                        else "inactive branch depends on an ERROR/CLAMP masked LOAD"
                    )
                    trapping_loads[instr.id] = (instr, guards, reason)

            if instr.op is LinearOp.SELECT and len(instr.operands) == 3:
                condition, true_value, false_value = instr.operands
                # SELECT conditions are evaluated eagerly.  Only branch values
                # receive the corresponding predicate context.
                walk(condition, guards)
                walk(true_value, guards + ((condition, True),))
                walk(false_value, guards + ((condition, False),))
                return
            for operand in instr.operands:
                walk(operand, guards)

        select_instructions = [
            instr
            for instr in self.kernel.instructions
            if instr.op is LinearOp.SELECT and len(instr.operands) == 3
        ]
        nested_selects: set[int] = set()

        def mark_nested_selects(value_id: int, seen: set[int]) -> None:
            if value_id in seen:
                return
            seen.add(value_id)
            instr = self.producers.get(value_id)
            if instr is None:
                return
            if instr.op is LinearOp.SELECT:
                nested_selects.add(instr.id)
            for operand in instr.operands:
                mark_nested_selects(operand, seen)

        for instr in select_instructions:
            for operand in instr.operands:
                mark_nested_selects(operand, set())

        for instr in select_instructions:
            if instr.id in nested_selects:
                continue
            condition, true_value, false_value = instr.operands
            walk(condition, ())
            walk(true_value, ((condition, True),))
            walk(false_value, ((condition, False),))

        for value_id, reason in trapping_values.items():
            value_contexts = contexts.get(value_id, set())
            if value_id in non_lazy_values or len(self.users.get(value_id, ())) != 1 or len(value_contexts) != 1:
                _cap(LinearOp.SELECT, reason)
            self.lazy_values.add(value_id)

            current = value_id
            while True:
                users = self.users.get(current, ())
                if len(users) != 1:
                    break
                user = users[0]
                result = user.result
                if result is None or user.op not in {
                    LinearOp.ALU,
                    LinearOp.CAST,
                    LinearOp.COMPARE,
                }:
                    if result is not None and user.op is LinearOp.SELECT:
                        result_contexts = contexts.get(result.id, set())
                        if len(result_contexts) == 1:
                            if len(self.users.get(result.id, ())) != 1:
                                _cap(
                                    LinearOp.SELECT,
                                    "shared SELECT result in a guarded trapping dependency",
                                )
                            self.guarded_selects[result.id] = next(iter(result_contexts))
                    break
                result_contexts = contexts.get(result.id, set())
                if len(self.users.get(result.id, ())) != 1 or len(result_contexts) != 1:
                    _cap(
                        LinearOp.SELECT,
                        "shared intermediate in a lazy trapping dependency",
                    )
                self.lazy_values.add(result.id)
                current = result.id

        for instr, guards, reason in trapping_loads.values():
            assert instr.result is not None
            value_contexts = contexts.get(instr.result.id, set())
            if len(self.users.get(instr.result.id, ())) != 1 or len(value_contexts) != 1:
                _cap(LinearOp.SELECT, reason)
            self.guarded_loads[instr.id] = guards
            proof = self.proofs[instr.id]
            if proof.guard_instruction_id is not None:
                self.guarded_asserts[proof.guard_instruction_id] = guards

    def _lazy_expression(self, value_id: int) -> str:
        instr = self.producers[value_id]
        if instr.op is LinearOp.ALU:
            assert isinstance(instr.attrs, ALUAttrs) and instr.result is not None
            self._alu_divisor_id = instr.operands[1] if instr.attrs.op in {ALUOp.DIV, ALUOp.MOD} else None
            try:
                return self._alu_expr(
                    instr.attrs.op,
                    instr.result.type.dtype,
                    tuple(self._expr(operand) for operand in instr.operands),
                )
            finally:
                self._alu_divisor_id = None
        if instr.op is LinearOp.CAST:
            assert isinstance(instr.attrs, CastAttrs) and instr.result is not None
            source = self._dtype(instr.operands[0])
            return self._cast_expr(self._expr(instr.operands[0]), source, instr.attrs.dtype)
        if instr.op is LinearOp.COMPARE:
            assert isinstance(instr.attrs, CompareAttrs)
            left, right = (self._expr(operand) for operand in instr.operands)
            symbol = {CompareOp.EQ: "==", CompareOp.LT: "<", CompareOp.LE: "<=", CompareOp.GT: ">", CompareOp.GE: ">="}[instr.attrs.op]
            return f"((uint8_t)({left} {symbol} {right}))"
        if instr.op is LinearOp.SELECT:
            condition, yes, no = (self._expr(operand) for operand in instr.operands)
            return f"(({condition}) ? ({yes}) : ({no}))"
        return self.values[value_id]

    def _cast_expr(self, expression: str, source: np.dtype, destination: np.dtype) -> str:
        source, destination = np.dtype(source), np.dtype(destination)
        if source == destination:
            return expression
        if destination.kind == "b":
            return f"((uint8_t)(({expression}) != 0))"
        if source.kind == "f" and destination.kind == "i":
            bits = destination.itemsize * 8
            self._status_helper(f"float_to_i{bits}")
            self._helper(f"float_to_i{bits}")
            argument = expression if np.dtype(source) == F64 else f"(double)({expression})"
            return f"float_to_i{bits}({argument}, &status)"
        if source.kind == "f" and destination.kind == "u":
            bits = destination.itemsize * 8
            self._status_helper(f"float_to_u{bits}")
            self._helper(f"float_to_u{bits}")
            argument = expression if np.dtype(source) == F64 else f"(double)({expression})"
            return f"float_to_u{bits}({argument}, &status)"
        return f"(({_ctype(destination)})({expression}))"

    def _status_helper(self, name: str) -> None:
        if self.parallelized:
            _cap(name, "parallel kernels cannot use mutable status")
        self.status_uses += 1

    @staticmethod
    def _integer_result_cast(dtype: np.dtype) -> str:
        """Return the cast needed after C integer promotion.

        Integer arithmetic at four bytes or less must be narrowed back to its
        IR width (and retain the IR's wrapping boundary).  Exact-width
        64-bit results already have the helper/expression type.
        """
        dtype = np.dtype(dtype)
        if dtype.itemsize <= 4:
            return _ctype(dtype)
        return ""

    def _alu_expr(self, op: ALUOp, dtype: np.dtype, args: tuple[str, ...]) -> str:
        dtype = np.dtype(dtype)
        ctype = _ctype(dtype)
        if dtype.kind in {"i", "u"}:
            if op in {ALUOp.ADD, ALUOp.SUB, ALUOp.MUL, ALUOp.NEG, ALUOp.DIV, ALUOp.MOD}:
                if op in {ALUOp.DIV, ALUOp.MOD}:
                    divisor_id = self._current_divisor_id
                    divisor = self.constants.get(divisor_id) if divisor_id is not None else None
                    constant_divisor = divisor is not None and int(cast(Any, divisor)) != 0
                    if dtype.kind == "i":
                        name = (
                            ("floor_i64_const" if op is ALUOp.DIV else "mod_i64_const")
                            if constant_divisor
                            else ("floor_i64" if op is ALUOp.DIV else "mod_i64")
                        )
                        if not constant_divisor:
                            self._status_helper(name)
                        self._helper(name)
                        result_cast = self._integer_result_cast(dtype)
                        left = args[0] if dtype.itemsize == 8 else f"(int64_t)({args[0]})"
                        right = args[1] if dtype.itemsize == 8 else f"(int64_t)({args[1]})"
                        suffix = "" if constant_divisor else ", &status"
                        expression = f"{name}({left}, {right}{suffix})"
                        return f"(({result_cast}){expression})" if result_cast else expression
                    name = (
                        ("udiv_u64_const" if op is ALUOp.DIV else "umod_u64_const")
                        if constant_divisor
                        else ("udiv_u64" if op is ALUOp.DIV else "umod_u64")
                    )
                    if not constant_divisor:
                        self._status_helper(name)
                    self._helper(name)
                    result_cast = self._integer_result_cast(dtype)
                    left = args[0] if dtype.itemsize == 8 else f"(uint64_t)({args[0]})"
                    right = args[1] if dtype.itemsize == 8 else f"(uint64_t)({args[1]})"
                    suffix = "" if constant_divisor else ", &status"
                    expression = f"{name}({left}, {right}{suffix})"
                    return f"(({result_cast}){expression})" if result_cast else expression
                if op is ALUOp.NEG:
                    expression = f"-({args[0]})"
                    return f"(({ctype})({expression}))" if self._integer_result_cast(dtype) else expression
                symbol = _BINARY_SYMBOLS[op]
                expression = f"(({args[0]}) {symbol} ({args[1]}))"
                return f"(({ctype}){expression})" if self._integer_result_cast(dtype) else expression
            if op is ALUOp.MAXIMUM:
                return f"(({args[0]} < {args[1]}) ? {args[1]} : {args[0]})"
            if op is ALUOp.MINIMUM:
                return f"(({args[0]} < {args[1]}) ? {args[0]} : {args[1]})"
        if dtype.kind == "b":
            symbol = {ALUOp.MAXIMUM: "||", ALUOp.MINIMUM: "&&"}.get(op)
            if symbol:
                return f"((uint8_t)(({args[0]}) {symbol} ({args[1]})))"
        if dtype.kind == "f":
            widened = dtype == F16
            math_width = 4 if widened or dtype == F32 else 8
            values = tuple(f"((float){arg})" for arg in args) if widened else args
            helper = _FLOAT_HELPERS[math_width].get(op)
            if helper:
                self._helper(helper)
                expression = f"{helper}({values[0]}, {values[1]})"
                return f"((_Float16){expression})" if widened else expression
            if op is ALUOp.RSQRT:
                function = "sqrtf" if math_width == 4 else "sqrt"
                expression = f"(1.0{'f' if math_width == 4 else ''} / {function}({values[0]}))"
            else:
                function = _FLOAT_FUNCTIONS[math_width].get(op)
                symbol = _BINARY_SYMBOLS.get(op)
                expression = f"{function}({values[0]})" if function else (
                    f"({values[0]} {symbol} {values[1]})" if symbol else f"(-({values[0]}))"
                )
            return f"((_Float16){expression})" if widened else expression
        _cap(op, f"dtype {dtype.name} is not scalar-renderable")
        raise AssertionError

    @property
    def _current_divisor_id(self) -> int | None:
        """The divisor of the ALU currently being lowered, when available."""
        return getattr(self, "_alu_divisor_id", None)

    def _load_expr(self, buffer_id: int, dtype: np.dtype, offset: str) -> str:
        name = self._buffer_name(buffer_id, input_buffer=True)
        if dtype.kind == "b":
            return f"((uint8_t)({name}[{offset}] != 0))"
        return f"{name}[{offset}]"

    def _store_statement(self, buffer_id: int, dtype: np.dtype, offset: str, value: str) -> str:
        name = self._buffer_name(buffer_id, input_buffer=False)
        if dtype.kind == "b":
            return f"{name}[{offset}] = (uint8_t)(({value}) != 0);"
        return f"{name}[{offset}] = {value};"

    def _buffer_name(self, buffer_id: int, *, input_buffer: bool) -> str:
        role = "in" if input_buffer else "out"
        return f"{role}_{buffer_id}"

    def _value_declaration(self, result: Result, expression: str, *, check_status: bool = False) -> None:
        dtype = np.dtype(result.type.dtype)
        ctype = _scalar_type(result.type, "SSA")
        self.types[result.id] = dtype
        self.values[result.id] = f"v_{result.id}"
        self.line(f"{ctype} v_{result.id} = {expression};")
        if check_status:
            self.line("if (status != 0) return status;")

    def render_instruction(self, instr: LinearInstr) -> None:
        op = instr.op
        if instr.result is not None:
            _scalar_type(instr.result.type, op)
            if instr.result.id in self.normalized_values:
                self.types[instr.result.id] = np.dtype(instr.result.type.dtype)
                return
            if instr.result.id in self.lazy_values:
                self.types[instr.result.id] = np.dtype(instr.result.type.dtype)
                return
        handler = self.handlers.get(op)
        if handler is not None:
            handler(instr)
            return
        if op in self.rejected:
            _cap(op, self.rejected[op])
        _cap(op, "renderer dispatch is incomplete")

    def _render_loop_begin(self, instr: LinearInstr) -> None:
        attrs = instr.attrs
        assert isinstance(attrs, LoopBeginAttrs) and instr.result is not None
        if not all(-(2**63) <= value < 2**63 for value in (attrs.start, attrs.stop, attrs.step)):
            _cap(instr.op, "loop bounds must fit the scalar C control type")
        dtype = np.dtype(instr.result.type.dtype)
        info = np.iinfo(dtype)
        low = attrs.start if attrs.step > 0 else attrs.stop + 1
        high = attrs.stop - 1 if attrs.step > 0 else attrs.start
        if low < info.min or high > info.max:
            _cap(instr.op, f"loop induction range does not fit {dtype.name}")
        control = f"loop_{self.loop_counter}"
        self.loop_counter += 1
        start, stop, step = map(_c_i64_literal, (attrs.start, attrs.stop, attrs.step))
        condition = f"{control} < {stop}" if attrs.step > 0 else f"{control} > {stop}"
        parallel = self.parallelized and attrs.parallel_candidate
        if attrs.step == 1:
            update = f"{control}++"
        elif attrs.step > 0:
            update = f"({control} > INT64_MAX - {step} ? {stop} : {control} + {step})"
        else:
            update = f"({control} < INT64_MIN - {step} ? {stop} : {control} + {step})"
        if parallel:
            self.line("#pragma omp parallel for")
        header = f"for (int64_t {control} = {start}; {condition}; {update if attrs.step == 1 else f'{control} = {update}'})"
        self.line(f"{header} {{")
        self.writer.indent += 1
        self.types[instr.result.id] = dtype
        self.values[instr.result.id] = (
            control if dtype == np.dtype("int64") else f"(({_ctype(dtype)}){control})"
        )

    def _render_loop_end(self, instr: LinearInstr) -> None:
        del instr
        self.writer.indent -= 1
        self.line("}")

    def _render_const(self, instr: LinearInstr) -> None:
        attrs = instr.attrs
        assert isinstance(attrs, ConstAttrs) and instr.result is not None
        dtype = np.dtype(instr.result.type.dtype)
        key = (dtype.str, np.asarray(attrs.value, dtype=dtype)[()].tobytes())
        name = self.constant_names.get(key)
        if name is None:
            name = f"c_{instr.result.id}"
            self.constant_names[key] = name
            self.constant_declarations.append(
                f"{_scalar_type(instr.result.type, 'CONST')} {name} = {_literal(attrs.value, dtype)};"
            )
        self.types[instr.result.id] = dtype
        self.values[instr.result.id] = name

    def _render_cast(self, instr: LinearInstr) -> None:
        attrs = instr.attrs
        assert isinstance(attrs, CastAttrs) and instr.result is not None
        status_before = self.status_uses
        self._value_declaration(
            instr.result,
            self._cast_expr(self._expr(instr.operands[0]), self._dtype(instr.operands[0]), attrs.dtype),
            check_status=self.status_uses != status_before,
        )

    def _render_alu(self, instr: LinearInstr) -> None:
        attrs = instr.attrs
        assert isinstance(attrs, ALUAttrs) and instr.result is not None
        status_before = self.status_uses
        self._alu_divisor_id = instr.operands[1] if attrs.op in {ALUOp.DIV, ALUOp.MOD} and len(instr.operands) > 1 else None
        try:
            self._value_declaration(
                instr.result,
                self._alu_expr(attrs.op, instr.result.type.dtype, tuple(self._expr(item) for item in instr.operands)),
                check_status=self.status_uses != status_before,
            )
        finally:
            self._alu_divisor_id = None

    def _render_compare(self, instr: LinearInstr) -> None:
        attrs = instr.attrs
        assert isinstance(attrs, CompareAttrs) and instr.result is not None
        status_before = self.status_uses
        left, right = (self._expr(item) for item in instr.operands)
        symbol = {CompareOp.EQ: "==", CompareOp.LT: "<", CompareOp.LE: "<=", CompareOp.GT: ">", CompareOp.GE: ">="}[attrs.op]
        self._value_declaration(
            instr.result,
            f"((uint8_t)({left} {symbol} {right}))",
            check_status=self.status_uses != status_before,
        )

    def _render_select(self, instr: LinearInstr) -> None:
        assert isinstance(instr.attrs, NoAttrs) and instr.result is not None
        guards = self.guarded_selects.get(instr.result.id)
        if guards is not None:
            dtype = np.dtype(instr.result.type.dtype)
            self.types[instr.result.id] = dtype
            self.values[instr.result.id] = f"v_{instr.result.id}"
            self.line(f"{_ctype(dtype)} v_{instr.result.id} = {_literal(False if dtype.kind == 'b' else 0, dtype)};")
            with self._guard_scope(guards):
                status_before = self.status_uses
                condition = self._materialize(instr.operands[0])
                yes, no = (self._expr(item) for item in instr.operands[1:])
                self.line(f"v_{instr.result.id} = (({condition}) ? ({yes}) : ({no}));")
                if self.status_uses != status_before:
                    self.line("if (status != 0) return status;")
            return
        condition = self._materialize(instr.operands[0])
        status_before = self.status_uses
        yes, no = (self._expr(item) for item in instr.operands[1:])
        self._value_declaration(
            instr.result,
            f"(({condition}) ? ({yes}) : ({no}))",
            check_status=self.status_uses != status_before,
        )

    def _emit_memory_bounds(
        self,
        instr: LinearInstr,
        attrs: LoadAttrs | StoreAttrs,
        proof: LinearMemoryProof,
        offset: str,
        offset_dtype: np.dtype,
        emit: Callable[[], None],
        *,
        skip_parallel_error: bool,
    ) -> None:
        extent = _c_i64_literal(proof.extent)
        if proof.extent == 0 and attrs.bounds in {BoundsPolicy.ERROR, BoundsPolicy.CLAMP}:
            self.line("return STATUS_BOUNDS;")
            return
        valid = self._memory_valid(offset, offset_dtype, extent)
        if attrs.bounds is BoundsPolicy.ERROR:
            if not (skip_parallel_error and self._parallel_memory(instr)):
                self.line(f"if (!{valid}) return STATUS_BOUNDS;")
            emit()
        elif attrs.bounds is BoundsPolicy.CLAMP:
            if offset_dtype.kind == "u":
                self.line(f"if ({offset} >= {extent}) {offset} = {extent} - INT64_C(1);")
            else:
                self.line(f"if ({offset} < INT64_C(0)) {offset} = INT64_C(0);")
                self.line(f"if ({offset} >= {extent}) {offset} = {extent} - INT64_C(1);")
            emit()
        elif attrs.bounds is BoundsPolicy.IGNORE:
            with self.writer.block(f"if ({valid})"):
                emit()
        else:
            _cap(instr.op, "unsupported memory bounds policy")

    def _memory_access(
        self,
        instr: LinearInstr,
        attrs: LoadAttrs | StoreAttrs,
        *,
        load: bool,
        guard: tuple[tuple[int, bool], ...] | None = None,
    ) -> None:
        result = instr.result
        if load:
            assert result is not None
        proof = self._memory_proof(instr, attrs)
        dtype = np.dtype(result.type.dtype) if load and result is not None else self._dtype(instr.operands[1])
        self._register_buffer(attrs.buffer_id, dtype)
        self._validate_memory_offset(instr, instr.operands[0])
        # A schedule proof establishes a non-empty, valid offset.  Keep this
        # common case as a direct C access; every other policy still goes
        # through the conservative offset/check scaffolding below.
        defer_other = load and attrs.has_mask and (
            guard is not None or instr.operands[2] in self.lazy_values
        )
        mask_id = instr.operands[1] if load and attrs.has_mask else instr.operands[2] if attrs.has_mask else None
        defer_offset = (
            guard is not None
            or instr.operands[0] in self.lazy_values
            or (mask_id is not None and mask_id in self.lazy_values)
        )
        if load and (guard is not None or defer_other):
            assert result is not None
            self.types[result.id] = dtype
            self.values[result.id] = f"v_{result.id}"
            self.line(f"{_ctype(dtype)} v_{result.id} = {_literal(False if dtype.kind == 'b' else 0, dtype)};")
        with self._guard_scope(guard or ()):
            if load and guard is None and not defer_other:
                assert result is not None
                initial = (
                    self._expr(instr.operands[2])
                    if attrs.has_mask
                    else _literal(False if dtype.kind == "b" else 0, dtype)
                )
                if not (
                    proof.kind is MemoryProofKind.SCHEDULE_BOUNDS
                    and attrs.bounds is BoundsPolicy.ERROR
                    and not attrs.has_mask
                    and proof.extent > 0
                ):
                    self.types[result.id] = dtype
                    self.values[result.id] = f"v_{result.id}"
                    self.line(f"{_ctype(dtype)} v_{result.id} = {initial};")
            if (
                proof.kind is MemoryProofKind.SCHEDULE_BOUNDS
                and attrs.bounds is BoundsPolicy.ERROR
                and not attrs.has_mask
                and proof.extent > 0
            ):
                offset_expression = self._materialize(instr.operands[0])
                if load:
                    assert result is not None
                    self.types[result.id] = dtype
                    self.values[result.id] = f"v_{result.id}"
                    if guard is None:
                        self.line(f"{_ctype(dtype)} v_{result.id} = {self._load_expr(attrs.buffer_id, dtype, offset_expression)};")
                    else:
                        self.line(f"v_{result.id} = {self._load_expr(attrs.buffer_id, dtype, offset_expression)};")
                else:
                    value = self._materialize(instr.operands[1])
                    self.line(self._store_statement(attrs.buffer_id, dtype, offset_expression, value))
                return
            self.line(f"/* {'LOAD' if load else 'STORE'} bounds={attrs.bounds.name}: flat offset/predicate are authoritative IR values */")

            def emit() -> None:
                if load:
                    self.line(f"v_{result.id} = {self._load_expr(attrs.buffer_id, dtype, offset)};")  # type: ignore[union-attr]
                else:
                    value = self._materialize(instr.operands[1])
                    self.line(self._store_statement(attrs.buffer_id, dtype, offset, value))

            offset: str
            access_offset_dtype: np.dtype

            def emit_access() -> None:
                nonlocal offset, access_offset_dtype
                if defer_offset:
                    offset, access_offset_dtype = self._memory_offset(instr, instr.operands[0])
                self._emit_memory_bounds(
                    instr,
                    attrs,
                    proof,
                    offset,
                    access_offset_dtype,
                    emit,
                    skip_parallel_error=not load or not attrs.has_mask,
                )

            if not defer_offset:
                offset, access_offset_dtype = self._memory_offset(instr, instr.operands[0])
            if attrs.has_mask:
                mask = self._materialize(instr.operands[1] if load else instr.operands[2])
                with self.writer.block(f"if ({mask})"):
                    emit_access()
                if defer_other:
                    assert load and result is not None
                    with self.writer.block("else"):
                        other = self._materialize(instr.operands[2])
                        self.line(f"v_{result.id} = {other};")
            else:
                emit_access()

    def _render_load(self, instr: LinearInstr) -> None:
        attrs = instr.attrs
        assert isinstance(attrs, LoadAttrs) and instr.result is not None
        guards = self.guarded_loads.get(instr.id)
        self._memory_access(instr, attrs, load=True, guard=guards)

    def _render_store(self, instr: LinearInstr) -> None:
        attrs = instr.attrs
        assert isinstance(attrs, StoreAttrs)
        self._memory_access(instr, attrs, load=False)

    def _render_assert(self, instr: LinearInstr) -> None:
        guards = self.guarded_asserts.get(instr.id)
        with self._guard_scope(guards or ()):
            condition = self._materialize(instr.operands[0])
            self.line(f"if (!({condition})) return STATUS_ASSERT;")

    def _render_reduce_init(self, instr: LinearInstr) -> None:
        attrs = instr.attrs
        assert isinstance(attrs, ReduceInitAttrs) and instr.accumulator is not None
        if attrs.value_type.shape:
            _cap(instr.op, "lane-shaped accumulator has no scalar C representation")
        dtype = reduction_accumulator_dtype(attrs.value_type.dtype)
        _check_dtype(dtype, instr.op.name)
        name = f"acc_{instr.accumulator}"
        self.accumulators[instr.accumulator] = (name,)
        self.line(f"{_ctype(dtype)} {name} = {_literal(attrs.identity, dtype)};")

    def _render_reduce_update(self, instr: LinearInstr) -> None:
        assert instr.accumulator is not None
        name = self.accumulators[instr.accumulator][0]
        source = self._dtype(instr.operands[0])
        init = self.reduce_defs[instr.accumulator]
        assert isinstance(init.attrs, ReduceInitAttrs)
        accumulator_dtype = reduction_accumulator_dtype(source)
        candidate_before = self.status_uses
        candidate_expression = self._cast_expr(self._expr(instr.operands[0]), source, accumulator_dtype)
        candidate = self._materialize_expression(candidate_expression, accumulator_dtype, candidate_before)
        status_before = self.status_uses
        op = ALUOp.ADD if init.attrs.op is ReduceOp.SUM else ALUOp.MAXIMUM
        self.line(f"{name} = {self._alu_expr(op, accumulator_dtype, (name, candidate))};")
        if self.status_uses != status_before:
            self.line("if (status != 0) return status;")

    def _render_reduce_final(self, instr: LinearInstr) -> None:
        assert instr.accumulator is not None and instr.result is not None
        status_before = self.status_uses
        name = self.accumulators[instr.accumulator][0]
        init = self.reduce_defs[instr.accumulator]
        assert isinstance(init.attrs, ReduceInitAttrs)
        accumulator_dtype = reduction_accumulator_dtype(init.attrs.value_type.dtype)
        if accumulator_dtype == np.dtype(instr.result.type.dtype):
            self.types[instr.result.id] = np.dtype(instr.result.type.dtype)
            self.values[instr.result.id] = name
            return
        self._value_declaration(
            instr.result,
            self._cast_expr(name, accumulator_dtype, instr.result.type.dtype),
            check_status=self.status_uses != status_before,
        )

    def _render_arg_reduce_init(self, instr: LinearInstr) -> None:
        attrs = instr.attrs
        assert isinstance(attrs, ArgReduceInitAttrs) and instr.accumulator is not None
        if attrs.value_type.shape or attrs.index_type.shape:
            _cap(instr.op, "lane-shaped accumulator has no scalar C representation")
        dtype = reduction_accumulator_dtype(attrs.value_type.dtype)
        _check_dtype(dtype, instr.op.name)
        value_name, index_name = f"arg_{instr.accumulator}_value", f"arg_{instr.accumulator}_index"
        self.accumulators[instr.accumulator] = (value_name, index_name)
        self.line(f"{_ctype(dtype)} {value_name} = {_literal(attrs.value_identity, dtype)};")
        self.line(f"{_ctype(attrs.index_type.dtype)} {index_name} = {_literal(attrs.index_identity, attrs.index_type.dtype)};")

    def _render_arg_reduce_update(self, instr: LinearInstr) -> None:
        assert instr.accumulator is not None
        value_name, index_name = self.accumulators[instr.accumulator]
        source = self._dtype(instr.operands[0])
        dtype = reduction_accumulator_dtype(source)
        candidate_before = self.status_uses
        candidate_expression = self._cast_expr(self._expr(instr.operands[0]), source, dtype)
        candidate = self._materialize_expression(candidate_expression, dtype, candidate_before)
        with self.writer.block(f"if ({candidate} > {value_name})"):
            index = self._materialize(instr.operands[1])
            self.line(f"{index_name} = {index};")
            self.line(f"{value_name} = {candidate};")

    def _render_arg_reduce_final(self, instr: LinearInstr) -> None:
        assert instr.accumulator is not None and instr.result is not None
        self._value_declaration(instr.result, self.accumulators[instr.accumulator][1])

    def source(self, symbol: str) -> str:
        writer = _CWriter()
        writer.preamble_line(
            "/* c-scalar-v1; source_identity=__SOURCE_ID__ */"
        )
        # Keep the common scalar kernel small.  stdint.h is part of the ABI
        # (and supplies the exact-width limit/literal macros); the other
        # headers are selected from actually emitted constructs.
        writer.include("stdint.h")
        fragments = "\n".join(
            (
                *self.writer.helpers.values(),
                *self.writer.lines,
                *self.constant_declarations,
            )
        )
        if any(
            token in fragments
            for token in (
                "NAN", "INFINITY", "copysign", "expf(", "exp(", "fmod",
                "isfinite", "isnan", "logf(", "log(", "signbit", "sinf(",
                "sin(", "sqrtf(", "sqrt(", "cosf(", "cos(",
            )
        ):
            writer.include("math.h")
        if self.parallelized:
            writer.include("omp.h")
        status_values = {
            "STATUS_OK": C_STATUS_OK,
            "STATUS_ASSERT": C_STATUS_ASSERT,
            "STATUS_DIV0": C_STATUS_DIVIDE_BY_ZERO,
            "STATUS_CAST": C_STATUS_CAST,
            "STATUS_BOUNDS": C_STATUS_BOUNDS,
        }
        status_fragments = fragments
        for name, value in status_values.items():
            if name != "STATUS_OK" and name in status_fragments:
                writer.declaration(f"#define {name} {value}")
        for name, source in self.writer.helpers.items():
            writer.helper(name, source)
        writer.line(f"int32_t {symbol}(void *const buffers[]) {{")
        writer.indent = 1
        if self.status_uses:
            writer.line("int32_t status = 0;")
        for buffer_ids, input_buffer, index_offset in (
            (self.kernel.input_buffer_ids, True, 0),
            (self.kernel.output_buffer_ids, False, len(self.kernel.input_buffer_ids)),
        ):
            for index, buffer_id in enumerate(buffer_ids):
                dtype = self.buffers.get(buffer_id)
                if dtype is None:
                    continue
                storage = "_Float16" if dtype == F16 else _ctype(dtype)
                qualifier = "const " if input_buffer else ""
                restrict = "restrict " if self.parallelized else ""
                name = self._buffer_name(buffer_id, input_buffer=input_buffer)
                writer.line(
                    f"{qualifier}{storage} *{restrict}{name} = ({qualifier}{storage} *)buffers[{index_offset + index}];"
                )
        writer.extend(self.constant_declarations)
        writer.extend(self.writer.lines)
        writer.line("return status;" if self.status_uses else "return 0;")
        writer.line("}")
        return writer.render()


def render_c_kernel(kernel: LinearKernelIR) -> RenderedCKernel:
    """Validate and deterministically render one scalar ``LinearKernelIR``.

    OpenMP is a fixed property of this Linux backend; the pragma is emitted
    only for a schedule-marked parallel candidate.
    """
    validate_linear_kernel(kernel)
    renderer = _Renderer(kernel)
    renderer._check_select_dependencies()
    for instr in kernel.instructions:
        renderer.render_instruction(instr)
    for buffer_id in (*kernel.input_buffer_ids, *kernel.output_buffer_ids):
        if buffer_id not in renderer.buffers:
            _cap(f"buffer {buffer_id}", "dtype cannot be inferred from any LOAD/STORE access")
    body = renderer.source("kernel___SYMBOL__")
    digest = json_identity((ABI_VERSION, {"kernel": kernel}, body))
    symbol = f"kernel_{digest[:16]}"
    source = body.replace("kernel___SYMBOL__", symbol).replace("__SOURCE_ID__", digest)
    # Include a canonical IR digest in metadata without making the symbol
    # depend on its own final spelling.
    input_metadata = tuple(
        CBufferMetadata(item, cast(np.dtype, renderer.buffers[item]), renderer.buffer_extents[item])
        for item in kernel.input_buffer_ids
    )
    output_metadata = tuple(
        CBufferMetadata(item, cast(np.dtype, renderer.buffers[item]), renderer.buffer_extents[item])
        for item in kernel.output_buffer_ids
    )
    return RenderedCKernel(
        source=source,
        symbol=symbol,
        abi_version=ABI_VERSION,
        input_buffers=input_metadata,
        output_buffers=output_metadata,
        source_identity=digest,
        parallelized=renderer.parallelized,
    )


__all__ = [
    "ABI_VERSION",
    "C_ALU_DISPATCH",
    "C_COMPARE_DISPATCH",
    "C_STATUS_ASSERT",
    "C_STATUS_BOUNDS",
    "C_STATUS_CAST",
    "C_STATUS_DIVIDE_BY_ZERO",
    "C_STATUS_OK",
    "LINEAR_OP_RENDERERS",
    "CBufferMetadata",
    "CCapabilityError",
    "RenderedCKernel",
    "render_c_kernel",
]
