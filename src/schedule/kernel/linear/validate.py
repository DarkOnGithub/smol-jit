"""Structural and semantic validation for the closed Linear Kernel IR."""

from __future__ import annotations

import sys
from dataclasses import dataclass, fields
from enum import Enum
from math import isfinite, isnan
from typing import Any, NoReturn, cast

import numpy as np

from core.tensor.dtypes import is_bfloat16_dtype, is_numeric_dtype

from .schema import (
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
    _int,
    _shape,
)


@dataclass(slots=True)
class _ReduceAccumulatorState:
    value_type: ValueType
    axes: tuple[int, ...]
    init_position: int
    opened_axes: set[int]
    finalized: bool = False
    updated: bool = False


@dataclass(slots=True)
class _ArgReduceAccumulatorState:
    value_type: ValueType
    index_type: ValueType
    axes: tuple[int, ...]
    init_position: int
    opened_axes: set[int]
    finalized: bool = False
    updated: bool = False


_AccumulatorState = _ReduceAccumulatorState | _ArgReduceAccumulatorState


def _is_scalar_signed_int64(value_type: ValueType) -> bool:
    """Whether a value is safe to use in the Python affine proof.

    The proof computes affine intervals with Python integers and then relies
    on those intervals to describe the machine values used for C indexing.
    Narrow or unsigned SSA integers can wrap before that proof reaches C, so
    they are deliberately not accepted as proof terms.
    """
    return value_type.shape == () and value_type.dtype == np.dtype("int64")


@dataclass(frozen=True, slots=True)
class LinearParallelFacts:
    """Independently validated facts needed for one OpenMP counted loop."""

    loop_instruction_id: int
    induction_value_id: int
    memory_instruction_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class LinearOffsetNormalization:
    """A proven divide-free affine form for one memory offset.

    The normalizer is deliberately a proof result, not a renderer heuristic.
    ``value_ids`` are the pure SSA instructions which may be omitted after the
    affine form is selected; callers must not use the result for any other
    use of those values.
    """

    instruction_id: int
    offset_value_id: int
    loop_value_ids: tuple[int, ...]
    affine: _Affine
    value_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _Affine:
    constant: int
    coefficients: tuple[int, ...]


# Offset terms are intentionally private.  They are only an intermediate
# proof language for the narrow positive-constant projection normalizer below:
# arbitrary integer expressions never enter this language and therefore keep
# the ordinary C division/status path.
_OffsetTerm = _Affine | tuple[Any, ...]


_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1


def _offset_in_range(value: int) -> bool:
    return _I64_MIN <= value <= _I64_MAX


def _offset_affine_interval(
    value: _Affine,
    loop_intervals: tuple[tuple[int, int], ...],
) -> tuple[int, int] | None:
    minimum = maximum = value.constant
    for coefficient, (start, end) in zip(value.coefficients, loop_intervals):
        term_a = coefficient * start
        term_b = coefficient * end
        minimum += min(term_a, term_b)
        maximum += max(term_a, term_b)
    if not _offset_in_range(minimum) or not _offset_in_range(maximum):
        return None
    return minimum, maximum


def _offset_affine_emission_safe(
    value: _Affine,
    loop_intervals: tuple[tuple[int, int], ...],
) -> bool:
    """Prove the exact left-to-right affine expression emitted by C is safe."""
    if not _offset_in_range(value.constant):
        return False
    minimum = maximum = value.constant
    for coefficient, (start, end) in zip(value.coefficients, loop_intervals):
        if not _offset_in_range(coefficient):
            return False
        product_a = coefficient * start
        product_b = coefficient * end
        product_min = min(product_a, product_b)
        product_max = max(product_a, product_b)
        if not _offset_in_range(product_min) or not _offset_in_range(product_max):
            return False
        minimum += product_min
        maximum += product_max
        if not _offset_in_range(minimum) or not _offset_in_range(maximum):
            return False
    return True


def _offset_term_interval(
    term: _OffsetTerm,
    loop_intervals: tuple[tuple[int, int], ...],
) -> tuple[int, int] | None:
    if isinstance(term, _Affine):
        return _offset_affine_interval(term, loop_intervals)
    if term[0] == "add":
        minimum = maximum = 0
        for child in cast(tuple[object, ...], term[1]):
            interval = _offset_term_interval(cast(_OffsetTerm, child), loop_intervals)
            if interval is None:
                return None
            minimum += interval[0]
            maximum += interval[1]
            if not _offset_in_range(minimum) or not _offset_in_range(maximum):
                return None
        return (minimum, maximum) if _offset_in_range(minimum) and _offset_in_range(maximum) else None
    if term[0] == "mul":
        interval = _offset_term_interval(cast(_OffsetTerm, term[1]), loop_intervals)
        if interval is None:
            return None
        factor = cast(int, term[2])
        minimum = min(interval[0] * factor, interval[1] * factor)
        maximum = max(interval[0] * factor, interval[1] * factor)
        return (minimum, maximum) if _offset_in_range(minimum) and _offset_in_range(maximum) else None
    if term[0] == "neg":
        interval = _offset_term_interval(cast(_OffsetTerm, term[1]), loop_intervals)
        if interval is None:
            return None
        minimum, maximum = -interval[1], -interval[0]
        return (minimum, maximum) if _offset_in_range(minimum) and _offset_in_range(maximum) else None
    if term[0] in {"div", "mod"}:
        interval = _offset_term_interval(cast(_OffsetTerm, term[1]), loop_intervals)
        divisor = cast(int, term[2])
        if interval is None or divisor <= 0:
            return None
        if term[0] == "div":
            minimum, maximum = interval[0] // divisor, interval[1] // divisor
        else:
            minimum, maximum = 0, divisor - 1
        return (minimum, maximum) if _offset_in_range(minimum) and _offset_in_range(maximum) else None
    return None


def _offset_affine(term: _OffsetTerm) -> _Affine | None:
    return term if isinstance(term, _Affine) else None


def _offset_make_mul(
    term: _OffsetTerm,
    factor: int,
    loop_intervals: tuple[tuple[int, int], ...],
) -> _OffsetTerm | None:
    if factor == 0:
        return _Affine(0, (0,) * len(loop_intervals))
    if factor == 1:
        return term
    if isinstance(term, _Affine):
        result = _affine_scale(term, factor)
        return result if _offset_affine_emission_safe(result, loop_intervals) else None
    if term[0] == "mul":
        return _offset_make_mul(
            cast(_OffsetTerm, term[1]), factor * cast(int, term[2]), loop_intervals
        )
    result = ("mul", term, factor)
    return result if _offset_term_interval(result, loop_intervals) is not None else None


def _offset_make_neg(
    term: _OffsetTerm,
    loop_intervals: tuple[tuple[int, int], ...],
) -> _OffsetTerm | None:
    if isinstance(term, _Affine):
        return _offset_make_mul(term, -1, loop_intervals)
    if term[0] == "neg":
        return cast(_OffsetTerm, term[1])
    return _offset_make_mul(term, -1, loop_intervals)


def _offset_make_add(
    terms: tuple[_OffsetTerm, ...],
    loop_intervals: tuple[tuple[int, int], ...],
) -> _OffsetTerm | None:
    running_minimum = running_maximum = 0
    for term in terms:
        interval = _offset_term_interval(term, loop_intervals)
        if interval is None:
            return None
        running_minimum += interval[0]
        running_maximum += interval[1]
        if not _offset_in_range(running_minimum) or not _offset_in_range(running_maximum):
            return None
    flat: list[_OffsetTerm] = []
    for term in terms:
        if not isinstance(term, _Affine) and term[0] == "add":
            flat.extend(cast(_OffsetTerm, child) for child in cast(tuple[object, ...], term[1]))
        else:
            flat.append(term)
    affine = _Affine(0, (0,) * len(loop_intervals))
    symbolic: list[_OffsetTerm] = []
    for term in flat:
        if isinstance(term, _Affine):
            affine = _affine_add(affine, term)
        else:
            symbolic.append(term)
    if affine != _Affine(0, (0,) * len(loop_intervals)):
        symbolic.append(affine)
    if not symbolic:
        return affine if _offset_affine_emission_safe(affine, loop_intervals) else None
    if len(symbolic) == 1:
        return symbolic[0]

    # Euclidean reconstruction is the key identity behind reshape/permute
    # projections.  For x >= 0 and d > 0,
    # floor(x/d) * d + mod(x,d) == x.  The scaled form also reconstructs a
    # digit after one more projection: floor(q/d)*d*k + mod(q,d)*k == q*k.
    for index, left in enumerate(symbolic):
        for right_index in range(index + 1, len(symbolic)):
            right = symbolic[right_index]
            replacement = _offset_reconstruction(left, right, loop_intervals)
            if replacement is None:
                replacement = _offset_reconstruction(right, left, loop_intervals)
            if replacement is not None:
                remaining = tuple(
                    term for item, term in enumerate(symbolic)
                    if item not in {index, right_index}
                )
                return _offset_make_add((replacement, *remaining), loop_intervals)
    result = ("add", tuple(symbolic))
    return result if _offset_term_interval(result, loop_intervals) is not None else None


def _offset_reconstruction(
    left: _OffsetTerm,
    right: _OffsetTerm,
    loop_intervals: tuple[tuple[int, int], ...],
) -> _OffsetTerm | None:
    def scaled(term: _OffsetTerm) -> tuple[_OffsetTerm, int] | None:
        if isinstance(term, tuple) and term[0] in {"div", "mod"}:
            return term, 1
        if not isinstance(term, tuple) or term[0] != "mul":
            return None
        child = cast(_OffsetTerm, term[1])
        if not isinstance(child, tuple) or child[0] not in {"div", "mod"}:
            return None
        return child, cast(int, term[2])

    left_scaled = scaled(left)
    right_scaled = scaled(right)
    if left_scaled is None or right_scaled is None:
        return None
    left_child, left_scale = left_scaled
    right_child, right_scale = right_scaled
    left_node = cast(tuple[Any, ...], left_child)
    right_node = cast(tuple[Any, ...], right_child)
    if left_node[0] != "div" or right_node[0] != "mod":
        return None
    quotient = cast(_OffsetTerm, left_node[1])
    remainder_base = cast(_OffsetTerm, right_node[1])
    divisor = cast(int, left_node[2])
    if quotient != remainder_base or right_node[2] != divisor:
        return None
    if left_scale % divisor != 0 or left_scale // divisor != right_scale:
        return None
    base = right_scale
    quotient_interval = _offset_term_interval(quotient, loop_intervals)
    if quotient_interval is None or quotient_interval[0] < 0:
        return None
    return _offset_make_mul(quotient, base, loop_intervals)


def _offset_make_div_or_mod(
    op: str,
    term: _OffsetTerm,
    divisor: int,
    loop_intervals: tuple[tuple[int, int], ...],
) -> _OffsetTerm | None:
    if divisor <= 0:
        return None
    interval = _offset_term_interval(term, loop_intervals)
    if interval is None:
        return None
    affine = _offset_affine(term)
    if interval[0] >= 0 and interval[1] < divisor:
        if op == "div":
            result = _Affine(0, (0,) * len(loop_intervals))
            return result if _offset_affine_emission_safe(result, loop_intervals) else None
        if isinstance(term, _Affine) and not _offset_affine_emission_safe(term, loop_intervals):
            return None
        return term
    if affine is not None:
        quotient = _Affine(
            affine.constant // divisor,
            tuple(coefficient // divisor for coefficient in affine.coefficients),
        )
        remainder = _affine_add(affine, _affine_scale(quotient, -divisor))
        remainder_interval = _offset_affine_interval(remainder, loop_intervals)
        if (
            remainder_interval is not None
            and 0 <= remainder_interval[0]
            and remainder_interval[1] < divisor
        ):
            result = quotient if op == "div" else remainder
            if _offset_affine_emission_safe(result, loop_intervals):
                return result
        if all(coefficient % divisor == 0 for coefficient in affine.coefficients):
            if op == "div":
                result = _Affine(
                    affine.constant // divisor,
                    tuple(coefficient // divisor for coefficient in affine.coefficients),
                )
                return result if _offset_affine_emission_safe(result, loop_intervals) else None
            result = _Affine(affine.constant % divisor, (0,) * len(loop_intervals))
            return result if _offset_affine_emission_safe(result, loop_intervals) else None
        quotient_low = interval[0] // divisor
        quotient_high = interval[1] // divisor
        if quotient_low == quotient_high:
            if op == "div":
                return _Affine(quotient_low, (0,) * len(loop_intervals))
            result = _affine_add(
                affine,
                _Affine(-quotient_low * divisor, (0,) * len(loop_intervals)),
            )
            return result if _offset_affine_emission_safe(result, loop_intervals) else None
    result = (op, term, divisor)
    return result if _offset_term_interval(result, loop_intervals) is not None else None


def _offset_projection_hints(term: _OffsetTerm) -> set[tuple[_OffsetTerm, int]]:
    hints: set[tuple[_OffsetTerm, int]] = set()
    if isinstance(term, _Affine):
        return hints
    if term[0] in {"div", "mod"}:
        child = cast(_OffsetTerm, term[1])
        hints.add((child, cast(int, term[2])))
        hints.update(_offset_projection_hints(child))
    elif term[0] == "add":
        for child in cast(tuple[object, ...], term[1]):
            hints.update(_offset_projection_hints(cast(_OffsetTerm, child)))
    elif term[0] in {"mul", "neg"}:
        hints.update(_offset_projection_hints(cast(_OffsetTerm, term[1])))
    return hints


def _offset_factor_divisions(
    term: _OffsetTerm,
    hints: set[tuple[_OffsetTerm, int]],
    loop_intervals: tuple[tuple[int, int], ...],
) -> _OffsetTerm | None:
    if isinstance(term, _Affine):
        return term
    if term[0] in {"div", "mod"}:
        child = _offset_factor_divisions(cast(_OffsetTerm, term[1]), hints, loop_intervals)
        if child is None:
            return None
        divisor = cast(int, term[2])
        if term[0] == "div" and divisor > 1:
            factors = sorted(
                (factor for base, factor in hints if base == child and 1 < factor < divisor and divisor % factor == 0),
                reverse=True,
            )
            if factors:
                factor = factors[0]
                nested = _offset_make_div_or_mod("div", child, factor, loop_intervals)
                if nested is not None:
                    return _offset_make_div_or_mod("div", nested, divisor // factor, loop_intervals)
        return _offset_make_div_or_mod(term[0], child, divisor, loop_intervals)
    if term[0] == "mul":
        child = _offset_factor_divisions(cast(_OffsetTerm, term[1]), hints, loop_intervals)
        return None if child is None else _offset_make_mul(child, cast(int, term[2]), loop_intervals)
    if term[0] == "neg":
        child = _offset_factor_divisions(cast(_OffsetTerm, term[1]), hints, loop_intervals)
        return None if child is None else _offset_make_neg(child, loop_intervals)
    if term[0] == "add":
        children = tuple(
            _offset_factor_divisions(cast(_OffsetTerm, child), hints, loop_intervals)
            for child in cast(tuple[object, ...], term[1])
        )
        if any(child is None for child in children):
            return None
        return _offset_make_add(cast(tuple[_OffsetTerm, ...], children), loop_intervals)
    return None


def _offset_simplify(
    term: _OffsetTerm,
    loop_intervals: tuple[tuple[int, int], ...],
) -> _OffsetTerm | None:
    hints = _offset_projection_hints(term)
    current = term
    for _ in range(8):
        updated = _offset_factor_divisions(current, hints, loop_intervals)
        if updated is None:
            return None
        if updated == current:
            return updated
        current = updated
    return current


def _affine_add(left: _Affine, right: _Affine, sign: int = 1) -> _Affine:
    return _Affine(
        left.constant + sign * right.constant,
        tuple(a + sign * b for a, b in zip(left.coefficients, right.coefficients)),
    )


def _affine_scale(value: _Affine, factor: int) -> _Affine:
    return _Affine(
        value.constant * factor,
        tuple(item * factor for item in value.coefficients),
    )


def _product(values: tuple[int, ...] | list[int]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def memory_offset_normalizations(
    kernel: LinearKernelIR,
) -> tuple[LinearOffsetNormalization, ...]:
    """Find divide-free affine forms for provably safe offset projections.

    This pass intentionally does *not* rewrite the Linear IR.  It returns
    renderer instructions only for pure SSA chains which are used exclusively
    by memory offsets.  Positive constant floor/mod terms may be factored and
    reconstructed (for example a reshape projection); dynamic, negative, or
    zero divisors, non-affine arithmetic, and potentially overflowing int64
    intermediates simply produce no fact and retain the normal renderer path.
    """
    loop_result_ids: list[int] = []
    loop_intervals: list[tuple[int, int]] = []
    for instr in kernel.instructions:
        if instr.op is not LinearOp.LOOP_BEGIN or not isinstance(instr.attrs, LoopBeginAttrs):
            continue
        if instr.result is None:
            return ()
        attrs = instr.attrs
        if attrs.stop <= attrs.start:
            return ()
        low = attrs.start if attrs.step > 0 else attrs.stop + 1
        high = attrs.stop - 1 if attrs.step > 0 else attrs.start
        if not _offset_in_range(low) or not _offset_in_range(high):
            return ()
        loop_result_ids.append(instr.result.id)
        loop_intervals.append((low, high))
    intervals = tuple(loop_intervals)
    zeroes = (0,) * len(loop_result_ids)
    result_instruction = {
        instr.result.id: instr
        for instr in kernel.instructions
        if instr.result is not None
    }
    constants = {
        instr.result.id: instr.attrs.value
        for instr in kernel.instructions
        if instr.op is LinearOp.CONST
        and instr.result is not None
        and isinstance(instr.attrs, ConstAttrs)
    }
    visiting: set[int] = set()
    term_cache: dict[int, _OffsetTerm | None] = {}

    def build(value_id: int) -> _OffsetTerm | None:
        if value_id in term_cache:
            return term_cache[value_id]
        if value_id in visiting:
            return None
        instr = result_instruction.get(value_id)
        if instr is None or instr.result is None or instr.result.type.shape:
            term_cache[value_id] = None
            return None
        if instr.result.type.dtype != np.dtype("int64"):
            term_cache[value_id] = None
            return None
        if instr.op is LinearOp.LOOP_BEGIN:
            try:
                index = loop_result_ids.index(value_id)
            except ValueError:
                term_cache[value_id] = None
                return None
            loop_term: _OffsetTerm = _Affine(0, tuple(1 if i == index else 0 for i in loop_result_ids))
            term_cache[value_id] = loop_term
            return loop_term
        if instr.op is LinearOp.CONST:
            value = constants.get(value_id)
            if type(value) is bool or not isinstance(value, (int, np.integer)):
                term_cache[value_id] = None
                return None
            number = int(value)
            if not _offset_in_range(number):
                term_cache[value_id] = None
                return None
            result = _Affine(number, zeroes)
            term_cache[value_id] = result
            return result
        visiting.add(value_id)
        result: _OffsetTerm | None = None
        if instr.op is LinearOp.CAST and len(instr.operands) == 1:
            result = build(instr.operands[0])
        elif instr.op is LinearOp.ALU and isinstance(instr.attrs, ALUAttrs):
            operands = tuple(build(operand) for operand in instr.operands)
            if all(operand is not None for operand in operands):
                left = cast(_OffsetTerm, operands[0]) if operands else None
                right = cast(_OffsetTerm, operands[1]) if len(operands) > 1 else None
                if instr.attrs.op is ALUOp.ADD and left is not None and right is not None:
                    result = _offset_make_add((left, right), intervals)
                elif instr.attrs.op is ALUOp.SUB and left is not None and right is not None:
                    negative = _offset_make_neg(right, intervals)
                    result = None if negative is None else _offset_make_add((left, negative), intervals)
                elif instr.attrs.op is ALUOp.NEG and left is not None:
                    result = _offset_make_neg(left, intervals)
                elif instr.attrs.op is ALUOp.MUL and left is not None and right is not None:
                    left_affine, right_affine = _offset_affine(left), _offset_affine(right)
                    if left_affine is not None and not any(left_affine.coefficients):
                        result = _offset_make_mul(right, left_affine.constant, intervals)
                    elif right_affine is not None and not any(right_affine.coefficients):
                        result = _offset_make_mul(left, right_affine.constant, intervals)
                elif instr.attrs.op in {ALUOp.DIV, ALUOp.MOD} and len(instr.operands) == 2:
                    divisor = constants.get(instr.operands[1])
                    if (type(divisor) is int or isinstance(divisor, np.integer)) and left is not None:
                        result = _offset_make_div_or_mod(
                            "div" if instr.attrs.op is ALUOp.DIV else "mod",
                            left,
                            int(divisor),
                            intervals,
                        )
        visiting.remove(value_id)
        term_cache[value_id] = result
        return result

    candidates: dict[int, tuple[_Affine, set[int]]] = {}
    projection_cache: dict[int, bool] = {}

    def has_projection(value_id: int) -> bool:
        cached = projection_cache.get(value_id)
        if cached is not None:
            return cached
        producer = result_instruction.get(value_id)
        result = False
        if producer is not None and producer.op is LinearOp.ALU and isinstance(producer.attrs, ALUAttrs):
            if producer.attrs.op in {ALUOp.DIV, ALUOp.MOD} and len(producer.operands) == 2:
                divisor = constants.get(producer.operands[1])
                result = isinstance(divisor, (int, np.integer)) and int(divisor) > 0
            else:
                result = any(has_projection(operand) for operand in producer.operands)
        elif producer is not None and producer.op is LinearOp.CAST:
            result = any(has_projection(operand) for operand in producer.operands)
        projection_cache[value_id] = result
        return result

    for instr in kernel.instructions:
        if instr.op not in {LinearOp.LOAD, LinearOp.STORE} or not instr.operands:
            continue
        root = instr.operands[0]
        term = build(root)
        if term is None:
            continue
        simplified = _offset_simplify(term, intervals)
        affine = _offset_affine(simplified) if simplified is not None else None
        if affine is None or not _offset_affine_emission_safe(affine, intervals):
            continue
        # A plain affine offset is already emitted without integer division;
        # only select chains which actually contain a positive projection.
        stack = [root]
        seen: set[int] = set()
        dependencies: set[int] = set()
        while stack:
            value_id = stack.pop()
            if value_id in seen:
                continue
            seen.add(value_id)
            producer = result_instruction.get(value_id)
            if producer is None:
                continue
            if producer.op is LinearOp.ALU and isinstance(producer.attrs, ALUAttrs):
                if not has_projection(value_id):
                    continue
                dependencies.add(value_id)
                stack.extend(producer.operands)
            elif producer.op is LinearOp.CAST:
                if has_projection(value_id):
                    dependencies.add(value_id)
                    stack.extend(producer.operands)
        if has_projection(root):
            candidates[instr.id] = (affine, dependencies)

    if not candidates:
        return ()
    users: dict[int, list[LinearInstr]] = {}
    for instr in kernel.instructions:
        for operand in instr.operands:
            users.setdefault(operand, []).append(instr)
    active = set(candidates)
    while active:
        all_dependencies = set().union(*(candidates[item][1] for item in active))
        rejected: set[int] = set()
        active_roots = {
            kernel_instr.operands[0]
            for kernel_instr in kernel.instructions
            if kernel_instr.id in active and kernel_instr.operands
        }
        for instruction_id in active:
            dependencies = candidates[instruction_id][1]
            for value_id in dependencies:
                for user in users.get(value_id, ()):
                    if user.result is not None and user.result.id in all_dependencies:
                        continue
                    if (
                        user.op in {LinearOp.LOAD, LinearOp.STORE}
                        and user.operands
                        and user.operands[0] in active_roots
                    ):
                        continue
                    rejected.add(instruction_id)
                    break
                if instruction_id in rejected:
                    break
        if not rejected:
            break
        active.difference_update(rejected)
    normalized: list[LinearOffsetNormalization] = []
    instruction_positions = {instr.id: position for position, instr in enumerate(kernel.instructions)}
    for instruction_id in sorted(active, key=instruction_positions.__getitem__):
        affine, dependencies = candidates[instruction_id]
        root = next(
            instr.operands[0]
            for instr in kernel.instructions
            if instr.id == instruction_id and instr.operands
        )
        normalized.append(
            LinearOffsetNormalization(
                instruction_id,
                root,
                tuple(loop_result_ids),
                affine,
                tuple(
                    sorted(
                        (
                            value_id
                            for value_id in dependencies
                            if result_instruction[value_id].op in {LinearOp.ALU, LinearOp.CAST}
                        ),
                        key=instruction_positions.__getitem__,
                    )
                ),
            )
        )
    return tuple(normalized)


def _kind(dtype: np.dtype) -> str:
    if is_bfloat16_dtype(dtype):
        return "floating"
    return {"b": "boolean", "i": "integer", "u": "integer", "f": "floating"}.get(dtype.kind, "other")


def _literal_ok(value: object, dtype: np.dtype, *, exact: bool = False) -> bool:
    if type(value) not in {bool, int, float}:
        return False
    kind = _kind(dtype)
    if kind == "boolean":
        return type(value) is bool
    if kind == "integer":
        if type(value) is float:
            number = cast(float, value)
            if not isfinite(number) or not number.is_integer():
                return False
            value = int(number)
        if type(value) is not int:
            return False
        info = np.iinfo(dtype)
        return info.min <= value <= info.max
    if kind == "floating":
        if type(value) not in {int, float}:
            return False
        try:
            converted = np.asarray(value, dtype=dtype)[()].item()
        except (TypeError, ValueError, OverflowError):
            return False
        if isinstance(value, float) and isnan(value):
            return isinstance(converted, float) and np.isnan(converted)
        if exact and converted != value:
            return False
        literal = cast(int | float, value)
        return not (
            isinstance(converted, float)
            and not isfinite(converted)
            and isfinite(literal)
        )
    return False


def _fail(message: str) -> NoReturn:
    raise ValueError(message)


def _check_closed_value(value: object, name: str) -> None:
    """Reject mappings, source objects, and non-schema values in attrs."""
    if isinstance(value, dict):
        _fail(f"{name} must not be a dictionary")
    if isinstance(value, ValueType):
        _validate_value_type(value, name)
        return
    if isinstance(value, (np.dtype, Enum)) or value is None:
        return
    if type(value) in {bool, int, float, str}:
        return
    if isinstance(value, tuple):
        for index, item in enumerate(value):
            _check_closed_value(item, f"{name}[{index}]")
        return
    _fail(f"{name} contains a non-primitive or preceding-stage object")


def _operand(values: dict[int, tuple[ValueType, int]], value_id: int, name: str) -> ValueType:
    if value_id not in values:
        _fail(f"{name} operand %{value_id} is undefined or out of lexical scope")
    return values[value_id][0]


def _validate_value_type(value_type: ValueType, name: str) -> None:
    if type(value_type) is not ValueType or not isinstance(value_type.dtype, np.dtype):
        _fail(f"{name} must be a ValueType")
    if not is_numeric_dtype(value_type.dtype):
        _fail(f"{name} dtype must be numeric")
    if not value_type.dtype.isnative and value_type.dtype.itemsize > 1:
        _fail(f"{name} dtype must use native byte order on {sys.byteorder}-endian host")
    if type(value_type.shape) is not tuple or any(type(dim) is not int or dim <= 0 for dim in value_type.shape):
        _fail(f"{name} shape must contain positive integer dimensions")


def _require_result(instr: LinearInstr) -> Result:
    if instr.result is None:
        _fail(f"{instr.op.name} must have an SSA result")
    return instr.result


def _require_no_result(instr: LinearInstr) -> None:
    if instr.result is not None:
        _fail(f"{instr.op.name} must not have an SSA result")


def validate_linear_kernel(kernel: LinearKernelIR) -> None:
    """Validate the closed schema, lexical SSA, and operation semantics."""
    if not isinstance(kernel, LinearKernelIR):
        raise TypeError("linear kernel must be a LinearKernelIR")
    for name, ids in (("input", kernel.input_buffer_ids), ("output", kernel.output_buffer_ids)):
        if not isinstance(ids, tuple) or any(type(item) is not int or item < 0 for item in ids):
            raise TypeError(f"{name} buffer IDs must be non-negative integers")
        if len(set(ids)) != len(ids):
            _fail(f"duplicate {name} buffer ID")
    _int(kernel.program_rank, "program_rank", non_negative=True)
    if len(kernel.program_extents) != kernel.program_rank:
        _fail("program_extents must contain exactly program_rank entries")
    if any(type(extent) is not int or extent <= 0 for extent in kernel.program_extents):
        _fail("program_extents entries must be positive integers")
    if not isinstance(kernel.instructions, tuple) or any(not isinstance(item, LinearInstr) for item in kernel.instructions):
        raise TypeError("instructions must contain LinearInstr records")
    if any(type(item) is not LinearMemoryProof for item in kernel.memory_proofs):
        _fail("memory proofs must contain LinearMemoryProof records")
    proof_ids: set[int] = set()
    error_assert_guard_ids: set[int] = set()
    buffer_extents: dict[int, int] = {}
    instruction_by_id: dict[int, LinearInstr] = {
        item.id: item for item in kernel.instructions
    }
    instruction_positions = {item.id: position for position, item in enumerate(kernel.instructions)}
    for proof in kernel.memory_proofs:
        if proof.instruction_id in proof_ids:
            _fail(f"duplicate memory proof for instruction {proof.instruction_id}")
        proof_ids.add(proof.instruction_id)
        previous_extent = buffer_extents.get(proof.buffer_id)
        if previous_extent is not None and previous_extent != proof.extent:
            _fail(f"memory proofs disagree on buffer {proof.buffer_id} extent")
        buffer_extents[proof.buffer_id] = proof.extent
        candidate = instruction_by_id.get(proof.instruction_id)
        if candidate is None:
            _fail(f"memory proof names unknown instruction {proof.instruction_id}")
        if candidate.op is LinearOp.LOAD:
            attrs = candidate.attrs
            assert isinstance(attrs, LoadAttrs)
        elif candidate.op is LinearOp.STORE:
            attrs = candidate.attrs
            assert isinstance(attrs, StoreAttrs)
        else:
            _fail(f"memory proof instruction {proof.instruction_id} is not LOAD or STORE")
        if attrs.buffer_id != proof.buffer_id or attrs.bounds is not proof.bounds:
            _fail(f"memory proof does not match instruction {proof.instruction_id}")
        if proof.kind is MemoryProofKind.IGNORE_MASK and not attrs.has_mask:
            _fail(f"IGNORE_MASK proof requires a memory mask at instruction {proof.instruction_id}")
        allowed_kinds = {
            BoundsPolicy.ERROR: {MemoryProofKind.ERROR_ASSERT, MemoryProofKind.SCHEDULE_BOUNDS},
            BoundsPolicy.CLAMP: {MemoryProofKind.CLAMP_OFFSET},
            BoundsPolicy.IGNORE: {MemoryProofKind.IGNORE_MASK},
        }[proof.bounds]
        if proof.kind not in allowed_kinds:
            _fail(f"memory proof kind does not match policy at instruction {proof.instruction_id}")
        if proof.kind is MemoryProofKind.ERROR_ASSERT:
            if proof.guard_instruction_id is None:
                _fail(f"ERROR_ASSERT proof lacks its guard at instruction {proof.instruction_id}")
            if proof.guard_instruction_id in error_assert_guard_ids:
                _fail(
                    "duplicate ERROR_ASSERT guard instruction "
                    f"{proof.guard_instruction_id}"
                )
            error_assert_guard_ids.add(proof.guard_instruction_id)
            guard = instruction_by_id.get(proof.guard_instruction_id)
            if (
                guard is None
                or guard.op is not LinearOp.ASSERT
                or instruction_positions.get(proof.guard_instruction_id, -1) >= instruction_positions.get(proof.instruction_id, 0)
            ):
                _fail(f"ERROR_ASSERT proof has an invalid guard at instruction {proof.instruction_id}")
        elif proof.guard_instruction_id is not None:
            _fail(f"only ERROR_ASSERT proofs may name a guard at instruction {proof.instruction_id}")
    if set(ALU_RULES) != set(ALUOp):
        _fail("ALU semantic rule table is incomplete")

    instruction_ids: set[int] = set()
    result_ids: set[int] = set()
    values: dict[int, tuple[ValueType, int]] = {}
    constants: dict[int, object] = {}
    open_loops: list[tuple[int, int, int]] = []  # axis, induction value, scope depth
    all_loop_positions: dict[int, list[int]] = {}
    accumulators: dict[int, _AccumulatorState] = {}

    # A shaped serial accumulator is legal only when its shape is supplied by
    # an already-open physical lane value.  IOTA is the closed IR witness for
    # such a lane; serial loops and PROGRAM_ID values are scalar witnesses.
    lane_shapes = {
        instr.result.type.shape
        for instr in kernel.instructions
        if instr.op is LinearOp.IOTA
        and instr.result is not None
        and instr.result.type.shape
    }
    if len(lane_shapes) > 1:
        _fail(
            "Linear IR supports one distinct non-scalar IOTA lane shape; "
            f"found {len(lane_shapes)}"
        )

    # A pre-scan allows reduction attrs to name loops which occur later.
    for position, instr in enumerate(kernel.instructions):
        if isinstance(instr, LinearInstr) and instr.op is LinearOp.LOOP_BEGIN and isinstance(instr.attrs, LoopBeginAttrs):
            all_loop_positions.setdefault(instr.attrs.axis_id, []).append(position)

    for position, instr in enumerate(kernel.instructions):
        if type(instr.id) is not int or instr.id < 0:
            raise TypeError(f"instruction {position} ID must be non-negative integer")
        if instr.id in instruction_ids:
            _fail(f"duplicate instruction ID {instr.id}")
        instruction_ids.add(instr.id)
        expected_attrs = OP_ATTRS[instr.op]
        if type(instr.attrs) is not expected_attrs:
            _fail(f"instruction {instr.id} has wrong closed attrs type")
        for field in fields(cast(Any, instr.attrs)):
            _check_closed_value(getattr(instr.attrs, field.name), f"instruction {instr.id}.{field.name}")
        if any(type(item) is not int or item < 0 for item in instr.operands):
            raise TypeError(f"instruction {instr.id} operands must be non-negative ValueIds")
        if instr.op not in {LinearOp.REDUCE_INIT, LinearOp.REDUCE_UPDATE, LinearOp.REDUCE_FINAL, LinearOp.ARG_REDUCE_INIT, LinearOp.ARG_REDUCE_UPDATE, LinearOp.ARG_REDUCE_FINAL} and instr.accumulator is not None:
            _fail(f"instruction {instr.id} has an invalid accumulator field")
        if instr.op in {LinearOp.REDUCE_INIT, LinearOp.ARG_REDUCE_INIT}:
            if type(instr.accumulator) is not int or instr.accumulator < 0:
                _fail("reduction INIT must create a non-negative accumulator")
            if instr.accumulator in accumulators:
                _fail(f"duplicate accumulator creation {instr.accumulator}")
        elif instr.op in {LinearOp.REDUCE_UPDATE, LinearOp.REDUCE_FINAL, LinearOp.ARG_REDUCE_UPDATE, LinearOp.ARG_REDUCE_FINAL}:
            if type(instr.accumulator) is not int or instr.accumulator < 0:
                _fail("reduction lifecycle instruction must reference an accumulator")

        # Operands are checked before operation-specific rules.
        operand_types = [_operand(values, value_id, f"instruction {instr.id}") for value_id in instr.operands]
        result = instr.result
        if result is not None:
            if type(result) is not Result or type(result.id) is not int or result.id < 0:
                _fail(f"instruction {instr.id} has an invalid result")
            if result.id in result_ids:
                _fail(f"duplicate SSA result ID %{result.id}")
            _validate_value_type(result.type, f"SSA result %{result.id}")
        depth = len(open_loops)

        if instr.op is LinearOp.LOOP_BEGIN:
            attrs = instr.attrs
            assert isinstance(attrs, LoopBeginAttrs)
            if type(attrs.parallel_candidate) is not bool:
                _fail("LOOP_BEGIN parallel_candidate must be a bool")
            for field_name in ("axis_id", "start", "stop", "step"):
                _int(getattr(attrs, field_name), f"LOOP_BEGIN {field_name}")
            if attrs.axis_id < 0:
                _fail("LOOP_BEGIN axis_id must be non-negative")
            if attrs.step == 0:
                _fail("LOOP_BEGIN step must be nonzero")
            if instr.operands:
                _fail("LOOP_BEGIN has no operands")
            loop_result = _require_result(instr)
            result_type = loop_result.type
            if result_type.shape or _kind(result_type.dtype) != "integer":
                _fail("LOOP_BEGIN induction result must be a scalar integer")
            if any(axis == attrs.axis_id for axis, _, _ in open_loops):
                _fail("LOOP_BEGIN axis_id must be unique among open loops")
            result_ids.add(loop_result.id)
            values[loop_result.id] = (result_type, depth + 1)
            open_loops.append((attrs.axis_id, loop_result.id, depth + 1))
            for state in accumulators.values():
                if not state.finalized and position > state.init_position and attrs.axis_id in state.axes:
                    state.opened_axes.add(attrs.axis_id)
            continue

        if instr.op is LinearOp.LOOP_END:
            _require_no_result(instr)
            if len(instr.operands) != 1:
                _fail("LOOP_END consumes one induction operand")
            if not open_loops or instr.operands[0] != open_loops[-1][1]:
                _fail("LOOP_END must close the most recent matching loop")
            # The induction value is specifically a final use.
            open_loops.pop()
            scope = depth
            for value_id, (_, value_depth) in tuple(values.items()):
                if value_depth >= scope:
                    values.pop(value_id)
                    constants.pop(value_id, None)
            continue

        if instr.op is LinearOp.PROGRAM_ID:
            attrs = instr.attrs
            assert isinstance(attrs, ProgramIdAttrs)
            _int(attrs.dimension, "PROGRAM_ID dimension", non_negative=True)
            if attrs.dimension >= kernel.program_rank or instr.operands:
                _fail("PROGRAM_ID dimension is outside program_rank or has operands")
            result_type = _require_result(instr).type
            if result_type.shape or _kind(result_type.dtype) != "integer":
                _fail("PROGRAM_ID result must be a scalar integer")
        elif instr.op is LinearOp.IOTA:
            attrs = instr.attrs
            assert isinstance(attrs, IotaAttrs)
            for name in ("start", "stop", "step"):
                _int(getattr(attrs, name), f"IOTA {name}")
            if attrs.step <= 0 or attrs.stop <= attrs.start:
                _fail("IOTA requires positive step and stop > start")
            result_type = _require_result(instr).type
            if _kind(result_type.dtype) != "integer" or result_type.shape != (len(range(attrs.start, attrs.stop, attrs.step)),):
                _fail("IOTA result must have its exact one-dimensional lane shape")
            if instr.operands:
                _fail("IOTA has no operands")
        elif instr.op is LinearOp.CONST:
            attrs = instr.attrs
            assert isinstance(attrs, ConstAttrs)
            const_result = _require_result(instr)
            result_type = const_result.type
            if instr.operands or result_type.shape or not _literal_ok(attrs.value, result_type.dtype):
                _fail("CONST must be a representable scalar literal with no operands")
            constants[const_result.id] = attrs.value
        elif instr.op is LinearOp.BROADCAST:
            attrs = instr.attrs
            assert isinstance(attrs, BroadcastAttrs)
            result_type = _require_result(instr).type
            target = _shape(attrs.shape, "BROADCAST shape", nonempty=True)
            if len(instr.operands) != 1 or operand_types[0].shape or result_type.shape != target or result_type.dtype != operand_types[0].dtype:
                _fail("BROADCAST requires one scalar and an exact same-dtype lane result")
        elif instr.op is LinearOp.ALU:
            attrs = instr.attrs
            assert isinstance(attrs, ALUAttrs)
            if type(attrs.op) is not ALUOp or attrs.op not in ALU_RULES:
                _fail("ALU has no declared semantic rule")
            rule = ALU_RULES[attrs.op]
            result_type = _require_result(instr).type
            if len(operand_types) != rule.arity or not operand_types:
                _fail(f"ALU.{attrs.op.name} has arity {rule.arity}")
            if any(item != operand_types[0] for item in operand_types) or result_type != operand_types[0]:
                _fail("ALU operands and result must have identical dtype and shape")
            if _kind(result_type.dtype) not in rule.accepted_kinds:
                _fail(f"ALU.{attrs.op.name} does not accept dtype {result_type.dtype.name}")
            if attrs.op in {ALUOp.DIV, ALUOp.MOD} and _kind(result_type.dtype) == "integer" and len(instr.operands) == 2:
                known = constants.get(instr.operands[1])
                if known is not None and known == 0:
                    _fail(f"integer ALU.{attrs.op.name} divisor is provably zero")
        elif instr.op is LinearOp.CAST:
            attrs = instr.attrs
            assert isinstance(attrs, CastAttrs)
            result_type = _require_result(instr).type
            if len(operand_types) != 1 or result_type.shape != operand_types[0].shape or result_type.dtype != attrs.dtype:
                _fail("CAST preserves shape and returns its declared dtype")
        elif instr.op is LinearOp.COMPARE:
            attrs = instr.attrs
            assert isinstance(attrs, CompareAttrs)
            result_type = _require_result(instr).type
            if type(attrs.op) is not CompareOp or len(operand_types) != 2 or operand_types[0] != operand_types[1] or result_type.shape != operand_types[0].shape or _kind(result_type.dtype) != "boolean":
                _fail("COMPARE requires two same-typed, same-shaped values and boolean result")
        elif instr.op is LinearOp.SELECT:
            no_attrs = instr.attrs
            assert isinstance(no_attrs, NoAttrs)
            result_type = _require_result(instr).type
            if len(operand_types) != 3 or operand_types[1] != operand_types[2] or result_type != operand_types[1] or _kind(operand_types[0].dtype) != "boolean" or (operand_types[0].shape not in {(), result_type.shape}):
                _fail("SELECT requires condition, same-typed branches, and scalar/exact-shape boolean condition")
        elif instr.op is LinearOp.LOAD:
            attrs = instr.attrs
            assert isinstance(attrs, LoadAttrs)
            result_type = _require_result(instr).type
            expected = 1 + (1 if attrs.has_mask else 0) + (1 if attrs.has_other else 0)
            if attrs.buffer_id not in kernel.input_buffer_ids:
                _fail("LOAD buffer_id is not a declared input buffer")
            if type(attrs.bounds) is not BoundsPolicy or type(attrs.has_mask) is not bool or type(attrs.has_other) is not bool:
                _fail("LOAD has invalid bounds or mask attributes")
            if attrs.has_mask != attrs.has_other or len(instr.operands) != expected or not operand_types or _kind(operand_types[0].dtype) != "integer" or operand_types[0].shape != result_type.shape:
                _fail("LOAD operand order, offset type, or mask/other flags are invalid")
            if attrs.has_mask:
                mask_index = 1
                if _kind(operand_types[mask_index].dtype) != "boolean" or operand_types[mask_index].shape not in {(), result_type.shape}:
                    _fail("LOAD mask must be scalar or exactly the loaded value shape")
                if operand_types[2] != result_type:
                    _fail("masked LOAD other must exactly match the result type")
        elif instr.op is LinearOp.STORE:
            attrs = instr.attrs
            assert isinstance(attrs, StoreAttrs)
            _require_no_result(instr)
            if attrs.buffer_id not in kernel.output_buffer_ids:
                _fail("STORE buffer_id is not a declared output buffer")
            expected = 2 + (1 if attrs.has_mask else 0)
            if type(attrs.bounds) is not BoundsPolicy or type(attrs.has_mask) is not bool or len(instr.operands) != expected:
                _fail("STORE operand order or attributes are invalid")
            if len(operand_types) >= 2 and (_kind(operand_types[0].dtype) != "integer" or operand_types[0].shape != operand_types[1].shape):
                _fail("STORE offset must be integer and match value shape")
            if attrs.has_mask and (_kind(operand_types[2].dtype) != "boolean" or operand_types[2].shape not in {(), operand_types[1].shape}):
                _fail("STORE mask must be scalar or exactly the stored value shape")
        elif instr.op is LinearOp.ASSERT:
            _require_no_result(instr)
            if len(operand_types) != 1 or _kind(operand_types[0].dtype) != "boolean":
                _fail("ASSERT condition must be boolean")
        elif instr.op in {LinearOp.REDUCE_INIT, LinearOp.ARG_REDUCE_INIT, LinearOp.REDUCE_UPDATE, LinearOp.ARG_REDUCE_UPDATE, LinearOp.REDUCE_FINAL, LinearOp.ARG_REDUCE_FINAL}:
            _validate_lifecycle(
                instr,
                operand_types,
                result,
                open_loops,
                accumulators,
                all_loop_positions,
                position,
                lane_shapes,
            )
        elif instr.op is LinearOp.REDUCE_AXIS:
            attrs = instr.attrs
            assert isinstance(attrs, ReduceAxisAttrs)
            result_type = _require_result(instr).type
            if len(operand_types) != 1 or not operand_types[0].shape or not (0 <= attrs.axis < len(operand_types[0].shape)) or result_type.shape != operand_types[0].shape[:attrs.axis] + operand_types[0].shape[attrs.axis + 1:] or result_type.dtype != operand_types[0].dtype or type(attrs.op) is not ReduceOp or not _literal_ok(attrs.identity, operand_types[0].dtype, exact=True):
                _fail("REDUCE_AXIS has invalid axis, identity, or result type")
        elif instr.op is LinearOp.ARG_REDUCE_AXIS:
            attrs = instr.attrs
            assert isinstance(attrs, ArgReduceAxisAttrs)
            result_type = _require_result(instr).type
            if len(operand_types) != 2 or not operand_types[0].shape or operand_types[0].shape != operand_types[1].shape or _kind(operand_types[1].dtype) != "integer" or not (0 <= attrs.axis < len(operand_types[0].shape)) or result_type.shape != operand_types[0].shape[:attrs.axis] + operand_types[0].shape[attrs.axis + 1:] or result_type.dtype != operand_types[1].dtype or type(attrs.tie_break) is not TieBreak or attrs.tie_break is not TieBreak.FIRST:
                _fail("ARG_REDUCE_AXIS has invalid axis, index, or result type")
        else:  # pragma: no cover - OP_ATTRS and enum are intentionally exhaustive.
            _fail(f"unhandled LinearOp {instr.op!r}")

        if result is not None:
            result_ids.add(result.id)
            values[result.id] = (result.type, depth)

    if open_loops:
        _fail("unbalanced loop begin/end instructions")
    if any(not state.finalized for state in accumulators.values()):
        _fail("reduction accumulator was not finalized")
    parallel_access_facts(kernel)


def parallel_access_facts(kernel: LinearKernelIR) -> LinearParallelFacts | None:
    """Recompute the authoritative counted-loop legality proof from Linear IR."""
    candidate_loops = tuple(
        instr
        for instr in kernel.instructions
        if instr.op is LinearOp.LOOP_BEGIN
        and isinstance(instr.attrs, LoopBeginAttrs)
        and instr.attrs.parallel_candidate
    )
    if not candidate_loops:
        return None
    if len(candidate_loops) != 1:
        _fail("Linear IR may contain at most one parallel candidate loop")

    loop_records: list[dict[str, Any]] = []
    loop_stack: list[dict[str, Any]] = []
    active_at: dict[int, tuple[dict[str, Any], ...]] = {}
    for position, instr in enumerate(kernel.instructions):
        if instr.op is LinearOp.LOOP_BEGIN:
            record: dict[str, Any] = {
                "instr": instr,
                "position": position,
                "depth": len(loop_stack),
                "end": None,
            }
            loop_records.append(record)
            loop_stack.append(record)
        elif instr.op is LinearOp.LOOP_END:
            if not loop_stack:
                _fail("parallel candidate has an unmatched LOOP_END")
            record = loop_stack.pop()
            record["end"] = position
        active_at[position] = tuple(loop_stack)
    if loop_stack:
        _fail("parallel candidate has an unbalanced loop scope")

    candidate = candidate_loops[0]
    candidate_record = next((record for record in loop_records if record["instr"] is candidate), None)
    if candidate_record is None or not loop_records or loop_records[0]["instr"] is not candidate:
        _fail("parallel candidate must be the first, outermost LOOP_BEGIN")
    if candidate_record["depth"] != 0:
        _fail("parallel candidate must be outermost")
    if candidate.result is None or not isinstance(candidate.attrs, LoopBeginAttrs):
        _fail("parallel candidate must have an induction result")
    if candidate.attrs.start != 0 or candidate.attrs.step != 1 or candidate.attrs.stop <= 0:
        _fail("parallel candidate loop must be a positive range starting at zero")
    candidate_end = candidate_record["end"]
    if not isinstance(candidate_end, int):
        _fail("parallel candidate has no matching LOOP_END")

    for record in loop_records:
        instr = record["instr"]
        assert isinstance(instr, LinearInstr)
        attrs = instr.attrs
        assert isinstance(attrs, LoopBeginAttrs)
        if record is candidate_record:
            continue
        if record["position"] <= candidate_record["position"] or record["end"] is None:
            _fail("every non-candidate loop must be nested inside the candidate")
        if record["end"] >= candidate_end or record["depth"] <= candidate_record["depth"]:
            _fail("every non-candidate loop must be lexically nested in the candidate")
        if attrs.step != 1 or attrs.stop <= attrs.start:
            _fail("nested parallel loops must have positive unit-step extents")

    loops = tuple(record["instr"] for record in loop_records)
    loop_result_ids: list[int] = []
    loop_extents: list[int] = []
    loop_starts: list[int] = []
    for instr in loops:
        assert isinstance(instr, LinearInstr) and isinstance(instr.attrs, LoopBeginAttrs)
        if instr.result is None or not _is_scalar_signed_int64(instr.result.type):
            _fail("parallel loop induction results must be scalar signed int64")
        loop_result_ids.append(instr.result.id)
        loop_extents.append(instr.attrs.stop - instr.attrs.start)
        loop_starts.append(instr.attrs.start)
    if any(extent <= 0 for extent in loop_extents):
        _fail("parallel loop extents must be positive")

    result_instruction: dict[int, LinearInstr] = {
        instr.result.id: instr for instr in kernel.instructions if instr.result is not None
    }
    reduction_axes: set[int] = set()
    reduction_instructions = {
        LinearOp.REDUCE_INIT,
        LinearOp.REDUCE_UPDATE,
        LinearOp.REDUCE_FINAL,
    }
    for instr in kernel.instructions:
        if instr.op in {
            LinearOp.ARG_REDUCE_INIT,
            LinearOp.ARG_REDUCE_UPDATE,
            LinearOp.ARG_REDUCE_FINAL,
            LinearOp.ARG_REDUCE_AXIS,
            LinearOp.REDUCE_AXIS,
        }:
            _fail("parallel candidate contains an unsupported arg or lane reduction")
        if instr.op is LinearOp.REDUCE_INIT:
            attrs = instr.attrs
            assert isinstance(attrs, ReduceInitAttrs)
            if attrs.op not in {ReduceOp.SUM, ReduceOp.MAX} or attrs.value_type.shape:
                _fail("parallel candidate reductions must be scalar SUM/MAX values")
            reduction_axes.update(attrs.axis_ids)
    loop_axis_by_result = {
        instr.result.id: instr.attrs.axis_id
        for instr in loops
        if isinstance(instr, LinearInstr)
        and instr.result is not None
        and isinstance(instr.attrs, LoopBeginAttrs)
    }
    reduction_loop_ids = tuple(
        value_id for value_id in loop_result_ids if loop_axis_by_result[value_id] in reduction_axes
    )
    output_loop_ids = tuple(value_id for value_id in loop_result_ids if value_id not in reduction_loop_ids)
    if not output_loop_ids or output_loop_ids[0] != candidate.result.id:
        _fail("parallel candidate requires an outer one-to-one output loop")
    if any(axis not in loop_axis_by_result.values() for axis in reduction_axes):
        _fail("parallel reduction axis has no wholly nested loop")
    first_reduction = next(
        (index for index, value_id in enumerate(loop_result_ids) if value_id in reduction_loop_ids),
        len(loop_result_ids),
    )
    if any(value_id in output_loop_ids for value_id in loop_result_ids[first_reduction:]):
        _fail("output loops may not follow a nested reduction loop")
    output_extents = tuple(
        loop_extents[index] for index, value_id in enumerate(loop_result_ids) if value_id in output_loop_ids
    )
    total_output_extent = _product(output_extents)
    forbidden = {
        LinearOp.PROGRAM_ID,
        LinearOp.IOTA,
        LinearOp.ASSERT,
    }
    if any(instr.op in forbidden for instr in kernel.instructions):
        _fail("parallel candidate contains a forbidden status, mask, or backend operation")
    if set(kernel.input_buffer_ids) & set(kernel.output_buffer_ids):
        _fail("parallel candidate input and output buffer IDs must be disjoint")

    memory = tuple(instr for instr in kernel.instructions if instr.op in {LinearOp.LOAD, LinearOp.STORE})
    if not memory:
        _fail("parallel candidate requires memory accesses")
    memory_positions = {instr.id: position for position, instr in enumerate(kernel.instructions)}
    active_loop_ids = {
        position: tuple(
            record["instr"].result.id
            for record in active_at.get(position, ())
            if record["instr"].result is not None
        )
        for position in range(len(kernel.instructions))
    }
    for instr in memory:
        position = memory_positions[instr.id]
        if position <= candidate_record["position"] or position >= candidate_end:
            _fail("parallel candidate memory accesses must be inside the candidate scope")
        offset_result = result_instruction.get(instr.operands[0]) if instr.operands else None
        if offset_result is None or offset_result.result is None or not _is_scalar_signed_int64(offset_result.result.type):
            _fail("parallel candidate memory offsets must be scalar signed int64")

    # Every reduction state must begin, update, and finalize in the same output
    # iteration.  This is the proof of C-private accumulators; no OpenMP
    # reduction clause is needed or emitted.
    lifecycle_by_acc: dict[int, list[LinearInstr]] = {}
    for instr in kernel.instructions:
        if instr.op in reduction_instructions:
            assert instr.accumulator is not None
            lifecycle_by_acc.setdefault(instr.accumulator, []).append(instr)
            position = memory_positions.get(instr.id, kernel.instructions.index(instr))
            active = active_loop_ids[position]
            if candidate.result.id not in active or position <= candidate_record["position"] or position >= candidate_end:
                _fail("parallel accumulator lifecycle must remain inside the outer output loop")
    for lifecycle in lifecycle_by_acc.values():
        init = next((item for item in lifecycle if item.op is LinearOp.REDUCE_INIT), None)
        final = next((item for item in lifecycle if item.op is LinearOp.REDUCE_FINAL), None)
        update = next((item for item in lifecycle if item.op is LinearOp.REDUCE_UPDATE), None)
        if init is None or update is None or final is None:
            _fail("parallel accumulator lifecycle is incomplete")
        assert init.accumulator is not None and final.result is not None
        init_scope = active_loop_ids[kernel.instructions.index(init)]
        final_scope = active_loop_ids[kernel.instructions.index(final)]
        if init_scope != final_scope or any(item in reduction_loop_ids for item in init_scope + final_scope):
            _fail("parallel accumulator INIT/FINAL scope is not lexical and private")
        final_users = [
            user
            for user in kernel.instructions
            if final.result.id in user.operands
        ]
        if not final_users or any(
            active_loop_ids[kernel.instructions.index(user)] != final_scope
            for user in final_users
        ):
            _fail("parallel reduction accumulator result escapes its output iteration")

    proof_by_id = {proof.instruction_id: proof for proof in kernel.memory_proofs}
    if set(proof_by_id) != {instr.id for instr in memory}:
        _fail("parallel candidate memory proofs must cover exactly every memory instruction")

    normalizations = memory_offset_normalizations(kernel)
    normalized_by_value = {item.offset_value_id: item.affine for item in normalizations}
    normalized_values = {
        value_id for item in normalizations for value_id in item.value_ids
    }
    for instr in kernel.instructions:
        if instr.op is LinearOp.ALU and isinstance(instr.attrs, ALUAttrs) and instr.attrs.op in {ALUOp.DIV, ALUOp.MOD}:
            result_type = instr.result.type if instr.result is not None else None
            if (
                result_type is not None
                and _kind(result_type.dtype) == "floating"
                and instr.attrs.op is ALUOp.MOD
            ):
                _fail("parallel candidate contains floating-point modulo")
            if result_type is not None and _kind(result_type.dtype) == "integer":
                divisor = None
                if len(instr.operands) == 2:
                    constant = result_instruction.get(instr.operands[1])
                    if constant is not None and isinstance(constant.attrs, ConstAttrs):
                        divisor = constant.attrs.value
                if not isinstance(divisor, (int, np.integer)) or int(divisor) <= 0 or instr.result is None or instr.result.id not in normalized_values:
                    _fail("parallel candidate contains dynamic integer division or modulo")
        if instr.op is LinearOp.CAST and instr.result is not None and instr.operands:
            source = result_instruction.get(instr.operands[0])
            if source is not None and source.result is not None and _kind(source.result.type.dtype) == "floating" and _kind(instr.result.type.dtype) == "integer":
                _fail("parallel candidate contains a checked float-to-integer cast")

    loop_index = {value_id: index for index, value_id in enumerate(loop_result_ids)}
    memo: dict[int, _Affine | None] = {}
    visiting: set[int] = set()
    def summarize(value_id: int) -> _Affine | None:
        if value_id in memo:
            return memo[value_id]
        if value_id in normalized_by_value:
            memo[value_id] = normalized_by_value[value_id]
            return memo[value_id]
        if value_id in visiting:
            return None
        instruction = result_instruction.get(value_id)
        if instruction is None or instruction.result is None or not _is_scalar_signed_int64(instruction.result.type):
            memo[value_id] = None
            return None
        zeroes = (0,) * len(loop_result_ids)
        if instruction.op is LinearOp.LOOP_BEGIN:
            index = loop_index.get(value_id)
            result = None if index is None else _Affine(0, tuple(1 if i == index else 0 for i in range(len(loop_result_ids))))
            memo[value_id] = result
            return result
        if instruction.op is LinearOp.CONST and isinstance(instruction.attrs, ConstAttrs):
            value = instruction.attrs.value
            if type(value) is bool or not isinstance(value, (int, np.integer)):
                memo[value_id] = None
                return None
            result = _Affine(int(value), zeroes)
            memo[value_id] = result
            return result
        if instruction.op is not LinearOp.ALU or not isinstance(instruction.attrs, ALUAttrs):
            memo[value_id] = None
            return None
        visiting.add(value_id)
        operands = tuple(summarize(operand) for operand in instruction.operands)
        result: _Affine | None = None
        if instruction.attrs.op is ALUOp.ADD and len(operands) == 2 and all(item is not None for item in operands):
            result = _affine_add(cast(_Affine, operands[0]), cast(_Affine, operands[1]))
        elif instruction.attrs.op is ALUOp.SUB and len(operands) == 2 and all(item is not None for item in operands):
            result = _affine_add(cast(_Affine, operands[0]), cast(_Affine, operands[1]), -1)
        elif instruction.attrs.op is ALUOp.NEG and len(operands) == 1 and operands[0] is not None:
            result = _affine_scale(cast(_Affine, operands[0]), -1)
        elif instruction.attrs.op is ALUOp.MUL and len(operands) == 2 and all(item is not None for item in operands):
            left, right = cast(_Affine, operands[0]), cast(_Affine, operands[1])
            if not any(left.coefficients):
                result = _affine_scale(right, left.constant)
            elif not any(right.coefficients):
                result = _affine_scale(left, right.constant)
        visiting.remove(value_id)
        memo[value_id] = result
        return result

    def interval(value: _Affine) -> tuple[int, int] | None:
        return _offset_affine_interval(
            value,
            tuple((start, start + extent - 1) for start, extent in zip(loop_starts, loop_extents)),
        )

    stores = tuple(instr for instr in memory if instr.op is LinearOp.STORE)
    if len(stores) != len(kernel.output_buffer_ids):
        _fail("parallel candidate must store every output exactly once")
    store_counts = {buffer_id: 0 for buffer_id in kernel.output_buffer_ids}
    expected_output_coefficients = tuple(
        _product(output_extents[index + 1:]) for index in range(len(output_extents))
    )
    output_index = {value_id: index for index, value_id in enumerate(output_loop_ids)}
    for instr in memory:
        attrs = instr.attrs
        assert isinstance(attrs, (LoadAttrs, StoreAttrs))
        if attrs.bounds is not BoundsPolicy.ERROR or attrs.has_mask:
            _fail("parallel candidate memory accesses must be unmasked ERROR accesses")
        proof = proof_by_id[instr.id]
        if proof.buffer_id != attrs.buffer_id or proof.bounds is not BoundsPolicy.ERROR or proof.kind is not MemoryProofKind.SCHEDULE_BOUNDS or proof.guard_instruction_id is not None or proof.extent <= 0:
            _fail("parallel candidate requires matching ERROR and SCHEDULE_BOUNDS proofs")
        if instr.op is LinearOp.STORE:
            if attrs.buffer_id not in store_counts:
                _fail("parallel candidate stores an undeclared output")
            store_counts[attrs.buffer_id] += 1
        offset = summarize(instr.operands[0]) if instr.operands else None
        if offset is None:
            _fail("parallel candidate memory offsets must be affine integer SSA values")
        offset_interval = interval(offset)
        if offset_interval is None:
            _fail("parallel candidate memory offset exceeds int64 range")
        if instr.op is LinearOp.LOAD:
            if offset_interval[0] < 0 or offset_interval[1] >= proof.extent:
                _fail("parallel candidate LOAD offset is outside its proven extent")
        else:
            if tuple(active_loop_ids[memory_positions[instr.id]]) != output_loop_ids:
                _fail("parallel candidate STORE must be inside every output loop and outside reductions")
            expected_all = tuple(
                expected_output_coefficients[output_index[value_id]] if value_id in output_index else 0
                for value_id in loop_result_ids
            )
            if offset.constant != 0 or offset.coefficients != expected_all or proof.extent != total_output_extent:
                _fail("parallel candidate STORE offset is not canonical flattening")
            if offset_interval != (0, total_output_extent - 1):
                _fail("parallel candidate STORE does not cover its proven extent exactly")
    if any(count != 1 for count in store_counts.values()):
        _fail("parallel candidate outputs must be stored exactly once")
    return LinearParallelFacts(candidate.id, candidate.result.id, tuple(instr.id for instr in memory))


def _validate_lifecycle(
    instr: LinearInstr,
    operand_types: list[ValueType],
    result: Result | None,
    open_loops: list[tuple[int, int, int]],
    accumulators: dict[int, _AccumulatorState],
    loop_positions: dict[int, list[int]],
    position: int,
    lane_shapes: set[tuple[int, ...]],
) -> None:
    op = instr.op
    acc = instr.accumulator
    if op is LinearOp.REDUCE_INIT:
        assert isinstance(instr.attrs, ReduceInitAttrs)
        attrs = instr.attrs
        if instr.operands or result is not None or not attrs.axis_ids or len(set(attrs.axis_ids)) != len(attrs.axis_ids):
            _fail("REDUCE_INIT has invalid operands, result, or axis_ids")
        if (
            type(attrs.op) is not ReduceOp
            or type(attrs.value_type) is not ValueType
            or (attrs.value_type.shape and attrs.value_type.shape not in lane_shapes)
            or not _literal_ok(attrs.identity, attrs.value_type.dtype, exact=True)
        ):
            _fail("REDUCE_INIT has invalid state type or identity")
        assert acc is not None
        if any(axis not in loop_positions or not any(item > position for item in loop_positions[axis]) for axis in attrs.axis_ids):
            _fail("REDUCE_INIT axis_ids must name later serial loops")
        if any(open_axis in attrs.axis_ids for open_axis, _, _ in open_loops):
            _fail("REDUCE_INIT must occur outside its reduction loops")
        accumulators[acc] = _ReduceAccumulatorState(
            attrs.value_type, attrs.axis_ids, position, set()
        )
        return
    if op is LinearOp.ARG_REDUCE_INIT:
        assert isinstance(instr.attrs, ArgReduceInitAttrs)
        attrs = instr.attrs
        if instr.operands or result is not None or not attrs.axis_ids or len(set(attrs.axis_ids)) != len(attrs.axis_ids):
            _fail("ARG_REDUCE_INIT has invalid operands, result, or axis_ids")
        if (
            type(attrs.value_type) is not ValueType
            or type(attrs.index_type) is not ValueType
            or attrs.value_type.shape != attrs.index_type.shape
            or (attrs.value_type.shape and attrs.value_type.shape not in lane_shapes)
            or _kind(attrs.index_type.dtype) != "integer"
            or not _literal_ok(attrs.value_identity, attrs.value_type.dtype, exact=True)
            or not _literal_ok(attrs.index_identity, attrs.index_type.dtype, exact=True)
            or attrs.tie_break is not TieBreak.FIRST
        ):
            _fail("ARG_REDUCE_INIT has invalid state types, identities, or tie break")
        assert acc is not None
        if any(axis not in loop_positions or not any(item > position for item in loop_positions[axis]) for axis in attrs.axis_ids):
            _fail("ARG_REDUCE_INIT axis_ids must name later serial loops")
        if any(open_axis in attrs.axis_ids for open_axis, _, _ in open_loops):
            _fail("ARG_REDUCE_INIT must occur outside its reduction loops")
        accumulators[acc] = _ArgReduceAccumulatorState(
            attrs.value_type, attrs.index_type, attrs.axis_ids, position, set()
        )
        return
    if acc is None or acc not in accumulators:
        _fail("reduction instruction references an unknown accumulator")
    state = accumulators[acc]
    if state.finalized:
        _fail("reduction accumulator was already finalized")
    axes = state.axes
    open_axis_ids = tuple(item[0] for item in open_loops)
    if op in {LinearOp.REDUCE_UPDATE, LinearOp.ARG_REDUCE_UPDATE}:
        if not all(axis in open_axis_ids for axis in axes) or open_axis_ids[-len(axes):] != axes:
            _fail("reduction UPDATE must be inside every declared axis loop")
        if op is LinearOp.REDUCE_UPDATE:
            if not isinstance(state, _ReduceAccumulatorState) or len(operand_types) != 1 or operand_types[0] != state.value_type or result is not None:
                _fail("REDUCE_UPDATE state or operand type is invalid")
        else:
            if not isinstance(state, _ArgReduceAccumulatorState) or len(operand_types) != 2 or operand_types[0] != state.value_type or operand_types[1] != state.index_type or result is not None:
                _fail("ARG_REDUCE_UPDATE state or operand types are invalid")
        state.updated = True
        return
    if state.opened_axes != set(axes):
        _fail("reduction FINAL occurs before every declared axis loop has run")
    if open_axis_ids and any(axis in open_axis_ids for axis in axes):
        _fail("reduction FINAL must occur after its axis loops close")
    if op is LinearOp.REDUCE_FINAL:
        if not isinstance(state, _ReduceAccumulatorState) or instr.operands or result is None or result.type != state.value_type:
            _fail("REDUCE_FINAL state, operands, or result type is invalid")
    elif op is LinearOp.ARG_REDUCE_FINAL:
        if not isinstance(state, _ArgReduceAccumulatorState) or instr.operands or result is None or result.type != state.index_type:
            _fail("ARG_REDUCE_FINAL state, operands, or result type is invalid")
    else:  # pragma: no cover
        _fail("invalid reduction lifecycle opcode")
    state.finalized = True
