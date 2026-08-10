"""Correctness-first ordinary renderer for the closed Linear Kernel IR.

This module deliberately does not import Triton.  It emits a real Python
module which imports Triton only when the returned source is imported.  The
renderer is intentionally conservative: Phase 3 recognizes only one explicit
direct vector-block dot form and records every fallback/selection decision in
immutable metadata rather than making an optimization claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isinf, isnan

import numpy as np

from core.tensor.dtypes import (
    is_bfloat16_dtype,
    is_float_dtype,
    is_integer_dtype,
    reduction_accumulator_dtype,
)
from schedule.kernel.linear.schema import (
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
    StoreAttrs,
    TieBreak,
    ValueType,
)
from schedule.kernel.linear.validate import validate_linear_kernel

TRITON_KERNEL_SYMBOL = "kernel"
STATUS_ASSERT = 1
STATUS_DIVIDE_BY_ZERO = 2
STATUS_CAST = 3
STATUS_BOUNDS = 4


class TritonCapabilityError(RuntimeError):
    """Raised when valid Linear IR is outside this renderer's ABI."""


@dataclass(frozen=True, slots=True)
class TritonBufferMetadata:
    """Ordered static metadata for one input or output pointer."""

    buffer_id: int
    dtype: np.dtype
    extent: int


@dataclass(frozen=True, slots=True)
class TritonLoweringDiagnostic:
    """Stable diagnostic for ordinary fallback or bounded dot lowering."""

    dot_selected: bool
    dot_reason: str
    lowering: str = "ordinary"


@dataclass(frozen=True, slots=True)
class RenderedTritonKernel:
    """Immutable source and ABI metadata returned by :func:`render_triton_kernel`."""

    source: str
    symbol: str
    input_buffers: tuple[TritonBufferMetadata, ...]
    output_buffers: tuple[TritonBufferMetadata, ...]
    grid: tuple[int, ...]
    lane_block: int
    error_capable: bool
    dot_selected: bool
    dot_reason: str
    diagnostic: TritonLoweringDiagnostic
    program_extents: tuple[int, ...]
    precision: str
    recognized_matmul: str | None

    @property
    def diagnostics(self) -> str:
        """Stable string form accepted by the compiler/resource boundary."""
        return f"lowering={self.diagnostic.lowering}; dot={self.diagnostic.dot_reason}"

    @property
    def error_capability(self) -> bool:
        """Compatibility spelling used by resource metadata normalizers."""
        return self.error_capable


_TRITON_HELPERS = r'''
@triton.jit
def _smol_error(error_ptr, code, mask=True, vector: tl.constexpr = False):
    """Publish only the first error category."""
    # Triton 3.6-3.7's atomic_cas has no mask operand.  Reduce the lane predicate
    # to one scalar branch so every issued atomic is the exact first-wins ABI
    # operation and masked lanes never touch an invalid pointer.
    if vector:
        active = tl.reduce(mask, axis=None, combine_fn=_smol_or)
    else:
        active = mask
    if active != 0:
        tl.atomic_cas(error_ptr, 0, code)


@triton.jit
def _smol_floor_div(left, right, error_ptr, active=True, vector: tl.constexpr = False):
    zero = right == 0
    safe_right = tl.where(zero, 1, right)
    _smol_error(error_ptr, 2, zero & active, vector=vector)
    quotient = left // safe_right
    remainder = left - quotient * safe_right
    adjust = (remainder != 0) & ((remainder < 0) != (safe_right < 0))
    return tl.where(adjust, quotient - 1, quotient)


@triton.jit
def _smol_floor_mod(left, right, error_ptr, active=True, vector: tl.constexpr = False):
    zero = right == 0
    safe_right = tl.where(zero, 1, right)
    _smol_error(error_ptr, 2, zero & active, vector=vector)
    quotient = left // safe_right
    remainder = left - quotient * safe_right
    adjust = (remainder != 0) & ((remainder < 0) != (safe_right < 0))
    quotient = tl.where(adjust, quotient - 1, quotient)
    return left - quotient * safe_right


@triton.jit
def _smol_maximum(left, right):
    left_nan = left != left
    right_nan = right != right
    # NaN propagates, and the right operand wins equality.
    ordered = tl.where(left < right, right, tl.where(left == right, right, left))
    return tl.where(left_nan, left, tl.where(right_nan, right, ordered))


@triton.jit
def _smol_minimum(left, right):
    left_nan = left != left
    right_nan = right != right
    ordered = tl.where(left > right, right, tl.where(left == right, right, left))
    return tl.where(left_nan, left, tl.where(right_nan, right, ordered))


@triton.jit
def _smol_or(left, right):
    return left | right


@triton.jit
def _smol_reduce_max_nan(left, right):
    """Associative max combine with explicit NaN propagation."""
    left_nan = left != left
    right_nan = right != right
    ordered = tl.where(left < right, right, tl.where(left == right, right, left))
    return tl.where(left_nan, left, tl.where(right_nan, right, ordered))


@triton.jit
def _smol_argmax_first(
    left_value, left_index, left_position,
    right_value, right_index, right_position,
):
    """Argmax combine: numbers beat NaNs; ties choose the lowest position."""
    left_nan = left_value != left_value
    right_nan = right_value != right_value
    equal = (~left_nan) & (~right_nan) & (right_value == left_value)
    both_nan = left_nan & right_nan
    right_better = (
        (left_nan & (~right_nan))
        | ((~left_nan) & (~right_nan) & (right_value > left_value))
        | (equal & (right_position < left_position))
        | (both_nan & (right_position < left_position))
    )
    return (
        tl.where(right_better, right_value, left_value),
        tl.where(right_better, right_index, left_index),
        tl.where(right_better, right_position, left_position),
    )
'''


_DTYPE_TOKENS: dict[str, str] = {
    "bool": "tl.int1",
    "int8": "tl.int8",
    "int16": "tl.int16",
    "int32": "tl.int32",
    "int64": "tl.int64",
    "uint8": "tl.uint8",
    "uint16": "tl.uint16",
    "uint32": "tl.uint32",
    "uint64": "tl.uint64",
    "float16": "tl.float16",
    "float32": "tl.float32",
    "float64": "tl.float64",
    "bfloat16": "tl.bfloat16",
}


def _dtype_token(dtype: np.dtype) -> str:
    dtype = np.dtype(dtype)
    if is_bfloat16_dtype(dtype):
        return "tl.bfloat16"
    try:
        return _DTYPE_TOKENS[dtype.name]
    except KeyError as error:
        raise TritonCapabilityError(f"unsupported Triton dtype {dtype.name}") from error


def _dtype_name(dtype: np.dtype) -> str:
    return "bfloat16" if is_bfloat16_dtype(dtype) else np.dtype(dtype).name


def _literal(value: object) -> str:
    if type(value) is bool:
        return "True" if value else "False"
    if type(value) is int:
        return str(value)
    if type(value) is float:
        if isnan(value):
            return "float('nan')"
        if isinf(value):
            return "float('-inf')" if value < 0 else "float('inf')"
        return repr(value)
    raise TritonCapabilityError(f"unsupported scalar literal {value!r}")


def _shape_text(shape: tuple[int, ...]) -> str:
    shape = tuple(1 << (dim - 1).bit_length() for dim in shape)
    if len(shape) == 1:
        return f"({shape[0]},)"
    return repr(shape)


def _shape_mask(shape: tuple[int, ...]) -> str | None:
    padded = tuple(1 << (dim - 1).bit_length() for dim in shape)
    if padded == shape:
        return None
    parts: list[str] = []
    for axis, (dim, physical) in enumerate(zip(shape, padded)):
        values = f"tl.arange(0, {physical})"
        if len(shape) > 1:
            reshape = [1] * len(shape)
            reshape[axis] = physical
            values = f"tl.reshape({values}, {tuple(reshape)!r})"
            values = f"tl.broadcast_to({values}, {_shape_text(shape)})"
        parts.append(f"({values} < {dim})")
    return "(" + " & ".join(parts) + ")"


def _result_type(instr: LinearInstr) -> ValueType:
    if instr.result is None:
        raise TritonCapabilityError(f"{instr.op.name} has no result")
    return instr.result.type


def _is_float_to_integer(source: np.dtype, destination: np.dtype) -> bool:
    return is_float_dtype(source) and is_integer_dtype(destination)


def _error_capable(kernel: LinearKernelIR, value_types: dict[int, ValueType]) -> bool:
    for instr in kernel.instructions:
        if instr.op is LinearOp.ASSERT:
            return True
        if instr.op in {LinearOp.LOAD, LinearOp.STORE}:
            proof = next(
                (item for item in kernel.memory_proofs if item.instruction_id == instr.id),
                None,
            )
            if proof is not None and proof.extent == 0 and proof.bounds in {
                BoundsPolicy.ERROR,
                BoundsPolicy.CLAMP,
            }:
                return True
        if (
            instr.op is LinearOp.ALU
            and isinstance(instr.attrs, ALUAttrs)
            and instr.attrs.op in {ALUOp.DIV, ALUOp.MOD}
        ):
            result = _result_type(instr)
            if is_integer_dtype(result.dtype):
                return True
        if instr.op is LinearOp.CAST and instr.operands:
            result = _result_type(instr)
            if _is_float_to_integer(value_types[instr.operands[0]].dtype, result.dtype):
                return True
    return False


def _ordered_buffers(
    kernel: LinearKernelIR,
    value_types: dict[int, ValueType],
) -> tuple[tuple[TritonBufferMetadata, ...], tuple[TritonBufferMetadata, ...]]:
    by_id: dict[int, TritonBufferMetadata] = {}
    for instr in kernel.instructions:
        proof = next((item for item in kernel.memory_proofs if item.instruction_id == instr.id), None)
        if instr.op is LinearOp.LOAD:
            attrs = instr.attrs
            assert isinstance(attrs, LoadAttrs)
            if instr.result is None or proof is None:
                raise TritonCapabilityError(f"LOAD {instr.id} lacks a validated proof/result")
            dtype = instr.result.type.dtype
            buffer_id = attrs.buffer_id
        elif instr.op is LinearOp.STORE:
            attrs = instr.attrs
            assert isinstance(attrs, StoreAttrs)
            if len(instr.operands) < 2 or proof is None:
                raise TritonCapabilityError(f"STORE {instr.id} lacks a validated proof/value")
            dtype = value_types[instr.operands[1]].dtype
            buffer_id = attrs.buffer_id
        else:
            continue
        candidate = TritonBufferMetadata(buffer_id, np.dtype(dtype), proof.extent)
        previous = by_id.get(buffer_id)
        if previous is not None and previous != candidate:
            raise TritonCapabilityError(f"buffer {buffer_id} has inconsistent dtype or extent")
        by_id[buffer_id] = candidate

    def ordered(ids: tuple[int, ...]) -> tuple[TritonBufferMetadata, ...]:
        missing = [buffer_id for buffer_id in ids if buffer_id not in by_id]
        if missing:
            raise TritonCapabilityError(
                "declared buffer has no typed memory access: "
                + ",".join(map(str, missing))
            )
        return tuple(by_id[buffer_id] for buffer_id in ids)

    return ordered(kernel.input_buffer_ids), ordered(kernel.output_buffer_ids)


@dataclass(frozen=True, slots=True)
class _DotMatch:
    selected: bool
    reason: str
    signature: str | None = None
    k: int = 0
    dtype: np.dtype | None = None
    lhs_load: LinearInstr | None = None
    rhs_load: LinearInstr | None = None
    product: LinearInstr | None = None
    reduction: LinearInstr | None = None
    final_cast: LinearInstr | None = None
    output_store: LinearInstr | None = None
    index_value_id: int | None = None
    precision: str = "fast"


def _dot_options(options: object | None) -> tuple[bool, str]:
    enabled = True if options is None else bool(getattr(options, "enable_dot", True))
    precision = "fast" if options is None else str(getattr(options, "precision", "fast"))
    if precision not in {"fast", "strict"}:
        precision = "fast"
    return enabled, precision


def _dot_match(
    kernel: LinearKernelIR,
    value_types: dict[int, ValueType],
    options: object | None,
) -> _DotMatch:
    """Recognize only the small, explicit vector-block dot contract.

    The production matmul lowering currently emits flattened scalar loops, so
    it intentionally remains fallback.  This first bounded form is a valid
    manually constructible Linear IR contraction: two K-lane loads, an exact
    multiply/reduce epilogue, and one scalar store.  The emitted dot expands
    those vectors to a 1xK by Kx1 blocked contraction.
    """
    enabled, precision = _dot_options(options)
    if not enabled:
        return _DotMatch(False, "dot-disabled-by-options", precision=precision)

    instructions = kernel.instructions
    loads = tuple(instr for instr in instructions if instr.op is LinearOp.LOAD)
    stores = tuple(instr for instr in instructions if instr.op is LinearOp.STORE)
    axis_reductions = tuple(instr for instr in instructions if instr.op is LinearOp.REDUCE_AXIS)
    products = tuple(
        instr
        for instr in instructions
        if instr.op is LinearOp.ALU
        and isinstance(instr.attrs, ALUAttrs)
        and instr.attrs.op is ALUOp.MUL
    )
    if not (len(loads) == 2 and len(stores) == 1 and len(axis_reductions) == 1 and len(products) == 1):
        if any(instr.op is LinearOp.REDUCE_INIT for instr in instructions) and products:
            return _DotMatch(False, "unrecognized-flat-index", precision=precision)
        return _DotMatch(False, "not-yet-recognized", precision=precision)
    if kernel.program_rank or any(
        instr.op in {LinearOp.LOOP_BEGIN, LinearOp.LOOP_END, LinearOp.PROGRAM_ID, LinearOp.ASSERT}
        for instr in instructions
    ):
        return _DotMatch(False, "unrecognized-flat-index", precision=precision)

    iotas = tuple(instr for instr in instructions if instr.op is LinearOp.IOTA)
    if len(iotas) != 1 or iotas[0].result is None:
        return _DotMatch(False, "unrecognized-flat-index", precision=precision)
    iota = iotas[0]
    assert iota.result is not None
    iota_attrs = iota.attrs
    assert isinstance(iota_attrs, IotaAttrs)
    if iota_attrs.start != 0 or iota_attrs.step != 1 or iota.result.type.shape != (iota_attrs.stop,):
        return _DotMatch(False, "unrecognized-flat-index", precision=precision)
    k = iota_attrs.stop
    if k < 16:
        return _DotMatch(False, "k<16", k=k, precision=precision)
    if k % 16:
        return _DotMatch(False, "non-tensorcore-tile", k=k, precision=precision)
    if k & (k - 1):
        return _DotMatch(False, "non-power-of-two-k", k=k, precision=precision)

    load_results = [instr.result for instr in loads]
    if any(result is None for result in load_results):
        return _DotMatch(False, "reduction-semantics-not-proven", k=k, precision=precision)
    load_results = [result for result in load_results if result is not None]
    if any(result.type.shape != (k,) for result in load_results):
        return _DotMatch(False, "unrecognized-flat-index", k=k, precision=precision)
    dtypes = [result.type.dtype for result in load_results]
    if dtypes[0] != dtypes[1]:
        return _DotMatch(False, "mixed-dtype", k=k, precision=precision)
    dtype = np.dtype(dtypes[0])
    if dtype.name not in {"float16", "float32", "bfloat16"} and not is_bfloat16_dtype(dtype):
        return _DotMatch(False, "unsupported-dot-dtype", k=k, dtype=dtype, precision=precision)

    if any(
        not isinstance(instr.attrs, LoadAttrs)
        or instr.attrs.has_mask
        or instr.attrs.has_other
        or instr.attrs.bounds is not BoundsPolicy.ERROR
        or len(instr.operands) != 1
        or instr.operands[0] != iota.result.id
        for instr in loads
    ):
        return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)
    proofs = {proof.instruction_id: proof for proof in kernel.memory_proofs}
    if any(
        instr.id not in proofs
        or proofs[instr.id].kind is not MemoryProofKind.SCHEDULE_BOUNDS
        or proofs[instr.id].bounds is not BoundsPolicy.ERROR
        or proofs[instr.id].extent != k
        for instr in loads
    ):
        return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)

    product = products[0]
    reduction = axis_reductions[0]
    product_result = _result_type(product)
    reduction_result = _result_type(reduction)
    if not isinstance(product.attrs, ALUAttrs) or len(product.operands) != 2:
        return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)
    load_ids = {result.id for result in load_results}
    cast_by_source = {
        instr.operands[0]: instr
        for instr in instructions
        if instr.op is LinearOp.CAST and len(instr.operands) == 1 and instr.result is not None
    }
    low_precision = dtype.name in {"float16", "bfloat16"} or is_bfloat16_dtype(dtype)
    if low_precision:
        casts = [cast_by_source.get(result.id) for result in load_results]
        if any(
            cast is None
            or not isinstance(cast.attrs, CastAttrs)
            or cast.attrs.dtype != np.dtype(np.float32)
            for cast in casts
        ):
            return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)
        cast_ids = {cast.result.id for cast in casts if cast is not None and cast.result is not None}
        if set(product.operands) != cast_ids or product_result.dtype != np.dtype(np.float32):
            return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)
    else:
        if set(product.operands) != load_ids or product_result.dtype != dtype:
            return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)
    assert reduction.result is not None
    if (
        not isinstance(reduction.attrs, ReduceAxisAttrs)
        or reduction.attrs.op is not ReduceOp.SUM
        or reduction.attrs.axis != 0
        or reduction.attrs.identity != 0
        or reduction.operands != (product.result.id if product.result is not None else -1,)
        or reduction_result.shape != ()
        or reduction_result.dtype != product_result.dtype
    ):
        return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)

    store = stores[0]
    store_attrs = store.attrs
    if not isinstance(store_attrs, StoreAttrs) or len(store.operands) != 2:
        return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)
    if (
        tuple(instr.attrs.buffer_id for instr in loads if isinstance(instr.attrs, LoadAttrs)) != kernel.input_buffer_ids
        or kernel.output_buffer_ids != (store_attrs.buffer_id,)
    ):
        return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)
    constants = {
        instr.result.id: instr.attrs.value
        for instr in instructions
        if instr.op is LinearOp.CONST and instr.result is not None and isinstance(instr.attrs, ConstAttrs)
    }
    output_offset = constants.get(store.operands[0])
    if output_offset != 0 or store_attrs.has_mask:
        return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)
    final_cast = next(
        (
            instr
            for instr in instructions
            if instr.op is LinearOp.CAST
            and instr.operands == (reduction.result.id,)
            and instr.result is not None
        ),
        None,
    )
    stored_value = final_cast.result.id if final_cast is not None and final_cast.result is not None else reduction.result.id
    if store.operands[1] != stored_value or store_attrs.bounds is not BoundsPolicy.ERROR:
        return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)
    output_type = value_types[stored_value]
    if output_type.shape:
        return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)
    if low_precision:
        if final_cast is None:
            if output_type.dtype != np.dtype(np.float32):
                return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)
        elif not isinstance(final_cast.attrs, CastAttrs) or final_cast.attrs.dtype != dtype:
            return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)
    elif output_type.dtype != dtype:
        return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)
    output_proof = proofs.get(store.id)
    if output_proof is None or output_proof.extent != 1 or output_proof.bounds is not BoundsPolicy.ERROR:
        return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)

    expected_cast_ids = {cast.id for cast in cast_by_source.values()}
    if final_cast is not None:
        expected_cast_ids.add(final_cast.id)
    if any(instr.op is LinearOp.CAST and instr.id not in expected_cast_ids for instr in instructions):
        return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)
    output_offset_ids = {store.operands[0]}
    if any(
        instr.op is LinearOp.CONST
        and instr.result is not None
        and instr.result.id not in output_offset_ids
        for instr in instructions
    ):
        return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)
    if len(kernel.memory_proofs) != 3:
        return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)
    allowed = {iota.id, *(instr.id for instr in loads), product.id, reduction.id, store.id}
    allowed.update(expected_cast_ids)
    if final_cast is not None:
        allowed.add(final_cast.id)
    allowed.update(instr.id for instr in instructions if instr.op is LinearOp.CONST)
    if any(instr.id not in allowed for instr in instructions):
        return _DotMatch(False, "reduction-semantics-not-proven", k=k, dtype=dtype, precision=precision)
    signature = f"direct-vector-dot:m=1,n=1,k={k},dtype={_dtype_name(dtype)},out={_dtype_name(output_type.dtype)}"
    return _DotMatch(
        True,
        "direct-vector-dot",
        signature,
        k,
        dtype,
        loads[0],
        loads[1],
        product,
        reduction,
        final_cast,
        store,
        iota.result.id,
        precision,
    )


class _Writer:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.indent = 0

    def line(self, text: str = "") -> None:
        self.lines.append("    " * self.indent + text)

    def push(self) -> None:
        self.indent += 1

    def pop(self) -> None:
        if self.indent == 0:
            raise TritonCapabilityError("renderer indentation underflow")
        self.indent -= 1

    def render(self) -> str:
        return "\n".join(self.lines)


class _Renderer:
    def __init__(
        self,
        kernel: LinearKernelIR,
        input_buffers: tuple[TritonBufferMetadata, ...],
        output_buffers: tuple[TritonBufferMetadata, ...],
    ) -> None:
        self.kernel = kernel
        self.input_buffers = input_buffers
        self.output_buffers = output_buffers
        self.writer = _Writer()
        self.value_types = {
            instr.result.id: instr.result.type
            for instr in kernel.instructions
            if instr.result is not None
        }
        self.values: dict[int, str] = {}
        self.value_masks: dict[int, str] = {}
        self.accumulators: dict[int, tuple[str, ...]] = {}
        self.accumulator_defs: dict[int, LinearInstr] = {}
        self.proofs = {proof.instruction_id: proof for proof in kernel.memory_proofs}
        self.bounds_guard_ids = {
            proof.guard_instruction_id
            for proof in kernel.memory_proofs
            if proof.kind is MemoryProofKind.ERROR_ASSERT
            and proof.guard_instruction_id is not None
        }
        self.instruction_by_id = {instr.id: instr for instr in kernel.instructions}
        self.input_pointer_names = {
            buffer.buffer_id: f"in_{buffer.buffer_id}" for buffer in input_buffers
        }
        self.output_pointer_names = {
            buffer.buffer_id: f"out_{buffer.buffer_id}" for buffer in output_buffers
        }
        self.result_instructions = {
            instr.result.id: instr
            for instr in kernel.instructions
            if instr.result is not None
        }
        self.condition_prerequisites: dict[int, frozenset[int]] = {}
        self.guard_terms: dict[int, set[tuple[int, bool]]] = {}
        self._build_select_guards()

    def _build_select_guards(self) -> None:
        """Recover branch masks for pure dependencies of SELECT operands."""
        visiting: set[tuple[int, int, bool]] = set()
        closure_cache: dict[int, frozenset[int]] = {}

        def prerequisite_closure(value_id: int, active: set[int]) -> frozenset[int]:
            """Return the values needed before ``value_id`` can be defined."""
            cached = closure_cache.get(value_id)
            if cached is not None:
                return cached
            if value_id in active:
                # Linear IR is expected to be acyclic.  Keeping the current
                # value in a cycle's closure makes the defensive behavior
                # deterministic without recursing forever.
                return frozenset({value_id})
            active.add(value_id)
            closure = {value_id}
            defining = self.result_instructions.get(value_id)
            if defining is not None:
                for operand in defining.operands:
                    closure.update(prerequisite_closure(operand, active))
            active.remove(value_id)
            result = frozenset(closure)
            closure_cache[value_id] = result
            return result

        def mark(value_id: int, condition_id: int, negated: bool) -> None:
            prerequisites = self.condition_prerequisites[condition_id]
            # Branch choice is not available while defining its condition.
            # Skip the complete prerequisite subtree, not just the condition
            # value, so masks can never self-reference or guard their inputs.
            if value_id in prerequisites:
                return
            key = (value_id, condition_id, negated)
            if key in visiting:
                return
            visiting.add(key)
            self.guard_terms.setdefault(value_id, set()).add((condition_id, negated))
            defining = self.result_instructions.get(value_id)
            if defining is not None:
                for operand in defining.operands:
                    mark(operand, condition_id, negated)
            visiting.remove(key)

        for instr in self.kernel.instructions:
            if instr.op is not LinearOp.SELECT:
                continue
            condition, true_value, false_value = instr.operands
            self.condition_prerequisites[condition] = prerequisite_closure(condition, set())
            mark(true_value, condition, False)
            mark(false_value, condition, True)

        # Defensive invariant: even malformed/cyclic hand-built IR must not
        # produce a value guarded by its own SELECT condition.
        for value_id, terms in self.guard_terms.items():
            terms.difference_update(
                (condition_id, negated)
                for condition_id, negated in tuple(terms)
                if condition_id == value_id
            )
            assert all(condition_id != value_id for condition_id, _ in terms)

    def _active_mask_for_value(self, value_id: int) -> str:
        terms = self.guard_terms.get(value_id)
        if not terms:
            return "True"
        for condition_id, _ in terms:
            if (condition_id, True) in terms and (condition_id, False) in terms:
                return "True"
        rendered = []
        for condition_id, negated in sorted(terms):
            # A SELECT condition may be emitted after a dependency that is
            # being guarded.  SSA names are deterministic, so a forward
            # reference here is still the correct generated source name.
            condition = self.values.get(condition_id, f"v_{condition_id}")
            rendered.append(f"~({condition})" if negated else f"({condition})")
        return "(" + " | ".join(rendered) + ")"

    def _active_mask_for_instruction(self, instr: LinearInstr) -> str:
        if instr.result is None:
            return "True"
        return self._active_mask_for_value(instr.result.id)

    def _active_mask_is_vector(self, instr: LinearInstr) -> bool:
        """Whether a guarded scalar expression has a lane-valued predicate."""
        if instr.result is None:
            return False
        return any(
            self.value_types[condition_id].shape
            for condition_id, _ in self.guard_terms.get(instr.result.id, ())
        )

    def _inherit_mask(self, instr: LinearInstr, operand_ids: tuple[int, ...] | None = None) -> None:
        if instr.result is None:
            return
        operands = instr.operands if operand_ids is None else operand_ids
        masks = [self.value_masks[item] for item in operands if item in self.value_masks]
        if masks:
            # Keep each inherited predicate grouped.  A branch-derived
            # ``a | b`` term must not become ``a | (b & c)`` when another
            # operand contributes a mask.
            self.value_masks[instr.result.id] = "(" + " & ".join(
                f"({mask})" for mask in masks
            ) + ")"

    def value(self, value_id: int) -> str:
        try:
            return self.values[value_id]
        except KeyError as error:
            raise TritonCapabilityError(f"value %{value_id} was not emitted") from error

    def result_name(self, instr: LinearInstr) -> str:
        assert instr.result is not None
        name = f"v_{instr.result.id}"
        self.values[instr.result.id] = name
        return name

    def _typed(self, expression: str, dtype: np.dtype) -> str:
        return f"({expression}).to({_dtype_token(dtype)})"

    def _zero(self, dtype: np.dtype, shape: tuple[int, ...] = ()) -> str:
        shape_text = _shape_text(shape)
        return f"tl.full({shape_text}, 0, dtype={_dtype_token(dtype)})"

    def _constant(self, value: object, dtype: np.dtype) -> str:
        return f"tl.full((), {_literal(value)}, dtype={_dtype_token(dtype)})"

    def _identity(self, value: object, dtype: np.dtype, shape: tuple[int, ...]) -> str:
        """Emit a scalar or lane-shaped reduction identity."""
        if not shape:
            return self._constant(value, dtype)
        return f"tl.full({_shape_text(shape)}, {_literal(value)}, dtype={_dtype_token(dtype)})"

    def _cast(
        self,
        expression: str,
        source: np.dtype,
        destination: np.dtype,
        shape: tuple[int, ...] = (),
        active: str = "True",
        vector: bool | None = None,
    ) -> str:
        source = np.dtype(source)
        destination = np.dtype(destination)
        if vector is None:
            vector = bool(shape)
        if source == destination:
            return expression
        if is_integer_dtype(destination) and is_float_dtype(source):
            info = np.iinfo(destination)
            # For float64 -> uint64, valid finite source values are >= 0 and
            # < 2**64.  float64 cannot represent every uint64 integer, but
            # every representable source in that interval is convertible; do
            # not silently clamp out-of-range values.
            source_expr = (
                f"({expression}).to(tl.float32)"
                if source.itemsize < 8
                else f"({expression})"
            )
            finite = f"({source_expr} == {source_expr})"
            finite += f" & (tl.abs({source_expr}) != float('inf'))"
            if destination.kind == "u":
                lower = "0"
                lower_operator = ">="
            elif destination.itemsize == 8:
                # The signed 64-bit minimum is exactly representable, while
                # min-1 rounds back to it in IEEE float64.
                lower = repr(float(int(info.min)))
                lower_operator = ">="
            else:
                lower = repr(float(int(info.min) - 1))
                lower_operator = ">"
            upper = repr(float(int(info.max) + 1))
            valid = f"{finite} & ({source_expr} {lower_operator} {lower}) & ({source_expr} < {upper})"
            safe = f"tl.where({valid}, {source_expr}, 0.0)"
            return (
                f"(_smol_checked_cast({safe}, {valid}, error_ptr, {_dtype_token(destination)}, active={active}, vector={vector}))"
            )
        if destination.kind == "b":
            return f"(({expression}) != 0).to(tl.int1)"
        return self._typed(expression, destination)

    def _emit_alu(self, instr: LinearInstr) -> None:
        attrs = instr.attrs
        assert isinstance(attrs, ALUAttrs)
        result = _result_type(instr)
        name = self.result_name(instr)
        operands = [self.value(item) for item in instr.operands]
        dtype = result.dtype
        if len(operands) == 1:
            operand = operands[0]
            if is_integer_dtype(dtype) and dtype.itemsize < 8:
                wide = "tl.int64" if dtype.kind == "i" else "tl.uint64"
                operand = f"({operand}).to({wide})"
            if is_bfloat16_dtype(dtype) or (
                dtype == np.dtype("float16")
                and attrs.op in {
                    ALUOp.EXP,
                    ALUOp.LOG,
                    ALUOp.RSQRT,
                    ALUOp.SIN,
                    ALUOp.COS,
                }
            ):
                operand = f"({operand}).to(tl.float32)"
            operation = {
                ALUOp.NEG: f"-({operand})",
                ALUOp.EXP: f"tl.exp({operand})",
                ALUOp.LOG: f"tl.log({operand})",
                ALUOp.RSQRT: f"tl.rsqrt({operand})",
                ALUOp.SIN: f"tl.sin({operand})",
                ALUOp.COS: f"tl.cos({operand})",
            }.get(attrs.op)
            if operation is None:
                raise TritonCapabilityError(f"no unary renderer for {attrs.op.name}")
        else:
            left, right = operands
            if is_integer_dtype(dtype) and dtype.itemsize < 8:
                wide = "tl.int64" if dtype.kind == "i" else "tl.uint64"
                left = f"({left}).to({wide})"
                right = f"({right}).to({wide})"
            if is_integer_dtype(dtype) and attrs.op in {ALUOp.DIV, ALUOp.MOD}:
                helper = "_smol_floor_div" if attrs.op is ALUOp.DIV else "_smol_floor_mod"
                operation = (
                    f"{helper}({left}, {right}, error_ptr, "
                    f"active={self._active_mask_for_instruction(instr)}, "
                    f"vector={bool(result.shape) or self._active_mask_is_vector(instr)})"
                )
            else:
                if is_bfloat16_dtype(dtype):
                    left = f"({left}).to(tl.float32)"
                    right = f"({right}).to(tl.float32)"
                operation = {
                    ALUOp.ADD: f"({left}) + ({right})",
                    ALUOp.SUB: f"({left}) - ({right})",
                    ALUOp.MUL: f"({left}) * ({right})",
                    ALUOp.MAXIMUM: f"_smol_maximum({left}, {right})",
                    ALUOp.MINIMUM: f"_smol_minimum({left}, {right})",
                    ALUOp.DIV: f"({left}) / ({right})",
                    ALUOp.MOD: f"({left}) % ({right})",
                }.get(attrs.op)
                if operation is None:
                    raise TritonCapabilityError(f"no binary renderer for {attrs.op.name}")
        # The final cast is intentional for narrow integers and booleans: the
        # Triton operation's intermediate width must not silently become the
        # declared Linear IR width.
        self.writer.line(f"{name} = {self._typed(operation, dtype)}")
        self._inherit_mask(instr)

    def _emit_compare(self, instr: LinearInstr) -> None:
        attrs = instr.attrs
        assert isinstance(attrs, CompareAttrs)
        name = self.result_name(instr)
        left, right = (self.value(item) for item in instr.operands)
        operation = {
            CompareOp.EQ: "==",
            CompareOp.LT: "<",
            CompareOp.LE: "<=",
            CompareOp.GT: ">",
            CompareOp.GE: ">=",
        }[attrs.op]
        self.writer.line(f"{name} = (({left}) {operation} ({right})).to(tl.int1)")
        self._inherit_mask(instr)

    def _memory_mask(self, instr: LinearInstr, proof: LinearMemoryProof) -> str | None:
        if proof.extent == 0:
            return "False"
        attrs = instr.attrs
        has_mask = isinstance(attrs, (LoadAttrs, StoreAttrs)) and attrs.has_mask
        mask: str | None = None
        if has_mask:
            mask_id = instr.operands[1] if instr.op is LinearOp.LOAD else instr.operands[2]
            mask = self.value(mask_id)
        offset_mask = self.value_masks.get(instr.operands[0])
        if offset_mask is not None:
            mask = offset_mask if mask is None else f"(({mask}) & ({offset_mask}))"
        if instr.op is LinearOp.STORE:
            value_mask = self.value_masks.get(instr.operands[1])
            if value_mask is not None:
                mask = value_mask if mask is None else f"(({mask}) & ({value_mask}))"
        active = (
            self._active_mask_for_instruction(instr)
            if instr.op is LinearOp.LOAD
            else self._active_mask_for_value(instr.operands[1])
        )
        if active != "True":
            mask = active if mask is None else f"(({mask}) & ({active}))"
        if proof.kind is MemoryProofKind.ERROR_ASSERT:
            guard_id = proof.guard_instruction_id
            guard = self.instruction_by_id.get(guard_id) if guard_id is not None else None
            if guard is None or not guard.operands:
                raise TritonCapabilityError(f"proof {proof.instruction_id} has no assertion guard")
            guard_mask = self.value(guard.operands[0])
            mask = guard_mask if mask is None else f"(({mask}) & ({guard_mask}))"
        return mask

    def _emit_zero_extent_status(self, proof: LinearMemoryProof) -> None:
        if proof.bounds in {BoundsPolicy.ERROR, BoundsPolicy.CLAMP}:
            self.writer.line(f"_smol_error(error_ptr, {STATUS_BOUNDS}, mask=True, vector=False)")

    @staticmethod
    def _clamped_offset(offset: str, extent: int) -> str:
        return f"tl.minimum(tl.maximum({offset}, 0), {extent - 1})"

    def _emit_load(self, instr: LinearInstr) -> None:
        attrs = instr.attrs
        assert isinstance(attrs, LoadAttrs)
        proof = self.proofs[instr.id]
        name = self.result_name(instr)
        offset = self.value(instr.operands[0])
        pointer = self.input_pointer_names[attrs.buffer_id]
        other = self.value(instr.operands[2]) if attrs.has_other else None
        if proof.extent == 0:
            self._emit_zero_extent_status(proof)
            safe_offset = self._zero(np.dtype(np.int64), self.value_types[instr.operands[0]].shape)
            other = other or self._zero(_result_type(instr).dtype, _result_type(instr).shape)
            self.writer.line(
                f"{name} = tl.load({pointer} + {safe_offset}, mask=False, other={other})"
            )
            if instr.result is not None:
                self.value_masks[instr.result.id] = "False"
            return
        effective_offset = offset
        if proof.bounds is BoundsPolicy.CLAMP:
            effective_offset = self._clamped_offset(offset, proof.extent)
        mask = self._memory_mask(instr, proof)
        if proof.kind is MemoryProofKind.ERROR_ASSERT:
            safe_offset = f"tl.where({mask}, {effective_offset}, 0)"
            mask = mask or "True"
            other = other or self._zero(_result_type(instr).dtype, _result_type(instr).shape)
            expression = f"tl.load({pointer} + {safe_offset}, mask={mask}, other={other})"
        elif proof.bounds is BoundsPolicy.IGNORE:
            if mask is None or other is None:
                raise TritonCapabilityError(f"IGNORE LOAD {instr.id} lacks mask/other")
            safe_offset = f"tl.where({mask}, {effective_offset}, 0)"
            expression = f"tl.load({pointer} + {safe_offset}, mask={mask}, other={other})"
        elif mask is not None:
            other = other or self._zero(_result_type(instr).dtype, _result_type(instr).shape)
            safe_offset = f"tl.where({mask}, {effective_offset}, 0)"
            expression = f"tl.load({pointer} + {safe_offset}, mask={mask}, other={other})"
        else:
            expression = f"tl.load({pointer} + {effective_offset})"
        self.writer.line(f"{name} = {expression}")
        if mask is not None and instr.result is not None:
            self.value_masks[instr.result.id] = mask

    def _emit_store(self, instr: LinearInstr) -> None:
        attrs = instr.attrs
        assert isinstance(attrs, StoreAttrs)
        proof = self.proofs[instr.id]
        offset, value = (self.value(item) for item in instr.operands[:2])
        if proof.extent == 0:
            self._emit_zero_extent_status(proof)
            safe_offset = self._zero(np.dtype(np.int64), self.value_types[instr.operands[0]].shape)
            self.writer.line(f"tl.store({self.output_pointer_names[attrs.buffer_id]} + {safe_offset}, {value}, mask=False)")
            return
        effective_offset = offset
        if proof.bounds is BoundsPolicy.CLAMP:
            effective_offset = self._clamped_offset(offset, proof.extent)
        mask = self._memory_mask(instr, proof)
        pointer = self.output_pointer_names[attrs.buffer_id]
        if proof.kind is MemoryProofKind.ERROR_ASSERT:
            mask = mask or "True"
            effective_offset = f"tl.where({mask}, {effective_offset}, 0)"
            self.writer.line(f"tl.store({pointer} + {effective_offset}, {value}, mask={mask})")
        elif mask is not None:
            safe_offset = f"tl.where({mask}, {effective_offset}, 0)"
            self.writer.line(f"tl.store({pointer} + {safe_offset}, {value}, mask={mask})")
        else:
            self.writer.line(f"tl.store({pointer} + {effective_offset}, {value})")

    def _emit_reduce_init(self, instr: LinearInstr) -> None:
        attrs = instr.attrs
        assert isinstance(attrs, ReduceInitAttrs) and instr.accumulator is not None
        dtype = reduction_accumulator_dtype(attrs.value_type.dtype)
        name = f"acc_{instr.accumulator}"
        self.accumulators[instr.accumulator] = (name,)
        self.accumulator_defs[instr.accumulator] = instr
        self.writer.line(f"{name} = {self._identity(attrs.identity, dtype, attrs.value_type.shape)}")

    def _emit_reduce_update(self, instr: LinearInstr) -> None:
        if instr.accumulator is None:
            raise TritonCapabilityError("REDUCE_UPDATE has no accumulator")
        init = self.accumulator_defs[instr.accumulator]
        attrs = init.attrs
        assert isinstance(attrs, ReduceInitAttrs)
        name = self.accumulators[instr.accumulator][0]
        candidate = self.value(instr.operands[0])
        dtype = reduction_accumulator_dtype(attrs.value_type.dtype)
        candidate_type = self.value_types[instr.operands[0]]
        candidate = self._cast(
            candidate,
            candidate_type.dtype,
            dtype,
            candidate_type.shape,
            self._active_mask_for_value(instr.operands[0]),
        )
        operation = (
            f"({name}) + ({candidate})"
            if attrs.op is ReduceOp.SUM
            else f"_smol_maximum({name}, {candidate})"
        )
        self.writer.line(f"{name} = {operation}")

    def _emit_reduce_final(self, instr: LinearInstr) -> None:
        if instr.accumulator is None:
            raise TritonCapabilityError("REDUCE_FINAL has no accumulator")
        name = self.result_name(instr)
        accumulator = self.accumulators[instr.accumulator][0]
        init = self.accumulator_defs[instr.accumulator]
        assert isinstance(init.attrs, ReduceInitAttrs)
        dtype = reduction_accumulator_dtype(init.attrs.value_type.dtype)
        self.writer.line(
            f"{name} = {self._cast(accumulator, dtype, _result_type(instr).dtype, _result_type(instr).shape)}"
        )

    def _emit_arg_reduce_init(self, instr: LinearInstr) -> None:
        attrs = instr.attrs
        assert isinstance(attrs, ArgReduceInitAttrs) and instr.accumulator is not None
        dtype = reduction_accumulator_dtype(attrs.value_type.dtype)
        value_name = f"arg_{instr.accumulator}_value"
        index_name = f"arg_{instr.accumulator}_index"
        self.accumulators[instr.accumulator] = (value_name, index_name)
        self.accumulator_defs[instr.accumulator] = instr
        self.writer.line(
            f"{value_name} = {self._identity(attrs.value_identity, dtype, attrs.value_type.shape)}"
        )
        self.writer.line(
            f"{index_name} = {self._identity(attrs.index_identity, attrs.index_type.dtype, attrs.index_type.shape)}"
        )

    def _emit_arg_reduce_update(self, instr: LinearInstr) -> None:
        if instr.accumulator is None:
            raise TritonCapabilityError("ARG_REDUCE_UPDATE has no accumulator")
        init = self.accumulator_defs[instr.accumulator]
        attrs = init.attrs
        assert isinstance(attrs, ArgReduceInitAttrs)
        value_name, index_name = self.accumulators[instr.accumulator]
        dtype = reduction_accumulator_dtype(attrs.value_type.dtype)
        candidate = self.value(instr.operands[0])
        candidate_type = self.value_types[instr.operands[0]]
        candidate = self._cast(
            candidate,
            candidate_type.dtype,
            dtype,
            candidate_type.shape,
            self._active_mask_for_value(instr.operands[0]),
        )
        candidate_index = self.value(instr.operands[1])
        # Serial K updates are scalar candidates, but the candidate index is
        # explicitly broadcast by lowering when the accumulator is open over
        # output lanes.  Use the same NaN/first-tie combine as lane argmax so
        # update order remains deterministic for both scalar and vector state.
        position_name = f"arg_{instr.accumulator}_position_{instr.id}"
        self.writer.line(
            f"{value_name}, {index_name}, {position_name} = "
            f"_smol_argmax_first({value_name}, {index_name}, {index_name}, "
            f"{candidate}, {candidate_index}, {candidate_index})"
        )

    def _emit_arg_reduce_final(self, instr: LinearInstr) -> None:
        if instr.accumulator is None:
            raise TritonCapabilityError("ARG_REDUCE_FINAL has no accumulator")
        name = self.result_name(instr)
        self.writer.line(f"{name} = {self.accumulators[instr.accumulator][1]}")

    def _emit_reduce_axis(self, instr: LinearInstr) -> None:
        attrs = instr.attrs
        assert isinstance(attrs, ReduceAxisAttrs)
        name = self.result_name(instr)
        operand = self.value(instr.operands[0])
        dtype = _result_type(instr).dtype
        accumulator = reduction_accumulator_dtype(dtype)
        operand = self._cast(
            operand,
            dtype,
            accumulator,
            self.value_types[instr.operands[0]].shape,
            self._active_mask_for_value(instr.operands[0]),
        )
        identity = self._constant(attrs.identity, accumulator)
        operand_mask = self.value_masks.get(instr.operands[0])
        if operand_mask is not None:
            operand = f"tl.where({operand_mask}, {operand}, {identity})"
        if attrs.op is ReduceOp.SUM:
            expression = f"tl.sum({operand}, axis={attrs.axis}) + ({identity})"
        else:
            reduced = f"tl.reduce({operand}, axis={attrs.axis}, combine_fn=_smol_reduce_max_nan)"
            expression = f"_smol_maximum({reduced}, {identity})"
        self.writer.line(f"{name} = {self._cast(expression, accumulator, dtype, _result_type(instr).shape)}")
        if instr.result is not None:
            result_mask = _shape_mask(_result_type(instr).shape)
            if result_mask is not None:
                self.value_masks[instr.result.id] = result_mask

    def _emit_arg_reduce_axis(self, instr: LinearInstr) -> None:
        attrs = instr.attrs
        assert isinstance(attrs, ArgReduceAxisAttrs)
        if attrs.tie_break is not TieBreak.FIRST:
            raise TritonCapabilityError("only FIRST arg-reduction ties are supported")
        name = self.result_name(instr)
        value = self.value(instr.operands[0])
        index_value = self.value(instr.operands[1])
        value_type = self.value_types[instr.operands[0]]
        value = self._cast(
            value,
            value_type.dtype,
            reduction_accumulator_dtype(value_type.dtype),
            value_type.shape,
            self._active_mask_for_value(instr.operands[0]),
        )
        operand_mask = self.value_masks.get(instr.operands[0])
        if operand_mask is not None:
            if is_float_dtype(value_type.dtype):
                safe_padding = "float('nan')"
            elif value_type.dtype.kind == "b":
                safe_padding = "False"
            else:
                safe_padding = str(np.iinfo(value_type.dtype).min)
            value = f"tl.where({operand_mask}, {value}, {safe_padding})"
        self.writer.line(
            f"# arg-reduce axis {attrs.axis}: custom combine ignores NaNs and keeps FIRST ties"
        )
        reduced_value = f"arg_axis_{instr.id}_value"
        reduced_index = f"arg_axis_{instr.id}_index"
        reduced_position = f"arg_axis_{instr.id}_position"
        axis_extent = value_type.shape[attrs.axis]
        padded_axis_extent = 1 << (axis_extent - 1).bit_length()
        position = f"tl.arange(0, {padded_axis_extent})"
        if len(value_type.shape) > 1:
            reshape_shape = [1] * len(value_type.shape)
            reshape_shape[attrs.axis] = padded_axis_extent
            position = f"tl.reshape({position}, {tuple(reshape_shape)!r})"
            position = f"tl.broadcast_to({position}, {_shape_text(value_type.shape)})"
        self.writer.line(
            f"{reduced_value}, {reduced_index}, {reduced_position} = tl.reduce(({value}, {index_value}, {position}), axis={attrs.axis}, combine_fn=_smol_argmax_first)"
        )
        self.writer.line(
            f"{name} = ({reduced_index}).to({_dtype_token(_result_type(instr).dtype)})"
        )
        if instr.result is not None:
            result_mask = _shape_mask(_result_type(instr).shape)
            if result_mask is not None:
                self.value_masks[instr.result.id] = result_mask

    def emit(self) -> str:
        for instr in self.kernel.instructions:
            op = instr.op
            if op is LinearOp.LOOP_BEGIN:
                attrs = instr.attrs
                assert isinstance(attrs, LoopBeginAttrs)
                name = self.result_name(instr)
                self.writer.line(f"for {name} in range({attrs.start}, {attrs.stop}, {attrs.step}):")
                self.writer.push()
            elif op is LinearOp.LOOP_END:
                self.writer.pop()
            elif op is LinearOp.PROGRAM_ID:
                attrs = instr.attrs
                assert isinstance(attrs, ProgramIdAttrs)
                name = self.result_name(instr)
                self.writer.line(f"{name} = tl.program_id({attrs.dimension}).to({_dtype_token(_result_type(instr).dtype)})")
            elif op is LinearOp.IOTA:
                attrs = instr.attrs
                assert isinstance(attrs, IotaAttrs)
                name = self.result_name(instr)
                extent = len(range(attrs.start, attrs.stop, attrs.step))
                base_extent = 1 << (extent - 1).bit_length()
                base = f"tl.arange(0, {base_extent})"
                expression = base if attrs.start == 0 and attrs.step == 1 else f"({base} * {attrs.step} + {attrs.start})"
                if base_extent != extent:
                    expression = f"tl.where({base} < {extent}, {expression}, 0)"
                self.writer.line(f"{name} = {self._typed(expression, _result_type(instr).dtype)}")
                assert instr.result is not None
                self.value_masks[instr.result.id] = f"{base} < {extent}"
            elif op is LinearOp.CONST:
                attrs = instr.attrs
                assert isinstance(attrs, ConstAttrs)
                name = self.result_name(instr)
                self.writer.line(f"{name} = {self._constant(attrs.value, _result_type(instr).dtype)}")
            elif op is LinearOp.BROADCAST:
                attrs = instr.attrs
                assert isinstance(attrs, BroadcastAttrs)
                name = self.result_name(instr)
                self.writer.line(f"{name} = tl.broadcast_to({self.value(instr.operands[0])}, {_shape_text(attrs.shape)})")
                self._inherit_mask(instr, (instr.operands[0],))
                shape_mask = _shape_mask(attrs.shape)
                if shape_mask is not None:
                    assert instr.result is not None
                    self.value_masks[instr.result.id] = shape_mask
            elif op is LinearOp.ALU:
                self._emit_alu(instr)
            elif op is LinearOp.CAST:
                attrs = instr.attrs
                assert isinstance(attrs, CastAttrs)
                name = self.result_name(instr)
                source = self.value_types[instr.operands[0]].dtype
                self.writer.line(
                    f"{name} = {self._cast(self.value(instr.operands[0]), source, attrs.dtype, self.value_types[instr.operands[0]].shape, self._active_mask_for_instruction(instr), bool(self.value_types[instr.operands[0]].shape) or self._active_mask_is_vector(instr))}"
                )
                self._inherit_mask(instr, (instr.operands[0],))
            elif op is LinearOp.COMPARE:
                self._emit_compare(instr)
            elif op is LinearOp.SELECT:
                assert isinstance(instr.attrs, NoAttrs)
                name = self.result_name(instr)
                condition, true_value, false_value = (self.value(item) for item in instr.operands)
                # Dependency-level lowering has already substituted safe
                # operands and applied branch-active error masks.  Emit the
                # final eager selection exactly once.
                self.writer.line(f"{name} = tl.where({condition}, {true_value}, {false_value})")
                condition_mask = self.value_masks.get(instr.operands[0])
                true_mask = self.value_masks.get(instr.operands[1])
                false_mask = self.value_masks.get(instr.operands[2])
                if (
                    condition_mask is not None
                    or true_mask is not None
                    or false_mask is not None
                ):
                    condition_mask = condition_mask or "True"
                    true_mask = true_mask or "True"
                    false_mask = false_mask or "True"
                    assert instr.result is not None
                    selected_mask = (
                        f"tl.where({condition}, {true_mask}, {false_mask})"
                    )
                    self.value_masks[instr.result.id] = (
                        f"(({condition_mask}) & ({selected_mask}))"
                    )
            elif op is LinearOp.LOAD:
                self._emit_load(instr)
            elif op is LinearOp.STORE:
                self._emit_store(instr)
            elif op is LinearOp.ASSERT:
                assert isinstance(instr.attrs, NoAttrs)
                condition_type = self.value_types[instr.operands[0]]
                status = STATUS_BOUNDS if instr.id in self.bounds_guard_ids else STATUS_ASSERT
                self.writer.line(
                    f"_smol_error(error_ptr, {status}, mask=~({self.value(instr.operands[0])}), vector={bool(condition_type.shape)})"
                )
            elif op is LinearOp.REDUCE_INIT:
                self._emit_reduce_init(instr)
            elif op is LinearOp.REDUCE_UPDATE:
                self._emit_reduce_update(instr)
            elif op is LinearOp.REDUCE_FINAL:
                self._emit_reduce_final(instr)
            elif op is LinearOp.ARG_REDUCE_INIT:
                self._emit_arg_reduce_init(instr)
            elif op is LinearOp.ARG_REDUCE_UPDATE:
                self._emit_arg_reduce_update(instr)
            elif op is LinearOp.ARG_REDUCE_FINAL:
                self._emit_arg_reduce_final(instr)
            elif op is LinearOp.REDUCE_AXIS:
                self._emit_reduce_axis(instr)
            elif op is LinearOp.ARG_REDUCE_AXIS:
                self._emit_arg_reduce_axis(instr)
            else:  # pragma: no cover - closed dispatch check catches additions.
                raise TritonCapabilityError(f"unhandled LinearOp {op!r}")
        if self.writer.indent:
            raise TritonCapabilityError("unbalanced generated loop indentation")
        return self.writer.render()


def _emit_dot_body(
    match: _DotMatch,
    input_buffers: tuple[TritonBufferMetadata, ...],
    output_buffers: tuple[TritonBufferMetadata, ...],
) -> str:
    assert (
        match.lhs_load is not None
        and match.rhs_load is not None
        and match.reduction is not None
        and match.output_store is not None
        and match.dtype is not None
    )
    lhs_attrs = match.lhs_load.attrs
    rhs_attrs = match.rhs_load.attrs
    store_attrs = match.output_store.attrs
    assert isinstance(lhs_attrs, LoadAttrs)
    assert isinstance(rhs_attrs, LoadAttrs)
    assert isinstance(store_attrs, StoreAttrs)
    lhs_result = _result_type(match.lhs_load)
    rhs_result = _result_type(match.rhs_load)
    lhs_name = f"v_{match.lhs_load.result.id}"  # type: ignore[union-attr]
    rhs_name = f"v_{match.rhs_load.result.id}"  # type: ignore[union-attr]
    index = f"tl.arange(0, {match.k})"
    mask = f"{index} < {match.k}"
    lhs_zero = f"tl.full({_shape_text(lhs_result.shape)}, 0, dtype={_dtype_token(lhs_result.dtype)})"
    rhs_zero = f"tl.full({_shape_text(rhs_result.shape)}, 0, dtype={_dtype_token(rhs_result.dtype)})"
    lines = [
        f"{lhs_name} = tl.load(in_{lhs_attrs.buffer_id} + {index}, mask={mask}, other={lhs_zero})",
        f"{rhs_name} = tl.load(in_{rhs_attrs.buffer_id} + {index}, mask={mask}, other={rhs_zero})",
    ]
    kwargs = ["out_dtype=tl.float32"]
    if match.dtype.name == "float32":
        kwargs.insert(0, f"input_precision={'tf32' if match.precision == 'fast' else 'ieee'!r}")
    dot_name = f"dot_{match.reduction.result.id}"  # type: ignore[union-attr]
    lines.append(
        f"{dot_name} = tl.dot(tl.expand_dims({lhs_name}, 0), tl.expand_dims({rhs_name}, 1), {', '.join(kwargs)})"
    )
    reduced_name = f"v_{match.reduction.result.id}"  # type: ignore[union-attr]
    lines.append(f"{reduced_name} = tl.reshape({dot_name}, ())")
    stored_name = reduced_name
    if match.final_cast is not None:
        assert match.final_cast.result is not None
        assert isinstance(match.final_cast.attrs, CastAttrs)
        stored_name = f"v_{match.final_cast.result.id}"
        lines.append(f"{stored_name} = ({reduced_name}).to({_dtype_token(match.final_cast.attrs.dtype)})")
    lines.append(f"tl.store(out_{store_attrs.buffer_id} + 0, {stored_name})")
    return "\n".join(lines)


def _render_source(
    body: str,
    input_buffers: tuple[TritonBufferMetadata, ...],
    output_buffers: tuple[TritonBufferMetadata, ...],
) -> str:
    arguments = [f"in_{item.buffer_id}" for item in input_buffers]
    arguments.extend(f"out_{item.buffer_id}" for item in output_buffers)
    arguments.append("error_ptr")
    lines = [
        "# Generated by smol-infer Triton Linear IR renderer.",
        "import triton",
        "import triton.language as tl",
        "STATUS_ASSERT = 1",
        "STATUS_DIVIDE_BY_ZERO = 2",
        "STATUS_CAST = 3",
        "STATUS_BOUNDS = 4",
        "",
        "@triton.jit",
        "def _smol_checked_cast(value, valid, error_ptr, dtype, active=True, vector: tl.constexpr = False):",
        "    _smol_error(error_ptr, 3, mask=(~valid) & active, vector=vector)",
        "    return value.to(dtype)",
        "",
        _TRITON_HELPERS.rstrip("\\"),
        "",
        "@triton.jit",
        f"def {TRITON_KERNEL_SYMBOL}({', '.join(arguments)}):",
    ]
    if body:
        lines.extend("    " + line if line else "" for line in body.splitlines())
    else:
        lines.append("    pass")
    return "\n".join(lines) + "\n"


def _lane_block(kernel: LinearKernelIR) -> int:
    for instr in kernel.instructions:
        if instr.op is LinearOp.IOTA and instr.result is not None and instr.result.type.shape:
            return instr.result.type.shape[-1]
    return 1


def render_triton_kernel(
    kernel: LinearKernelIR, options: object | None = None
) -> RenderedTritonKernel:
    """Validate and render one ordinary or bounded-dot LinearKernelIR module."""
    validate_linear_kernel(kernel)
    value_types = {
        instr.result.id: instr.result.type
        for instr in kernel.instructions
        if instr.result is not None
    }
    input_buffers, output_buffers = _ordered_buffers(kernel, value_types)
    match = _dot_match(kernel, value_types, options)
    if match.selected:
        body = _emit_dot_body(match, input_buffers, output_buffers)
    else:
        renderer = _Renderer(kernel, input_buffers, output_buffers)
        body = renderer.emit()
    source = _render_source(body, input_buffers, output_buffers)
    lane_block = _lane_block(kernel)
    diagnostic = TritonLoweringDiagnostic(
        match.selected,
        match.reason,
        "dot" if match.selected else "ordinary",
    )
    return RenderedTritonKernel(
        source=source,
        symbol=TRITON_KERNEL_SYMBOL,
        input_buffers=input_buffers,
        output_buffers=output_buffers,
        grid=kernel.program_extents if kernel.program_rank else (1,),
        lane_block=lane_block,
        error_capable=_error_capable(kernel, value_types),
        dot_selected=diagnostic.dot_selected,
        dot_reason=diagnostic.dot_reason,
        diagnostic=diagnostic,
        program_extents=kernel.program_extents,
        precision=match.precision,
        recognized_matmul=match.signature,
    )


LINEAR_OP_RENDERERS: dict[LinearOp, str] = {
    LinearOp.LOOP_BEGIN: "loop_begin",
    LinearOp.LOOP_END: "loop_end",
    LinearOp.PROGRAM_ID: "program_id",
    LinearOp.IOTA: "iota",
    LinearOp.CONST: "const",
    LinearOp.BROADCAST: "broadcast",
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
    LinearOp.REDUCE_AXIS: "reduce_axis",
    LinearOp.ARG_REDUCE_AXIS: "arg_reduce_axis",
}

ALU_RENDERERS: dict[ALUOp, str] = {
    ALUOp.ADD: "add",
    ALUOp.SUB: "sub",
    ALUOp.MUL: "mul",
    ALUOp.DIV: "div",
    ALUOp.MOD: "mod",
    ALUOp.NEG: "neg",
    ALUOp.EXP: "exp",
    ALUOp.LOG: "log",
    ALUOp.RSQRT: "rsqrt",
    ALUOp.SIN: "sin",
    ALUOp.COS: "cos",
    ALUOp.MAXIMUM: "maximum",
    ALUOp.MINIMUM: "minimum",
}

COMPARE_RENDERERS: dict[CompareOp, str] = {
    CompareOp.EQ: "eq",
    CompareOp.LT: "lt",
    CompareOp.LE: "le",
    CompareOp.GT: "gt",
    CompareOp.GE: "ge",
}

if set(LINEAR_OP_RENDERERS) != set(LinearOp):  # pragma: no cover - enum guard
    raise RuntimeError("Triton LinearOp renderer table is incomplete")
if set(ALU_RENDERERS) != set(ALUOp):  # pragma: no cover - enum guard
    raise RuntimeError("Triton ALU renderer table is incomplete")
if set(COMPARE_RENDERERS) != set(CompareOp):  # pragma: no cover - enum guard
    raise RuntimeError("Triton compare renderer table is incomplete")

# Descriptive aliases keep the dispatch contract easy to discover without
# introducing another mutable source of truth.
LINEAR_OP_DISPATCH = LINEAR_OP_RENDERERS
ALU_DISPATCH = ALU_RENDERERS
COMPARE_DISPATCH = COMPARE_RENDERERS


__all__ = [
    "ALU_DISPATCH",
    "ALU_RENDERERS",
    "COMPARE_DISPATCH",
    "COMPARE_RENDERERS",
    "LINEAR_OP_DISPATCH",
    "LINEAR_OP_RENDERERS",
    "RenderedTritonKernel",
    "TritonBufferMetadata",
    "TritonCapabilityError",
    "TritonLoweringDiagnostic",
    "render_triton_kernel",
]
