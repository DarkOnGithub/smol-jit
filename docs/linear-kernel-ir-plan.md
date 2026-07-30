# Linear Kernel IR Implementation Plan

## Status and decision

`LinearKernelIR` is the closed per-kernel contract between scheduling and later
backends:

```text
RangeKernel
  -> ScheduledKernelIR
  -> linearize
  -> LinearKernelIR
  -> C source or Triton Python source
```

The IR must support scalar and lane-shaped values, masks, serial loops,
program IDs, lane indices, loads/stores, and reductions. This does **not** mean
the first C backend must implement vector intrinsics. Its schedule may remain
fully scalar and emit canonical loops that Clang/GCC can autovectorize.

The C and Triton packages may already provide scheduling policies, but their
renderers/runtimes are later consumers. Triton is expected to generate readable
Python `@triton.jit` source. This document preserves the common linear semantics
without implementing either renderer.

## Responsibilities

Linear IR must:

1. Flatten `ScheduledKernelIR` into deterministic instruction order.
2. Assign explicit SSA result IDs and operand IDs.
3. Make loop, program, and lane coordinates explicit.
4. Convert the `Expr` DAG into typed scalar or lane-shaped values.
5. Preserve hash-consed sharing within its valid lexical scope.
6. Make memory masks, fallback values, and bounds behavior explicit.
7. Expand serial reductions into accumulator lifecycle instructions.
8. Preserve lane reductions as explicit high-level reduction instructions.
9. Contain only numeric buffer IDs, closed attrs, primitive values, and explicit
   semantic options.

It must not contain:

- `TensorNode`, `GraphOp`, `RangeKernel`, or `ScheduledKernelIR` objects;
- reshape, permute, concat, gather, or other tensor-level operations;
- fusion/materialization logic;
- physical memory addresses or allocations. The implemented common
  lifetime/arena-offset planner and executable handoff are described in
  `docs/memory-planning-plan.md` and `docs/execution-plan.md`; neither is part
  of this IR;
- C syntax, Triton syntax, or backend objects;
- register allocation, machine instructions, tensor cores, or autotuning.

## Placement

Use the same per-kernel package as Scheduled IR:

```text
src/schedule/kernel/
  __init__.py                  # exports schedule_kernel and linearize
  scheduled.py                 # ScheduledKernelIR and schedule_kernel
  linear.py                    # records, linearize, validation, rendering

src/backends/c/schedule.py     # produces scalar ScheduledKernelIR
src/backends/triton/schedule.py # produces program/lane ScheduledKernelIR

tests/test_schedule_kernel_scheduled.py
tests/test_schedule_kernel_linear.py
```

Keep one file per IR layer until file size or ownership gives a concrete reason
to split that layer into its own subpackage.

## Value types

Use one explicit type for scalar and lane-shaped values:

```python
@dataclass(frozen=True, slots=True)
class ValueType:
    dtype: np.dtype
    shape: tuple[int, ...] = ()
```

- `shape=()` is scalar.
- `shape=(BLOCK,)` is a one-dimensional lane value.
- Lane shapes are compile-time constants.
- Elementwise operations require exact shape equality. Scalar-to-lane
  broadcasting is legal only through the explicit `BROADCAST` opcode.
- Memory indices, masks, and values may be scalar or lane-shaped.

Do not add explicit C vector types such as `float32x4`. Triton naturally maps a
lane shape to a block tensor; scalar C schedules simply never create lane-shaped
values.

## Instruction model

Allow zero or one SSA result. `LinearOp` and all operation enums are closed and
use explicit names:

```python
class LinearOp(Enum):
    LOOP_BEGIN = auto()
    LOOP_END = auto()
    PROGRAM_ID = auto()
    IOTA = auto()
    CONST = auto()
    BROADCAST = auto()
    ALU = auto()
    CAST = auto()
    COMPARE = auto()
    SELECT = auto()
    LOAD = auto()
    STORE = auto()
    ASSERT = auto()
    REDUCE_INIT = auto()
    REDUCE_UPDATE = auto()
    REDUCE_FINAL = auto()
    ARG_REDUCE_INIT = auto()
    ARG_REDUCE_UPDATE = auto()
    ARG_REDUCE_FINAL = auto()
    REDUCE_AXIS = auto()
    ARG_REDUCE_AXIS = auto()


class ALUOp(Enum):
    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    MOD = auto()
    NEG = auto()
    EXP = auto()
    LOG = auto()
    RSQRT = auto()
    SIN = auto()
    COS = auto()
    MAXIMUM = auto()
    MINIMUM = auto()


class CompareOp(Enum):
    EQ = auto()
    LT = auto()
    LE = auto()
    GT = auto()
    GE = auto()


class ReduceOp(Enum):
    SUM = auto()
    MAX = auto()


class TieBreak(Enum):
    FIRST = auto()


class BoundsPolicy(Enum):
    ERROR = auto()
    CLAMP = auto()
    IGNORE = auto()
```

`LinearAttrs` is a closed marker base for frozen dataclass records. Every
instruction carries exactly one concrete record, including `NoAttrs` when no
attributes are needed. The allowed `(LinearOp, attrs type)` pairs below are
the closed union; an unknown subclass or arbitrary dictionary is invalid.
Adding a new operation or attrs record requires extending this table and the
validator in the same change. Every field described as an integer means a
mathematical integer value, not a boolean.

```python
class LinearAttrs:
    """Closed marker base; only listed frozen subclasses are valid."""

    __slots__ = ()


@dataclass(frozen=True, slots=True)
class NoAttrs(LinearAttrs):
    pass
```

Reduction state uses a separate controlled accumulator namespace:

```python
AccumulatorId = int
ValueId = int

@dataclass(frozen=True, slots=True)
class Result:
    id: ValueId
    type: ValueType

@dataclass(frozen=True, slots=True)
class LinearInstr:
    id: int
    op: LinearOp
    result: Result | None
    operands: tuple[ValueId, ...]
    attrs: LinearAttrs
    accumulator: AccumulatorId | None = None

@dataclass(frozen=True, slots=True)
class LinearKernelIR:
    input_buffer_ids: tuple[int, ...]
    output_buffer_ids: tuple[int, ...]
    program_rank: int
    instructions: tuple[LinearInstr, ...]
    semantics: LinearSemantics
```

Scalar values use SSA. Serial reductions additionally use explicit
`AccumulatorId`s because a loop-carried accumulator is state, not an ordinary
acyclic SSA value. The `accumulator` field is the only place an accumulator ID
may occur: `*_INIT` creates it, `*_UPDATE` and `*_FINAL` reference it, and all
other instructions must set the field to `None`. Accumulator IDs are not SSA
operands and never appear in `operands`.

### Semantic options

Result-changing numeric policy is part of the closed IR contract, not a backend
hint. These are the concrete Stage 1 records:

```python
class IntegerOverflowPolicy(Enum):
    WRAP = auto()  # fixed-width modular integer arithmetic


class FloatingPointPolicy(Enum):
    STRICT_IEEE = auto()  # primitive arithmetic: round-to-nearest-even, no contraction
    INFERENCE_FAST = auto()  # explicit inference-only relaxed numeric semantics


@dataclass(frozen=True, slots=True)
class LinearSemantics:
    integer_overflow: IntegerOverflowPolicy = IntegerOverflowPolicy.WRAP
    floating_point: FloatingPointPolicy = FloatingPointPolicy.STRICT_IEEE
```

`IntegerOverflowPolicy` remains a deliberately closed single-member enum, while
`FloatingPointPolicy` is a closed enum with exactly the two supported modes
shown above; no speculative policy members are added. The enum wrappers give
backend capability checks stable policy identities and preserve a stable schema
for future extension. Thus `LinearSemantics()` constructs the explicit baseline
record without redundant arguments. Under `STRICT_IEEE`, primitive floating-point arithmetic
keeps strict IEEE behavior and transcendental functions retain the project
reference/1-ULP contract; strict `RSQRT` and large-argument float64 `SIN`/`COS`
may require a selected math library or software fallback. Under
`INFERENCE_FAST`, the IR explicitly permits contraction/FMA, reassociation,
reciprocal/rsqrt approximations, backend-native transcendental implementations,
and relaxed NaN/infinity/signed-zero behavior. Fast semantics never apply to a
strict kernel implicitly. A backend must reject a kernel whose selected mode it
cannot meet rather than silently weakening it. Every `INFERENCE_FAST` backend
path must pass project inference conformance tests with operation/model-
appropriate tolerances; inference use alone does not make every fast-math
transformation safe. `LinearKernelIR.semantics`
remains required; these defaults only avoid repeating baseline values while
constructing that explicit record.

## Minimum operation vocabulary

Use a small opcode enum and closed dataclass attrs. Do not use arbitrary attrs
dictionaries.

### Control and execution coordinates

```text
LOOP_BEGIN   # opens a serial loop and returns its induction value
LOOP_END     # closes one matching serial loop
PROGRAM_ID   # scalar independent-program coordinate
IOTA         # lane-shaped [start, ..., stop) coordinate
```

Scheduled-axis lowering is direct:

- `SERIAL` -> `LOOP_BEGIN` / `LOOP_END`;
- `PROGRAM` -> `PROGRAM_ID`;
- `LANE` -> `IOTA`.

`LOOP_BEGIN` has closed attributes and a scalar integer result:

```python
@dataclass(frozen=True, slots=True)
class LoopBeginAttrs(LinearAttrs):
    axis_id: int
    start: int
    stop: int
    step: int
```

The loop uses half-open, Python-`range`-style iteration. Its induction value is
`start + n * step` for each integer `n >= 0` for which that value is before
`stop` in the direction of `step`; it is a fresh scalar value for the current
iteration. For positive `step`, the trip set is empty when `start >= stop`;
for negative `step`, it is empty when `start <= stop`. `start`, `stop`, and
`step` are actual integer attributes (not value IDs), and `step` must be
nonzero. Initial schedules use `start=0` and `step=1`. `LOOP_END`
takes the matching induction result as its operand and must close the most
recent open loop.

`LOOP_END` uses `NoAttrs`. `axis_id` is the stable scheduled-axis/scope ID and
is unique among open loops. `PROGRAM_ID` and `IOTA` have these closed attrs:

```python
@dataclass(frozen=True, slots=True)
class ProgramIdAttrs(LinearAttrs):
    dimension: int

@dataclass(frozen=True, slots=True)
class IotaAttrs(LinearAttrs):
    start: int
    stop: int
    step: int = 1
```

`PROGRAM_ID` has no operands, returns one scalar integer result, and requires
`0 <= dimension < LinearKernelIR.program_rank`; `program_rank` is a
non-negative kernel attribute and is zero when no program coordinates exist.
Its value is the current independent-program coordinate supplied by the
launch/runtime in that dimension; launch grid extents are backend options, not
hidden IR attrs.
`IOTA` has no operands, returns one integer lane result, and requires positive
`step`, `stop > start`, and a result shape of
`(len(range(start, stop, step)),)`. Its start, stop, step are integer attrs,
so its result is always one-dimensional and compile-time sized. The lane
coordinate in lane `n` is `start + n * step`.

Use `IOTA` rather than `ARANGE` to avoid confusion with frontend
`GraphOp.ARANGE`. A later Triton renderer may emit `tl.arange` for it.

### Scalar and lane expressions

```text
CONST
BROADCAST
ALU
CAST
COMPARE
SELECT
```

`BROADCAST` is the only scalar-to-lane conversion. It has one scalar operand
and one lane-shaped result with the same dtype and a closed, compile-time
target shape. It conceptually repeats the scalar in every lane; it does not
read memory or change the scalar's value. No other instruction may silently
broadcast a scalar operand. Thus a scalar constant used by lane arithmetic is
lowered as `CONST` followed by `BROADCAST` before the lane `ALU`, `COMPARE`, or
memory operation. A scalar `SELECT` condition remains a scalar whole-value
condition and is not an implicit lane value conversion.

Its target shape is a closed attribute rather than an operand:

```python
@dataclass(frozen=True, slots=True)
class BroadcastAttrs(LinearAttrs):
    shape: tuple[int, ...]
```

The shape must be nonempty, have positive compile-time dimensions, and equal
the result shape. The operand must have `shape=()` and the result dtype must
equal the operand dtype.

The remaining scalar-expression records and contracts are:

```python
ScalarLiteral = int | float | bool

@dataclass(frozen=True, slots=True)
class ConstAttrs(LinearAttrs):
    value: ScalarLiteral

@dataclass(frozen=True, slots=True)
class ALUAttrs(LinearAttrs):
    op: ALUOp

@dataclass(frozen=True, slots=True)
class CastAttrs(LinearAttrs):
    dtype: np.dtype

@dataclass(frozen=True, slots=True)
class CompareAttrs(LinearAttrs):
    op: CompareOp
```

`CONST` has no operands, returns a scalar result, and stores its representable
scalar literal in `ConstAttrs`; the result dtype is authoritative for literal
conversion. `ALU` has the arity and dtype rules of `ALUAttrs.op`, returns one
value of the declared result type, and has no implicit promotion. `CAST` has
one operand, preserves its shape, and returns the `CastAttrs.dtype` (with the
explicit cast policy of the source IR). `COMPARE` has two same-shaped,
same-dtype operands, returns a boolean value of that shape, and uses
`CompareAttrs.op`; floating NaNs compare unordered, so every listed comparison
returns false when either operand is NaN. `SELECT` uses `NoAttrs` and the closed operand order
`condition, when_true, when_false`; it returns the branch type. Its condition
is either scalar (a whole-value condition) or exactly the result shape.

`ALU` carries a closed arithmetic/transcendental operation enum rather than
creating one Linear opcode per operation. The enum must exhaustively cover all
current `ExprOp`s assigned to the arithmetic/transcendental category; `CAST`,
`COMPARE`, and `SELECT` retain their dedicated instructions. Add a coverage
test so a new `ExprOp` cannot silently reach code generation.

The current planned `ALU` variants are the binary operations `ADD`, `SUB`,
`MUL`, `DIV`, `MOD`, `MAXIMUM`, and `MINIMUM`, and the unary operations `NEG`,
`EXP`, `LOG`, `RSQRT`, `SIN`, and `COS`. The enum's definition is the
authoritative closed table: for every variant it must state its arity, accepted
input dtypes, result dtype, domain/error behavior, overflow policy, floating
point policy, and lane-wise behavior. Validation rejects an arity, dtype, or
result mismatch; it does not infer missing rules. The baseline rules require
same-dtype operands and result for the integer and floating binary variants;
`MAXIMUM`/`MINIMUM` additionally accept boolean operands, and the unary
arithmetic variants accept the corresponding integer or floating dtype.
Transcendental variants accept floating dtypes only. There is no implicit
dtype promotion in Linear IR.

The initial semantic table must be precise and target-independent:

- `ADD`, `SUB`, and `MUL` perform elementwise arithmetic in the declared result
  dtype. Integer overflow follows `LinearSemantics.integer_overflow`; the
  baseline policy is fixed-width two's-complement/unsigned modular wrapping.
  Floating-point operations round each result to the declared dtype using
  strict IEEE round-to-nearest-even behavior.
- `DIV` is elementwise division. Integer quotient is floor division, matching
  the existing Python/NumPy indexing convention; signed `MIN_INT / -1` is
  reduced under the selected integer overflow policy (the baseline wrapping
  result is `MIN_INT`). Integer division by zero is invalid. Floating-point division follows strict IEEE behavior, including
  infinities and NaNs for zero or zero-over-zero, without observable traps.
- `MOD` is the remainder paired with that integer floor quotient (`a -
  floor(a/b) * b`) and follows the existing Python/NumPy convention. Its
  integer divisor must be nonzero. Floating-point `MOD` uses the same
  floor-remainder definition and declared-dtype rounding; a zero divisor
  produces NaN and other NaN/domain cases follow the explicit floating-point
  policy.
- `NEG` is unary negation in the declared dtype. Integer negation follows the
  selected overflow policy; floating-point negation preserves IEEE signed
  zero, infinities, and NaNs.
- `MAXIMUM` and `MINIMUM` are ordered, elementwise binary operations with no
  reassociation. If either floating operand is NaN, the result is NaN;
  otherwise the numerically larger/smaller operand wins, with the second
  operand retained for an equality (including signed zero). This is the
  current NumPy-style scalar reference behavior. For booleans, `MAXIMUM` is
  disjunction and `MINIMUM` is the existing explicit conjunction operation.
  The implementation must lock NaN, signed-zero, and boolean cases in tests
  rather than delegate those choices to a target.
- `EXP`, `LOG`, `RSQRT`, `SIN`, and `COS` are the corresponding mathematical
  unary functions. Under `STRICT_IEEE`, they retain the project reference/1-ULP
  contract; under `INFERENCE_FAST`, backend-native or approximate
  implementations are permitted. `RSQRT(x)` means `1 / sqrt(x)`; zero, infinity,
  negative, and NaN inputs use the selected policy's domain behavior. `LOG`
  maps positive zero to negative infinity and negative inputs to NaN; `EXP`
  maps negative infinity to zero and positive infinity to positive infinity;
  `SIN`/`COS` map infinities to NaN. Integer operands are invalid for these
  variants unless a future enum rule explicitly permits them.

`ALU` operands have identical shapes and the declared dtype rules; a scalar
and lane operand must use `BROADCAST` first. Under `STRICT_IEEE`, the
implementation must not introduce implicit FMA/contraction, reassociation,
algebraic identities, or fast-math behavior, and reduction update order is
observable. Under `INFERENCE_FAST`, those relaxations are explicit semantics,
not backend discretion. Both modes must retain their documented operation
and model-level conformance requirements.

`SELECT` is elementwise for lane values. Its condition must be boolean and have
the result shape or scalar shape.

### Memory and bounds

```text
LOAD
STORE
ASSERT
```

One polymorphic `LOAD` and `STORE` is enough; do not add separate scalar,
vector, masked, and unmasked opcodes. Their result/operand `ValueType` and attrs
provide those distinctions.

```python
@dataclass(frozen=True, slots=True)
class LoadAttrs(LinearAttrs):
    buffer_id: int
    bounds: BoundsPolicy
    has_mask: bool = False
    has_other: bool = False

@dataclass(frozen=True, slots=True)
class StoreAttrs(LinearAttrs):
    buffer_id: int
    bounds: BoundsPolicy
    has_mask: bool = False
```

Operand order is closed and documented:

```text
LOAD:  offset [, mask, other]
STORE: offset, value [, mask]
```

`LOAD` returns the buffer element type and shape, and `STORE` has no result.
`ASSERT` uses `NoAttrs`, has one boolean condition operand, and has no result.
The `has_mask` and `has_other` flags must exactly match the optional operands;
a masked `LOAD` must set both flags, so every inactive load has a defined
`other`. `other` has exactly the load result type and shape. A scalar lane
fallback therefore requires an explicit `BROADCAST`.

The linearizer converts logical multidimensional indices to a flat element
offset using concrete shape strides. A mask must be boolean and either scalar
or exactly match the loaded/stored value shape. A scalar mask is a whole-value
condition; it is not implicitly expanded to lanes. A masked load always has a
defined `other` value; zero is sufficient when a following lazy select discards
that branch.

Bounds policies lower as follows:

- `ERROR` -> `ASSERT` before the memory operation;
- `CLAMP` -> clamped offset arithmetic;
- `IGNORE` -> mask plus defined fallback value.

For precise composition, let `p` be the source predicate including all active
lazy-`SELECT` branch conditions, and let `q` be the in-bounds predicate. The
linearizer composes shape-mismatched scalar and lane predicates by explicitly
`BROADCAST`ing the scalar and using boolean `ALU MINIMUM` (conjunction). It
then lowers them as follows:

- `IGNORE`: the `LOAD`/`STORE` memory mask is `p & q` (or `q`/`p` when the
  other predicate is absent). An inactive load lane returns its `other`; an
  inactive store lane performs no store.
- `ERROR`: emit `ASSERT(not p or q)` before the operation, with the same
  scalar/lane shape as the active predicate. The memory mask is `p`; therefore
  inactive source lanes neither assert nor access memory. An unmasked active
  operation has `p=true`.
- `CLAMP`: clamp the offset using `q`'s index information and use `p` as the
  memory mask; no bounds assertion is emitted.

The assertion and memory operation are both guarded by the active lazy
predicate. A lazy `SELECT` evaluates only its selected branch, so an unselected
branch must neither assert nor access memory. `LOAD.other` is only the defined
value for an inactive masked load; it is not the false operand of the enclosing
lazy `SELECT`, and the linearizer must not substitute one for the other.
The `not` and `or` in the `ERROR` formula are not hidden operations: lower `not
p` as `COMPARE EQ(p, false)` and `or` as boolean `ALU MAXIMUM`, with explicit
`BROADCAST` when their shapes differ.

### Reductions

```text
REDUCE_INIT
REDUCE_UPDATE
REDUCE_FINAL
ARG_REDUCE_INIT
ARG_REDUCE_UPDATE
ARG_REDUCE_FINAL
REDUCE_AXIS
ARG_REDUCE_AXIS
```

The lifecycle operations implement reductions over explicitly named serial
axis loops. Their closed attrs are:

```python
@dataclass(frozen=True, slots=True)
class ReduceInitAttrs(LinearAttrs):
    op: ReduceOp
    value_type: ValueType
    identity: ScalarLiteral
    axis_ids: tuple[int, ...]

@dataclass(frozen=True, slots=True)
class ArgReduceInitAttrs(LinearAttrs):
    value_type: ValueType
    value_identity: ScalarLiteral
    index_type: ValueType
    index_identity: int
    tie_break: TieBreak
    axis_ids: tuple[int, ...]

@dataclass(frozen=True, slots=True)
class ReduceAxisAttrs(LinearAttrs):
    op: ReduceOp
    axis: int
    identity: ScalarLiteral

@dataclass(frozen=True, slots=True)
class ArgReduceAxisAttrs(LinearAttrs):
    axis: int
    tie_break: TieBreak
```

`REDUCE_INIT` has no SSA result, no value operands, and `accumulator` set to a
new ID. Its serial state `value_type` is scalar, is initialized to the typed
`identity`, and its `axis_ids` are the ordered reduction loops that must
subsequently be opened for updates; init occurs outside the first such loop.
`axis_ids` is nonempty and contains each reduction loop exactly once.
`REDUCE_UPDATE` has operands `(value,)`, no
SSA result, `NoAttrs`, and references an existing accumulator; `value` must
have the accumulator state type. `REDUCE_FINAL` has no operands, returns one
SSA result of that state type, and references the accumulator after every
declared axis loop has closed.

Arg-reduction state is the pair `(best_value, best_index)` with types
`(value_type, index_type)`, where both are scalar and `index_type` is an integer
dtype. `ARG_REDUCE_INIT` has no SSA result or value operands, creates a new
accumulator, and initializes that pair from
`value_identity` and `index_identity`. Only `ReduceOp.MAX` is currently legal
for this state, and `tie_break` must be `TieBreak.FIRST`. `ARG_REDUCE_UPDATE`
has operands `(candidate_value,
candidate_index)`, no result, `NoAttrs`, and updates the pair only when the
candidate is greater. Equal values preserve the existing index, implementing
`TieBreak.FIRST`. The candidate index is the current flattened row-major
index over `axis_ids`: `n_j = (induction_j - start_j) / step_j`, `E_j` is the
number of trips of that loop, and the index is
`sum(n_j * product(E_k for k > j))`. `ARG_REDUCE_FINAL` has no operands,
returns one SSA result of `index_type`, and references the finalized
accumulator. An empty `REDUCE_FINAL` returns its identity; an empty
`ARG_REDUCE_FINAL` returns its `index_identity`.

The lifecycle operand/result/attrs contract is therefore:

| opcode | operands | result | attrs | accumulator field |
| --- | --- | --- | --- | --- |
| `REDUCE_INIT` | none | none | `ReduceInitAttrs` | create |
| `REDUCE_UPDATE` | `value` | none | `NoAttrs` | reference |
| `REDUCE_FINAL` | none | reduced value | `NoAttrs` | reference/finalize |
| `ARG_REDUCE_INIT` | none | none | `ArgReduceInitAttrs` | create |
| `ARG_REDUCE_UPDATE` | `value, index` | none | `NoAttrs` | reference |
| `ARG_REDUCE_FINAL` | none | flattened index | `NoAttrs` | reference/finalize |

`REDUCE_AXIS` is pure: operands `(value,)`, result shape is the input shape
with `axis` removed (scalar when the input is one-dimensional), and attrs are
`ReduceAxisAttrs`. It applies `op` in lane order with the declared identity.
`ARG_REDUCE_AXIS` is also pure: operands `(value, index)`, where both have the
same lane shape and `index` has integer dtype; its result is the index shape
with `axis` removed and integer dtype. It selects the maximum value and uses
the supplied flattened row-major index, with `TieBreak.FIRST` only. Neither
axis instruction has an accumulator or mutates
state. Axis reductions require a nonempty input axis and valid axis number.

`REDUCE_AXIS` and `ARG_REDUCE_AXIS` are pure instructions over lane-shaped
values. They preserve enough structure for Triton-style block reductions. They
are not emitted by the first all-serial linearizer.

The complete non-reduction contract is:

| opcode | operands | result | attrs |
| --- | --- | --- | --- |
| `LOOP_BEGIN` | none | scalar induction value | `LoopBeginAttrs` |
| `LOOP_END` | induction value | none | `NoAttrs` |
| `PROGRAM_ID` | none | scalar integer | `ProgramIdAttrs` |
| `IOTA` | none | one-dimensional integer lane value | `IotaAttrs` |
| `CONST` | none | scalar | `ConstAttrs` |
| `BROADCAST` | scalar value | lane value | `BroadcastAttrs` |
| `ALU` | variant-defined values | one value | `ALUAttrs` |
| `CAST` | one value | same shape, target dtype | `CastAttrs` |
| `COMPARE` | two same-shaped values | boolean, same shape | `CompareAttrs` |
| `SELECT` | condition, true value, false value | branch type | `NoAttrs` |
| `LOAD` | offset, optional mask/other | buffer element type | `LoadAttrs` |
| `STORE` | offset, value, optional mask | none | `StoreAttrs` |
| `ASSERT` | boolean condition | none | `NoAttrs` |

The attrs mapping is authoritative and complete:

```python
OP_ATTRS: dict[LinearOp, type[LinearAttrs]] = {
    LinearOp.LOOP_BEGIN: LoopBeginAttrs,
    LinearOp.LOOP_END: NoAttrs,
    LinearOp.PROGRAM_ID: ProgramIdAttrs,
    LinearOp.IOTA: IotaAttrs,
    LinearOp.CONST: ConstAttrs,
    LinearOp.BROADCAST: BroadcastAttrs,
    LinearOp.ALU: ALUAttrs,
    LinearOp.CAST: CastAttrs,
    LinearOp.COMPARE: CompareAttrs,
    LinearOp.SELECT: NoAttrs,
    LinearOp.LOAD: LoadAttrs,
    LinearOp.STORE: StoreAttrs,
    LinearOp.ASSERT: NoAttrs,
    LinearOp.REDUCE_INIT: ReduceInitAttrs,
    LinearOp.REDUCE_UPDATE: NoAttrs,
    LinearOp.REDUCE_FINAL: NoAttrs,
    LinearOp.ARG_REDUCE_INIT: ArgReduceInitAttrs,
    LinearOp.ARG_REDUCE_UPDATE: NoAttrs,
    LinearOp.ARG_REDUCE_FINAL: NoAttrs,
    LinearOp.REDUCE_AXIS: ReduceAxisAttrs,
    LinearOp.ARG_REDUCE_AXIS: ArgReduceAxisAttrs,
}
```

The validator requires `type(instr.attrs) is OP_ATTRS[instr.op]`; subclasses
of a listed attrs record are not accepted implicitly. Adding an opcode or attrs
record must update this mapping, its operand/result contract, and validation in
the same change.

Only the operations shown with a result produce SSA values; accumulator
lifecycle operations have no SSA result except their `*_FINAL` operations as
specified above. A result defined inside a loop follows the lexical lifetime
rules below.

## Linearization algorithm

Linearization is deterministic and scope-aware:

1. Copy numeric input/output buffer IDs from `ScheduledKernelIR`.
2. Walk its structured body in statement order.
3. Emit execution-coordinate instructions when entering scheduled axes.
4. Lower each reachable `Expr` recursively in dependency order.
5. Resolve `AXIS` expressions through the scheduled logical range bindings.
6. Lower `ExprOp.REF` by lowering its single input and reusing that `ValueId`
   with no emitted instruction when its `ValueType` matches; if the REF changes
   dtype, emit the explicit `CAST` required by that source semantic.
7. Resolve source `LOAD` buffers through aligned input buffer IDs.
8. Convert source store outputs through aligned output buffer IDs.
9. Expand serial `ComputeReduction` statements into accumulator lifecycle and
   loop instructions.
10. Emit the explicit current flattened row-major index operand for arg
    reductions from the declared serial axis loops.
11. Emit lane reductions directly when their ranges bind to `LANE` axes.
12. Close lexical loops and validate the resulting kernel.

Preserve expression sharing with a memo keyed by:

```text
MemoKey = (
  expr_uid,
  open_scope_ids,
  resolved_bindings,
)

expr_uid: int                         # stable dependency-first traversal ID
open_scope_ids: tuple[int, ...]       # outer-to-inner LoopBegin axis_id values
resolved_bindings: tuple[             # sorted by range_id
  (range_id, axis_ids, strides, offset, extent, needs_mask), ...
]
```

Assign `expr_uid` by a deterministic dependency-first traversal of reachable
source expressions, never by Python object address. `axis_ids`, `strides`, and
the remaining binding fields are copied as concrete tuples from
`RangeBinding`. Clear only entries whose operands leave scope. A value defined
inside a loop is valid in that loop and nested scopes, but expires at its
`LOOP_END`; an outer value remains valid inside nested loops. `LOOP_END` consumes
its induction `ValueId` as its final use and expires that value. Reduction
`FINAL` results are defined after their axis loops close and may be reused by
dependent reductions and stores.

## Example

For `M=128` and `K=64`:

```text
out[i] = sum(x[i,k] * 2, k)
```

the baseline all-serial form is:

```text
%i = LOOP_BEGIN axis=0 start=0 stop=128 step=1
REDUCE_INIT acc=0 op=SUM value=f32 identity=0 axes=(1,)
%k = LOOP_BEGIN axis=1 start=0 stop=64 step=1
%stride = CONST 64
%row_off = ALU MUL (%i, %stride)
%off = ALU ADD (%row_off, %k)
%x = LOAD buffer=0 (%off)
%two = CONST 2
%value = ALU MUL (%x, %two)
REDUCE_UPDATE acc=0 (%value)
LOOP_END %k
%sum = REDUCE_FINAL acc=0
STORE buffer=1 (%i, %sum)
LOOP_END %i
```

If `2` is used in a lane-shaped multiply, the corresponding fragment is
explicit:

```text
%two_s = CONST 2
%two = BROADCAST shape=(BLOCK,) %two_s
%value = ALU MUL (%x_lanes, %two)
```

For a `ScheduledKernelIR` produced by the planned Triton policy, an output
coordinate is represented by `PROGRAM_ID`, `IOTA`, index arithmetic, a tail
mask, and lane-shaped `LOAD`/`STORE` instructions.

## C scalar plus compiler autovectorization

This is possible and should be the initial C strategy. Vector-capable Linear IR
does not force explicit C vectors because the C scheduling policy can emit only
scalar values and serial loops.

The eventual C renderer should favor:

- canonical counted loops;
- stride-one accesses in the innermost legal loop;
- simple affine pointer arithmetic;
- no unnecessary temporary arrays;
- invariant expressions hoisted outside inner loops;
- `restrict` only when the runtime enforces non-aliasing;
- `-O3` as a normal optimization mode.

For `IntegerOverflowPolicy.WRAP`, C codegen must avoid C signed-overflow UB
(for example by using unsigned modular operations and explicit casts) and must
implement the specified division/modulo rules rather than inheriting accidental
language behavior. Triton codegen likewise must emulate or prove support for
the selected integer policy; unsupported policy is a compile-time rejection.

Floating-point reductions must preserve the selected numeric policy. Do not
enable fast-math silently: reassociation changes strict semantics. For explicit
`INFERENCE_FAST`, C may map the mode to suitable fast-math compiler flags as a
deliberate backend choice; the IR does not mandate one exact flag set. The
backend must still pass project inference conformance tests with
operation/model-appropriate tolerances, and must reject the kernel if it cannot
meet the selected mode. Fast math is not assumed safe merely because the model
is used for inference.

Explicit C SIMD intrinsics can be added later as another scheduling/rendering
policy without changing Linear IR.

## Triton compatibility reminder

The later Triton Python-source backend should be able to map:

```text
PROGRAM_ID        -> tl.program_id
IOTA              -> tl.arange
BROADCAST         -> a backend-neutral repeated lane value
lane arithmetic   -> Triton block-tensor arithmetic
LOAD/STORE mask   -> tl.load/tl.store mask
SELECT            -> tl.where
REDUCE_AXIS       -> tl.sum/tl.max or equivalent
ARG_REDUCE_AXIS   -> Triton arg-reduction logic
```

Do not include Triton imports, source templates, launch grids, autotuning
records, or block-size selection in the initial Linear IR implementation.
For explicit `INFERENCE_FAST`, Triton may use corresponding native or
approximate operations as a deliberate backend choice. It must meet the
project's inference conformance tolerances or reject the kernel; it must never
silently apply fast behavior to `STRICT_IEEE`.

## Validation invariants

Keep `validate_linear_kernel()` beside the records initially. Verify:

1. Instruction IDs and SSA result IDs are unique and non-negative.
2. Every operand is defined earlier and remains in lexical scope.
3. Loop begin/end instructions are balanced and properly nested.
4. Every instruction has the exact closed attrs type for its `LinearOp`; all
   attrs fields have concrete types and no dictionaries or preceding objects.
5. Each `LOOP_BEGIN` has integer `axis_id`/`start`/`stop`/`step` attrs, nonzero
   step, and an integer induction result; each `LOOP_END` consumes the matching
   induction value and closes that scope. Empty and reverse loops have the
   defined half-open trip behavior. Values defined in a loop expire at its end;
   outer values remain visible in nested loops, and the induction value's
   `LOOP_END` use is its final use.
6. `program_rank` is non-negative, every `PROGRAM_ID` dimension is in range,
   and every `IOTA` has positive step, valid bounds, and the exact result shape.
7. Value dtypes and shapes satisfy every operation's rules.
8. Every scalar-to-lane conversion is an explicit, shape-correct `BROADCAST`;
   scalar masks remain whole-value conditions.
9. Every `ALU` variant has a declared arity, dtype rule, and complete numeric
   semantic policy; integer division/modulo by zero is rejected when provable.
10. `LinearSemantics` contains recognized `WRAP` and exactly one of the closed
    `STRICT_IEEE`/`INFERENCE_FAST` floating policies.
11. Memory buffer IDs are declared by the kernel.
12. Load/store offsets have integer dtype.
13. Masks are boolean, scalar or exact-value-shape, and their composed
    predicate/bounds behavior follows the documented lazy rules.
14. Load mask/other flags match operands, and masked loads have a defined
    `other` of exactly the result type and shape.
15. Accumulator IDs are non-negative and unique on creation; only INIT creates,
    UPDATE references inside every declared open axis scope, and FINAL
    references after those scopes close and finalizes exactly once. Only these
    lifecycle ops may set `LinearInstr.accumulator`; INIT/UPDATE have no result
    and FINAL has exactly its specified SSA result.
16. Reduction accumulator state types, identities, operand arities, axis IDs,
    flattened-index operands, and `TieBreak.FIRST` rules are valid. Every
    identity literal must be exactly representable by its declared value or
    index dtype; validation does not silently narrow or round identities.
17. Lane reductions have valid nonempty axes, compatible value/index shapes,
    and expected result shapes/types.
18. `ASSERT` conditions are boolean and gated as specified.
19. No preceding-stage objects remain in attrs or operands.

Validation checks structure and semantics, not backend support or performance.

## Deterministic rendering

Render one instruction per line with stable IDs, dtypes, shapes, operands, and
closed attrs. The renderer is diagnostic text only and must not affect IDs,
operand order, or semantics.

```text
%0:index = loop_begin axis=0 start=0 stop=128 step=1
%1:f32 = load b0[%0]
%2:f32 = const 2.0
%3:f32 = alu.mul %1, %2
store b1[%0], %3
loop_end %0
```

The renderer is diagnostic text, not C or Triton source.

## Implementation stages

### Stage 1: Closed records and validator

Add `ValueType`, result/instruction/kernel records, the explicit `LinearOp`,
ALU/compare/reduction/policy enums, `LinearSemantics`, `AccumulatorId`, every
closed attrs record, validation, and deterministic rendering.

Exit evidence: hand-built scalar and lane kernels validate; malformed SSA,
scope, type, mask, loop-bound, accumulator lifecycle, buffer, ALU, policy, and
semantics cases fail precisely.

### Stage 2: Scalar expression linearization

Lower constants, axis bindings, explicit `BROADCAST`, ALU, casts, comparisons,
selects, `REF`, loads, stores, and serial loops. Preserve expression identity
sharing and implement the complete ALU semantic table. Strict kernels preserve
no-contraction/no-reassociation semantics; fast behavior is available only
through explicit `INFERENCE_FAST`.

Exit evidence: every non-reduction current `ExprOp` has an exhaustive lowering
rule; integer overflow/division/modulo and floating-point edge cases are
defined; and representative scheduled kernels produce stable instruction
streams.

### Stage 3: Bounds and predication

Lower all `BoundsPolicy` variants and lazy-select load predicates into explicit
assertions, composed masks, and fallback values without evaluating inactive
branches.

Exit evidence: concat and both gather conventions never issue an undefined
out-of-range load in the linear semantics.

### Stage 4: Serial reductions

Lower SUM/MAX and compound reduction dependencies to explicitly scoped
accumulator lifecycle instructions. Then add ARGMAX state, current flattened
row-major indices, empty-loop identities, and first-index tie behavior.

Exit evidence: reduction initialization, update scope, finalization placement,
and reuse by epilogues are exact for single, multi-axis, and compound cases.

### Stage 5: Lane and program primitives

Implement `PROGRAM_ID`, `IOTA`, explicit `BROADCAST`, scalar whole-value masks,
masked lane memory, and lane reduction records and validation. No backend is
required yet.

Exit evidence: scheduled kernels produced by `CSchedulePolicy` and
`TritonSchedulePolicy` both linearize without target syntax; the C stream uses
serial loops while the Triton-oriented stream uses program/lane values and
tail masks.

### Stage 6: Global compilation handoff

Linearize every scheduled kernel independently while preserving global kernel
indices, symbolic buffer IDs, and dependency order. The implemented generic
backend contract accepts a validated `LinearKernelIR` plus target options;
physical placement remains in `MemoryPlan` and execution preparation, outside
this IR. See `docs/memory-planning-plan.md` and `docs/execution-plan.md`.

Compilation selects the policy from the backend without making common modules
import backend packages:

```python
scheduled = schedule_kernel(range_kernel, backend.schedule_policy)
linear = linearize(scheduled)
compiled = backend.compile(linear)
```

## Required tests

- exhaustive `ExprOp` lowering coverage;
- explicit `LinearOp`/ALU/compare/reduction enum and closed-attrs coverage;
- deterministic instruction and result numbering;
- lexical SSA scope/lifetime at loop boundaries, induction `LOOP_END` use, and
  deterministic memo keys;
- scalar/lane type and explicit `BROADCAST` rules;
- `CONST`, `CAST`, `COMPARE`, `SELECT` operand order, `PROGRAM_ID`, and `IOTA`
  contracts;
- loop nesting, closed bounds, empty/reverse trips, and induction values;
- exhaustive ALU arity/type/semantic rules, integer overflow/division/modulo,
  floating-point NaN/infinity/signed-zero behavior, and no-FMA/no-reassociation
  guarantees;
- flat address calculation for every rank;
- masked loads/stores and fallback values;
- ERROR/CLAMP/IGNORE bounds policies;
- lazy concat branches, composed source/bounds masks, and inactive-branch
  non-access/non-assert behavior, including scalar whole-value masks;
- SUM/MAX lifecycle operand/attrs/state scopes and identities;
- ARGMAX state, flattened row-major indices, empty reductions, and first-index
  ties;
- dependent compound reductions;
- PROGRAM_ID/IOTA and tail masks;
- lane reductions and axis/result-shape rules;
- `REF` ValueId reuse and explicit cast fallback;
- both `STRICT_IEEE` and `INFERENCE_FAST` primitive/math-function policies,
  inference conformance tolerances, and backend rejection of unsupported modes;
- C-policy scheduled kernels linearize to scalar loop instructions;
- Triton-policy scheduled kernels linearize to program/lane instructions;
- absence of `TensorNode`, `Expr`, and other preceding IR objects;
- deterministic rendering.

## Explicit omissions

Do not initially add:

- C vector intrinsic types or opcodes;
- LLVM-like basic blocks, phi nodes, or arbitrary jumps;
- general frontend control flow;
- register allocation or liveness intervals;
- instruction selection;
- shared/local memory and barriers;
- atomics or scatter conflict handling beyond current graph semantics;
- tensor-core or matrix intrinsics;
- target-specific source fragments;
- optimization passes beyond preserving existing expression sharing;
- a separate serialization format.

The completion criterion is:

> Every validated `ScheduledKernelIR` can be deterministically converted into
> a closed, typed, scope-correct instruction stream expressive enough for a
> scalar-loop C renderer and a later blocked Triton Python renderer.

This criterion is for IR construction, not universal backend support: a backend
may reject a validated stream when it cannot meet its explicit numeric policy
or other required semantics.
