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
9. Contain only numeric buffer IDs, closed attrs, and primitive values.

It must not contain:

- `TensorNode`, `GraphOp`, `RangeKernel`, or `ScheduledKernelIR` objects;
- reshape, permute, concat, gather, or other tensor-level operations;
- fusion/materialization logic;
- physical memory addresses or allocations;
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
- Arithmetic follows exact shape equality or scalar-to-lane broadcasting.
- Memory indices, masks, and values may be scalar or lane-shaped.

Do not add explicit C vector types such as `float32x4`. Triton naturally maps a
lane shape to a block tensor; scalar C schedules simply never create lane-shaped
values.

## Instruction model

Allow zero or one SSA result. Reduction state uses a separate controlled
accumulator namespace:

```python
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

@dataclass(frozen=True, slots=True)
class LinearKernelIR:
    input_buffer_ids: tuple[int, ...]
    output_buffer_ids: tuple[int, ...]
    instructions: tuple[LinearInstr, ...]
```

Scalar values use SSA. Serial reductions additionally use explicit
`AccumulatorId`s because a loop-carried accumulator is state, not an ordinary
acyclic SSA value. Only reduction instructions may create or mutate one.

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

Use `IOTA` rather than `ARANGE` to avoid confusion with frontend
`GraphOp.ARANGE`. A later Triton renderer may emit `tl.arange` for it.

### Scalar and lane expressions

```text
CONST
ALU
CAST
COMPARE
SELECT
```

`ALU` carries a closed arithmetic/transcendental operation enum rather than
creating one Linear opcode per operation. The enum must exhaustively cover all
non-structural current `ExprOp`s. Add a coverage test so a new `ExprOp` cannot
silently reach code generation.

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
    has_mask: bool = False
    has_other: bool = False

@dataclass(frozen=True, slots=True)
class StoreAttrs(LinearAttrs):
    buffer_id: int
    has_mask: bool = False
```

Operand order is closed and documented:

```text
LOAD:  offset [, mask, other]
STORE: offset, value [, mask]
```

The linearizer converts logical multidimensional indices to a flat element
offset using concrete shape strides. A mask must be boolean and scalar or match
the loaded/stored value shape. A masked load always has a defined `other`
value; zero is sufficient when a following lazy select discards that branch.

Bounds policies lower as follows:

- `ERROR` -> `ASSERT` before the memory operation;
- `CLAMP` -> clamped offset arithmetic;
- `IGNORE` -> mask plus defined fallback value.

For a predicated load, an `ERROR` assertion is itself gated: its condition is
equivalent to `not load_mask or index_in_bounds`. An unselected lazy branch must
not raise or access memory. For lane values, the assertion applies only to
active lanes.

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

The lifecycle operations implement reductions over serial loops. `INIT`
creates an accumulator, `UPDATE` mutates only that accumulator inside the
declared loop scope, and `FINAL` produces an SSA result after the loops close.

`REDUCE_AXIS` and `ARG_REDUCE_AXIS` are pure instructions over lane-shaped
values. They preserve enough structure for Triton-style block reductions. They
are not emitted by the first all-serial linearizer.

Arg-reduction state contains best value and flattened row-major index. Update
semantics must preserve `TieBreak.FIRST`; equal values do not replace the
existing index.

## Linearization algorithm

Linearization is deterministic and scope-aware:

1. Copy numeric input/output buffer IDs from `ScheduledKernelIR`.
2. Walk its structured body in statement order.
3. Emit execution-coordinate instructions when entering scheduled axes.
4. Lower each reachable `Expr` recursively in dependency order.
5. Resolve `AXIS` expressions through the scheduled logical range bindings.
6. Resolve source `LOAD` buffers through aligned input buffer IDs.
7. Convert source store outputs through aligned output buffer IDs.
8. Expand serial `ComputeReduction` statements into accumulator lifecycle and
   loop instructions.
9. Emit lane reductions directly when their ranges bind to `LANE` axes.
10. Close lexical loops and validate the resulting kernel.

Preserve expression sharing with a memo keyed by:

```text
(identity of source Expr, active lexical scope, resolved range bindings)
```

Do not deliberately duplicate a hash-consed expression. Clear only entries
whose operands leave scope. Reduction results become ordinary SSA values after
their `FINAL` instruction and can be reused by dependent reductions and stores.

## Example

For:

```text
out[i] = sum(x[i,k] * 2, k)
```

the baseline all-serial form is:

```text
%i = LOOP_BEGIN extent=M
%acc0 = REDUCE_INIT SUM identity=0
%k = LOOP_BEGIN extent=K
%off = ALU linear_index(%i, %k)
%x = LOAD buffer=0 (%off)
%two = CONST 2
%value = ALU MUL (%x, %two)
REDUCE_UPDATE acc0 (%value)
LOOP_END %k
%sum = REDUCE_FINAL acc0
STORE buffer=1 (%i, %sum)
LOOP_END %i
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
- optional alignment facts only when proven;
- `-O3` as a normal optimization mode.

Floating-point reductions must preserve the selected numeric policy. Do not
enable `-ffast-math` silently: reassociation changes semantics. Make relaxed
math an explicit later backend option. Transcendental-loop vectorization also
depends on compiler and vector-math-library support and is not guaranteed.

Explicit C SIMD intrinsics can be added later as another scheduling/rendering
policy without changing Linear IR.

## Triton compatibility reminder

The later Triton Python-source backend should be able to map:

```text
PROGRAM_ID        -> tl.program_id
IOTA              -> tl.arange
lane arithmetic   -> Triton block-tensor arithmetic
LOAD/STORE mask   -> tl.load/tl.store mask
SELECT            -> tl.where
REDUCE_AXIS       -> tl.sum/tl.max or equivalent
ARG_REDUCE_AXIS   -> Triton arg-reduction logic
```

Do not include Triton imports, source templates, launch grids, autotuning
records, or block-size selection in the initial Linear IR implementation.

## Validation invariants

Keep `validate_linear_kernel()` beside the records initially. Verify:

1. Instruction IDs and SSA result IDs are unique and non-negative.
2. Every operand is defined earlier and remains in lexical scope.
3. Loop begin/end instructions are balanced and properly nested.
4. `PROGRAM_ID` dimensions and `IOTA` bounds are valid.
5. Value dtypes and shapes satisfy every operation's rules.
6. Scalar-to-lane broadcasting is explicit and legal.
7. Memory buffer IDs are declared by the kernel.
8. Load/store offsets have integer dtype.
9. Masks are boolean and shape-compatible.
10. Masked loads have defined fallback values.
11. Accumulator IDs are unique, initialized before updates, updated only inside
    their declared scopes, and finalized exactly once.
12. Serial reduction finalization occurs after its reduction loops close.
13. Lane reductions name valid axes and return the expected shape.
14. `ASSERT` conditions are boolean.
15. No preceding-stage objects remain in attrs or operands.

Validation checks structure and semantics, not backend support or performance.

## Deterministic rendering

Render one instruction per line with stable IDs, dtypes, shapes, operands, and
closed attrs:

```text
%0:index = loop_begin extent=128
%1:f32 = load b0[%0]
%2:f32 = const 2.0
%3:f32 = alu.mul %1, %2
store b1[%0], %3
loop_end %0
```

The renderer is diagnostic text, not C or Triton source.

## Implementation stages

### Stage 1: Closed records and validator

Add `ValueType`, result/instruction/kernel records, the minimal opcode enum,
closed attrs, validation, and deterministic rendering.

Exit evidence: hand-built scalar and lane kernels validate; malformed SSA,
scope, type, mask, loop, accumulator, and buffer cases fail precisely.

### Stage 2: Scalar expression linearization

Lower constants, axis bindings, ALU, casts, comparisons, selects, loads,
stores, and serial loops. Preserve expression identity sharing.

Exit evidence: every non-reduction current `ExprOp` has an exhaustive lowering
rule and representative scheduled kernels produce stable instruction streams.

### Stage 3: Bounds and predication

Lower all `BoundsPolicy` variants and lazy-select load predicates into explicit
assertions, masks, and fallback values.

Exit evidence: concat and both gather conventions never issue an undefined
out-of-range load in the linear semantics.

### Stage 4: Serial reductions

Lower SUM/MAX and compound reduction dependencies to accumulator lifecycle
instructions. Then add ARGMAX state and first-index tie behavior.

Exit evidence: reduction initialization, update scope, finalization placement,
and reuse by epilogues are exact for single, multi-axis, and compound cases.

### Stage 5: Lane and program primitives

Implement `PROGRAM_ID`, `IOTA`, lane broadcasting, masked lane memory, and
lane reduction records and validation. No backend is required yet.

Exit evidence: scheduled kernels produced by `CSchedulePolicy` and
`TritonSchedulePolicy` both linearize without target syntax; the C stream uses
serial loops while the Triton-oriented stream uses program/lane values and
tail masks.

### Stage 6: Global compilation handoff

Linearize every scheduled kernel independently while preserving global kernel
indices, symbolic buffer IDs, and dependency order. Define the future backend
contract as accepting a validated `LinearKernelIR` plus target options.

Compilation selects the policy from the backend without making common modules
import backend packages:

```python
scheduled = schedule_kernel(range_kernel, backend.schedule_policy)
linear = linearize(scheduled)
compiled = backend.compile(linear)
```

## Required tests

- exhaustive `ExprOp` lowering coverage;
- deterministic instruction and result numbering;
- lexical SSA scope and sharing;
- scalar/lane type and broadcasting rules;
- loop nesting and induction values;
- flat address calculation for every rank;
- masked loads/stores and fallback values;
- ERROR/CLAMP/IGNORE bounds policies;
- lazy concat branches;
- SUM/MAX lifecycle and identities;
- ARGMAX first-index ties;
- dependent compound reductions;
- PROGRAM_ID/IOTA and tail masks;
- lane reductions;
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
