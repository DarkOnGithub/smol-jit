# Minimal Fusion Engine Implementation Plan

## Status

This document describes the fusion design and its implementation boundaries.
The downstream memory and execution seams noted below are now implemented; the
range-fusion design remains the plan for that layer.

## Decision

Use **implicit fusion with an explicit range-kernel result**.

Fusion will not be represented by discovered candidates or mutable fusion
groups. Instead, range demands propagate backward from requested outputs. A
producer is fused when it can be recursively lowered into its consumer without
crossing a retained materialization boundary.

```text
canonical TensorNode DAG
  -> backward range-demand analysis
  -> explicit materialization set with reasons
  -> recursive range lowering across every other edge
  -> explicit RangeKernel DAG
  -> topologically ordered Schedule
```

The materialization set is the fusion plan. `RangeKernel`, its loads, scalar
values, reductions, stores, and dependencies are explicit and independently
validatable.

This follows tinygrad's important idea—fusion is the absence of a surviving
buffer boundary—without copying tinygrad's full UOp, rewrite, device, memory,
and code-generation systems. It deliberately avoids the old smol-infer-v2
candidate discovery, scoring, specialized-pattern, and competing-plan layers.

## Goals

1. Every current `GraphOp` has a complete range-lowering rule.
2. No current pure operation is an unconditional fusion barrier, including
   `CONCAT`, `GATHER`, `ARGMAX`, and reductions.
3. All current composite Tensor APIs work without specialized fusion patterns.
4. Views are folded into coordinates rather than emitted as copy kernels.
5. Elementwise producers and epilogues fuse around reductions.
6. Compatible compound reductions, including stable softmax, are representable
   in one `RangeKernel` without recognizing a softmax pattern.
7. Incompatible fanout is handled conservatively and correctly.
8. Every retained boundary records a deterministic reason.
9. The generated IR remains inspectable through structural validation and a
   deterministic text renderer.
10. Adding a `GraphOp` fails a coverage test until an explicit lowering or
    boundary policy is added.

## Non-goals for the first implementation

- GPU thread/workgroup assignment, tiling, vectorization, or tensor cores.
- Physical allocation calls and runtime view creation. Static lifetime and
  arena-offset planning is provided by `schedule/memory.py`.
- Fusion profitability search or autotuning.
- Specialized matmul, softmax, normalization, or activation recognition.
- Symbolic shapes; current shapes are concrete.
- Mutation, assignment, in-place aliasing, copies, or cross-device execution;
  the current graph exposes none of these as `GraphOp`s.
- Device-specific kernel argument limits in the first correctness milestone.

These can be added after the range semantics and evidence path are stable.

## Existing insertion point

Current graph construction produces immutable `TensorNode`s, and graph tooling
ends at `canonicalize_graph_outputs()`.

The new public scheduling seam should be:

```python
schedule = create_schedule(outputs)
```

`create_schedule` owns canonicalization so callers cannot accidentally schedule
independently canonicalized outputs. It orchestrates the complete graph-to-
schedule path while keeping each internal pass independently testable:

```text
canonicalize all outputs together
  -> rangeify and choose materialization boundaries
  -> lower fused regions to RangeKernel
  -> build symbolic buffers and kernel dependencies
  -> topologically order kernels
  -> validate and return Schedule
```

Static lifetime analysis and physical arena-offset reuse are provided by the
implemented `schedule/memory.py` planner. Physical allocation and view creation
remain downstream from scheduling. Code generation is also downstream from
`create_schedule`.

Relevant existing components to reuse:

- `TensorNode`: `src/core/tensor/tensor.py`
- `GraphOp` and operation families: `src/graph/ops.py`
- canonicalization: `src/graph/canonicalize.py`
- traversal and user analysis: `src/graph/traversal.py`
- concrete view metadata: `src/core/tensor/shapetracker.py`

Multi-output traversal helpers must be added rather than scheduling each output
independently. Independent canonicalization/scheduling would lose cross-output
fanout and multi-output fusion opportunities.

## Proposed package layout

```text
src/schedule/
  __init__.py          # exports the stable create_schedule entry point
  scheduler.py         # orchestrates canonicalization through final Schedule
  ir.py                # shared Schedule, Buffer, dependency, boundary records
  memory.py            # implemented one-device lifetime/arena-offset planning

  fusion/
    __init__.py
    ir.py              # Expr, Range, Load, Reduce, Store, RangeKernel
                       # plus local RangeKernel validation
    indexing.py        # broadcast/view/concat/gather coordinate transforms
    rangeify.py        # range demands and materialization fixpoint
    lower.py           # fused TensorNode regions -> RangeKernel
```

Keep these modules small. Do not introduce separate candidate, selection,
fusion-plan, kernel-plan, and range-program representations. Local expression
and kernel invariants belong in `fusion/ir.py`; schedule dependency validation
belongs in `schedule/ir.py`. Dedicated validation modules should only be
extracted if these checks later become substantial.

Follow-on per-kernel lowering uses `schedule/kernel/scheduled.py` and
`schedule/kernel/linear.py`. Target-aware axis policies may live under
`backends/c/schedule.py` and `backends/triton/schedule.py`; common scheduling
modules must not import those backend packages.

## Position of the range IR

The range IR is a small backend-independent **kernel IR**. It is not the current
semantic graph and it is not a final linear/code-generation IR.

```text
TensorNode semantic graph
  -> fusion/rangeification
  -> RangeKernel IR
  -> global Schedule containing RangeKernels, buffers, and dependencies
  -> ScheduledKernelIR for per-kernel iteration order and bindings
  -> LinearKernelIR
  -> backend-specific program IR/code
```

The direction of consumption is therefore:

- the semantic `TensorNode` graph is consumed to produce range IR;
- the global `Schedule` contains and orders range kernels rather than replacing
  them;
- memory planning consumes schedule buffers and dependencies;
- a kernel scheduler consumes each `RangeKernel` and chooses iteration order
  and target-aware serial/program/lane bindings;
- a linearizer consumes each `ScheduledKernelIR` and emits a closed, ordered
  instruction stream;
- backend lowering consumes linear IR and emits executable programs.

Range IR intentionally preserves structured loops, reductions, predicated
loads, and stores. Linear IR may later turn that structure into ordered control
flow and backend operations. Keeping this boundary prevents fusion from being
tied to any particular CPU/GPU execution model.

Detailed follow-on plans:

- `docs/memory-planning-plan.md`
- `docs/scheduled-kernel-ir-plan.md`
- `docs/linear-kernel-ir-plan.md`
- `docs/execution-plan.md`

## Core data model

### Expressions

Use one hash-consed immutable expression DAG for index and scalar expressions:

```python
@dataclass(frozen=True, slots=True)
class Expr:
    op: ExprOp
    dtype: np.dtype
    inputs: tuple[Expr, ...] = ()
    arg: object | None = None
```

Minimum expression operations:

- literal constant;
- loop/reduction axis reference;
- arithmetic and comparisons;
- cast;
- lazy select;
- buffer load with coordinates and optional predicate;
- reduction;
- arg-reduction result;
- reference to another expression/value.

The expression factory should perform only safe local simplifications: constant
arithmetic, `i + 0`, `i * 1`, `i % 1`, and deduplication. It must not reproduce
the semantic graph rewrite system.

### Ranges

```python
class RangeKind(Enum):
    LOOP = auto()
    REDUCE = auto()

@dataclass(frozen=True, slots=True)
class Range:
    id: int
    extent: int
    kind: RangeKind
```

Extent-one dimensions use constant zero coordinates and need not create a
physical range.

### Loads and runtime checks

A load must support dynamic indices and guarded execution:

```python
Load(buffer, indices, predicate=None)
BoundsCheck(index, extent, policy=ERROR)
```

`predicate` is essential for `CONCAT`: a load from a non-selected concat branch
must not be evaluated with an out-of-bounds coordinate. `Select` therefore has
lazy branch semantics, and lowering/code generation must preserve it.

For `GATHER`, the IR must carry a bounds check for negative or out-of-range
dynamic indices. `IndexError` is the initial semantic contract; backend-specific
checked lowering can be designed later without changing range semantics.

### Reductions

```python
Reduce(op, ranges, value, identity)
ArgReduce(ranges, value, tie_break=FIRST)
```

`ArgReduce` logically carries both the best value and its flattened reduction
index. Ties select the first index in row-major reduction-axis order.

Reductions are values in the expression DAG, not kernel boundaries. A reduction
may consume another reduction value when its range scopes are acyclic and
compatible. This is required for stable softmax:

```text
row_max = reduce_max(x[row, k])
exp_value = exp(x[row, j] - row_max)
row_sum = reduce_sum(exp(x[row, k] - row_max))
out[row, j] = exp_value / row_sum
```

Hash-consed value IDs must preserve sharing so later code generation can
hoist/cache reduction values at their natural loop scope.

### Kernels and schedules

```python
@dataclass(frozen=True, slots=True)
class Store:
    output: TensorNode
    indices: tuple[Expr, ...]
    value: Expr

@dataclass(frozen=True, slots=True)
class RangeKernel:
    loop_ranges: tuple[Range, ...]
    inputs: tuple[TensorNode, ...]
    outputs: tuple[TensorNode, ...]
    stores: tuple[Store, ...]
    values: tuple[Expr, ...]

@dataclass(frozen=True, slots=True)
class Schedule:
    kernels: tuple[RangeKernel, ...]
    dependencies: tuple[tuple[int, ...], ...]
    buffers: tuple[SymbolicBuffer, ...]
    boundaries: tuple[Materialization, ...]
```

All newly materialized output buffers are logically contiguous. View metadata
affects input coordinates, never the contiguous address calculation of a newly
allocated output.

## Fusion algorithm

### 1. Canonicalize all outputs together

Inside `create_schedule`, call `canonicalize_graph_outputs(outputs)`, then
construct one dependency-before-user topological order and one user map across
every output.

### 2. Seed materialization

Initially materialize requested outputs only. Inputs and non-scalar constant
arrays are external read-only buffers, not produced kernels.

Keep a reason on every decision:

```python
Materialization(node, reason, consumer=None, details={})
```

Initial reasons should include:

- `REQUESTED_OUTPUT`
- `INCOMPATIBLE_FANOUT`
- `INCOMPATIBLE_REDUCTION_SCOPE`
- `BACKEND_CAPABILITY`
- `KERNEL_INPUT_LIMIT`
- `KERNEL_COMPLEXITY_LIMIT`
- `FUTURE_SIDE_EFFECT`

No current `GraphOp` is intrinsically assigned one of these reasons.

### 3. Propagate coordinate demands backward

A demand describes how one planned kernel accesses one tensor:

```python
Demand(
    node,
    coordinates,
    predicate,
    loop_scope,
    reduction_scope,
    requesting_output,
)
```

Starting from fresh contiguous output ranges, call the operation's indexing rule
to derive demands on each input.

- Elementwise operations propagate broadcast-adjusted output coordinates.
- Views transform coordinates.
- Reductions add reduction ranges and inject them into input coordinates.
- `CONCAT` creates predicated demands for each input segment.
- `GATHER` first demands the index tensor, then uses the loaded scalar as one
  source coordinate.

### 4. Reconcile fanout

Canonicalize expressions before comparing demands.

Demands are compatible when they have equivalent coordinates, predicates, and
range scopes, or when they can be represented as outputs of one multi-output
kernel. Compatible demands share the producer expression.

When consumers require irreconcilable domains, materialize the producer and
restart those demands from fresh contiguous ranges. This process runs to a
fixpoint because introducing one boundary changes upstream range domains.

The first implementation may use a conservative rule:

1. Share exactly equivalent demands within one kernel.
2. Merge requested outputs only when loop domains are identical.
3. Otherwise materialize the common producer.

This is correct and leaves clear room for partial-axis realization later.

### 5. Lower each materialized output

For each materialized produced node, recursively lower its expression:

```python
def lower_value(node, coordinates, current_kernel):
    if node is an external source:
        return lower_source(node, coordinates)
    if node is materialized and node not in current_kernel.outputs:
        return load_materialized(node, coordinates)
    return LOWERING_RULES[node.op](node, coordinates, current_kernel)
```

Crossing no retained materialization means fusion. Memoize by
`(node, coordinates, predicate, reduction_scope)` so shared subgraphs remain
shared without relying on graph shape alone.

### 6. Build dependencies and topologically order kernels

A kernel depends on the kernel owning every materialized input it loads. Perform
a stable Kahn topological sort and reject cycles. Input/constant buffers do not
create kernel dependencies.

## Complete current operation coverage

`GraphOp` currently contains 30 primitives. The lowering registry coverage test
must compare against this complete set.

### Sources

| Operation | Current metadata | Range lowering |
|---|---|---|
| `INPUT` | `name`, shape, dtype, device | External buffer load at the demanded logical coordinates. |
| `CONST` | `attrs["value"]`, scalar or copied NumPy array | Scalar/fill constants become literals. Array payloads become immutable constant-buffer loads using demanded coordinates. |
| `ARANGE` | `start`, `stop`, `step`; one-dimensional static shape | Compute `start + coordinate[0] * step`, cast exactly to the node dtype. No buffer. |

### Elementwise and select

| Operations | Inputs | Range lowering |
|---|---|---|
| `ADD`, `SUB`, `MUL`, `DIV`, `MAXIMUM` | two broadcastable tensors | Right-align each input shape; coordinate is zero where input dimension is one, otherwise the corresponding output coordinate. Emit scalar ALU. |
| `EQ`, `LT`, `LE`, `GT`, `GE` | two broadcastable tensors | Same indexing as binary arithmetic; emit boolean scalar result. |
| `NEG`, `EXP`, `LOG`, `RSQRT`, `SIN`, `COS` | one shape-preserving input | Propagate coordinates unchanged and emit scalar unary operation. |
| `CAST` | one input; `attrs["to_dtype"]` | Propagate coordinates and emit explicit scalar cast preserving intermediate rounding. |
| `WHERE` | condition, true value, false value | Broadcast all three inputs independently. Emit lazy `Select`; only the selected branch may perform guarded loads. |

The scalar operation registry must define dtype behavior explicitly rather than
re-running NumPy promotion. Tensor construction has already selected each
node's output dtype.

### Views and movement

All current shapes are concrete, so every current view can be represented with
integer coordinate expressions.

| Operation | Current metadata | Output-to-input mapping |
|---|---|---|
| `RESHAPE` | `attrs["shape"]` | Flatten output coordinates in row-major logical order, then unravel into the source logical shape. Recurse through earlier views afterward. |
| `PERMUTE` | `attrs["dims"]` | For each output axis `i`, assign its coordinate to source axis `dims[i]`. |
| `EXPAND` | output shape in attrs | Right-align source and output. Added/broadcast singleton axes map to zero; equal axes map to the output coordinate. |
| `SLICE` | normalized-at-lowering Python `slice` tuple | For each source dimension use `start + output_coordinate * step`, where `(start, stop, step) = slice.indices(source_extent)`. Negative steps are valid. |
| `CONCAT` | variadic inputs, `attrs["axis"]` | Build prefix sums along the concat axis. For input `n`, predicate on its interval and use `out_axis - prefix[n]`; other axes pass through. Combine branches with lazy selects/guarded loads. |

`squeeze`, `unsqueeze`, `transpose`, `T`, `flip`, `stack`, `split`, `chunk`, and
basic `__getitem__` do not require additional rules: they construct the view and
concat primitives above.

Do not initially lower views by calling `ShapeTracker.linear_index()`: it only
accepts concrete integer coordinates. Per-operation symbolic mappings compose
directly and preserve logical reshape semantics through non-contiguous inputs.
`ShapeTracker` can later gain an expression-producing API and become an
optimization/validation aid.

### Dynamic indexing

`GATHER` has two current shape conventions and both must be supported.

1. **Index rank equals source rank**
   - Output shape is the index shape.
   - Load the index value at the output coordinates.
   - Replace the selected source axis with that value.
   - On other axes, apply source broadcasting (`0` for a source singleton,
     otherwise the corresponding output coordinate).

2. **Index rank differs from source rank**, including `embedding`
   - Output shape is
     `source[:axis] + index.shape + source[axis + 1:]`.
   - Index coordinates are the output-coordinate slice beginning at `axis` with
     `index.ndim` entries.
   - Source coordinates before/after the gather axis come from the corresponding
     output prefix/suffix.
   - Replace the gather-axis source coordinate with the loaded index value.

The index load and source load remain ordinary expressions, so producers of
both the data and index tensors can fuse into the gather consumer. Dynamic
bounds checks must execute before the source load.

### Reductions

| Operation | Current metadata | Range lowering |
|---|---|---|
| `SUM` | normalized axis tuple, `keepdims`; accumulator cast may already be in graph | Add one `REDUCE` range per reduced source axis. Insert them into source coordinates. Identity is typed zero. Cast final value to node dtype if needed. |
| `MAX` | normalized axis tuple, `keepdims` | Same coordinate construction. Use the dtype's lowest representable value only for non-empty domains; an empty domain raises `ValueError`. |
| `ARGMAX` | public API reduces one axis, or flatten+reduce; output `int64` | Reduce `(value, row-major reduction index)` pairs. Replace on larger value only, preserving the earlier index on ties. Empty domain raises `ValueError`. |

For `keepdims=True`, reduced output axes exist with extent one and coordinate
zero; replace those zero coordinates with reduction axes when mapping to the
input. For `keepdims=False`, insert reduction axes at their original source-axis
positions.

Multiple reduction axes use row-major lexical iteration. The IR should support
the general normalized axis tuple even though public `argmax()` currently takes
one axis.

### Composite API coverage

These APIs require no fusion patterns because they lower to primitives:

- `log1p`, `sqrt`, `tanh`, `relu`, `sigmoid`, `silu`, `gelu`;
- `mean`, stable `softmax`;
- vector, matrix, and batched `matmul`, `dot`, `bmm`;
- transpose, squeeze/unsqueeze, flip;
- stack, split, chunk, and basic indexing;
- embedding.

End-to-end tests are still required for each composite because they exercise
important combinations: compound reductions in softmax, reduction plus views
in matmul, concat plus inserted dimensions in stack, and dynamic indexing in
embedding.

## Materialization policy

All current operations are pure. An operation kind alone must therefore never
force a boundary.

Retain a boundary only when one of these applies:

1. The node is a requested output.
2. Fanout demands cannot be represented in one range scope without duplicating
   an unbounded amount of work.
3. Reduction scopes are cyclic or incompatible.
4. A selected backend cannot implement a required feature such as dynamic
   indexing, compound reductions, or predicated loads.
5. A deterministic kernel input/complexity limit is exceeded.
6. Future mutation, alias, copy, or side-effect operations require ordering.

Correctness policy must be separate from profitability. Optional limits can
materialize additional nodes, but disabling them must not change semantics.

## Implementation stages

### Stage 1: IR and local validation

Implement expression/range/kernel records, hash-consing, local validation in the
IR modules, and deterministic text rendering.

Validator invariants:

- unique range IDs within a kernel;
- every axis reference is in scope;
- reduction ranges do not escape their value scope;
- every buffer load refers to a declared input;
- every store refers to a declared output;
- output store coordinates match output rank;
- dependencies point only to earlier kernels after scheduling;
- lazy-select branches preserve load predicates;
- dtype of every expression is explicit.

Exit evidence: valid hand-built kernels for scalar ALU, guarded select, and
reduction pass validation and render deterministically; malformed variants fail
with precise invariant errors.

### Stage 2: Sources and elementwise fusion

Add multi-output graph traversal, output range creation, source lowering,
broadcast mapping, all scalar operations, and recursive inlining.

Exit evidence: every source/elementwise `GraphOp` produces the expected scalar
IR, and an arbitrary elementwise chain creates one kernel with no intermediate
loads.

### Stage 3: Complete movement fusion

Add coordinate transforms for reshape, permute, expand, slice, and concat.

Exit evidence: randomized view chains, negative-step slices, concat at every
axis, and stack/split/chunk produce independently checked coordinate maps and no
operation-forced intermediate kernel.

### Stage 4: Dynamic gather fusion

Add dynamic load indices, bounds checks, both gather shape conventions, and
embedding coverage.

Exit evidence: data producers and index producers both inline into gather; both
shape conventions produce the expected dynamic coordinates, and each source
load is dominated by an explicit bounds check.

### Stage 5: Reductions and compatible compound reductions

Add reduction scope construction, identities, keepdims mapping, arg-reduction,
and expression dependencies between reductions.

Exit evidence: SUM/MAX/ARGMAX, mean, matmul, and stable softmax produce the
expected range scopes, identities, value dependencies, and stores. Softmax is
represented as one compatible compound-reduction kernel when backend
capabilities allow it; no softmax pattern matcher exists.

### Stage 6: Global demand reconciliation and scheduling

Add materialization fixpoint, fanout reconciliation, compatible multi-output
kernels, dependency construction, stable topological ordering, and boundary
diagnostics.

Exit evidence: diamonds, shared reductions, multiple requested outputs, and
incompatible views produce deterministic kernels and only necessary retained
boundaries.

### Stage 7: Integration and limits

Expose `create_schedule`, add optional backend capability/limit records, cache
schedules using canonical graph keys, and document the stable IR contract for
future code generation.

Do not add scoring or specialized candidates. A limit is a direct predicate on
one prospective kernel and records one boundary reason.

## Verification strategy

Before a real execution backend exists, the evidence path is deliberately
structural:

```text
Tensor graph
  -> create_schedule
  -> validate schedule
  -> render range IR
  -> assert coordinates, scopes, dtypes, guards, boundaries, and dependencies
```

This establishes scheduling and range-lowering structure, not numerical backend
execution. End-to-end numerical differential tests should be added when the
first real backend can execute `RangeKernel`; building a second interpreter only
for fusion verification is outside the minimal engine.

### Verification affordances

1. Structural validation for expressions, ranges, kernels, and schedules.
2. Deterministic text rendering for ranges, loads, reductions, stores, and
   boundaries.
3. A test-only evaluator limited to pure integer coordinate expressions. It may
   substitute concrete axis values into index arithmetic, but must not execute
   loads, reductions, kernels, or schedules.

Expected coordinate maps in tests must be computed independently from lowering
helpers; otherwise one indexing bug could validate itself.

### Required test layers

1. **Expression tests:** simplification, hashing, dtype, lazy select, bounds.
2. **Coordinate-map tests:** enumerate small concrete output coordinates and
   compare generated input coordinates against independently computed mappings.
3. **Per-op lowering tests:** exact scalar IR, coordinates, ranges, and guards
   for every `GraphOp`.
4. **Structural tests:** expected kernel count, inputs, stores, ranges, and
   boundary reasons.
5. **Composite tests:** every public composite API listed above.
6. **Fanout tests:** compatible and incompatible diamonds and multiple outputs.
7. **Error tests:** empty MAX/ARGMAX, invalid gather, invalid range scope.

### Exhaustive registry guard

Add a test equivalent to:

```python
assert set(GraphOp) == set(LOWERING_RULES)
```

If source handling is separate, compare against the union of source and ordinary
lowering registries. This test is the definition of primitive operation
coverage and must fail whenever a new operation has no scheduling semantics.

### Initial structural expectations

- A pure elementwise chain: one kernel.
- Elementwise -> view chain -> elementwise: one kernel.
- Elementwise -> SUM/MAX -> elementwise: one kernel.
- Matmul decomposition: one reduction kernel before backend-imposed limits.
- Stable softmax: one compatible compound-reduction kernel when supported.
- Concat or gather with fusible producers/consumer: one kernel.
- Explicitly incompatible fanout: one materialized producer plus consumer
  kernels, each with `INCOMPATIBLE_FANOUT` recorded.
- Compatible multiple outputs: one multi-output kernel.

## Completion criteria

The minimal fusion engine is complete when:

1. The exhaustive registry guard covers all 30 current `GraphOp`s.
2. Every primitive has focused lowering coverage and every current composite has
   structural schedule coverage.
3. No current operation is an unconditional fusion boundary.
4. Every kernel boundary is explained by requested output, range incompatibility,
   backend capability, or an explicit deterministic limit.
5. Views, concat, gather, reductions, and argmax can all exist inside fused
   kernels.
6. Stable softmax and matmul require no specialized graph pattern.
7. Schedule validation rejects malformed ranges, loads, reductions, stores, and
   dependencies before execution.
8. The implementation contains no candidate discovery/scoring/selection layer.
