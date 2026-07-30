# Scheduled Kernel IR Implementation Plan

## Status and decision

The fusion scheduler already produces validated `RangeKernel` objects and a
global `Schedule`:

```text
TensorNode graph
  -> create_schedule
  -> Schedule[RangeKernel]
```

The next per-kernel layer will be `ScheduledKernelIR`:

```text
RangeKernel
  -> schedule_kernel(policy)
  -> ScheduledKernelIR
  -> linearize
  -> LinearKernelIR
```

`Schedule` and `ScheduledKernelIR` are different concepts:

- `Schedule` orders kernels and owns symbolic buffers and dependencies.
- `ScheduledKernelIR` orders the iteration and reduction work inside one
  kernel.

The implementation must be smaller than old-v2. It will not copy the
`RangeProgram -> SemanticKernelIR -> ScheduledKernelIR` chain or duplicate the
entire expression hierarchy. Scheduled statements may refer directly to the
immutable, hash-consed `Expr` DAG from `RangeKernel`; `LinearKernelIR` will be
the first closed, graph-free instruction representation.

## Responsibilities

`ScheduledKernelIR` must decide:

1. Physical iteration axes and their outer-to-inner order.
2. How each logical `Range` coordinate is produced.
3. Where reductions are computed relative to output loops.
4. Ordering between dependent and compound reductions.
5. Where output stores occur.
6. Which execution binding is intended for each physical axis.

It must preserve:

- lazy `SELECT` semantics;
- predicated loads and bounds checks;
- `ReduceOp` identities and dtypes;
- `ArgReduce` first-index tie breaking;
- expression sharing by `Expr` identity;
- input/output buffer order from the global `Schedule`.

It must not decide:

- fusion or materialization boundaries;
- cross-kernel dependencies;
- physical allocation and buffer reuse. The common one-device lifetime and
  arena-offset planner is implemented separately; see
  `docs/memory-planning-plan.md` and its executable handoff in
  `docs/execution-plan.md`;
- concrete C or Triton syntax;
- register allocation or instruction selection;
- autotuning, tensor cores, or shared-memory algorithms.

## Placement

Keep per-kernel scheduling separate from the global `Schedule` records:

```text
src/schedule/kernel/
  __init__.py                # public per-kernel scheduling exports
  scheduled.py               # records, schedule_kernel, validation, rendering
  linear.py                  # next IR layer and linearizer; planned separately

src/backends/c/
  schedule.py                # CSchedulePolicy only; renderer/runtime later

src/backends/triton/
  schedule.py                # TritonSchedulePolicy only; renderer/runtime later
```

Suggested tests:

```text
tests/test_schedule_kernel_scheduled.py
tests/test_schedule_kernel_linear.py
```

Use one file per IR layer initially. Split `scheduled.py` or `linear.py` into a
subpackage only after that individual file becomes difficult to navigate.

## Core records

### Execution axes

A logical `Range` describes tensor semantics. A `ScheduledAxis` describes one
physical execution dimension.

```python
class AxisBinding(Enum):
    SERIAL = auto()
    PROGRAM = auto()
    LANE = auto()


@dataclass(frozen=True, slots=True)
class ScheduledAxis:
    id: int
    extent: int
    binding: AxisBinding
```

Semantics:

- `SERIAL`: ordinary ordered loop.
- `PROGRAM`: independent program or outer parallel instance.
- `LANE`: block/vector lane values evaluated together.

Only `SERIAL` is produced by the common baseline scheduler. Backend-owned
policies may also produce `PROGRAM` and `LANE`. The vocabulary remains
backend-neutral, while a particular scheduled kernel may contain target-aware
decisions. These bindings are not C intrinsics or Triton APIs.

### Logical range bindings

Tiling creates more physical axes than logical ranges, so a direct
`Range -> ScheduledAxis` map is insufficient.

```python
@dataclass(frozen=True, slots=True)
class RangeBinding:
    range_id: int
    axis_ids: tuple[int, ...]
    strides: tuple[int, ...]
    offset: int
    extent: int
    needs_mask: bool = False
```

Baseline C-style scheduling binds a logical range directly:

```text
r0 = serial_axis0
```

A binding means:

```text
logical_coordinate = offset + sum(axis_value * stride)
```

The planned Triton blocked policy binds:

```text
r0 = program0 * BLOCK + lane0
needs_mask = true
```

`needs_mask` means the linearizer must generate `r0 < extent` and combine it
with every affected load/store mask. This intentionally supports only affine
range bindings: direct serial axes and ordinary program/lane tiling. Add a more
general schedule-index expression only when a real scheduling policy requires
one.

### Policy contract

Policies choose physical axes and logical bindings, but common code owns
reduction/store placement:

```python
@dataclass(frozen=True, slots=True)
class AxisPlan:
    axes: tuple[ScheduledAxis, ...]
    bindings: tuple[RangeBinding, ...]


class KernelSchedulePolicy(Protocol):
    name: str

    def plan_axes(self, kernel: RangeKernel) -> AxisPlan: ...
```

`schedule_kernel()` validates the returned `AxisPlan`, then builds the common
structured body. A backend policy must not construct `Block`, reduction, or
store statements itself.

### Structured body

Use a small tree instead of copying every `Expr` variant:

```python
class ScheduledStmt: ...

@dataclass(frozen=True, slots=True)
class Block(ScheduledStmt):
    statements: tuple[ScheduledStmt, ...]

@dataclass(frozen=True, slots=True)
class For(ScheduledStmt):
    axis_id: int
    body: Block

@dataclass(frozen=True, slots=True)
class ComputeReduction(ScheduledStmt):
    result_id: int
    expression: Expr
    axis_ids: tuple[int, ...]

@dataclass(frozen=True, slots=True)
class WriteStore(ScheduledStmt):
    store_index: int

@dataclass(frozen=True, slots=True)
class ScheduledKernelIR:
    source: RangeKernel
    input_buffer_ids: tuple[int, ...]
    output_buffer_ids: tuple[int, ...]
    axes: tuple[ScheduledAxis, ...]
    bindings: tuple[RangeBinding, ...]
    body: Block
```

`ComputeReduction.expression` must be a `REDUCE` or `ARG_REDUCE` expression
already owned by `source`. The statement fixes its placement and traversal
order. The linearizer later expands it into serial accumulator instructions or
a vector-axis reduction.

`WriteStore` references `source.stores` by index. The linearizer resolves
reduction expressions through the preceding `ComputeReduction` result IDs and
then lowers the remaining expression DAG.

Do not initially add `LetStmt`, copies of `Load`/`Store`, arbitrary `IfStmt`,
or scheduled versions of every scalar expression. Add a statement only when it
encodes information absent from `RangeKernel`.

## Baseline serial scheduling

The first scheduler is deterministic and target-independent enough to test:

1. Create one `SERIAL` axis for every `RangeKernel.loop_ranges` item.
2. Discover all reachable reduction expressions by identity and create one
   `SERIAL` axis for every distinct declared reduction range.
3. Preserve logical loop-range order, outermost first, and reduction declaration
   order within each reduction.
4. Bind each logical loop/reduction range directly to its serial induction
   value.
5. Topologically order reductions by expression dependency.
6. Place each reduction at the shallowest loop scope containing all of its
   non-reduction axis dependencies.
7. Emit each store after every reduction value on which it depends.

No tiling, interchange heuristic, parallelization, or vectorization belongs in
this first policy.

Example:

```text
out[i] = sum(x[i,k] * w[i,k], k) + bias[i]
```

becomes:

```text
For(i):
  ComputeReduction(value0, SUM over k)
  WriteStore(out using value0)
```

The linearizer expands `ComputeReduction` into initialization, a loop over
`k`, updates, and finalization.

## Compound reductions

Reduction expressions form a dependency DAG. Schedule them in stable
topological order at their natural outer scope.

For stable softmax:

```text
row_max = max(x[row,k], k)
row_sum = sum(exp(x[row,k] - row_max), k)
out[row,j] = exp(x[row,j] - row_max) / row_sum
```

the body is conceptually:

```text
For(row):
  ComputeReduction(max_value, MAX over k)
  ComputeReduction(sum_value, SUM over k, depends=max_value)
  For(j):
    WriteStore(out using max_value and sum_value)
```

No softmax pattern is needed. If a target cannot lower compound reductions,
fusion capabilities must retain a boundary before this stage.

## Scheduling policies

The scheduler API should accept a policy rather than importing a backend:

```python
scheduled = schedule_kernel(
    range_kernel,
    input_buffer_ids=...,
    output_buffer_ids=...,
    policy=policy,
)
```

Common scheduling code defines `KernelSchedulePolicy` but does not import
backend policy modules. Backend packages may import the common contract.

### Serial baseline policy

`SerialSchedulePolicy` lives in `schedule/kernel/scheduled.py` and directly
binds every logical loop and reduction range to one `SERIAL` axis. It is the
reference correctness policy and fallback for tests.

### C policy

`backends/c/schedule.py` implements `CSchedulePolicy` before the C renderer.
Its initial behavior is intentionally close to the serial baseline:

- use `SERIAL` axes only;
- preserve a deterministic outer-to-inner order;
- keep the most contiguous legal output traversal innermost;
- keep reduction ranges serial;
- emit no explicit lane/vector binding.

The eventual C renderer emits canonical loops and lets Clang/GCC autovectorize
legal inner loops. The policy may become more sophisticated later without
changing Scheduled IR.

### Triton policy

`backends/triton/schedule.py` implements a minimal
`TritonSchedulePolicy(block_size=...)` before source generation:

- choose one eligible output range, initially the innermost range;
- split it into a `PROGRAM` axis and `LANE` axis;
- bind `r = program * block_size + lane`;
- require a tail mask when the extent is not divisible by `block_size`;
- leave remaining output and reduction ranges `SERIAL` initially;
- optionally bind a reduction to lanes only after capability and validation
  rules for that reduction are implemented.

This policy is correctness-oriented rather than performant, but proves that
the common IR can represent a blocked program. It must not contain
`tl.program_id`, `tl.arange`, launch code, or source templates.

Scalar/zero-rank kernels may use the serial fallback until Triton launch-grid
semantics are implemented.

## Validation invariants

Keep `validate_scheduled_kernel()` in
`src/schedule/kernel/scheduled.py` initially. It must verify:

1. `source` is a valid `RangeKernel`.
2. Axis IDs are unique and extents are non-negative.
3. Every logical loop and reduction range has exactly one binding.
4. Binding axis IDs reference only declared scheduled axes.
5. Axis/stride lengths match, extents agree with their logical ranges, and a
   binding that can exceed its extent requires a mask.
6. Every `For` refers to a `SERIAL` axis and lexical nesting agrees with axis
   order.
7. Every reduction statement references a source reduction expression.
8. Reduction statements are topologically ordered before their users.
9. Reduction axis bindings match the expression's declared ranges.
10. Every source store is written exactly once.
11. Input/output buffer ID counts match the source kernel declarations.
12. Result IDs are unique and defined before use.

Validation must not estimate profitability or backend resource usage.

## Deterministic rendering

Provide compact stable text before any backend exists:

```text
scheduled kernel inputs=[0] outputs=[1]
  axis s0 serial extent=M binds r0=s0
  for s0:
    reduce v0 = SUM axes=[s1]
    store #0
```

Do not include object addresses or unordered mapping iteration.

## Implementation stages

### Stage 1: Records, validation, and rendering

Add `ScheduledAxis`, `RangeBinding`, `AxisPlan`, `KernelSchedulePolicy`, the
four statement records, and `ScheduledKernelIR`. Add constructor checks, full
validation, and stable text.

Exit evidence: hand-built valid kernels pass and malformed scopes, IDs,
bindings, reductions, and stores fail with precise errors.

### Stage 2: Baseline elementwise scheduler

Lower loop-only `RangeKernel`s to nested serial axes and stores.

Exit evidence: elementwise, broadcast, reshape, permute, concat, and gather
kernels preserve source store order and produce deterministic serial nests.

### Stage 3: Reduction placement

Discover reductions by expression identity, calculate outer dependencies, and
emit stable topological `ComputeReduction` statements.

Exit evidence: SUM, MAX, ARGMAX, matmul decomposition, and reduction epilogues
have correct placement and traversal order.

### Stage 4: Compound reductions

Schedule dependent reductions without recognizing operation patterns.

Exit evidence: stable softmax and normalization-shaped graphs place each
reduction once at the correct scope.

### Stage 5: Global schedule integration

Add a helper that resolves each `RangeKernel`'s aligned input/output
`SymbolicBuffer` IDs and schedules every kernel independently while retaining
global dependency order.

Do not add physical memory planning to this IR, or thread `MemoryPlan` through
it. The common planner and executable handoff are documented in
`docs/memory-planning-plan.md` and `docs/execution-plan.md`; rendering,
compilation, and runtime execution remain separate concerns.

### Stage 6: Backend-owned policies

Add `CSchedulePolicy` under `backends/c/schedule.py` and a minimal fixed-block
`TritonSchedulePolicy` under `backends/triton/schedule.py`. These modules contain
axis planning only; they do not render or execute kernels.

Exit evidence: the C policy matches baseline scalar semantics, while the Triton
policy produces validated `PROGRAM`/`LANE` bindings and correct tail masks for
divisible and non-divisible extents. Both policies feed the same common body
scheduler.

## Required tests

- one-to-one baseline logical range bindings;
- policy contract rejects malformed `AxisPlan`s;
- C policy produces serial, autovec-friendly loop order;
- Triton policy produces affine program/lane bindings and tail masks;
- deterministic outer-to-inner loop order;
- scalar and zero-rank outputs;
- multiple stores and requested outputs;
- broadcast/view index expressions preserved;
- predicated concat loads preserved;
- gather bounds policies preserved;
- single and multi-axis SUM/MAX;
- ARGMAX first-index tie semantics preserved;
- reduction epilogues;
- dependent compound reductions;
- malformed axis, result, store, and buffer references;
- deterministic rendering.

## Explicit omissions

Do not port from old-v2:

- duplicate semantic and scheduled expression classes;
- generic candidate and intrinsic alternatives;
- contraction recognition;
- tiling, reorder, unroll, and upcast transform frameworks;
- SymPy conversion layers;
- physical memory records; those belong to the implemented common planner in
  `docs/memory-planning-plan.md`, with execution handoff in
  `docs/execution-plan.md`;
- separate validation and text packages;
- backend-specific launch records.

The completion criterion is narrow:

> Every valid current `RangeKernel` receives one deterministic, validated,
> structured execution order that a linearizer can consume without recovering
> reduction placement or loop scope itself.
