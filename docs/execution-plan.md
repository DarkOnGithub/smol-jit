# Execution Plan Implementation Plan

## Status and decision

The common immutable execution IR, plan builder, compile coordination, `Backend`
contract, prepared runtime, explicit copies/synchronization, and executable
lifecycle are implemented and fake-backed/tested. `LinearKernelIR` is the
per-kernel prerequisite for compilation. The repository has no concrete C or
Triton compiler/code generator yet; concrete backends remain later adapters to
this implemented generic contract, so this document does not claim that a real
C path works.

The global compile-time schedule already provides the execution-item equivalent
needed here. Do not add a duplicate `ScheduleItem`: `Schedule`,
`RangeKernel`, and `SymbolicBuffer` remain the global schedule records, while
`ScheduledKernelIR` and `LinearKernelIR` describe one kernel before backend
compilation.

The implemented layer is a small, ordered runtime plan:

```text
TensorNode graph
  -> Schedule[RangeKernel, SymbolicBuffer, dependencies]
       +-> MemoryPlan[BufferPlacement, MemoryArena]
       +-> schedule_global: ScheduledKernelIR per kernel
             -> LinearKernelIR tuple
             -> compile_kernels -> CompiledProgram bundles
       MemoryPlan + CompiledProgram bundles
         -> ExecutionPlan[ExecutionStep]
  -> prepared Executable
  -> ordered launches, copies, and barriers
```

`ExecutionPlan` is immutable and contains no frontend, fusion, scheduling-IR,
linear-IR, allocation, or physical-resource objects. Its closed step union is
initially exactly:

```text
KernelCall | BufferCopy | Synchronize
```

The tuple position of a step is its order. The initial executor is serial and
does not add step IDs or copy `Schedule.dependencies` into per-step dependency
records. Schedule dependencies are consumed when the ordered kernel sequence is
constructed; they remain owned by `Schedule`.

The initial engine selects exactly one device and one ordered stream. Preparation
is separate from execution: it validates that the schedule, memory plan,
compiled resources, constants, inputs, and runtime agree on that device,
allocates the single `MemoryArena` once, creates owned-buffer views, binds
immutable constants once, and takes ownership of compiled program resources. A
repeated run only binds caller inputs, resolves references, dispatches the
existing ordered steps, and returns the requested outputs.
Static inference allocation and freeing are lifecycle operations, not execution
steps.

## Responsibilities

The execution-plan layer must:

1. Consume a validated global `Schedule`, a validated `MemoryPlan`, and already
   compiled program bundles.
2. Convert logical buffer IDs through the `MemoryPlan` external-ID lists or
   offset `BufferPlacement` records into closed `BufferRef` records.
3. Preserve the exact ordered buffer arguments for every compiled kernel call.
4. Represent explicit byte copies and explicit synchronization without hiding
   either operation in a generic step wrapper.
5. Expose requested outputs as `ArenaBufferRef` references to the single arena.
6. Separate immutable plan construction from physical allocation and resource
   ownership.
7. Validate the one-device agreement, all references, argument order, byte
   ranges, and output placement;
   backend-specific launch metadata is validated during compilation and
   preparation.
8. Render the same plan deterministically without object addresses or backend
   resource representations.

It must not decide:

- graph fusion or materialization boundaries;
- iteration order inside a kernel;
- physical arena allocation, view creation, or lifetime analysis;
- kernel source generation, compilation semantics, or autotuning;
- a dependency scheduler or asynchronous task graph;
- error recovery or partial continuation;
- selecting another device or executing a transfer to another device.

## Placement

Keep the records downstream of `schedule` and separate from `schedule/ir.py`:

```text
src/execution/
  __init__.py       # stable execution exports
  ir.py             # BufferRef, ExecutionStep, steps, plan, validation, rendering
  builder.py        # schedule/memory/compiled-program conversion
  runtime.py        # compiler, runtime, and Executable protocols

tests/test_execution_ir.py
tests/test_execution_builder.py
tests/test_execution_runtime.py
```

Do not introduce an `ExecutionPlan` record into `schedule/ir.py`, and do not
create a second schedule-item hierarchy. Keep one file per execution concern
until a concrete size or ownership problem requires a split.

## Core records

### Buffer references

`BufferRef` is a closed marker base. External schedule buffers are either
runtime `INPUT` nodes or immutable ndarray `CONST` nodes. They are distinct
runtime bindings: inputs are supplied on every run, while constants are bound
once during preparation. The initial variants also include a reference into
the one memory-plan-owned arena:

```python
class BufferRef:
    __slots__ = ()


@dataclass(frozen=True, slots=True)
class InputRef(BufferRef):
    logical_buffer_id: int
    input_index: int


@dataclass(frozen=True, slots=True)
class ConstantRef(BufferRef):
    logical_buffer_id: int
    constant_index: int


@dataclass(frozen=True, slots=True)
class ArenaBufferRef(BufferRef):
    logical_buffer_id: int
    offset: int
```

`logical_buffer_id` is the index in `Schedule.buffers`. `input_index` is the
stable position in the per-run input tuple. `constant_index` is the stable
position in the preparation-time immutable-constant tuple. `offset` is the
non-negative byte offset in `MemoryPlan.arena` specified by the
matching `BufferPlacement`. These records contain names and the static offset
only; they contain no `TensorNode`, ndarray payload, address, allocation, or
physical device object.

The plan builder resolves every logical buffer exactly once:

```text
Schedule.buffers[logical_id]
  -> MemoryPlan external-input IDs -> InputRef(logical_id, input_index)
  -> MemoryPlan external-constant IDs -> ConstantRef(logical_id, constant_index)
  -> MemoryPlan.placement(logical_id) -> ArenaBufferRef(logical_id, offset)
```

An input reference is caller-bound on every run. A constant reference is bound
once during preparation. An owned placement resolves to a view of the one
arena at its offset during preparation. A requested output must resolve to an
`ArenaBufferRef`; an external input or constant cannot be returned as a
requested produced output in the initial plan.

The memory-planning contract remains the source of truth for `MemoryArena`,
offset `BufferPlacement`, byte size, alignment, and lifetime-based offset reuse.
It also makes the logical namespace self-describing for this handoff:
`buffer_count`, `external_input_buffer_ids`,
`external_constant_buffer_ids`, and `requested_output_buffer_ids` are stable
tuples of logical buffer IDs. This layer must use those records rather than
redefining them:

```text
logical buffer ID
  -> BufferPlacement(offset, size_bytes) -> MemoryArena
  -> ArenaBufferRef(logical_id, offset)
  -> physical arena view during prepare()
```

External input and constant IDs have no `BufferPlacement` or arena storage;
only owned IDs follow the placement path. The memory planner continues to
exclude both kinds of external buffer from the single arena allocation.

### Backend launch state

There is no common launch record. Static shape means one fixed launch setup per
compiled kernel, and that setup belongs solely to the opaque
`CompiledProgramResource` owned by the prepared `Executable`. The C resource
stores callable/library state. A Triton resource stores its kernel handle,
grid, block, meta, and options. These fields are backend contracts, not
`ExecutionPlan`, `CompiledProgramManifest`, or `KernelCall` fields. The
backend validates the setup during compilation and preparation; the execution
layer does not reinterpret, synthesize, or duplicate it.

### Execution steps

Use a closed frozen marker base and frozen dataclass variants, not a generic
`kind + attrs` wrapper:

```python
class ExecutionStep:
    __slots__ = ()


@dataclass(frozen=True, slots=True)
class KernelCall(ExecutionStep):
    program_id: int
    args: tuple[BufferRef, ...]


@dataclass(frozen=True, slots=True)
class BufferCopy(ExecutionStep):
    source: BufferRef
    destination: ArenaBufferRef
    source_offset: int
    destination_offset: int
    nbytes: int


@dataclass(frozen=True, slots=True)
class Synchronize(ExecutionStep):
    pass
```

`KernelCall` means one already-compiled kernel launch. `program_id` indexes a
compiled-program manifest/resource supplied during preparation. `args` is the
exact ordered `BufferRef` sequence expected by that program, normally the
compiled kernel's input IDs followed by its output IDs. The fixed backend
launch setup is owned by the opaque compiled resource, not by this call. The
call owns no allocations and performs no memory planning.

`BufferCopy` explicitly carries a current `BufferRef` source, a writable owned
`ArenaBufferRef` destination, independent source and destination byte offsets,
and a byte count. It represents an explicit input, constant, or arena source
copying into an owned arena placement, including arena-to-arena copies. The
builder rejects an input or constant destination, a range that exceeds the
known source binding or destination placement/arena, and any reference outside
the one selected device. A copy is never inferred from a kernel dependency.

`Synchronize` is an explicit fieldless barrier that waits for all submitted work
on the one selected backend device and ordered stream. It is not implied by
every kernel call. The default builder emits only kernel calls. An explicit copy
builder may interleave `BufferCopy` and `Synchronize` records, but the executor
never discovers them.

### Plan and compiled manifests

The plan contains only closed records and primitive metadata:

```python
@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    inputs: tuple[InputRef, ...]
    constants: tuple[ConstantRef, ...]
    outputs: tuple[ArenaBufferRef, ...]
    compiled_programs: tuple[CompiledProgramManifest, ...]
    steps: tuple[ExecutionStep, ...]
```

`inputs`, `constants`, and `outputs` retain their stable binding/output order.
`outputs` are the requested arena-buffer references, not copies of the
requested `TensorNode`s. `compiled_programs` is the immutable program-manifest
tuple needed to validate the calls without retaining compilation IR or resources.
`steps` is the sole ordered execution sequence.

`Backend.compile(LinearKernelIR)` returns only an opaque
`CompiledProgramResource`. `compile_kernels` is the common coordinator: it
enumerates the input tuple, assigns `program_id=kernel_index`, copies the
`LinearKernelIR` input/output buffer IDs into a new immutable manifest, and
wraps that manifest with the returned resource. Backend implementations do not
assign common program IDs or construct the manifest. Backend-specific launch
state is stored only in the resource; it is never put in `ExecutionPlan`:

```python
@dataclass(frozen=True, slots=True)
class CompiledProgramManifest:
    program_id: int
    input_buffer_ids: tuple[int, ...]
    output_buffer_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CompiledProgram:
    manifest: CompiledProgramManifest
    resource: CompiledProgramResource
```

`program_id` is the stable identity shared by the manifest, its `KernelCall`,
and the compiled resource bundle. The manifest defines the ABI buffer IDs and
their exact input/output order and contains no generic grid or block fields. A
manifest is not a `LinearKernelIR` and cannot contain one. The frozen bundle
wrapper is immutable even though its resource is opaque to this layer;
preparation transfers resource ownership to `Executable`.

## Building the plan

The public construction seams are:

```python
def compile_schedule(
    schedule: Schedule,
    *,
    backend: Backend,
    max_workers: int | None = None,
) -> tuple[CompiledProgram, ...]: ...


def compile_kernels(
    kernels: tuple[LinearKernelIR, ...],
    backend: Backend,
    *,
    max_workers: int | None = None,
) -> tuple[CompiledProgram, ...]: ...


def build_execution_plan(
    schedule: Schedule,
    memory_plan: MemoryPlan,
    compiled: tuple[CompiledProgram, ...],
    *,
    backend: Backend,
) -> ExecutionPlan: ...


def prepare(
    plan: ExecutionPlan,
    *,
    schedule: Schedule,
    runtime: ExecutionRuntime,
    memory_plan: MemoryPlan,
    compiled: tuple[CompiledProgram, ...],
    backend: Backend,
    constants: tuple[ExternalBuffer, ...],
) -> Executable: ...
```

`compile_schedule` preserves `Schedule.kernels` order. Its implementation uses
the existing per-kernel seam and later linearizer:

```python
scheduled = schedule_global(schedule, policy=backend.schedule_policy)
linear = tuple(linearize(item) for item in scheduled)
compiled = compile_kernels(linear, backend, max_workers=max_workers)
```

`compile_schedule` uses the common scheduling and linearization seams and the
backend's generic `compile` contract. The repository currently has no concrete C
or Triton compiler/code generator: `LinearKernelIR` is the prerequisite, while
those concrete backends remain later adapters using the same plan records.
`compile_kernels` is the implementation-ready compilation seam after
per-kernel `LinearKernelIR` creation. Kernels are dependency-independent, so
it preserves kernel-index tuple order regardless of completion order. It
validates `max_workers` as `None` or a positive non-boolean integer. An empty
input returns `()` without creating a pool. On a parallel-safe backend,
`max_workers=None` uses
`min(len(kernels), max(1, os.cpu_count() or 1))`; an explicit positive value
uses the smaller of that value and `len(kernels)`, while positive `1` is
serial. On a non-thread-safe backend, `None` or any valid `max_workers` value
executes serially. Parallel compilation is available only to a backend that
declares it safe; a concrete C or Triton compiler is not present yet.

Compilation worker parallelism is only a host-side build concern; it does not
create execution devices or streams. Every resulting `Executable` still owns
one selected device, one arena, and one ordered execution stream.

The successful per-kernel operation is equivalent to:

```python
for kernel_index, kernel in enumerate(kernels):
    resource = backend.compile(kernel)
    manifest = CompiledProgramManifest(
        program_id=kernel_index,
        input_buffer_ids=kernel.input_buffer_ids,
        output_buffer_ids=kernel.output_buffer_ids,
    )
    result = CompiledProgram(manifest=manifest, resource=resource)
```

Parallel workers perform this operation independently; result collection
places each `result` at its input kernel index.

On failure, the implementation cancels pending work, waits for and reconciles
already-running work, clears every resource returned by a worker exactly once,
and then deterministically raises the lowest kernel-index failure observed,
not the completion-order failure, preserving that original cause. This cleanup
also applies when a worker completes concurrently with failure reporting. There
is no cache,
deduplication, autotuning, or `ExecutionStep` representing compilation.
`compile_schedule` is the schedule/linearize convenience seam and delegates to
`compile_kernels`; callers that already have `LinearKernelIR` should use
`compile_kernels` directly. Do not add a torch dependency; no runtime/backend
import is assumed unless already present in the project.

`build_execution_plan` validates the schedule and memory plan, asks `backend`
to validate each opaque compiled resource for the selected device, resolves all
kernel input/output IDs through their logical placements, and creates one
`KernelCall` per compiled bundle in schedule order. It copies each bundle's
manifest into `compiled_programs`; its argument construction is closed and
deterministic:

```text
args = refs(bundle.manifest.input_buffer_ids) + refs(bundle.manifest.output_buffer_ids)
```

The source-aware validation rejects an empty/no-device schedule and any
schedule whose kernels, buffers, inputs, constants, or requested outputs do not
agree on the one selected device.

`inputs`, `constants`, and `outputs` are derived from the self-describing
`MemoryPlan` ID tuples. The builder validates the `Schedule` and `MemoryPlan`
share exactly one recorded device, and that every compiled resource agrees
with it. The default builder emits only `KernelCall` records and does not
synthesize copies or synchronization. An explicit copy builder may construct
and interleave `BufferCopy` and fieldless `Synchronize` records at declared
positions, but it cannot target another device. Tuple positions remain order
rather than step IDs.

`prepare` receives the same compiled bundles and checks that each bundle has one
manifest with the same `program_id` as the plan manifest and call, validates
the one-device schedule/memory-plan agreement, runtime selected device,
backend resource device and launch state, and constant device bindings, then
allocates the arena and binds immutable constants once. Runtime inputs are
supplied to each `run`; each input must agree with the same selected device.

## Prepared execution and lifecycle

`Executable` owns the prepared state, not `ExecutionPlan`:

```python
class Executable:
    def run(
        self, inputs: tuple[ExternalBuffer, ...]
    ) -> tuple[PhysicalBuffer, ...]: ...

    def clear(self) -> None: ...
```

Preparation performs, once, for the one selected device:

1. Validate the `Schedule`, immutable plan, `MemoryPlan`, manifests, resource
   IDs, selected runtime device, and backend resource device/launch state.
   Validate `runtime.zero_arena` with `runtime.validate_arena()` against that
   selected device, even when the planned arena size is nonzero.
2. Allocate the single `MemoryArena` once on `MemoryPlan.arena.device`, using
   its alignment and size. If `size_bytes == 0`, perform no device allocation
   and use `runtime.zero_arena` as the memory contract's safe sentinel.
   Validate any allocated physical arena against the same device contract.
3. For every owned `BufferPlacement`, create a safe physical base-plus-offset
   subview with its exact `offset` and `size_bytes`. A zero-size placement uses
   offset zero and `runtime.view(runtime.zero_arena, offset=0, size_bytes=0)`
   or the equivalent safe zero-length sentinel/view contract.
4. Transfer ownership of the compiled program resources keyed by the shared
   `CompiledProgramManifest.program_id`.
5. Bind the immutable ndarray `CONST` buffers from `constants` once and retain
   their prepared handles.
6. Retain the logical-ID-to-physical-buffer-view table and the input binding
   schema.

Each `run` then:

1. Fails fast unless the executable is prepared and not cleared.
2. Checks the exact runtime-input count and each required binding's byte size,
   dtype/shape metadata, permitted memory space, and equality with the selected
   device.
3. Resolves `InputRef` from that run's bindings, `ConstantRef` from the prepared
   constant table, and `ArenaBufferRef` from the prepared arena-view table.
4. Dispatches the plan's steps in tuple order.
5. Returns physical handles for `outputs` in requested-output order.

Runs do not allocate or free the arena or views, bind constants again, compile
programs, mutate the plan, reorder steps, or infer dependencies. Initial errors
are fail-fast: the first invalid binding, unresolved reference, unsupported
operation, launch failure, copy failure, or synchronization failure aborts the
run and is raised to the caller.
There is no partial continuation or result-status aggregate.

`clear()` is idempotent. It frees the single physical arena once when it was
allocated and releases compiled program resources through their owners, marks
the executable unusable, and does not append lifecycle operations to `steps`.
The zero-arena sentinel is never freed. If preparation fails, the arena (if
allocated), its views, and acquired program resources are released before the
original error is reported.

## Backend and runtime protocols

Keep compilation ownership distinct from physical execution ownership. The
existing `Backend` ABC in `src/backends/backend.py` is extended by the
implementation with `schedule_policy`, resource-only `compile`, resource
validation, and resource-clear behavior;
do not silently shadow it with another `Backend` protocol:

```python
class Backend(ABC):
    schedule_policy: KernelSchedulePolicy
    supports_parallel_compile: bool

    def compile(self, kernel: LinearKernelIR) -> CompiledProgramResource: ...

    def validate_resource(
        self, resource: CompiledProgramResource, device: DeviceLike
    ) -> None: ...

    def clear(self, resource: CompiledProgramResource) -> None: ...


class ExecutionRuntime(Protocol):
    selected_device: DeviceLike
    zero_arena: PhysicalArena

    def validate_arena(
        self, arena: PhysicalArena, device: DeviceLike
    ) -> None: ...

    def allocate_arena(self, arena: MemoryArena) -> PhysicalArena: ...

    def view(
        self,
        arena: PhysicalArena,
        *,
        offset: int,
        size_bytes: int,
    ) -> PhysicalBuffer: ...

    def free_arena(self, arena: PhysicalArena) -> None: ...

    def launch(
        self,
        program: CompiledProgramResource,
        args: tuple[PhysicalBuffer, ...],
    ) -> None: ...

    def copy(
        self,
        source: PhysicalBuffer,
        destination: PhysicalBuffer,
        *,
        source_offset: int,
        destination_offset: int,
        nbytes: int,
    ) -> None: ...

    def synchronize(self) -> None: ...
```

`ExecutionRuntime` is the only new protocol in this layer. `CompiledProgram`,
`CompiledProgramResource`, `MemoryArena`, `PhysicalArena`, `PhysicalBuffer`,
and `ExternalBuffer` are backend/memory-plan contracts, not execution-step
variants. `compile_kernels` creates the common manifest/bundle around the
resource returned by the backend; preparation owns that resource and later
calls the backend's `clear`. The runtime owns the one-device
arena allocation, base-plus-offset views, launch/copy/barrier behavior, and
arena release. `selected_device` must equal the schedule, memory plan, arena,
compiled resources, constants, and each run's inputs. Preparation calls
`validate_arena(runtime.zero_arena, selected_device)` so the sentinel is
explicitly proven to represent the selected device contract. `zero_arena` is a
non-allocating sentinel used only for zero-size arena/placement views; it is
never passed to `free_arena`.

The backend must reject unsupported `LinearKernelIR` semantics or
backend-specific launch state during compilation. Preparation validates that
state again before ownership is transferred to `Executable`. `launch` receives
only the compiled resource and resolved physical arguments; the resource may
expose its fixed launch setup to the runtime. Do not add generic grid/block
fields or contradictory backend-specific launch records to `KernelCall`.

## Ordering and synchronization

The executor submits all steps to the one selected device's ordered stream.
Kernel calls that follow one another therefore observe same-stream ordering without a
barrier after each call. A `Schedule` dependency means an earlier kernel must
precede its consumer; it does not require a copied dependency field in the
execution step.

Insert fieldless `Synchronize()` only when an explicit binding boundary, a
runtime ownership boundary, or a caller-visible completion requirement needs
it. It waits for all submitted work on the one selected backend device and
ordered stream. Do not fabricate barriers between ordinary launches; the engine
has no operation targeting another device.

## Validation invariants

Keep the local validator beside the records with this explicit signature:

```python
def validate_execution_plan(
    plan: ExecutionPlan, memory_plan: MemoryPlan
) -> None: ...
```

`validate_execution_plan()` uses only the plan and the self-describing
`MemoryPlan`: its `buffer_count`, `device`, external input/constant ID tuples,
`requested_output_buffer_ids`, owned offset `BufferPlacement`s, and
`MemoryArena`.
It must verify:

1. The plan and memory plan are exact frozen records with non-negative integer
   logical buffer, input, constant, offset, and program IDs; booleans are not
   accepted as integers. Offsets and sizes are non-negative integers.
2. `inputs`, `constants`, `outputs`, `compiled_programs`, and `steps` are tuples
   of the listed exact record types; unknown `BufferRef` or `ExecutionStep`
   subclasses are rejected.
3. Every logical buffer ID is in `range(memory_plan.buffer_count)`. Input and
   constant refs cover the corresponding memory-plan ID tuples exactly once in
   their declared order; they are not treated as one shared input tuple.
4. Every owned ref is an exact `ArenaBufferRef` matching one declared
   `BufferPlacement`'s `buffer_id` and `offset`; its logical buffer is owned and
   its offset/size range is within `memory_plan.arena`. Every requested output
   ID comes from `memory_plan.requested_output_buffer_ids`, resolves to an
   owned arena ref, and preserves that order.
5. `compiled_programs` has unique program IDs equal to their tuple indices;
   every manifest is represented by exactly one `KernelCall` with the same
   program ID; and every `KernelCall` program ID is present in the manifest
   tuple. The manifest input/output IDs are the IDs copied from the originating
   `LinearKernelIR` by `compile_kernels`.
6. Every `KernelCall` has the exact argument sequence derived from its
   manifest's ABI buffer IDs and the plan's refs. It has no launch metadata,
   allocation, dependency, step-ID, or preceding-stage object.
7. Every `BufferCopy` has an exact current `InputRef`, `ConstantRef`, or
   `ArenaBufferRef` source and exact `ArenaBufferRef` destination; `InputRef`
   and `ConstantRef` are never destinations. It has non-negative
   `source_offset`, `destination_offset`, and
   `nbytes`. Source binding ranges and destination ranges are checked against
   the matching `BufferPlacement`/`MemoryArena` or explicit input/constant
   binding requirements at preparation. All refs agree with the selected
   device.
8. Every `Synchronize` is the exact fieldless frozen record. It always means
   completion of all submitted work on the selected device/ordered stream; no
   target or scope enum is accepted.
9. No plan record retains `TensorNode`, `RangeKernel`, `ScheduledKernelIR`,
   `LinearKernelIR`, `Expr`, `Schedule`, ndarray payloads, or backend resource
   objects. Opaque resources, including all backend-specific launch state,
   occur only in `CompiledProgram` bundles passed to preparation, never in the
   plan or its manifests.
10. Rendering and validation do not depend on Python object addresses or
    unordered mapping iteration.

`build_execution_plan()` performs source-aware checks using the validated
`Schedule`: manifest count/order and tuple-index program IDs, each manifest's
input/output IDs against its `RangeKernel`, external node kind (`INPUT` versus
immutable ndarray `CONST`), requested-output identity, and explicit copy
requirements. Those
checks cannot be moved into the local validator because `Schedule` and its
`TensorNode`s are intentionally absent from `ExecutionPlan`.

`prepare()` additionally validates the supplied `Schedule` against its
one-device `MemoryPlan`, the runtime's selected device, every constant binding,
and every compiled resource before the first run. It then verifies that each
received `CompiledProgram` bundle
has the same `program_id` as its plan manifest and `KernelCall`, that the
bundle's resource is owned by the selected backend, and that its
backend-specific launch state is valid. Validation checks structure and
ownership contracts, not backend performance. Resource capability checks fail
before the first run.

## Deterministic rendering

Render one step per line. The displayed ordinal is derived from tuple position
and is diagnostic text, not a stored step ID:

```text
execution plan inputs=[input[0]=>b0] constants=[constant[0]=>b1] outputs=[arena[b3+128]]
  programs=[p0, p1]
  0: kernel program=0 args=[input[0]=>b0, arena[b2+0]]
  1: kernel program=1 args=[arena[b2+0], arena[b3+128]]
  2: synchronize
```

Render arena refs with their logical buffer ID and static arena offset. Copies
render their source/destination refs, independent source/destination offsets,
and byte count. The renderer must use stable numeric IDs only; it must never
render physical addresses, opaque resource `repr`s, or object identities.

## Implementation stages

### Stage 1: Closed records and validation

Add `BufferRef` variants, the closed `ExecutionStep` marker and three step
records, `CompiledProgramManifest`, `CompiledProgram`, `ExecutionPlan`,
validation, and deterministic rendering. Keep launch state opaque to these
records. Do not add allocation or backend execution yet.

Exit evidence: hand-built kernel-call, copy, barrier, and output plans validate;
unknown variants, malformed IDs, ranges, output placement, and preceding-stage
object retention fail precisely; repeated rendering is identical; no plan,
manifest, or call contains generic launch fields.

### Stage 2: Memory-plan and schedule builder

Consume validated `Schedule` and self-describing `MemoryPlan`. Resolve runtime
`INPUT`s to `InputRef`, immutable ndarray `CONST`s to `ConstantRef`, and owned
offset placements to `ArenaBufferRef`; preserve requested-output order from the
memory plan, verify the common selected device and manifest argument order, and
build the default serial kernel-call sequence. Do not add an automatic
copy/binding seam.

Exit evidence: logical buffer IDs resolve as
`INPUT -> InputRef`, `CONST -> ConstantRef`, or
`BufferPlacement(offset) -> ArenaBufferRef`; every schedule kernel has one
exact call; owned requested outputs are exposed; the one-device path contains
no fabricated copies or barriers.

### Stage 3: Compile coordination and prepared executable

Use the implemented `Backend` ABC contract for scheduling, resource-only
compilation, parallel-safety, validation, and clearing; call `compile_kernels`
after `LinearKernelIR` creation. Fake backends exercise coordinator-owned
tuple-index manifests and indexed failure cleanup. Allocate the single arena
once in `prepare`, create safe offset views, validate backend launch state and
one-device agreement, bind constants once, transfer compiled resource
ownership, run ordered calls, and implement fail-fast `clear` lifecycle.

Exit evidence: fake-backed tests cover order-preserving bundles with
coordinator-owned tuple-index program IDs, including supported parallel
compilation; preparation validates and owns their fixed backend launch state;
it makes one arena allocation and one constant binding per constant, creates
safe views for every owned offset placement, runs repeatedly with different
runtime input bindings without new allocations or constant rebinding, returns
requested output handles in order, and frees the arena and every owned
resource exactly once on success, preparation failure, or partial compilation
failure.

### Stage 4: Explicit copies and synchronization

Implement only explicitly supplied copies whose source is an `InputRef`,
`ConstantRef`, or `ArenaBufferRef` and whose destination is an owned
`ArenaBufferRef`, plus fieldless barriers. Validate independent source and
destination offsets and byte ranges, dispatch them in sequence, and retain
one-device ordered-stream ordering without per-kernel barriers. The default
builder continues to emit only calls.

Exit evidence: explicitly declared input/constant/arena-to-arena copies occur
at the declared positions, invalid destinations and ranges fail before
execution, and fieldless synchronization tests show no unnecessary barrier in
the ordinary kernel-call path.

### Stage 5: Concrete backend adapters (later)

Later concrete C or Triton adapters may feed program manifests and opaque
resources into the same `ExecutionPlan` and `Executable` contracts. Their
resources own backend launch state; compilation and preparation validate it,
while `ExecutionRuntime.launch` receives only that resource and physical
arguments. Do not change `BufferRef`, add target syntax to the plan, or add a
launch record. No such compiler or code generator is present in this repository.

Exit evidence for a future adapter: a valid compilation for the selected device
would produce deterministic calls while keeping launch state in its opaque
resource and resolving the same memory placements; the generic contract is
already covered by fake-backed tests.

## Required tests

- exact frozen dataclass records, the closed `ExecutionStep` marker/union, and
  closed `BufferRef` coverage;
- no duplicate schedule-item or per-step dependency/step-ID records;
- logical buffer ID resolution for runtime inputs, immutable constants, and
  owned `BufferPlacement` offsets into `ArenaBufferRef`;
- owned requested outputs, output order, and rejection of external outputs;
- one selected-device agreement across schedule, `MemoryPlan`, arena, compiled
  resources, constants, runtime, and run inputs;
- one arena allocation and one arena free, safe base-plus-offset views, and
  zero-size arena/placement sentinel behavior without a device allocation;
- one coordinator-owned compiled bundle per schedule kernel, tuple-index
  program IDs, manifest/call agreement, and exact input/output argument order;
- no generic launch fields in `KernelCall`, `CompiledProgramManifest`, or
  `ExecutionPlan`, with C callable/library state and Triton launch state kept
  solely in opaque compiled resources;
- `compile_kernels` requires a `tuple[LinearKernelIR, ...]`, validates
  `max_workers`, preserves kernel-index order under parallel completion, uses
  parallel workers only for an explicitly thread-safe backend, and remains
  serial for a backend that does not advertise thread safety;
- indexed first-failure compilation cleanup cancels pending work, reconciles
  running work, clears every returned resource exactly once, and raises the
  lowest observed kernel-index failure with its original cause;
- explicit `InputRef`/`ConstantRef`/`ArenaBufferRef` sources into writable
  `ArenaBufferRef` destinations, arena-to-arena copies, independent offsets,
  byte ranges, input/constant destination rejection, and explicit-only builder
  emission;
- fieldless synchronization, selected-device ordered-stream completion, and
  rejection of targeted or scoped barriers;
- one-device ordered-stream kernel ordering with no unnecessary barriers or
  fabricated copies;
- rejection of `TensorNode`, `RangeKernel`, `ScheduledKernelIR`,
  `LinearKernelIR`, `Expr`, `Schedule`, and backend resources in plan records;
- deterministic rendering with stable step ordinals and no addresses;
- `validate_execution_plan(plan, memory_plan)` uses no absent `Schedule` data;
- preparation allocates the single arena once, creates safe offset views,
  validates `zero_arena` for the selected device, binds constants once,
  validates one-device agreement, and owns compiled resources;
- repeated runs rebind runtime inputs without allocation, constant rebinding, or
  recompilation;
- exact output handle order and fail-fast invalid input/launch/copy/synchronize
  behavior;
- preparation rollback, idempotent `clear()`, and no use after clear;
- fake-backed compilation coordination and prepared execution integration;
- later concrete C/Triton manifest/resource adapters without plan-schema changes;
- no torch import or undeclared runtime dependency in the generic execution layer.

## Explicit omissions

Do not initially add:

- a duplicate `ScheduleItem` or generic `kind + attrs` step wrapper;
- per-step dependency lists, step IDs, a dependency scheduler, or task graph;
- allocation/free steps, dynamic memory planning, arena growth, or runtime
  placement decisions;
- `ErrorPolicy`, partial continuation, retries, or `ExecutionResult` status
  aggregates;
- implicit copies, implicit barriers, or copies targeting a second device;
- TensorNode or any fusion/scheduling/linear IR object in execution records;
- backend-specific launch records in common IR, source templates, stream
  objects, or autotuning metadata;
- asynchronous futures, events, callbacks, graph capture, or additional streams;
- tensor views, aliasing, mutation, scatter conflict handling, or host-output
  conversion beyond the explicit physical output handles;
- host-output copies, writable host references, and host-destination/staging
  abstractions;
- a torch dependency or an interpreter introduced only to test execution.

The completion criterion is:

> Every validated single-device `Schedule` with a validated `MemoryPlan` can be
> scheduled, linearized into per-kernel `LinearKernelIR`, and passed through
> `compile_kernels` to produce order-preserving coordinator-owned compiled
> bundles around resource-only backend results. The bundles
> can then be converted deterministically into a closed, immutable ordered
> `ExecutionPlan` containing manifests but no generic launch fields;
> preparation validates the one selected device, owns each opaque backend launch
> resource, allocates the single `MemoryArena` once, creates safe offset views,
> and binds immutable constants exactly once; repeated runs bind runtime inputs,
> resolve `BufferRef`s, dispatch `KernelCall`, explicitly supplied
> `BufferCopy` (current-ref source to owned-arena destination), and
> `Synchronize` steps in order, and return the requested owned outputs with
> fail-fast lifecycle and validation behavior. Host-output copies and writable
> host references are outside this initial contract.
> Parallel compilation is used only by an explicitly thread-safe backend, and
> indexed failure cleanup releases every returned resource exactly once and
> raises the lowest observed kernel-index failure with its original cause.

This criterion covers the implemented generic contract; concrete C/Triton
compiler adapters remain later work. It does not require a dependency
scheduler, implicit copies, or a richer execution-result model.
