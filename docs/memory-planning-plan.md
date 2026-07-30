# Memory Planning Implementation Plan

## Status and decision

The common planner, immutable records, validation, deterministic rendering, and
public exports are implemented. Executable preparation also implements the
one-device arena allocation/view handoff, including safe zero-size handling.
The validated `Schedule` contains the complete logical information used by the
planner:

```text
validated topologically ordered Schedule
  -> plan_memory(constraints=...)
  -> immutable MemoryPlan
```

`plan_memory()` consumes `Schedule` directly. There is no `ScheduleItem`,
`Step`, or second execution-order layer. The tuple index of `Schedule.buffers`
is the stable `BufferId`; `SymbolicBuffer.owner` is the birth kernel;
`RangeKernel.inputs` identifies consumer kernels; and each buffer node's
`TensorSpec` supplies its concrete shape, dtype, and device.

The current engine supports exactly one device. `plan_memory()` rejects a
schedule whose buffers or kernels span multiple devices and records that one
device in the returned `MemoryPlan`. The first planner allocates one
contiguous `MemoryArena` once during executable preparation. External inputs
and immutable array constants remain outside that arena and are bound
separately.

Memory planning is separate from the implemented per-kernel scheduling layer:

```text
Schedule
  +-> plan_memory(...) -> MemoryPlan
  +-> schedule_kernel(...) -> ScheduledKernelIR
                          -> LinearKernelIR
                          -> backend.compile(...)

MemoryPlan + compiled kernels
  -> execution-plan construction/preparation
  -> allocate one arena and create logical-buffer views
```

`ScheduledKernelIR` is implemented. `LinearKernelIR` is its prerequisite and
follow-on lowering contract, as described by the Linear Kernel IR plan.
`MemoryPlan` must not be threaded into either IR or `backend.compile`; those
layers already use logical buffer IDs. Planning computes offsets only, while
physical arena allocation and view creation belong to executable preparation.

The strategy is deterministic static interval packing, not globally optimal
allocation. It needs no TLSF or free-list runtime allocator and normally packs
differently sized overlapping and non-overlapping values better than fixed
whole-allocation reuse.

## Responsibilities

Memory planning must:

1. Validate or require a validated, dependency-before-user `Schedule`.
2. Validate that every schedule buffer and kernel belongs to one device.
3. Derive inclusive lifetimes for every kernel-owned symbolic buffer.
4. Preserve external caller-bound inputs and immutable array constants without
   assigning them arena storage.
5. Obtain backend-supplied per-buffer alignment requirements without importing
   a backend package.
6. Assign deterministic byte offsets in one contiguous arena.
7. Report logical, arena, and peak-live byte metrics.
8. Return immutable records with structural validation and deterministic text.

It must not decide:

- fusion or materialization boundaries;
- kernel order or per-kernel iteration order;
- cross-device transfers, synchronization, or stream scheduling;
- physical addresses, allocation calls, or deallocation calls;
- TLSF, free-list, or other runtime allocation algorithms;
- register, shared-memory, or temporary compiler storage;
- global optimality, profitability, or autotuning.

The initial scope is static shapes and one ordered execution stream. The arena
has one device and no cross-device concepts. An arena may have size zero when
the schedule has no owned bytes.

## Placement

Add one common module and keep it independent of backend implementations:

```text
src/schedule/
  memory.py                 # records, constraints, planning, validation, rendering
  ir.py                     # existing Schedule and SymbolicBuffer records
  __init__.py               # public memory-planning exports

tests/test_schedule_memory.py
```

`memory.py` may consume `Schedule` and the common `TensorSpec` metadata. It
must not import `backends.c`, `backends.triton`, or a backend allocator.
Backend code supplies a policy object or concrete constraints to the common
API.

## Core records

Use immutable, closed records. Keep `TensorNode` and `RangeKernel` out of the
result so the plan is a physical-placement description rather than another
schedule representation.

```python
BufferId = int

@dataclass(frozen=True, slots=True)
class MemoryConstraints:
    alignment: int = 1


class MemoryPlanningPolicy(Protocol):
    def constraints_for(self, spec: TensorSpec) -> MemoryConstraints: ...


@dataclass(frozen=True, slots=True)
class BufferLifetime:
    buffer_id: BufferId
    owner: int
    first_use: int
    last_use: int
    shape: tuple[int, ...]
    dtype: np.dtype
    device: DeviceLike
    alignment: int
    size_bytes: int


@dataclass(frozen=True, slots=True)
class BufferPlacement:
    buffer_id: BufferId
    offset: int
    size_bytes: int


@dataclass(frozen=True, slots=True)
class MemoryArena:
    device: DeviceLike
    alignment: int
    size_bytes: int


@dataclass(frozen=True, slots=True)
class MemoryPlan:
    kernel_count: int
    buffer_count: int
    device: DeviceLike
    external_input_buffer_ids: tuple[BufferId, ...]
    external_constant_buffer_ids: tuple[BufferId, ...]
    requested_output_buffer_ids: tuple[BufferId, ...]
    lifetimes: tuple[BufferLifetime, ...]
    placements: tuple[BufferPlacement, ...]
    arena: MemoryArena
    logical_bytes: int
    peak_live_bytes: int
```

The exact aliases may remain local to `memory.py`, but every integer ID is a
mathematical non-negative integer, never a boolean. `MemoryPlan` contains no
reference to the source `Schedule`. `buffer_count` is the number of entries in
the source schedule's buffer tuple. The two external ID tuples preserve
schedule buffer order:

- `external_input_buffer_ids` contains external `INPUT` buffers;
- `external_constant_buffer_ids` contains immutable ndarray `CONST` buffers.

Neither category has a lifetime, placement, or arena storage. They are bound
outside the arena. `requested_output_buffer_ids` preserves
`REQUESTED_OUTPUT` materialization-boundary order, not numeric order. These
fields make the plan self-describing for validation and execution handoff.

`lifetimes` and `placements` are sorted by numeric buffer ID. The three ID
tuples retain their documented schedule or boundary order. Use tuples, frozen
dataclasses, and immutable normalized dtypes; do not expose mutable mappings
or lists through the public records.

### Size and alignment semantics

Compute element counts with Python integers and `math.prod`:

```text
numel(())       = 1
numel(shape)    = 0                    if any extent is zero
numel(shape)    = math.prod(shape)     otherwise
size_bytes      = numel(shape) * dtype.itemsize
```

Thus a scalar has one element, while `(0,)`, `(2, 0, 4)`, and any other
zero-extent shape require zero bytes. Implement this as an explicit scalar
case, zero-extent check, and `math.prod(shape)` otherwise. Do not use a NumPy
reduction whose dtype could overflow or accidentally turn `shape=()` into zero
elements.

`BufferLifetime.size_bytes` is the logical value size. Validate every required
alignment as a positive power-of-two integer. This initial restriction makes
the maximum required alignment a valid arena base alignment for every weaker
power-of-two requirement. Define:

```text
align_up(0, alignment) = 0
align_up(value, alignment) =
    ((value + alignment - 1) // alignment) * alignment   for value > 0
```

The arena alignment is the maximum alignment among owned buffers, or `1` when
there are no owned buffers. The arena size is the maximum placement end,
rounded up safely to that arena alignment. Every nonzero placement offset is
aligned to its own `BufferLifetime.alignment`; zero-size placements use offset
zero and consume no arena bytes while retaining their lifetime metadata. During
preparation, every zero-size owned placement resolves to a valid non-owning
zero-size physical handle, view, or sentinel associated with the selected
device and accepted by the kernel launch ABI. It is never null or absent just
because its size is zero.

## Constraints and one-device validation

`plan_memory()` has this public shape:

```python
def plan_memory(
    schedule: Schedule,
    *,
    constraints: MemoryConstraints | MemoryPlanningPolicy = MemoryConstraints(),
) -> MemoryPlan:
    ...
```

The default concrete constraint is alignment `1`. A backend should normally
pass a `MemoryPlanningPolicy` whose `constraints_for(spec)` returns the
required alignment for that tensor's concrete `TensorSpec`. A concrete
`MemoryConstraints` applies the same alignment to every owned buffer and is
useful for tests and a single backend.

Validate constraints before placement:

- `alignment` is a positive, non-boolean power-of-two integer;
- policy results are exact `MemoryConstraints` records;
- the returned alignment is deterministic for a given `TensorSpec`.

The current engine is strictly one-device. After `schedule.validate()`:

1. Reject a kernel with zero outputs before deriving its execution device.
2. Require every kernel's outputs to be nonempty and to share one device.
3. Require every kernel input's device to equal that kernel's output device.
4. Require every schedule buffer's `TensorSpec.device` to equal one common
   schedule device, including external inputs and constants.
5. Record that common device in both `MemoryPlan.device` and `MemoryArena.device`.

Reject any mixed-device schedule with a precise error. Do not partition the
plan by device, infer a transfer, create a staging buffer, or add a device
transition. An external-only schedule still records its one common device and
gets an arena of size zero. A schedule with no buffers or kernels has no device
to record and is rejected by the strict one-device API.

## Lifetime derivation

Call `schedule.validate()` at the public boundary, then derive records from
the schedule without changing it. Buffer IDs are the indices in
`schedule.buffers`.

For each buffer with `owner is not None`:

1. Set `owner` and `first_use` to the owning kernel index.
2. Find every kernel index whose `kernel.inputs` contains that buffer's node by
   identity. These are the consumers. Do not infer consumers from a new graph
   traversal or from physical placement.
3. Set `last_use` to the maximum of the owner and all consumer indices.
4. If a `Materialization` for the buffer has reason `REQUESTED_OUTPUT`, set
   `last_use = kernel_count`, the one-past-end marker.
5. Copy concrete shape, dtype, and device from the node's `TensorSpec` and
   obtain its required alignment.
6. Compute `size_bytes` using the scalar and zero-extent rules above.

An owned buffer with no consumers and no `REQUESTED_OUTPUT` boundary has the
inclusive lifetime `[owner, owner]`. It is available for placement overlap
with a later birth at `owner + 1`, but not with another value born in the owner
kernel.

Lifetimes are inclusive. A value born at kernel `k` is live at `k`, and a value
whose last use is `k` is live at `k`:

```text
prior.last_use == new.first_use  -> lifetime overlap; sharing is forbidden
prior.last_use <  new.first_use  -> no lifetime overlap; sharing is allowed
```

Requested outputs may occupy byte storage used by an earlier intermediate that
is dead before their birth. Once born, a requested output remains live through
`kernel_count`, so its placement conflicts with every later value whose
lifetime reaches that interval.

Buffers with `owner is None` are external caller-bound `INPUT`s or immutable
ndarray `CONST`s. Their IDs populate the corresponding external tuple in
schedule order. They have no `BufferLifetime`, `BufferPlacement`, or arena
storage and never contribute to allocation metrics. Preparation binds inputs
per run and immutable constants separately; the planner rejects any attempted
external placement rather than silently allocating it.

## Deterministic static interval packing

Compute all owned lifetimes before placing any buffer. Sort them by
`(-size_bytes, first_use, buffer_id)`. This order is intentionally different
from execution order: large values get the first opportunity to occupy the
lowest available ranges, while lifetime and buffer ID tie-breaks remain stable.

For each owned buffer in that order:

1. If `size_bytes == 0`, assign `offset = 0`, record the placement, and
   continue. It consumes no arena bytes even when its lifetime overlaps other
   values.
2. Collect every already placed buffer whose inclusive lifetime overlaps this
   lifetime. These are the only lifetime-conflicting placements that constrain
   this buffer's byte range.
3. Build candidate offsets from `0` and from the end of each conflicting
   placement, `other.offset + other.size_bytes`, rounded up with
   `align_up(..., lifetime.alignment)`. Deduplicate and sort candidates.
4. Choose the lowest candidate whose half-open byte range
   `[offset, offset + size_bytes)` does not overlap the half-open range of any
   lifetime-conflicting placement. Non-conflicting lifetimes may occupy the
   same bytes because their execution intervals do not overlap.
5. Record `BufferPlacement(buffer_id, offset, size_bytes)` and update the
   maximum placement end.

The candidate at the end of the conflicting range with the greatest end always
provides a valid fallback, so the finite candidate set cannot fail for a
nonnegative static size. A placement offset is relative to the arena base and
is aligned to its own requirement. Because the arena base is aligned to the
maximum power-of-two requirement, the resulting address satisfies both base
and offset alignment.

After all placements, set `arena_alignment` to the maximum owned alignment, or
`1` when there are no owned buffers. Set `arena_size` to
`align_up(max(placement.offset + placement.size_bytes), arena_alignment)`, with
the maximum equal to zero when there are no nonzero placements. Construct
`MemoryArena(common_device, arena_alignment, arena_size)`.

This is a deterministic greedy interval-packing heuristic. It is not a global
optimizer: it does not solve optimal weighted interval packing, reorder
kernels, split a logical buffer, or search alternative placement orders.

## Byte metrics

Compute and validate these metrics from the final records:

- `logical_bytes`: sum of every owned lifetime's `size_bytes`; this counts
  each logical value once, including values whose arena bytes are reused later;
- `MemoryArena.size_bytes`: the one contiguous arena allocation size after
  final alignment rounding;
- `peak_live_bytes`: the maximum sum of `size_bytes` for lifetimes satisfying
  `first_use <= event <= last_use`, evaluated at each event in
  `range(kernel_count + 1)`; event `kernel_count` is needed for requested
  outputs' one-past-end lifetime.

Placement gaps and arena-end alignment padding are included in the arena size,
but not in logical or peak-live bytes. Zero-size placements contribute lifetime
metadata but zero bytes to every metric. The arena may therefore have size
zero, and executable preparation must not request a device allocation for it.

## Memory-plan validation

Keep `validate_memory_plan()` beside the records initially. It must verify:

1. `kernel_count` and `buffer_count` are non-negative integers, and all IDs are
   non-negative integers.
2. `device` is the one recorded concrete device and equals `arena.device`.
3. `external_input_buffer_ids` and `external_constant_buffer_ids` are unique,
   disjoint, in range, and have no lifetime or placement.
4. The union of both external ID tuples and lifetime buffer IDs covers exactly
   `range(buffer_count)`.
5. `requested_output_buffer_ids` are unique, in range, owned, and preserve the
   plan's declared boundary order. Their lifetimes end at `kernel_count`.
6. Lifetimes and placements are unique and in their documented numeric order.
7. Every lifetime is owned, has `first_use == owner`, has
   `0 <= first_use <= last_use <= kernel_count`, and has non-negative size.
8. Every lifetime has exactly one placement and every placement references one
   declared lifetime with matching `buffer_id` and `size_bytes`.
9. Every alignment is a positive power of two; each nonzero placement offset is
   aligned to its lifetime alignment; and zero-size placements have offset zero.
10. Placement ranges are nonnegative half-open byte ranges within the arena.
11. Two buffers whose inclusive lifetimes overlap have non-overlapping byte
    ranges; buffers with disjoint lifetimes may share any byte range.
12. `arena.alignment` is the maximum lifetime alignment, or `1` when there are
    no owned buffers; `arena.size_bytes` is the safely aligned maximum end.
13. `logical_bytes` and `peak_live_bytes` equal values recomputed from the
    records, and zero-size placements do not increase arena size.

Schedule-dependent checks remain in `plan_memory()` after `schedule.validate()`:
owner/output identity, consumer discovery, requested-output boundaries,
concrete `TensorSpec` metadata, zero-output kernels, and the one-device rule.
A malformed schedule must fail before any plan is returned.

## Deterministic rendering

Provide `render_memory_plan(plan)` and `MemoryPlan.render()` with no addresses,
object representations, or unordered iteration. Render the common device and
arena first, then external IDs in schedule order, requested IDs in boundary
order, lifetimes, and placements in numeric buffer order:

```text
memory-plan kernels=3 buffers=3 device=cpu external_inputs=[0] external_constants=[1] requested=[2]
  arena alignment=16 size=512
  lifetime b2 owner=2 first=2 last=3 shape=(128,) dtype=float32 device=cpu alignment=16 bytes=512
  placement b2 offset=0 bytes=512
```

Use canonical dtype names, tuple formatting, stable device text, and explicit
zero-size offsets. The renderer is diagnostic text and must not affect IDs,
offsets, or semantics.

## Execution handoff

Executable preparation owns the one physical arena allocation:

1. Receive the validated `MemoryPlan` alongside compiled kernels and the
   logical schedule/buffer bindings. Use `buffer_count`,
   `external_input_buffer_ids`, `external_constant_buffer_ids`, and
   `requested_output_buffer_ids` rather than reconstructing those categories.
2. Allocate `MemoryArena` once on its recorded device with its base alignment
   and size. If `arena.size_bytes == 0`, perform no device allocation, but still
   create a valid non-owning zero-size physical handle, view, or sentinel for
   every zero-size owned placement. Each such object is associated with the
   selected device and accepted by the kernel launch ABI; it is never null or
   absent.
3. For each owned `BufferPlacement`, create a safe base-plus-offset view or
   sub-buffer of the arena. The backend/runtime must support arena views and
   validate the requested range.
4. Bind external inputs per run and immutable ndarray constants during
   preparation, outside the arena.
5. Resolve every logical `BufferId` to its external binding or arena view;
   requested outputs resolve to their arena views in boundary order.

C uses pointer arithmetic from the arena base for these views. A later Triton
backend provides equivalent device-buffer slicing. Preparation must not add
allocation or free execution steps: runs launch compiled kernels using the
resolved views, and runtime clear/release owns the arena lifecycle separately.
`MemoryPlan` remains separate from `ScheduledKernelIR`, `LinearKernelIR`, and
`backend.compile`; all three continue to use logical buffer IDs.

## Implementation stages

### Stage 1: Closed records, size rules, constraints, and rendering

Add `MemoryConstraints`, the policy protocol, `BufferLifetime`,
`BufferPlacement`, `MemoryArena`, the self-describing `MemoryPlan`, constructor
checks, `math.prod` byte-size helpers, alignment helpers, plan validation, and
deterministic rendering.

Exit evidence: hand-built scalar, ordinary, and zero-extent records validate;
invalid alignment/IDs, mutable inputs, negative sizes, inconsistent
device metadata, and incomplete external/requested ID metadata fail precisely.
`shape=()` reports one element, zero extents report zero bytes, and zero-size
arena records require no allocation.

### Stage 2: Schedule lifetime extraction and device validation

Implement `plan_memory()`'s schedule validation, common-device discovery,
owner/consumer discovery, requested-output extension, metadata/constraint
resolution, and external-buffer exclusion. Preserve schedule buffer IDs and
kernel order.

Exit evidence: structural schedules produce exact inclusive intervals;
unconsumed non-requested values are `[owner, owner]`; external inputs and
immutable ndarray constants appear in their split ID tuples but have no
placements; requested IDs preserve boundary order and end at the one-past-end
marker; zero-output and mixed-device schedules are rejected before placement.

### Stage 3: Greedy arena-offset packing and metrics

Implement descending-size lifetime sorting, inclusive conflict discovery,
aligned-end candidate generation, lowest-valid-offset selection, zero-size
placements, arena alignment/size calculation, and the logical/arena/peak-live
metrics. Validate the completed plan before returning it.

Exit evidence: equal-end/birth intervals never share bytes, strictly earlier
dead intermediates may share bytes, requested outputs reuse an earlier dead
range but remain live through plan end, differently sized values pack into
gaps, every offset satisfies its own alignment, zero placements stay at zero,
and repeated planning renders byte-for-byte identical output.

### Stage 4: Public seam and arena-view preparation contract

Export the public records, constraints, `plan_memory`, validator, and renderer
from `src/schedule/__init__.py`. Define the preparation handoff for one-time
arena allocation and base-plus-offset views without adding allocation/free
execution steps or threading `MemoryPlan` through per-kernel IR or backend
compilation.

Exit evidence: callers can construct a one-device schedule, obtain an
immutable plan, resolve split external IDs and owned placements, create safe
arena views, and inspect unchanged logical BufferIds in every kernel IR.

## Required tests

- external-only one-device schedules produce split input/constant IDs, no
  placements, and a zero-size arena;
- `buffer_count`, external IDs in schedule order, and requested-output IDs in
  boundary order;
- empty schedules are rejected because no common device can be recorded;
- owner birth, consumer discovery from `kernel.inputs`, and inclusive
  first/last-use intervals;
- unconsumed non-requested intermediates with lifetime `[owner, owner]`;
- `last_use == first_use` rejection of byte overlap and `last_use < first_use`
  reuse;
- requested outputs reuse an earlier dead range and remain live through
  `kernel_count`;
- zero-output kernels, differing output devices, differing input devices, and
  mixed schedule-buffer devices are rejected;
- scalar `shape=()` size of one dtype element;
- zero extents, mixed zero/nonzero extents, explicit `math.prod`, and large
  products without narrow integer overflow;
- positive power-of-two alignments, arena base alignment as the maximum
  requirement, aligned offsets, and invalid alignment rejection;
- descending `(size_bytes, first_use, buffer_id)` placement order;
- candidate offsets at zero and aligned conflicting-range ends, lowest-valid
  offset choice, and byte sharing only for disjoint lifetimes;
- differently sized overlapping/non-overlapping values pack into gaps better
  than fixed whole-allocation reuse;
- zero-size placements use offset zero, do not grow arena size, and resolve to
  valid non-owning device-associated zero-size handles/views/sentinels accepted
  by the kernel launch ABI;
- immutable records, exact placement coverage, arena bounds, and metric
  recomputation;
- malformed ownership, boundary, metadata, overlap, alignment, and device
  cases;
- deterministic rendering with canonical shapes, dtypes, device, arena,
  external IDs, requested IDs, lifetimes, and placements;
- preparation resolves external bindings and arena views without runtime
  allocation/free steps;
- plan generation leaves `ScheduledKernelIR`, `LinearKernelIR`, and logical
  buffer IDs unchanged.

## References and package updates

The implementation change described by this plan must also:

- add `src/schedule/memory.py` and export its stable public names from
  `src/schedule/__init__.py` and its `__all__`;
- update `docs/minimal-fusion-engine-plan.md` so `schedule/memory.py` is the
  one-device arena-offset memory seam and link this plan beside the scheduled,
  linear, and execution plans;
- update `docs/execution-plan.md` to consume
  `external_input_buffer_ids`, `external_constant_buffer_ids`,
  `MemoryArena`, and offset-based `BufferPlacement` records rather than legacy
  fixed-allocation records;
- update the memory-related omission/reference notes in
  `docs/scheduled-kernel-ir-plan.md` and `docs/linear-kernel-ir-plan.md` to
  point to this plan while keeping physical placement outside both IRs;
- add `tests/test_schedule_memory.py` without changing existing logical buffer
  ID expectations.

Those source, documentation, and test updates are implementation work; this
document is the only file changed by the current documentation change.

## Explicit omissions

Do not initially add:

- a `ScheduleItem`, `Step`, executable-kernel wrapper, or duplicated schedule;
- legacy fixed-allocation records or identifiers, whole-allocation reuse, free
  pools, or runtime growth;
- additional arenas, cross-device copies, events, multiple streams, or transfer
  scheduling;
- dynamic shapes, symbolic byte sizes, or runtime shape-dependent planning;
- TLSF, arena suballocation, runtime allocation/free lists, or runtime
  placement decisions;
- mutation, in-place alias declarations, view aliasing, or storage effects not
  represented by current `Schedule` ownership;
- global interval-packing optimization, optimal allocation claims,
  profitability scoring, or autotuning;
- backend imports, backend allocator handles, physical addresses, or
  compile-time physical buffer arguments;
- register, local/shared, scratch, temporary, or kernel-private memory plans;
- serialization or a second memory-plan representation.

The planner may be extended later for these concerns without changing the
logical buffer IDs consumed by per-kernel IR and compilation.

The completion criterion is narrow:

> For every validated static-shape, one-device, one-stream `Schedule`,
> `plan_memory()` returns an immutable, self-describing, validated,
> deterministically rendered `MemoryPlan` with split external/requested-output
> IDs, correct inclusive lifetimes, one aligned contiguous `MemoryArena`,
> deterministic greedy offset packing, no placement for external buffers,
> correct scalar/zero-extent byte semantics, safe zero-size preparation
> handling, and a handoff that leaves all kernel IR buffer IDs logical.

This criterion establishes static placement planning, not physical allocation
execution or global allocation optimality.
