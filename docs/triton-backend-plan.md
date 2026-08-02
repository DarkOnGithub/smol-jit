# Triton/CUDA backend: staged implementation plan

This is an implementation plan for a small, complete Triton backend.  It is
not a description of code that exists today (the existing
`docs/c-backend-plan.md` is the current-design reference for the C backend).
The plan deliberately keeps the common schedule and execution contracts as
the source of truth and adds only the seams that CUDA Graph capture requires.

## 1. Status, scope, and non-goals

### Target

* The only initial hardware target is one NVIDIA GeForce RTX 3070 Laptop GPU,
  compute capability **SM86/Ampere**, exposed as `cuda:0`, with CUDA and
  Triton 3.7.1 currently installed alongside PyTorch 2.13.0+cu130.
* Shapes are static for a prepared executable.  A changed shape, dtype,
  schedule, memory plan, or selected Triton configuration requires a new
  preparation.
* The backend executes every operation in the closed `LinearKernelIR`, not
  only matrix multiplication.  `float32`, `float64` where Triton supports it,
  `float16`, **bfloat16**, bool, and the declared integer types are part of the
  capability contract; unsupported hardware/dtype combinations fail during
  compilation rather than silently changing the IR.
* PyTorch owns CUDA allocation, typed views, copies, and the backend stream.
  Triton owns kernel code generation and launches.  CUDA Graph replay is a
  prepare-time optimization, not a second execution model.

### Explicit non-goals

* No dynamic-shape specialization, runtime Triton autotuning, additional CUDA
  devices, multi-GPU placement, CPU fallback inside a GPU kernel, or
  portability layer for other vendors/architectures.
* No broad `triton.Config` search, persistent autotune cache, speculative
  fusion IR, or graph-level matmul recognizer that claims to recognize every
  matmul.  The current `LinearKernelIR` can obscure the original operation.
* No change to the common execution plan's meaning or ordering.  A replay is
  an optimization of `KernelCall` steps, never a replacement plan.
* No timing inference to decide whether `tl.dot` was used; the selected path
  is explicit resource metadata and diagnostics.

## 2. Execution path and minimal module layout

The intended path mirrors the C backend while replacing source compilation and
ctypes with Triton modules and PyTorch tensors:

```text
Tensor graph
  -> TritonSchedulePolicy(block_size=128)
  -> scheduled IR -> LinearKernelIR
  -> deterministic Triton Python module
  -> lazy Triton JIT specialization, warmed during prepare
  -> TritonKernelResource
  -> validated ExecutionPlan / Executable
  -> TorchCudaExecutionRuntime.launch
  -> optional CUDAGraph.replay
```

The common contracts are the existing `Backend` ABC in
`src/backends/backend.py`, the ordered plan/lifecycle in
`src/execution/{ir,builder,runtime,replay,profiling}.py`, linear schema and
lowering/validation in `src/schedule/kernel/linear/{schema,lowering,validate}.py`,
and static allocation facts in `src/schedule/memory.py`.  The C implementation
at `src/backends/c/{backend,compiler,render,runtime,replay,schedule}.py` is the
API/cleanup/diagnostic reference, and its `tests/test_backends_c_*.py` tests
are the analogous contract tests.  Triton should reuse those contracts, not
copy their host implementation or introduce a second plan format.

The implementation should add only these backend modules:

* `src/backends/triton/backend.py`: `TritonBackend`, immutable options,
  resource validation, replay selection, and public capability errors.
* `src/backends/triton/compiler.py`: deterministic module emission/import,
  Triton availability/version checks, configuration selection, resource
  identity, specialization warmup, and cleanup.
* `src/backends/triton/render.py`: exhaustive `LinearOp`/`ALUOp`/`CompareOp`
  lowering and the bounded `tl.dot` recognizer.  It emits a real Python file,
  never `exec`-generated JIT functions.
* `src/backends/triton/runtime.py`: `TorchCudaArena`, typed arena views,
  `TorchCudaBuffer`, `TorchCudaExecutionRuntime`, stream ownership, copies,
  and launch/error handling.
* `src/backends/triton/replay.py`: `TritonReplayResource`, stable bindings,
  CUDA Graph capture/replay, eligibility reasons, and idempotent cleanup.
* The existing `src/backends/triton/schedule.py` remains the sole scheduling
  policy: `TritonSchedulePolicy(block_size=128)` and its PROGRAM/LANE plan.

The public export surface should parallel `src/backends/c/__init__.py`:
`TritonBackend`, `TritonOptions`, `TritonKernelResource`,
`TorchCudaExecutionRuntime`, `TritonReplayResource`, and the backend error
types.  Importing `backends.triton` must not import Triton or require a CUDA
device; availability is checked when the backend/runtime is constructed.

### Required common seam, and why

The current `LinearKernelIR` contains `program_rank` but not the static extent
of each PROGRAM axis.  A Triton grid cannot be selected correctly from rank
alone.  The smallest common change is to carry an immutable
`program_extents: tuple[int, ...]` from scheduled axes through
`src/schedule/kernel/linear/lowering.py` into `LinearKernelIR`, validate that
the tuple has exactly `program_rank` entries and that every entry is positive
(`()` is valid for rank zero), and include it in the IR's stable
render/signature.  This is necessary for static launch grids and does not
change any existing execution-plan step.  `PROGRAM_ID` dimensions must be
validated as `0 <= dimension < program_rank`.

CUDA Graph capture needs executable-specific physical pointers.  Add one
narrow optional common hook in `src/execution/runtime.py`, for example
`backend.build_bound_replay(plan, compiled, runtime, arena, views, constants)`,
invoked by `_prepare` only after the executable arena views and constants are
bound.  C continues to use its existing `build_replay` and
`PreparedProgramSet`-owned replay.  Triton's `build_replay` performs only
eligibility and prevalidation and never creates a graph owned by the shared
`PreparedProgramSet`; its bound hook creates the executable-specific graph.
Do not capture lazily in the first user run.

There is deliberately no proposed change to
`execution.runtime._buffer_metadata`.  The local
`TorchCudaExecutionRuntime` adapter/metadata extractor accepts a Torch tensor,
accepts only `cuda:0`, maps it to common `device="gpu"`, and explicitly maps each `torch.dtype`
to the engine NumPy or `ml_dtypes` dtype before callers pass a
`TorchCudaBuffer` adapter through the existing `ExternalBuffer` contract.

## 3. Options, capabilities, and stable resource identity

Use a frozen `TritonOptions` with a deliberately small surface:

```text
replay: "auto" | "off" | "required" = "auto"
precision: "fast" | "strict" = "fast"
enable_dot: bool = True
error_checks: bool = True
```

`precision="fast"` permits the selected fp32 `tl.dot` `input_precision`
policy (TF32 where Triton exposes it); `precision="strict"` requests IEEE
input precision.  This option applies to dot lowering only and is part of
identity.  `TritonOptions` does not expose mutable `triton.Config` objects or
a broad user configuration tuple.  The compiler owns a small checked-in set
of immutable canonical choices, creates actual `triton.Config(kwargs,
num_warps, num_stages, num_ctas=1, ...)` instances lazily, and deterministically
selects one by static shape, dtype, and dot heuristics.  Every choice has
`num_ctas=1` for the RTX 3070 Laptop GPU and a power-of-two `num_warps`; an initial set can be
`(kwargs={}, num_warps=2, num_stages=1)`, `(kwargs={}, num_warps=4,
num_stages=2)`, and `(kwargs={}, num_warps=8, num_stages=3)`.  The set is
checked in and bounded, not searched at runtime.

Capabilities should report GPU device, bf16, static shapes, ordinary Triton
lowering, bounded config selection, and CUDA Graph support.  `tl.dot` is a
diagnostic optimization capability, not a promise that any given IR uses it.
`supports_parallel_compile=False` initially: Triton compilation has global
JIT/cache interactions and the installed API has not been made safe for
parallel preparation.

`TritonKernelResource` is immutable metadata plus private live module/function
handles.  It records:

* backend ABI version, fixed `device="gpu"`/`cuda:0` target, Triton version, and
  PyTorch/CUDA identity needed for validation;
* ordered input/output buffer IDs, dtype/storage metadata, static program
  extents, lane block size, and the generated module/source identity;
* canonical selected-config fields (`kwargs`, `num_warps`, `num_stages`,
  `num_ctas`), precision/error policy, and whether the resource uses `tl.dot`
  or fallback lowering, including a stable dot-reason string;
* error-buffer ABI/capability metadata and any recognized matmul signature;
  the resource owns no mutable error tensor; and
* artifact/module identity, with no pointer addresses or Python object reprs.

The artifact identity hashes canonical IR, program extents, ordered buffer
metadata, generated source with the symbol normalized, Triton/CUDA/PyTorch
versions, options, and selected config.  Resource identity must not hash
addresses: addresses are only validated at replay preparation.  Resource
`clear()` drops module/function references and temporary files under a lock;
it is safe after failed compilation, failed warmup, failed capture, and
repeated `Executable.clear`.

## 4. Renderer and lowering semantics

`render_triton_kernel` first calls `LinearKernelIR.validate()`, checks the
program extents and memory proofs, then performs exhaustive dispatch.  The
dispatch table must contain exactly one entry for every current member of
`LinearOp`, `ALUOp`, and `CompareOp`; an enum addition must fail renderer
tests until consciously implemented.  It returns deterministic source,
ordered metadata, and a lowering diagnostic.

### Values and dtype mapping

The project already depends on `ml-dtypes`; represent bf16 canonically as
`np.dtype(ml_dtypes.bfloat16)` in engine and schema metadata.  `ValueType` and
the central dtype-category, reduction-accumulator, validation, and memory-size
logic must explicitly accept exactly that dtype even though NumPy reports kind
`V`.  Do not introduce a uint16 storage alias, a float16 sentinel, or a new
dtype-token field.  The runtime maps this dtype explicitly to
`torch.bfloat16`, while the renderer maps it explicitly to `tl.bfloat16`.
Torch conversion handles runtime storage, but does not eliminate the need for
IR-level bf16 identification.

Map all other NumPy/schema dtypes to Triton types explicitly: `bool -> tl.int1`,
signed and unsigned 8/16/32/64 to their matching integer types, and
float16/32/64 to their matching types.  Memory remains byte-sized and bf16
views use two-byte storage.  bf16 arithmetic and reductions use fp32
intermediates where required, with an explicit final cast to bf16.  In
particular, do not request `tl.dot(..., out_dtype=bf16)`: Ampere Triton does
not support that form.  bf16 dot accumulates in fp32 and casts the result
explicitly.

Integer operations must not inherit accidental Triton/C/Python differences.
Implement narrow-width wrap at the declared width, defined signed/unsigned
casts, floor division and floor remainder as specified by `ALU_RULES`, and
checked floating-to-integer casts.  Use widened intermediates and masks where
needed.  Integer divide/modulo by zero uses a safe divisor for the actual
instruction and records an error; validation still rejects a provably-zero
constant divisor as it does today.  Boolean values use logical semantics, not
integer overflow semantics.

### Exhaustive operation table

| `LinearOp` | Triton lowering contract |
|---|---|
| `LOOP_BEGIN` / `LOOP_END` | Represent a static serial loop in the generated program.  Preserve start/stop/step and lexical SSA lifetime; use compile-time bounded loops where possible, otherwise a scalar induction value per program. |
| `PROGRAM_ID` | `tl.program_id(dimension)` for the declared dimension.  The grid is exactly the validated static `program_extents`; no runtime shape argument. |
| `IOTA` | `tl.arange(start, stop)` with the exact lane extent.  Only the schedule's fixed lane block is mapped to this vector. |
| `CONST` | A typed scalar literal, with exact signedness, bf16 conversion, and no implicit host promotion. |
| `BROADCAST` | Scalar-to-lane expansion to the exact validated shape; do not broadcast incompatible non-scalars. |
| `ALU` | Lane-wise typed helpers for ADD, SUB, MUL, DIV, MOD, NEG, EXP, LOG, RSQRT, SIN, COS, MAXIMUM, and MINIMUM.  Float math uses the declared dtype/intermediate policy; maximum/minimum preserve NaN propagation and second-wins equality. |
| `CAST` | Same shape, explicit target type, with checked float-to-int and defined integer narrowing.  Error status is recorded for invalid conversions. |
| `COMPARE` | Typed EQ/LT/LE/GT/GE, returning `tl.int1`; comparisons are explicit where NaN or signed zero affects project semantics. |
| `SELECT` | `tl.where` with predicate-safe operands.  Potentially trapping/invalid scalar operations are guarded by substituting safe operands before evaluation, then selecting, because `tl.where` itself is not lazy. |
| `LOAD` | Compute flat offset, combine active/memory predicates, and use a safe in-range address plus `other` for masked lanes.  Apply `ERROR`, `CLAMP`, or `IGNORE` exactly as below; never issue an invalid address merely because an error will be reported. |
| `STORE` | Compute flat offset/value and use the exact mask.  `ERROR` records a status before a safe store path; `IGNORE` suppresses out-of-range stores. |
| `ASSERT` | Evaluate the boolean predicate and atomically publish the first stable error code to the runtime/replay error buffer.  It must not silently disappear under a vector mask. |
| `REDUCE_INIT` / `REDUCE_UPDATE` / `REDUCE_FINAL` | Allocate/use one lexical accumulator.  Preserve serial update order for serial axes and the declared identity; use fp32 accumulation for low-precision floating values where `reduction_accumulator_dtype` requires it. |
| `ARG_REDUCE_INIT` / `ARG_REDUCE_UPDATE` / `ARG_REDUCE_FINAL` | Maintain value and index state, use the declared value/index identities, and update only on a strictly better value so `TieBreak.FIRST` is deterministic. |
| `REDUCE_AXIS` | Reduce the declared vector axis using a correctness-first reduction.  It may use `tl.sum`/`tl.max` only when identity, dtype, mask, and tie/NaN semantics match; otherwise emit the ordinary explicit reduction. |
| `ARG_REDUCE_AXIS` | Explicit value/index reduction with first-tie behavior.  Do not substitute an unordered primitive whose tie behavior is not proven. |

For reductions, “ordinary explicit reduction” means a bounded Triton loop or
lane-wise compare/select sequence generated from static extents.  It is slower
than a tensor-core path but covers arbitrary valid IR.  There is no silent
operation drop or host round trip.

### Bounds, assertions, and GPU errors

Consume `LinearMemoryProof` rather than rediscovering graph bounds.  For
`ERROR`, combine the proof's predicate with the active predicate, set the
error buffer using only `tl.atomic_cas(error_ptr, 0, status_code)` (first
status wins), and perform only a safe masked load/store.  For `CLAMP`, clamp
each proven index to `[0, extent-1]` before forming the flat offset and
preserve the active predicate.  For `IGNORE`, use the provided mask and load
`other`; masked stores are suppressed.  A missing or mismatched proof is a
renderer capability error.

CUDA cannot raise a synchronous Python exception from an arbitrary lane as C
does.  Kernel resources record only error-buffer ABI/capability metadata; they
own no mutable error tensors.  For ordinary execution, the runtime owns one
reusable one-element `int32` CUDA error tensor and a runtime lock serializes
reset -> launch -> readback for each error-capable launch.  Stable status codes
mirror the C categories: assertion, divide/modulo by zero, checked cast, and
bounds.  The runtime translates a nonzero status to `LaunchError` with the
ordinary step/program context.  Kernels proven to have no assertions, checked
operations, or error bounds may skip the readback, but retain the ABI
metadata.  `error_checks=False` is an explicitly unsafe diagnostic mode and
must be visible in metadata.

Each executable-specific replay owns one shared one-element `int32` CUDA
error tensor passed to every captured kernel.  It resets that tensor once
before replay and checks it once afterward.  Replay can identify the first
stable status category, but without adding per-instruction metadata it cannot
truthfully attribute the status to an exact internal step; such failures use
replay-level error context rather than promising first-step attribution.

## 5. Schedule, grid, and masks

Use the existing `TritonSchedulePolicy(block_size=128)` unchanged.  Its
PROGRAM/LANE bindings are descriptive scheduled IR bindings that the
linearizer turns into `PROGRAM_ID` and `IOTA`; they are not an invitation to
invent a second scheduler.

* One eligible innermost output range becomes a PROGRAM axis of extent
  `ceil(range_extent / 128)` and a LANE axis of extent 128.  Launch
  `grid=tuple(program_extents)` for nonzero program rank and use
  `tl.arange(0, 128)` for lanes.
* `program_extents` is an exact validated tuple: its length equals
  `program_rank` and every entry is positive.  An empty tuple is valid only
  for `program_rank=0`; scalar/zero-rank kernels launch `grid=(1,)`.
* Every `PROGRAM_ID` dimension must be in `[0, program_rank)`; malformed IR is
  rejected before source emission.
* Other serial axes remain explicit loops inside each program.  The renderer
  combines their axis values exactly as the linearizer's flat-offset SSA
  specifies.
* Tail masks come from the lowered predicates and memory proofs.  Do not
  infer a full block from a non-multiple extent.  All loads/stores, selects,
  assertions, and reductions must carry their active/tail masks.
* The initial implementation supports the schedule's current one blocked
  output range.  If validated IR contains an ambiguous program-rank/grid
  mapping, reject it with a named capability error rather than launching an
  accidental grid.

## 6. Compilation, config selection, and preparation

Triton JIT compilation is lazy and specializes on dtype, constexpr values,
scalar integer values, and pointer alignment.  `compile(kernel)` therefore
validates and emits/imports the real Python module and selects a bounded config;
it does not claim that the kernel is compiled until preparation warms it.

Selection is deterministic: use static program/lane extents, dtype, dot
diagnostic, and the compiler-owned fixed choice table to select one lazily
created `triton.Config(kwargs, num_warps, num_stages, num_ctas=1, ...)`.  Do
not use runtime `@triton.autotune`.  Record only canonical config fields in
resource identity and diagnostics, never `repr(config)`.  All configs pass
`num_ctas=1` and use power-of-two `num_warps`.

Preparation must, on the runtime's owned stream and with the exact static
bindings, launch a warmup for **every selected specialization** that replay
will use.  This includes each dtype, constexpr block/config value, scalar
integer specialization, and pointer-alignment class that can occur.  The
minimal implementation chooses one config and one alignment class, rejects
unexpected alignment, and warms exactly that specialization.  Ordinary
warmup uses the runtime's reusable error tensor; bound replay preparation
uses its executable-local shared error tensor.  Warmup synchronizes before
capture and does not allocate in a capture region.

Preparation order is:

1. Validate backend, schedule, `ExecutionPlan`, `MemoryPlan`, manifests, and
   resource identities using the existing `execution.builder` and
   `execution.ir` checks.  Triton's `build_replay` may perform eligibility and
   static prevalidation here, but creates no graph and returns no
   ProgramSet-owned CUDA Graph resource.
2. Import the real module, allocate/bind the Torch arena and constants, and
   validate every static shape/dtype/device through the local Torch adapter.
3. In `_prepare`, after all arena views and constants are bound, invoke the
   optional `backend.build_bound_replay(...)` hook.  For Triton it allocates
   executable-local staging and error tensors, warms every selected
   specialization, and captures the fixed sequence; it never captures on the
   first user run.
4. Install the finalized replay only on that `Executable`.  On any failure,
   clear the partial executable replay first, then arena/views and the
   ProgramSet reference; `auto` records the reason and uses ordinary launches,
   `off` skips bound replay, and `required` raises.

`supports_parallel_compile=False` remains explicit in the first version.
Adding parallel compilation is a later, evidence-based change, not a default.

## 7. PyTorch CUDA runtime, arena, views, bindings, and streams

`TorchCudaExecutionRuntime` targets only `cuda:0`, owns one
`torch.cuda.Stream(device=0)`, and
every Triton launch, arena operation, error reset, copy, warmup, and capture
operation runs under `with torch.cuda.stream(self.stream):`.  Do not rely on
the caller's current/default stream.

* `TorchCudaArena` owns a long-lived `torch.empty((size,), dtype=torch.uint8,
  device="cuda:0")`; the zero arena is a permanent zero-size sentinel.
  The allocation is made before graph capture and is never resized.
* An arena view is a typed, contiguous slice/view of that uint8 tensor with
  validated byte offset, dtype itemsize/alignment, shape, and exact nbytes.
  The view retains the arena tensor.  No NumPy or DLPack copy is used for
  internal buffers.
* A local adapter/metadata extractor accepts only `cuda:0` PyTorch tensors,
  maps that device to common `device="gpu"`, and explicitly maps
  `torch.dtype` to the engine's NumPy or `ml_dtypes` dtype, including
  `np.dtype(ml_dtypes.bfloat16)`.  `TorchCudaBuffer` is the narrow wrapper
  exposing the existing `shape`, engine `dtype`, `device="gpu"`, and `nbytes`
  fields to the common `ExternalBuffer` contract.  It validates contiguity,
  exact static shape/dtype/device, and output writability.  Constants are
  retained for their lifetime and are not copied unless executable-local
  staging requires it.
* `launch(resource, args)` validates the ordered input/output ABI and calls
  the generated Triton function with the static grid/config.  For ordinary
  error-capable execution it passes the runtime's one reusable error tensor;
  the public `KernelCall.args` ABI remains unchanged.  Reset, launch, and
  readback are serialized by the runtime error lock.
* `copy` uses `Tensor.copy_(..., non_blocking=True)` on the owned stream with
  exact byte ranges.  `synchronize` synchronizes that stream and is the only
  ordinary explicit barrier.
* Executable-local replay uses stable input staging tensors allocated during
  bound preparation.  Each replay call validates/copies caller inputs into
  those tensors on the owned stream, then replays against staging pointers,
  constants, the stable arena, and that replay's shared error tensor.  This
  makes graph correctness independent of caller input pointer reuse at the
  cost of one input copy; it is preferable to an unsafe pointer assumption.

No allocation, Python callback, shape decision, or module lookup occurs inside
the captured launch sequence.  Keep all tensors/resources alive until replay
is cleared.  Runtime and replay cleanup must synchronize or otherwise honor
the owned stream before dropping storage, and must be idempotent.

## 8. CUDA Graph replay

`src/execution/replay.py` remains the common eligibility contract:
`replay_eligibility(plan)` accepts only `KernelCall` steps.  Any
`BufferCopy` or `Synchronize` returns the existing stable fallback reason.
The Triton backend additionally requires static shapes, one validated call per
manifest, stable constants, a prepared arena, warmed kernels, and successful
capture.

`TritonReplayResource` is created by `build_bound_replay` and is owned by one
`Executable`, not by shared `PreparedProgramSet`.  It owns a
`torch.cuda.CUDAGraph`, stable input staging tensors, one shared `int32`
error tensor passed to all captured kernels, borrowed compiled Triton
resources, borrowed constants/arena views, the manifest/plan identity, and
capture metadata.  It does not own or clear the borrowed kernel resources.
Its `validate_replay` checks exact resource types, config/dot diagnostics,
ordered manifests, static binding metadata, the fixed `cuda:0` target, and ABI.  Pointer
addresses may be checked at capture/replay time but never enter stable
identity.

Capture is performed on the runtime stream after warmup:

```text
reset replay error tensor
with torch.cuda.graph(graph, stream=owned_stream):
    launch kernel 0(error_ptr=replay_error_tensor)
    launch kernel 1(error_ptr=replay_error_tensor)
    ...
graph.replay()
check replay error tensor once
```

The actual implementation may use `capture_begin/end`, but must use the same
owned stream and fixed launch sequence.  `auto` records a precise fallback
reason and uses ordinary per-kernel execution; `off` records that replay was
disabled; `required` raises `ReplayUnavailable` on ineligibility, warmup, or
capture failure.  Each `Executable` has its own replay lock around staging
updates, error reset, graph replay, and status check because those stable
tensors cannot be updated concurrently.  Do not claim that the existing
`PreparedProgramSet.replay_dispatch` lock provides this protection.  Before
every replay, reset the shared error tensor outside the graph on the same
stream, replay, synchronize only when checking status, and report error
category with replay-level context when the internal step cannot be known.

`Executable._run_impl` selects this local replay branch and passes its own
stable staging/constants/arena bindings; it does not route Triton replay
through the shared ProgramSet replay path.  The local clear path likewise
clears this resource directly before releasing executable storage.

`build_bound_replay` has transactional ownership: until warmup and capture
complete, its graph, staging tensors, and replay error tensor are partial
resources and are cleared on every exception.  In `auto`, an eligibility,
warmup, or capture failure returns no executable replay plus a stable fallback
reason and ordinary execution remains usable; `off` never invokes bound
capture; `required` propagates `ReplayUnavailable` after the same rollback.
There is no first-run capture path.

Capture/cleanup tests must prove that a failed capture releases the graph and
does not release borrowed kernels twice.  `Executable.clear` takes its local
replay lock, clears the executable-owned replay first, then releases its
arena/constants and finally releases the ProgramSet reference.  The replay
clear is idempotent; borrowed compiled resources are released only by the
ProgramSet after all Executables are gone.

## 9. `tl.dot` recognition and fallback

The recognizer is a conservative analysis over validated Linear IR, not a
pattern name heuristic.  It may select `tl.dot` only when all of these are
proven:

1. The lowered form is a two- or three-dimensional block contraction with two
   operands and one output, with a single reduction K axis and compatible
   block ranks/strides.
2. Both operands have the same supported dot dtype (float16, bfloat16, or the
   supported fp32 path), K dimensions agree, and K is at least 16 (at least
   32 for int8 if that path is ever admitted).  The M/N/K tiles are practical
   tensor-core tiles for the RTX 3070 Laptop GPU's SM86 target;
   non-tile-aligned tails must have a proven safe
   masked form accepted by the recognizer.
3. The accumulation dtype, output cast, reduction identity, indexing, and
   active mask match `tl.dot` semantics.  For fp32, `precision="fast"` may
   request TF32 input precision; `precision="strict"` requests IEEE.  For
   bf16, accumulate fp32 and explicitly cast the fp32 result to bf16.
4. There are no mixed/unsupported dtypes, extra ALU operations in the
   contraction, unsupported transposes/strides, assertions in the contracted
   path, or unrecognized NaN/tie semantics.

If any condition is uncertain, use the ordinary Triton scalar/vector/reduction
lowering.  In particular, an IR with flat offsets, opaque casts, multiple
reductions, or an unrecognized index expression must not be forced through
`tl.dot`.  The resource records `dot_selected=False` and a stable reason such
as `unrecognized-flat-index`, `mixed-dtype`, `k<16`, `non-tensorcore-tile`, or
`reduction-semantics-not-proven`.

The first recognition stage should cover only the direct blocked matmul form
that the current scheduler can prove.  A later small stage can add one
explicitly tested flattened-index recognition rule.  There is a truthful
limitation: graph-level matmuls are not guaranteed to reach either form in
`LinearKernelIR`; the current lowering may obscure their provenance.  Correct
fallback execution is the contract, and a timing win is not evidence of dot
selection.

## 10. Profiling

Profiling must bypass replay, as the existing `Executable.run_profiled` path
already does, so results describe each kernel rather than one opaque graph
launch.  Add an optional runtime timing hook used by
`execution.runtime._profile_ordinary`:

* record `torch.cuda.Event(enable_timing=True)` immediately before and after
  each kernel on the owned stream;
* synchronize the required end event/stream before calling
  `elapsed_time`; never read an event duration before synchronization;
* convert milliseconds to non-negative integer nanoseconds and return the
  existing `KernelTiming`/`ProfileResult` records; and
* retain host dispatch timing only as supplementary observation.  Copies and
  explicit synchronization remain ordered plan steps, while kernel timings
  are per `KernelCall`.

If an event or timing hook is unavailable, fail profiling explicitly rather
than returning host wall time as a CUDA kernel measurement.  Profiled runs
must still surface the same error-buffer statuses and cleanup behavior as
ordinary runs.

## 11. Staged implementation sequence and exit criteria

### Stage 0 — contracts and availability

Add the minimal common static program-extent and bound-replay seams, with
unit tests proving C backend behavior is unchanged.  Add an optional Triton
dependency/extra to `pyproject.toml` only when implementation begins; keep
the base import lazy because the current file lists `torch>=2.13.0` but no
direct Triton dependency.  Add availability diagnostics for missing Triton,
CUDA, a missing RTX 3070 Laptop GPU, or any device other than `cuda:0`.

**Exit:** existing full CPU/C test suite passes; a non-CUDA machine can import
the package and receives a clear Triton capability error; a constructed
static IR exposes validated program extents.

### Stage 1 — resource/module boundary and schedule integration

Implement `TritonOptions`, `TritonBackend`, resource metadata/identity, and
the real-file module compiler with deterministic config selection.  Wire the
existing `TritonSchedulePolicy` through `execution.builder.compile_schedule`
without changing plan step semantics.  Initially render a tested single-op
kernel in a generated real Python module and validate its ABI.

**Exit:** exhaustive resource/identity/rollback tests pass; one static GPU
kernel imports, lazily compiles, launches, and clears on the RTX 3070 Laptop
GPU at `cuda:0`; no parallel
compile is attempted.

### Stage 2 — complete ordinary Linear IR lowering

Implement the exhaustive renderer table, dtype mapping including bf16, safe
selects, integer helpers, loads/stores/proofs, assertions/error buffer, serial
reductions, lane reductions, and arg reductions.  Implement generic fallback
first; do not add dot recognition yet.

**Exit:** every current enum dispatch entry has a test; exhaustive generated
kernels cover every `LinearOp`, every ALU/compare operation, all bounds modes,
assertions, reductions, arg reductions, scalar and tail masks, and supported
dtypes on the RTX 3070 Laptop GPU.  Differential results match NumPy/C within documented
floating tolerances and exact integer/boolean/error semantics.

### Stage 3 — PyTorch runtime and static preparation

Implement Torch CUDA arena/views/bindings/copies, the local Torch tensor
adapter/dtype extractor, owned-stream discipline, the runtime-owned reusable
error tensor plus reset/launch/readback lock, and warmup of all selected
specializations.  Validate static shape/dtype/device metadata through the
existing `execution.runtime` contracts.  Keep allocation outside
launch/capture.

**Exit:** ordinary `Executable.run` works for input/constants/arena views,
copies are ordered on the owned stream, a bad shape/device/dtype fails before
launch, error statuses map to `LaunchError`, and failed prepare frees every
partial resource.

### Stage 4 — CUDA Graph replay

Implement Triton eligibility preflight, the `_prepare`-only
`build_bound_replay` hook, executable-owned stable input staging and shared
error tensor, warm-before-capture, CUDAGraph capture/replay,
`auto|off|required`, per-Executable replay locking, fallback reasons, and
idempotent borrowed-resource cleanup.

**Exit:** repeated runs replay one captured fixed sequence with unchanged
static pointers; ordinary fallback is correct for copy/synchronize plans;
`required` fails deterministically when ineligible; graph and arena cleanup
passes success, failed-capture, repeated-clear, and executable-sharing tests.

### Stage 5 — bounded `tl.dot`

Implement only the proven direct blocked-contraction recognizer and the
RTX 3070 Laptop GPU/SM86-safe curated configs.  Add fp16/bf16/fp32 precision policy and explicit
bf16 fp32 accumulation/cast.  Retain fallback for every uncertain form.

**Exit:** tests assert both `dot_selected=True` and each important fallback
reason from resource metadata/diagnostics; no test uses timing to infer dot;
dot and fallback are numerically equivalent under their stated tolerances.

### Stage 6 — deliberate GPT-2 GPU integration

Do not merely remove `GPT2Runner`'s current non-CPU rejection.  Add a GPU
integration path that constructs GPU graph specs, transfers parameters into
long-lived CUDA Torch tensors, uses static token/position/cache shapes, and
binds those tensors through `TorchCudaExecutionRuntime`.  Update the loader,
model/layer device checks, graph executable bindings, and sampling/output copy
contracts together, or leave the runner CPU-only until all are ready.

**Exit:** a fixed-shape GPT-2 smoke run executes with Triton backend/replay,
CPU/C reference outputs agree within model tolerances, cleanup succeeds, and
an RTX 3070 Laptop GPU comparison records compile, warmup, ordinary, replay, and profiled
performance against the C backend without confusing GPU kernel time with host
dispatch time.

## 12. Verification matrix and evidence path

Tests should remain split between host-only renderer/identity tests and
explicit CUDA tests skipped with a clear reason when the RTX 3070 Laptop GPU
is unavailable as `cuda:0`.
The minimum evidence is:

| Area | Required evidence |
|---|---|
| Dispatch | Exhaustive tests enumerate every `LinearOp`, `ALUOp`, and `CompareOp`; adding an enum member makes the test fail until a renderer decision exists. |
| Renderer semantics | Deterministic real-file source, neutral/stable symbol, metadata order, masks/proofs, safe select, integer edge cases, NaN/signed-zero behavior, cast errors, serial/lane/arg reduction behavior. |
| RTX 3070 Laptop GPU | Run the full ordinary lowering matrix on the single `cuda:0` SM86 device with static scalar, vector, multidimensional, tail, zero-size, and alias-safe cases. Reject tensors and runtime selection for every other CUDA device. |
| Differential | Compare NumPy, C backend/reference, and Triton for exact bool/integer outputs and documented fp16/bf16/fp32 tolerances. Ordinary execution records the status code and failing step; replay records the first stable status category with replay-level context. |
| bf16 | Test bf16 load/store, ALU/cast, reductions, direct dot, explicit fp32 accumulation, final bf16 cast, and output tolerances against an fp32 reference. |
| Config/warmup | Assert the compiler constructs the selected `triton.Config` lazily, resource metadata records canonical fields (not object repr), `num_ctas=1`, power-of-two warps, lazy compile before prepare, and successful warmup of every specialization before capture. |
| Dot/fallback | Inspect `TritonKernelResource.dot_selected`, `dot_reason`, and diagnostics for selected and rejected cases; never infer selection from elapsed time. |
| Graph replay | Prove executable-local ownership, fixed pointer capture, stable input staging copies, per-Executable replay locking, one shared replay error tensor, repeated replay output parity, one fixed sequence, ineligible-plan fallback reason, and required-mode failure without lazy first-run capture. |
| Profiling | Assert replay is bypassed; CUDA events are synchronized before elapsed time; per-kernel timings and error fields populate `ProfileResult`. |
| Failure/cleanup | Exercise missing Triton/CUDA, compile/import/JIT/warmup/capture failures, invalid buffers, serialized ordinary error reset/launch/readback, replay-level error status, `Executable.clear` ordering, shared program sets, and repeated resource/replay clear. |
| GPT-2 | Fixed-shape GPU smoke, NumPy/C/reference differential check, CPU-vs-GPU output tolerance, replay-vs-ordinary parity, and C-vs-Triton compile/inference/perf comparison on the RTX 3070 Laptop GPU. |

The evidence record for a benchmark must include device, driver/CUDA,
PyTorch/Triton versions, dtype, static shapes, selected config, dot
diagnostic, replay mode, warmup count, event timings, and whether input
staging copies were included.  This keeps optimization claims reproducible.

## 13. Risks and open limitations

* The current IR's flattened offsets may make a valid graph matmul
  unrecognizable.  This is expected; fallback correctness is the initial
  contract, not a reason to weaken dot proofs.
* Triton scalar integer and floating edge behavior may differ from C/NumPy in
  corner cases.  Explicit helpers, safe operands, status buffers, and
  differential tests are required; unverified native shortcuts are not.
* CUDA error-buffer readback and per-error-capable-launch synchronization can
  reduce throughput.  It is the minimal semantic-parity mechanism.  A later
  proven no-error mode may reduce checks, but must remain visible in resource
  metadata.
* Stable input staging makes generic graph replay safe but adds copies.  A
  future deliberate API could accept caller-owned stable inputs, but the
  first implementation must not infer pointer stability.
* Triton/PyTorch exact APIs can evolve.  Pin and record the tested dependency
  range, keep kernels in real Python files, and isolate only the small
  compatibility checks needed for the installed API.  Do not build a broad
  version abstraction.
* GPT-2 currently has CPU-only guards in `GPT2Runner`, model construction,
  loader, and layers.  Removing only the runner guard would produce a partial
  and misleading integration; Stage 6 must change the complete binding path
  or explicitly defer GPU GPT-2 support.
