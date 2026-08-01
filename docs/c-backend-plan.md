# C backend: current design

This document describes the implementation that exists today.  It is a
current design reference, not a staged implementation plan.

## Scope and execution path

The C backend is a Linux-only host-CPU backend.  It consumes the existing
scheduled and linearized kernel IR; it does not add a C graph builder or a C
form of the common IR.

```text
Tensor graph
  -> Schedule / CSchedulePolicy
  -> LinearKernelIR
  -> deterministic C source
  -> clang shared object
  -> CKernelResource
  -> validated ExecutionPlan / Executable
  -> CExecutionRuntime.launch
```

`CBackend` targets `cpu`, uses `CSchedulePolicy`, and compiles one opaque
`CKernelResource` per linear kernel.  The common execution plan remains the
source of truth for ordered `KernelCall`, `BufferCopy`, and `Synchronize`
steps.  Backend state, compiler handles, and native resources stay outside
that plan.  C compilation is not parallelized (`supports_parallel_compile` is
false).

The deployment requirements are modern Clang with fixed C23 support and libm.
An OpenMP runtime is required when a generated kernel is proven parallel. These
are backend requirements, not optional capabilities detected by executable
probes. `probe_clang` performs identity-only discovery; compiler identity
consists of the resolved path, version line, and target.

## Public API and options

The canonical `backends.c` exports are:

`C_ABI_VERSION`, `CBackend`, `CBackendError`, `CBufferMetadata`,
`CCapabilityError`, `CCompilationError`, `CKernelResource`, `COptions`,
`CRenderedKernel`, `CResourceError`, `CToolchainError`, `ClangProbe`,
`CSchedulePolicy`, `CHostArena`, `CHostBuffer`, `CExecutionRuntime`,
`CReplayResource`, `REPLAY_ABI_VERSION`, `build_clang_argv`,
`compile_c_kernel`, `discover_clang`, and `probe_clang`.

`CBackend` selects the CPU backend and owns immutable `COptions`; the runtime
provides synchronous host allocation, views, copies, synchronization, and
ctypes dispatch. `CKernelResource` and `CReplayResource` are opaque native
resource types.

`COptions` currently contains:

```text
clang_path: str | None = None
target: str | None = None
fast_math: bool = True
optimization: str = "O3"
optimization_flags: tuple[str, ...] = ()
diagnostic_flags: tuple[str, ...] = ()
timeout: float = 30.0
replay: "auto" | "off" | "required" = "auto"
```

There are no `parallel`, `standard`, or `profile` options.  The language
standard is always C23.  The default compiler flags include `-fwrapv`,
`-fPIC`, `-shared`, the selected optimization level, and `-lm`.  `fast_math`
is a boolean and defaults to true; false adds `-fno-fast-math` and
`-ffp-contract=off` instead.  `-fopenmp` is added only when the generated
kernel contains the proven parallel loop.

## Rendering and generated C

`render_c_kernel` is deterministic and independent of the compiler.  It
validates the `LinearKernelIR`, checks producer memory proofs and scalar
capabilities, renders instructions in IR order, and returns immutable source
and ordered canonical typed buffer metadata.  The compiler accepts only the
current renderer fields (`source`, `symbol`, `abi_version`, input/output
metadata, and `parallelized`) and exact metadata types.  Re-rendering the same
IR produces the same source, symbol, and source identity.

The generated kernel has the fixed pointer-array ABI:

```c
int32_t kernel_<stable_digest>(void *const buffers[]);
```

Input pointers precede output pointers in the exact IR tuple order.  A zero
status means success; stable nonzero statuses represent assertion, divide by
zero, checked-cast, or bounds failures.  There are no hidden shape, stride,
grid, thread, or scalar arguments.

The runtime boundary is typed and canonical: buffers provide shape, dtype,
device, and exact `nbytes` metadata, with a single-segment C-contiguous export.
Generic foreign buffers must expose those current fields directly; compatibility
field spellings are not accepted.  Memory alias safety remains enforced,
including physical-span checks for proven parallel kernels.

Generated names are deliberately neutral: kernel symbols look like
`kernel_<digest>`, and locals and buffer names use forms such as `v_17`,
`in_0`, and `out_100`.  Generated C contains no `smol_` or `SMOL_` names and
does not emit generated static assertions.  The replay symbol namespace is
also neutral (`replay_<digest>`).  The Python ABI/version constants and
private temporary-directory prefixes are not generated C symbols.

Storage and computation are kept explicit.  Supported scalar storage types
include bool, native-endian signed and unsigned integers of widths 8/16/32/64,
float32, float64, and float16.  Float16 is stored directly as `_Float16`;
there is no byte-storage or memcpy fallback.  Float16 arithmetic is widened
where the lowering requires it, and float16 reductions accumulate in the
declared float32 accumulator type.  bfloat16 is not a supported C dtype.

The renderer has explicit, exhaustive dispatch decisions for linear ops,
ALU ops, and comparisons.  It supports scalar loops, constants, casts,
comparisons, lazy scalar selects, loads/stores, assertions, serial SUM/MAX
reductions, and first-tie arg reductions.  `PROGRAM_ID`, `IOTA`,
lane-shaped `BROADCAST`, and lane-axis reductions are rejected with named
capability errors rather than silently removed.  Memory accesses require the
producer bounds proof and preserve `ERROR`, `CLAMP`, and `IGNORE` behavior.

Remaining semantic helpers are intentional.  C has undefined or unsuitable
behavior around some arithmetic and conversions, while the project requires
defined integer behavior and exact edge semantics.  Helpers cover C-UB-safe
integer operations, floor division and modulo, checked floating-to-integer
casts, and floating NaN, signed-zero, and tie behavior.  They are emitted on
demand: a helper is included only if the rendered kernel uses it.  Simple
kernels therefore do not acquire a large generic helper preamble.

The source uses `-fwrapv` for the signed-integer model, but that does not make
C's native division, remainder, casts, comparisons, or floating selection
semantics identical to the project semantics.  The renderer consequently
keeps those cases explicit.  Math operations use the host libm functions;
their availability is a deployment requirement, not a per-machine probe.

## OpenMP and optimization

OpenMP is linked only for a generated kernel whose schedule and linear IR prove
the narrow independent parallel-candidate form.  Such a kernel also contains
`#pragma omp parallel for`.  The current scheduler marks a direct
one-dimensional output loop with one direct store and no reductions, selects,
casts, division/modulo, predicates, or bounds checks.  The renderer checks the
associated memory proofs before accepting the candidate.

Unsafe or unsupported shapes remain serial and contain no OpenMP pragma.
Two-dimensional cases, reductions, uncertain accesses, aliases, assertions,
and other non-candidates are not force-parallelized.  Parallel resources
retain runtime alias checks: overlapping parallel input/output or output
spans are rejected.  The OpenMP host runtime is used only for this generated
host loop; there is no offload ABI or device execution.  Replay source is
compiled without OpenMP and is never linked with `-fopenmp`.

## Compilation, identity, and cleanup

Compilation invokes Clang with an argument vector and `shell=False` in a
private temporary directory.  The normal artifact is `kernel.so`; replay's
artifact is `replay.so`.  A resource owns its loaded library and temporary
directory, and cleanup is idempotent on success, failed compilation, failed
preparation, and `Executable.clear`.

Source, ordered buffer metadata, ABI, floating optimization setting,
parallelized state, selected options, and compiler identity contribute to normal
artifact identity.  Replay has a separate identity based on its plan/manifests,
borrowed kernel artifact identities, ABI, configuration, and compiler
identity.  Identities do not use pointer addresses or object representations.
There is no global provenance registry and no artifact cache or persistent
compilation state.

Resource validation checks the exact resource type, CPU device, ABI, callable
ctypes signature, ordered metadata, compiler/configuration identity, and
parallelized-source agreement.  The backend also verifies that compiled
program manifests match the resource's ordered input and output IDs.

## Host runtime and ABI validation

`CExecutionRuntime` is synchronous and owns host arenas.  It provides a
permanent zero-arena/sentinel path for zero-byte plans and aligned views for
nonzero placements.  It does not own caller input or constant storage.

Before a native call, bindings are checked for:

* exact shape, native-endian dtype, byte size, CPU device, and permitted host
  memory space;
* a single-segment C-contiguous zero-copy buffer export;
* required writability for outputs and natural dtype alignment; and
* a live runtime-owned arena for internal buffers.

Nonconforming buffers are rejected rather than silently copied.  Exporters
and views are kept alive through the synchronous ctypes call.  The runtime
constructs the ordered `void *` array, invokes the status-returning function,
and translates a nonzero status or ctypes failure to `LaunchError`.  Normal
execution resolves plan references for each step, so copies and synchronization
retain their existing ordered semantics.

Physical span checks reject the aliasing that would make a proven parallel
kernel unsafe, while making no claim to prove arbitrary foreign-buffer
non-aliasing.  Serial kernels do not acquire a `restrict` assumption.

## Replay

Replay is an optional optimization of an already validated execution plan;
the plan remains the only execution description.  C replay is built during
`prepare` from a plan whose steps are all `KernelCall`, validated kernel
resources, manifests, and the selected memory plan.  Plans containing
`BufferCopy` or `Synchronize` are explicitly ineligible and use ordinary
per-kernel execution.  `auto` records the reason and falls back, `off` skips
construction, and `required` raises if construction cannot complete.

The replay source is a small C dispatcher compiled to `replay.so`.  It has a
single native entry call with input pointer array, prepared constant pointer
array, arena base, and a table of validated kernel function pointers.  Static
source bindings map each plan reference to an input, constant, or arena offset;
the dispatcher invokes kernels in plan order and returns the first nonzero
status.  It does not pass Python objects, dynamic shapes, callbacks, or
physical addresses through replay identity metadata.  Per-invocation arrays
are local, and `Executable` serializes replay calls.

Each normal `Executable.run`, including repeated non-profiled benchmark calls,
uses this one native replay dispatch when replay is enabled.  The separate
`run_profiled_repeated` benchmark path deliberately bypasses replay so its
measurements remain per-kernel.  `Executable.clear` releases replay before
the independently owned kernel resources and arena.  Replay resources borrow
kernel function pointers but do not own or clear those kernel resources.

## Profiling

Profiling is Python-side execution observation.  `Executable.run_profiled`
uses `time.perf_counter_ns`, deliberately bypasses replay, and launches the
ordinary per-kernel path so `ProfileResult` can report total time, dispatch
time, per-step/program kernel timings, launch count, completion, and first
error fields.  `run_profiled_repeated` supports warmup and repeated steady
runs.

The C backend has no native profiling artifacts, timing ABI, instrumented
entry point, or native timing buffer.  Profiling therefore cannot describe
individual internal replay calls; it always takes the normal path.

## Validation and verification

The retained tests cover the current contracts rather than future capability
stages:

* renderer byte stability, neutral names, metadata ordering, scalar
  capability rejection, memory proofs, lazy-select safety, statuses, dtype
  lowering, integer wrapping/floor arithmetic, casts, NaN/signed-zero
  behavior, comparisons, reductions, and on-demand helpers;
* compiler identity-only discovery, fixed C23 flags, `-fwrapv`, conditional
  OpenMP plus libm flags, fast-math configuration, ctypes ABI, `.so` loading,
  diagnostics, and idempotent artifact cleanup;
* automatic OpenMP selection, serial fallback, thread-count result parity,
  and parallel alias rejection;
* host arena/sentinel behavior, alignment, C-contiguous buffer compatibility,
  metadata and device rejection, pointer lifetime, copy behavior, alias
  safety, status translation, rollback, and cleanup; and
* replay eligibility, exact input/constant/arena binding, function-table
  order, one-dispatch execution, first-error propagation, fallback reasons,
  repeated runs, profiling bypass, and independent cleanup.

The principal implementation modules are `src/backends/c/backend.py`,
`compiler.py`, `render.py`, `runtime.py`, and `replay.py`; common execution
profiling and replay contracts live under `src/execution`.  No common plan
fields, provenance registry, native profiling ABI, optional-capability probe,
or generated C naming convention beyond the fixed contracts above is required.
