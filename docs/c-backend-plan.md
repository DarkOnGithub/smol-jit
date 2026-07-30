# Scalar C Backend Implementation Plan

## Status and decision

The repository has `CSchedulePolicy`, but no C renderer, Clang compiler
adapter, shared-library resource, or C launch implementation. This document
plans those additions; it does not claim that a C backend currently works.

Implement one conservative host-CPU backend which consumes the existing,
validated `LinearKernelIR` directly:

```text
Tensor graph -> Schedule -> CSchedulePolicy -> ScheduledKernelIR
             -> LinearKernelIR -> C renderer -> clang shared object
             -> opaque kernel resources -> validated ExecutionPlan
             -> optional C replay resource -> ExecutionRuntime.launch (once)
             -> per-KernelCall launch fallback (when replay is unavailable)
```

Generated C is scalar and canonical. It uses counted loops so Clang/LLVM can
autovectorize suitable inner loops; it does not add C vector types. The
conceptual `with lang.function(...): lang.for(...)` snippet is not a repository
API and must not result in a new builder. Source generation consumes only
`LinearKernelIR`.

The initial target is a CPU shared library. OpenMP, when selected and proven
legal, is host threading only. There is no GPU offload, dynamic shape support,
autotuning, implicit fast math, or parallel reduction in this plan.

Every current `LinearOp`, `ALUOp`, and `CompareOp` must have a tested lowering
or an explicit capability rejection. In particular, `PROGRAM_ID`, `IOTA`,
lane-shaped `BROADCAST`, and lane-axis reductions may be rejected by the first
scalar backend, but never silently omitted.

## Exact scope and placement

In scope are a concrete `CBackend`, deterministic C source generation,
Clang capability probes and compilation, cache/shared-library lifecycle, an
opaque resource, optional CPU launch glue, and exhaustive correctness tests.
Do not change the common execution plan to contain C handles or launch fields.

Planned files:

```text
src/backends/backend.py       # only backend-neutral ABC/hooks
src/execution/replay.py       # optional replay-resource contract, if split out
src/backends/c/
  __init__.py                 # export CBackend
  schedule.py                 # existing CSchedulePolicy
  backend.py                  # CBackend, options, resource boundary
  render.py                   # LinearKernelIR -> C source
  compiler.py                 # probes, clang argv, cache, loading
  replay.py                   # CReplay/CReplayResource generation and loading
  runtime.py                  # only if a C physical-buffer launcher is needed

tests/test_backends_backend.py
tests/test_backends_c_render.py
tests/test_backends_c_compiler.py
tests/test_backends_c_replay.py
tests/test_backends_c_runtime.py # only if c/runtime.py is added
tests/test_backends_c_exhaustive.py
tests/test_execution_replay.py   # only if the common contract is split out
```

`render.py` is deliberately usable without Clang: it is a pure deterministic
`LinearKernelIR -> source` lowering pass. That makes source unit-testable and
inspectable without a toolchain, lets it report C capability errors before
starting a subprocess, and provides the canonical source/metadata identity
needed to form a pre-compilation cache key. This is a separation-of-concerns
decision, not a promise that execution works without Clang and not a required
public source-rendering API. `compiler.py` owns executable discovery, flags,
temporary paths, subprocesses, shared-library loading, and cache keys. A
C-specific `runtime.py` is justified only when the existing
`ExecutionRuntime.launch(resource, args)` needs host-pointer conversion; do
not add a C abstraction to common execution merely for symmetry.

The integration remains the existing one:

```python
scheduled = schedule_kernel(range_kernel, backend.schedule_policy)
linear = linearize(scheduled)
resource = backend.compile(linear)
```

`compile_kernels` continues to assign common program IDs and manifests. C
state remains inside its opaque resource.

Graph-level sources, arithmetic/transcendentals, comparisons, casts, and
selects reach this backend through their existing fusion and linearization
rules. Movement and indexing operations are not a second C operation family:
reshape/permute/broadcasted coordinates, concat, and gathers become flat
offset expressions, masks, and `LOAD`/`STORE` instructions. The C backend must
test those generated address expressions through the existing IR rather than
adding graph-level cases to its renderer.

## Common `Backend` abstraction

`src/backends/backend.py:43-99` currently owns constructor validation,
capabilities, `schedule_policy`, `supports_parallel_compile`, a raising
`compile`, device validation, and no-op `clear`. Refine it without importing
Clang, C syntax, OpenMP, NumPy dtype lowering, or shared-library modules.

Common ownership is limited to backend identity/device, immutable capabilities,
schedule-policy validation, the generic
`compile(LinearKernelIR) -> object` seam, the resource/device invariant, and
neutral validation/release delegation. It must not own compiler flags, source,
symbols, paths, `ctypes`, pointer ABI, C dtype tables, or OpenMP state.

Use the following shape (the hook names may be adjusted, but the boundary is
mandatory):

```python
class Backend(ABC):
    @abstractmethod
    def compile(self, kernel: LinearKernelIR) -> object: ...

    def validate_resource(self, resource: object, device: DeviceLike) -> None:
        if device != self.device:
            raise ValueError("resource device does not agree with backend device")
        self._validate_resource(resource, device)

    def _validate_resource(self, resource: object, device: DeviceLike) -> None:
        pass

    def clear(self, resource: object) -> None:
        self._clear_resource(resource)

    def _clear_resource(self, resource: object) -> None:
        pass
```

`CBackend` implements `compile`, `_validate_resource`, and `_clear_resource`,
and optionally overrides the non-abstract `build_replay` hook.
The common device check remains reusable by future Triton or other backends.
`compile` validates the IR before dispatching to C rendering; capability
errors name the opcode, instruction, dtype, shape, or semantic mode.

Making `compile` abstract changes the currently accidental ability to
instantiate `Backend("cpu", "cpu")`. Migrate the direct construction in
`tests/test_schedule_scheduler.py:70-77` to a small capability-only test
subclass (or neutral capability record) with an intentionally failing compile
hook. Existing execution fakes are duck-typed and need not inherit `Backend`;
subclasses must implement the new seam. Preserve constructor argument order,
properties, device values, `supports_parallel_compile`, and the callable
`validate_resource(resource, device)` API.

## Optional replay contract

Replay is an optimization of the already-built execution plan, not another
task graph. `ExecutionPlan.steps` remains the sole immutable ordered
description of `KernelCall | BufferCopy | Synchronize`; no `ReplayPlan` or
second dependency representation is added. The only common abstraction needed
is an optional replay builder plus its opaque resource:

```python
class ReplayResource(ABC):
    """Opaque native resource for replaying one validated ExecutionPlan."""

    @abstractmethod
    def validate_replay(self) -> None:
        """Validate the resource's fixed replay ABI and native bindings."""


class Replay(ABC):
    @abstractmethod
    def build(
        self,
        plan: ExecutionPlan,
        compiled: tuple[CompiledProgram, ...],
    ) -> ReplayResource:
        """JIT-compile one validated ordered plan into a replay resource."""


class Backend(ABC):
    replay: Replay | None = None

    def build_replay(
        self,
        plan: ExecutionPlan,
        compiled: tuple[CompiledProgram, ...],
    ) -> ReplayResource | None:
        """Return a native replay resource, or None for ordinary execution."""
        if self.replay is None:
            return None
        return self.replay.build(plan, compiled)
```

`Replay` is the reusable JIT-builder abstraction; `ReplayResource` is its
backend-neutral validation/lifecycle boundary. Common code does not inspect
steps or native fields. `Backend.build_replay` is deliberately non-abstract and
delegates only when the backend installs a replay builder, so existing fake and
future backends are not forced to implement replay. `Backend.validate_resource`
and `Backend.clear` apply to a returned replay resource using the same device
and ownership hooks as a kernel resource. Keep these small contracts in
`src/execution/replay.py` if that avoids coupling the generic backend module to
execution records; do not create a generic replay task graph. Runtime imports
must not create a backend/execution cycle.

The C implementation names are `CReplay(Replay)` (the deterministic
source/compiler adapter) and `CReplayResource` (the loaded native resource).
`CReplay.build` accepts
the validated `ExecutionPlan` and compiled-program manifests/resources and
either returns a `CReplayResource` or reports an explicit unsupported-plan
reason. Stage 1 supports only plans whose steps are all `KernelCall`. A plan
containing `BufferCopy` or `Synchronize` returns `None` with a diagnostic and
uses the existing Python executor; it does not silently drop or reorder those
steps. Native copy/barrier support can be added later without changing
`ExecutionPlan`.

Replay is built after `build_execution_plan`/resource validation has accepted
the plan and compiled bundles, during `prepare` before ownership is transferred
to `Executable`. It consumes only the immutable plan, its manifests, validated
kernel resource identities/function pointers, C ABI/profile/compiler identity,
and the static memory-plan binding facts needed to map refs. It owns the
replay shared-library handle, native function table, and replay cache
reference. It does not own kernel resources, the arena, input bindings,
prepared constants, or Python step objects.

Preparation must retain an optional replay resource on `Executable`. If replay
construction, loading, or validation fails with an ordinary capability error,
preparation records the reason and falls back to per-kernel execution. The
C-only options record should make this policy explicit: `replay="auto"` (the
default) falls back on replay capability/compile failure, `replay="off"` never
builds replay, and `replay="required"` reports the replay failure instead of
falling back. If preparation later fails, clear the replay resource and any
acquired kernel resources/arena exactly once. On `Executable.clear`, release
replay handles and then the independently owned kernel resources; persistent
cache files are never deleted by clear.

When replay is present, `Executable.run` makes one call through the existing
`ExecutionRuntime.launch` with the replay resource and one native binding
tuple. It does not call `launch` once per `KernelCall`. The per-kernel path
remains a correctness fallback and test oracle, and must produce identical
values, statuses, and first-error behavior.

### Initial C replay ABI

The smallest initial implementation uses a validated native function table,
not dynamic linker dependencies between separate kernel shared objects. Every
per-kernel C resource already exposes a validated function pointer with the
same status-returning kernel ABI. `CReplay` emits a deterministic `.c` source
file containing one exported entry point and a private function-pointer type;
the loaded `CReplayResource` supplies the table of validated kernel pointers.
The replay source does not link against or recompile kernel source. C is the
default and only required implementation; a later C++ emitter would be an
optional compiler detail, not a C++ requirement for replay.

The native entry point is conceptually:

```c
typedef int32_t (*smol_kernel_fn)(void *const buffers[]);

int32_t smol_c_replay_<stable_name>(
    void *const input_ptrs[],
    void *const constant_ptrs[],
    unsigned char *arena_base,
    smol_kernel_fn const kernel_table[]);
```

The C runtime adapter receives one binding tuple in this exact order:

```text
runtime input physical buffers, in plan.inputs order
prepared constant physical buffers, in plan.constants order
one arena-base view/sentinel
```

The `CReplayResource` callable binds its native function table internally; the
adapter supplies that table without putting it in the per-run binding tuple.
It does not pass Python objects per step. The replay source has static maps
derived from `ExecutionPlan` and each manifest. For each `KernelCall` in
`plan.steps`, in exact tuple order, it constructs a local pointer array whose
entries are:

- an input pointer selected by the manifest's logical buffer ID;
- a prepared constant pointer selected by its logical buffer ID; or
- `arena_base + static BufferPlacement.offset` for an owned
  `ArenaBufferRef`.

It invokes `kernel_table[program_id]` and immediately returns the first
nonzero status. A zero-size arena uses the runtime's validated zero-arena
sentinel and offset zero; it is never dereferenced for a nonzero access.
Preparation performs the same input/constant/output order, alias/offset,
one-device CPU, dtype/shape/size, and zero-size validation as ordinary
execution. The replay ABI has no dynamic shapes, Python references, per-step
callbacks, or hidden output ordering.

After the arena and prepared constants exist, `prepare` obtains one arena-base
view (or the validated zero-arena sentinel) and stores it with the optional
replay state. Each run validates its input bindings as usual, then constructs
`input_ptrs + prepared_constant_ptrs + (arena_base,)` and passes that one tuple
to `ExecutionRuntime.launch`. Requested outputs are still returned through
`plan.outputs` in their existing order; the replay binding does not expose a
second output list. The arena-base view is not reallocated between runs.

The replay function table is immutable after resource construction and is
safe for concurrent calls only if the kernel resources and generated kernels
are reentrant. The initial C resource must declare its thread-safety policy;
if it cannot prove concurrent/repeated calls are safe, `Executable` serializes
replay as it does the existing ordered executor. No mutable per-run state may
be stored in `CReplayResource`; all pointer arrays are invocation-local.

`BufferCopy` and `Synchronize` are unsupported in Stage 1 replay and cause
explicit replay fallback. The ordinary executor faithfully performs copies,
barriers, and their existing validation. A later native implementation may
add checked `memmove` for copies and CPU synchronous no-op/barrier semantics,
but it must preserve step order and first-error behavior before enabling those
variants.

Replay cache identity is independent and acyclic. The key includes the ordered
plan/manifests and logical buffer-binding metadata (never physical pointer
addresses), per-kernel artifact IDs, replay ABI/schema, profile, target, and
compiler identity. A kernel artifact ID is assigned by
the per-kernel compiler from its own canonical source and flags; replay uses
that ID rather than hashing a generated symbol back into its own source. The
replay symbol is derived from the completed metadata key, not used to create
that key. Cached replay artifacts are cache-owned; `clear` releases loaded
handles/references but does not delete persistent cache entries.

## C options, resource, and ABI

`CBackend` targets `device == "cpu"` and uses `CSchedulePolicy()`. Keep
`supports_parallel_compile=False` until concurrent Clang/cache tests pass;
then it may be `True`, since only independent compiler processes are
parallelized. This flag does not enable generated OpenMP.

The C-only options record contains Clang path/discovery, target, language
standard, strict/relaxed profile, OpenMP selection, optimization/diagnostic
flags, cache directory, timeout, and replay mode (`auto`, `off`, or
`required`). Unknown flags are rejected by default;
users cannot silently disable strict semantics or inject arbitrary linker
behavior.

Use a pointer-array ABI so no fp16/bf16 scalar crosses a dynamic-library
boundary:

```c
/* inputs first, then outputs, in the exact LinearKernelIR tuple order */
int32_t smol_c_kernel_<stable_name>(void *const buffers[]);
```

`buffers[0:len(input_buffer_ids)]` are inputs and the remaining entries are
outputs. There are no hidden shape, stride, program-grid, thread, or scalar
arguments. The return value is zero for success and a stable nonzero code for
`ASSERT`/`BoundsPolicy.ERROR`; the C runtime adapter translates that to a
launch error. Preparation/runtime validation rejects null/wrong-device,
dtype, shape, byte-size, and memory-space bindings before invocation.

The resource contains only C state: loaded library, validated symbol/callable,
ABI version, ordered buffer metadata, compiler/target/profile identity, and an
owned cache or temporary path. It does not retain graph objects or the
`LinearKernelIR`.

Use a symbol such as `smol_c_kernel_<first_16_hex_sha256>`. Compute the digest
from a canonical pre-symbol rendering payload plus ABI/profile identity, then
insert the resulting symbol into the final source; never hash source that
already contains the derived symbol. The name must not depend on the global
kernel index or a Python object address. Each deterministic source unit contains
a schema/ABI comment, fixed includes, target-checked typedefs/static assertions,
`static inline` numeric helpers, and one exported function. Pointer declarations
are derived from validated load/store uses. A buffer must have one consistent
element dtype. Shapes and strides are static: linearization already emitted flat
offset expressions; the C renderer does not rediscover graph shapes. `CONST`
values are embedded as exactly representable typed literals. Do not add
`restrict` or alignment claims unless a C-only alias proof exists and runtime
enforces it.

## Structured lowering

The renderer validates first, builds a result-ID/type table, checks scalar
capability, and walks instruction order with a stack of lexical loops. Each SSA
result gets a deterministic local such as `v_17`, declared in its narrowest
valid scope and assigned once. It must not move loads, assertions, or
potentially trapping operations across loop boundaries. Reduction state is
named C locals, not invented phi nodes.

`LOOP_BEGIN` emits a half-open canonical counted loop and `LOOP_END` closes its
matching scope. Positive unit steps are the initial schedule; reverse/non-unit
loops require direction-safe conditions and overflow checks. Empty loops
preserve identities. Induction arithmetic must not rely on signed-overflow UB.

Expression rules are:

- `CONST`: exact typed literal; `CAST`: explicit source/destination helper;
- `COMPARE`: exact `EQ`, `LT`, `LE`, `GT`, or `GE`; NaN makes all false;
- scalar `SELECT`: ordered condition/true/false operands and C conditional
  evaluation; lane values reject before rendering;
- `LOAD`/`STORE`: typed flat pointer indexing, `ERROR` assertion, `CLAMP`
  clamping, and `IGNORE` mask plus defined `other`;
- `ASSERT`: stable return code, never process-aborting C `assert`.

Linearization already propagates active predicates into branch loads/asserts.
The renderer must preserve lazy-select behavior: an inactive branch cannot
perform an out-of-range access or assertion. It may use conditional
expressions/blocks for the final choice, but must not turn an inactive
operation into an unconditional memory access. No separate source builder or
branch IR may be invented.

ALU dispatch is registry-driven through `ALU_RULES`:

- `ADD`, `SUB`, `MUL`: same-dtype arithmetic and defined integer wrapping;
- `DIV`: project floor division, not C truncation, with explicit zero and
  `MIN_INT/-1` behavior;
- `MOD`: project floor remainder, not blindly C `%`/`fmod`;
- `NEG`: signed-zero-preserving floating negation and modular integer negation;
- `MAXIMUM`/`MINIMUM`: NaN propagation and second-operand-wins equality,
  including signed zero; boolean forms are explicit conjunction/disjunction;
- `EXP`, `LOG`, `RSQRT`, `SIN`, `COS`: checked `libm`/approved helpers;
  `RSQRT` means `1 / sqrt(x)` and domain behavior follows the selected policy.

Wrapping uses corresponding unsigned arithmetic and bit-preserving conversion
so generated C never evaluates signed-overflowing expressions. Floor helpers
handle negative operands and `MIN_INT/-1`. Unsupported semantic modes are
rejected, never weakened.

Serial reductions map `REDUCE_INIT/UPDATE/FINAL` to an identity-initialized C
local, exact loop-order updates, and post-loop finalization. `SUM`/`MAX` use
the declared `reduction_accumulator_dtype`, including float16-to-float32
promotion. Arg reductions hold `(best_value, best_index)` and update only on
strictly greater candidates, preserving equal candidates and implementing
`TieBreak.FIRST`; flattened indices come from IR operands. Empty loops return
the declared identities.

## Exhaustive operation matrix

| `LinearOp` | Initial C result | Contract |
| --- | --- | --- |
| `LOOP_BEGIN` | support | scalar canonical loop, half-open bounds |
| `LOOP_END` | support | matching scope/lifetime closure |
| `PROGRAM_ID` | explicit reject | scalar ABI has no program-grid argument |
| `IOTA` | explicit reject | lane-shaped result has no scalar representation |
| `CONST` | support | exact typed literal |
| `BROADCAST` | explicit reject | scalar backend has no lane value |
| `ALU` | support for scalar | every `ALUOp` below; lane values reject |
| `CAST` | support for scalar | explicit conversion |
| `COMPARE` | support for scalar | all five compare forms |
| `SELECT` | support for scalar | lazy/ordered scalar choice |
| `LOAD` | support for scalar | all masks and bounds policies |
| `STORE` | support for scalar | all masks and bounds policies |
| `ASSERT` | support | returned status, not abort |
| `REDUCE_INIT` | support | `SUM` and `MAX` identity/state |
| `REDUCE_UPDATE` | support | exact serial update |
| `REDUCE_FINAL` | support | after declared axes close |
| `ARG_REDUCE_INIT` | support | MAX, first-tie pair state |
| `ARG_REDUCE_UPDATE` | support | strict-greater update |
| `ARG_REDUCE_FINAL` | support | index identity/result |
| `REDUCE_AXIS` | explicit lane reject | name axis/shape; never silently erase |
| `ARG_REDUCE_AXIS` | explicit lane reject | name axis/shape and tie rule |

The exhaustive tests must assert that matrix keys equal `set(LinearOp)`, C
ALU dispatch keys equal `set(ALUOp)`/`ALU_RULES`, and compare dispatch keys
equal `set(CompareOp)`. Every matrix row must have either an execution test or
an exact expected capability-error test. A scalar-shaped axis form, if
accepted by validation, needs a real scalar lowering; otherwise it gets the
same explicit capability check rather than an accidental fall-through.

| `ALUOp` | Arity | Accepted scalar kinds | Implementation |
| --- | ---: | --- | --- |
| `ADD`, `SUB`, `MUL` | 2 | integer/floating, same dtype | wrap helper or strict arithmetic |
| `DIV`, `MOD` | 2 | integer/floating, same dtype | floor helpers / strict floating path |
| `NEG` | 1 | integer/floating | wrap or strict signed-zero path |
| `EXP`, `LOG`, `RSQRT`, `SIN`, `COS` | 1 | floating only | probed math helper |
| `MAXIMUM`, `MINIMUM` | 2 | bool/integer/floating | ordered NaN/equality helper |

`CompareOp.EQ`, `LT`, `LE`, `GT`, and `GE` are all binary, same-dtype,
same-shape scalar comparisons with boolean results. They must remain explicit
dispatch entries, not host truthiness shortcuts.

## Dtypes and Clang type facts

Keep storage dtype, compute dtype, reduction accumulator dtype, and ABI dtype
distinct. Initial mapping:

| NumPy dtype | Storage/ABI | Compute | Status |
| --- | --- | --- | --- |
| `bool` | one byte `uint8_t` | normalized `_Bool`/integer | support |
| `int8/16/32/64` | exact `intN_t` | safe widened helpers as needed | support |
| `uint8/16/32/64` | exact `uintN_t` | safe unsigned helpers | support |
| `float16` | fixed 16-bit storage | `_Float16` when probed, else f32 conversion | probe required |
| `bfloat16` | not currently representable | none yet | requires common dtype support first |
| `float32/64` | 32/64-bit storage | `float`/`double` | support with profile checks |
| other dtype | none | none | reject before rendering |

`_Float16` is the appropriate C/Clang arithmetic type and works on supported
Clang targets; do not use `__fp16`. C23 incorporates interchange floating
types, but C23 and target portability vary, so accepting `-std=c23` is not a
capability proof. There is no standard C23 bfloat16 type. Clang `__bf16` is a
non-standard extension and arithmetic is generally widened/emulated through
float depending on target.

The current project uses `np.dtype` throughout, and its accepted kind set does
not by itself provide a bfloat16 dtype. Before the C backend can receive bf16
IR, a separate backend-neutral dtype change must define bf16 normalization,
promotion, literals, accumulator policy, byte layout, and validation. Once that
exists, the C backend should keep its memory ABI as fixed 16-bit bf16 storage
and use explicit float32 conversions, optionally replacing compute conversions
with `__bf16` only when an exact-target probe proves the extension path. Do not
encode bf16 as an ordinary `uint16` IR dtype, because that loses numeric
semantics.

Compile/run probes must test `_Float16`, `__bf16`, `sizeof`, alignment,
conversion, NaN/infinity behavior, `libm`, and OpenMP for the exact target.
Consider and test `-ffloat16-excess-precision=...` and
`-fbfloat16-excess-precision=...` when accepted; never assume those options
exist on every Clang. Unsupported or unproven behavior is a capability error.
No fp16/bf16 scalar is passed through the dynamic-library ABI.

Float16 reductions use `reduction_accumulator_dtype` and therefore accumulate
in float32. bf16 follows the declared accumulator policy. Casts back to
storage round at the explicit boundary. Strict transcendental behavior needs
a tested library/helper contract; otherwise strict compilation rejects the
kernel rather than claiming that native `libm` is universally 1-ULP.

## OpenMP and autovectorization

OpenMP is optional CPU threading. A legality pass may put
`#pragma omp parallel for` on an outer counted loop only when each iteration
has disjoint output regions, reads are safe, aliases are ruled out, reductions
are private and finalized within the iteration, and there are no cross-
iteration assertions, side effects, overflow-dependent dependencies, or
unknown overlaps. The first implementation should remain serial for
`BoundsPolicy.ERROR`, explicit `ASSERT`, uncertain aliases, and shared
reductions. It may parallelize a pure outer output loop containing a private
inner serial reduction. Never parallelize the reduction axis.

OpenMP uses a probed `-fopenmp` profile and host runtime only; no `target`,
`teams`, device mapping, or offload clauses. Unsafe cases must contain no
pragma. Serial and OpenMP results are compared in tests.

Generated code favors canonical loops, contiguous innermost access, affine
pointer arithmetic, invariant hoisting, and no temporary arrays. Use `-O2` or
`-O3` without requiring a particular SIMD width. Optional
`-Rpass=loop-vectorize`/`-Rpass=slp-vectorize` diagnostics belong in tests or
benchmarks, not correctness requirements. Strict mode must prevent implicit
contraction/reassociation and fast math; a later explicit `INFERENCE_FAST`
profile may use tested relaxed flags only when the IR selects it.

## Compilation, cache, runtime, and lifecycle

`compiler.py` must locate Clang, probe capabilities, render source, and invoke
Clang with an argv list (`shell=False`), `-fPIC`, `-shared`, selected standard,
optimization, math/OpenMP link options, and a timeout. Capture stdout/stderr
and expose diagnostics with kernel/program index, instruction/opcode, profile,
and compiler identity.

The cache key includes the canonical pre-symbol payload, schema/ABI version,
Clang version, target, standard, flags, dtype probe results, and profile. Compile
in a private unique directory, publish only after successful
load/symbol/ABI validation, and use atomic rename/locking for concurrent
writers. Failed/partial entries are not cache hits. A persistent cache artifact
is cache-owned and is not deleted by `clear`; a non-cached temporary artifact is
resource-owned and is removed exactly once. In both cases `clear` releases the
resource's callable/library state exactly once. Platform-specific unload
behavior must be documented and tested. A `CReplayResource` owns only its
replay library and native function table; its kernel function pointers are
borrowed from validated compiled-program resources and are cleared by their
own owners.

`Backend.validate_resource` checks CPU device, exact resource type, ABI version,
callable symbol, and ordered buffer metadata. `ExecutionRuntime.launch` gets
only the opaque resource and physical buffers. If necessary, C runtime glue
checks host addresses, creates the ordered `void *` array, invokes the symbol,
and translates its status. Common allocation, arena offsets, constants,
metadata validation, repeated runs, and `Executable.clear` remain unchanged.

Security and diagnostics requirements are strict: private temporary dirs,
bounded source/output/compile time, no shell interpolation, sanitized numeric
identifiers, validated literals/ranges, restricted compiler flags, and cleanup
on success/failure/rollback. Never place addresses, arbitrary user strings,
or object reprs in source or cache keys.

## Stages and exit evidence

### Stage 1: Backend seam and records

Add the abstract compile seam, neutral hooks, optional `ReplayResource`/
`build_replay` contract, migrate the bare-Backend test, and add C
options/resource/errors/exports without invoking Clang.

**Exit:** common tests prove no C imports/state; fake execution backends and
parallel compile coordination retain existing behavior.

### Stage 2: Renderer and exhaustive dispatch

Render scalar loops, SSA, constants, casts, compares, select, memory,
assertions, every scalar ALU form, and serial reduction lifecycle. Add exact
matrix/registry checks and explicit lane/program rejection tests.

**Exit:** every `LinearOp`, `ALUOp`, and `CompareOp` is executed or fails with
the expected named capability error; repeated source is byte-identical.

### Stage 3: Numeric/dtype correctness

Implement wrapping/floor arithmetic, ordered min/max, math policies, all
integer/bool/f32/f64 mappings, fp16 probes/conversions, accumulator promotion,
SUM/MAX, ARGMAX first ties, identities, and casts. Add bf16 toolchain probes and
conversion helpers only as dormant readiness work until the common dtype layer
can represent bf16 numerically.

**Exit:** differential edge-case tests pass; unsupported dtype/type probes fail
before compilation; strict flags do not include fast math.

### Stage 4: Bounds and lazy predicates

Implement ERROR/CLAMP/IGNORE, masks/fallbacks, active lazy-select behavior,
error status, loop nesting, and inactive out-of-bounds tests.

**Exit:** inactive branches perform no invalid access/assertion and active
errors are observable launch failures without signed-overflow UB.

### Stage 5: Clang, replay, and execution lifecycle

Implement probes, argv compilation, diagnostics, cache, shared-library load,
resource validation/clear, timeout/rollback, `CReplay`/`CReplayResource`, and C
runtime glue if required. Build replay after plan/program validation, retain it
on `Executable`, dispatch one binding tuple through `ExecutionRuntime.launch`,
and retain the existing per-kernel executor as fallback/oracle. Integrate with
`compile_kernels`, `prepare`, repeated `run`, and `clear`.

**Exit:** a real Clang smoke kernel compiles/launches; success, cache hit,
compile failure, replay fallback, preparation failure, and clear release
resources exactly once. Replay and per-kernel execution agree on values and
first nonzero errors.

### Stage 6: Conservative OpenMP/vectorization

Add legality analysis, safe outer-loop pragma, serial fallback, OpenMP probe,
and non-mandatory vectorizer diagnostics.

**Exit:** safe independent loops match serial results; reductions, aliases,
assertions, and uncertain cases remain serial; no offload is emitted.

## Required tests and explicit omissions

Tests must cover the common ABC and migration, optional `build_replay` default,
exact registry exhaustiveness,
deterministic source/symbol/cache keys, every operation/ALU/compare form,
scope/loops/constants/casts/select, all bounds/mask/error cases, integer and
floating edge semantics, dtype/probe behavior, serial reductions and ARGMAX,
strict/fast profiles, Clang diagnostics/timeouts/cache/cleanup, ABI and runtime
argument order, repeated execution, and OpenMP legality/serial fallback.
Replay tests must cover immutable plan reuse, kernel-call-only eligibility,
explicit `BufferCopy`/`Synchronize` fallback, exact input/constant/arena
binding order, static arena offsets and zero-arena sentinel, function-table
order, first nonzero status propagation, parity with per-kernel execution,
cache-key acyclicity/artifact identity, repeated runs, reentrancy policy,
preparation rollback, and idempotent replay/kernel cleanup.
Vectorizer diagnostics must not require identical SIMD output across targets.

Initially omit a `lang` builder, C syntax in common IR, lane C values,
program-grid ABI, `IOTA`, lane-axis reductions, dynamic shapes/strides,
parallel reductions, atomics/scatter conflict handling, offload, unproven
`restrict`, default `-ffast-math`, arbitrary flags, shell commands, and
C-specific records in common execution plans, and native replay for
`BufferCopy`/`Synchronize` in Stage 1. These are deliberate omissions, not
untracked operation gaps; unsupported valid IR forms and replay step variants
have explicit diagnostics/tests and use the ordinary executor where required.

## Completion criterion

> Every validated scalar `LinearKernelIR` produced by the existing C schedule
> can be capability-checked, deterministically rendered into canonical C,
> compiled by a probed Clang toolchain under the selected semantic profile,
> loaded as an opaque CPU resource with the exact ordered input/output pointer
> ABI, and launched through the existing execution runtime. Every scalar-valid
> `LinearOp`, `ALU_RULES` entry, compare form, serial reduction, first-tie
> ARGMAX, dtype, mask, and bounds policy is implemented and tested. Valid lane
> or program forms the scalar backend cannot represent are rejected explicitly
> and exhaustively. Optional OpenMP is used only for proven independent outer
> loops, strict floating-point semantics remain the default, and vectorization
> is an optimization opportunity rather than a required target artifact. After
> plan/program validation, eligible kernel-call-only plans can additionally be
> compiled into a deterministic `CReplayResource` whose one native invocation
> receives runtime inputs, prepared constants, and the arena binding, builds
> exact per-kernel pointer arrays from static offsets, calls kernels in plan
> order, and propagates the first nonzero status. Ineligible plans explicitly
> fall back to the existing per-kernel executor, and replay produces identical
> results/errors while preserving input/constant/output order, alias checks,
> zero-arena behavior, repeated-run, and clear/rollback semantics.

This does not require portable fp16 support on every Clang target, bf16 before
the common dtype contract can represent it, identical SIMD output, or a future
relaxed profile.
