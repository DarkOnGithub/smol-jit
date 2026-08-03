# smol-infer

`smol-infer` is a minimal lazy, static-shape JIT inference engine. Its
graph-first design is inspired by tinygrad: tensor operations build a program,
and the engine transforms, schedules, compiles, and executes that program only
when a result is needed.

The project behaves more like a small compiler than an eager tensor library.
Model code describes computation while the engine owns graph optimization,
kernel generation, memory planning, and execution.

## Pipeline

```text
Tensor operations
  -> computation graph
  -> graph optimization and canonicalization
  -> rangeification and fusion
  -> semantic kernel IR
  -> scheduled kernel IR
  -> linear kernel IR
  -> memory plan and execution steps
  -> backend JIT compilation
  -> backend execution and replay
```

### Computation graph

Tensor operations create immutable graph nodes instead of running immediately.
Each node records its inputs, operation, static shape, dtype, device, and view
information. This gives the compiler the complete computation before it
allocates buffers or launches kernels.

### Graph optimization and canonicalization

The graph is rewritten into a deterministic form before scheduling. Equivalent
expressions are normalized, constants are folded where possible, and repeated
subexpressions can be shared. This gives later stages a smaller and more stable
graph to work from.

### Rangeification and fusion

Rangeification turns tensor operations into explicit iteration ranges and
scalar expressions. Instead of treating every tensor operation as a separate
kernel, producers can be inserted directly into compatible consumers. This is
where most operation fusion happens.

Not every value should remain fused. Outputs, fanout, reductions, incompatible
iteration domains, and complexity limits create materialization boundaries.
Those boundaries split the graph into kernels and preserve selected values in
intermediate buffers.

### Kernel IRs

Kernel lowering passes through three representations:

- **Semantic IR** — `RangeKernel` describes the computation, indexing, ranges,
  and reductions without committing to a backend loop layout.
- **Scheduled IR** — `ScheduledKernelIR` applies a backend scheduling policy and
  decides how ranges map to loops, programs, or lanes.
- **Linear IR** — `LinearKernelIR` flattens the scheduled kernel into validated
  control flow, loads, stores, arithmetic, and reductions that a backend can
  render directly.

Keeping these stages separate lets common graph and fusion logic remain
backend-neutral while each backend still controls its execution layout.

### Memory planning and execution steps

The memory planner computes the lifetime of every materialized intermediate.
Buffers with non-overlapping lifetimes can share one arena region, reducing the
amount of storage needed across the full graph. Inputs and constants remain
external to that arena.

The schedule and memory plan are then converted into fixed execution steps.
Those steps contain kernel calls, buffer copies, synchronization points, and
output references in the exact order required at runtime.

### Backend JIT compilation

Each linear kernel is rendered and compiled by the selected backend. The C
backend produces native host kernels, while the Triton backend produces GPU
kernels. Both consume the same compiler pipeline and return opaque compiled
resources to the execution layer.

Compilation happens for a prepared static graph rather than for every run. The
resulting kernels and their manifests can therefore be reused across repeated
inference steps.

### Backend execution and replay

Preparing an execution allocates the arena, creates typed buffer views, binds
constants, and connects the compiled kernels to their runtime resources. A run
then validates its inputs and follows the prebuilt execution steps without
rebuilding the graph, schedule, or kernels.

Optional replay can replace repeated kernel launches with one prepared backend
dispatch. Profiling uses the ordinary launch path when individual kernel
timings are needed.

## Backends

- **C** — native host compilation and execution.
- **Triton** — GPU JIT compilation and execution.

The backends are intentionally small. They share the graph, fusion, IR, memory,
and execution pipeline, and mainly differ in scheduling, rendering, and runtime
dispatch.

## GPT-2

The GPT-2 path builds three reusable graph roles:

- `embed` — token and position embeddings;
- `block` — one transformer block step and its key/value cache rows;
- `head` — final normalization and vocabulary projection.

These graphs are compiled once and reused across token steps. The block program
is shared across transformer layers while the runner supplies each layer's
parameters and persistent KV-cache state. `run.py` is the command-line entry
point for this path.

## Repository Layout

- `src/core/tensor/` — tensors, dtypes, shapes, and views.
- `src/graph/` — graph operations, traversal, and canonicalization.
- `src/schedule/fusion/` — rangeification, fusion, and materialization.
- `src/schedule/kernel/` — semantic, scheduled, and linear kernel IRs.
- `src/schedule/memory.py` — lifetime analysis and arena planning.
- `src/execution/` — execution steps, preparation, replay, and profiling.
- `src/backends/` — C and Triton compilation and runtimes.
- `src/nn/` — reusable layers and the GPT-2 model runner.
- `run.py` — GPT-2 command-line entry point.

## Current Scope

- Inference only; there is no autograd or training path.
- Shapes are static when graphs and executables are built.
- Backends favor a small lowering path over broad hardware coverage or a large
  optimization library.
- The recorded GPU evidence is a fixed-workload validation, not a general
  performance claim.
