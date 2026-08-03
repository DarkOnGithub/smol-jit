# smol-infer

`smol-infer` is a minimal lazy inference engine built around static tensor
graphs, kernel fusion, planned memory reuse, and reusable compiled executables.

The project keeps model code separate from scheduling and execution. Tensor
operations describe a program first; the engine decides how to fuse, lower,
compile, and run it afterward.

## Pipeline

```text
Tensor operations
  -> computation graph
  -> graph optimization and fusion
  -> kernel scheduling
  -> memory planning
  -> backend compilation
  -> reusable execution
```

### Tensor operations

The tensor API is the model-facing surface. Operations describe computation and
return new tensors without immediately allocating buffers or launching kernels.

### Computation graph

Tensor operations create immutable graph nodes instead of running immediately.
Each node carries its shape, dtype, device, inputs, and view information, so the
complete computation is available before any buffers are allocated.

### Graph optimization and fusion

Equivalent graph patterns are normalized into a consistent form. Compatible
operations are then fused into larger kernels, reducing the number of temporary
buffers and launches. Values that cannot remain fused are kept as intermediate
results between kernels.

### Kernel scheduling

The scheduler decides how each fused kernel should iterate over its output and
reduction dimensions. This produces a simple backend-neutral kernel program,
which lets different backends compile the same scheduled computation.

### Memory planning

The memory planner computes intermediate lifetimes and packs non-overlapping
buffers into one reusable arena. Inputs and constants remain external to that
arena.

### Backend compilation

Each scheduled kernel is compiled by the selected backend. The compiled kernels
and memory placements are combined into a fixed execution plan that records the
order of launches, copies, and outputs.

### Reusable execution

Preparing a plan allocates the arena, binds constants, creates typed buffer
views, and produces a reusable executable. Repeated runs reuse the compiled
kernels and planned storage without rebuilding the graph or schedule.

Execution normally follows the plan as ordered kernel launches, copies, and
synchronization steps. Optional replay can replace repeated launches with one
prepared backend dispatch. Profiling uses the ordinary path when individual
kernel timings are needed.

## Backends

- **C** — compiles scheduled work into native host kernels.
- **Triton** — compiles the same scheduled work into GPU kernels.

Both implementations are intentionally small. Graph construction, fusion,
memory planning, and execution ownership remain backend-neutral.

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
- `src/graph/` — graph operations, traversal, and rewrites.
- `src/schedule/fusion/` — rangeification, fusion, and materialization.
- `src/schedule/kernel/` — kernel scheduling and linear IR.
- `src/schedule/memory.py` — lifetime analysis and arena planning.
- `src/execution/` — plans, preparation, execution, replay, and profiling.
- `src/backends/` — C and Triton lowering and runtimes.
- `src/nn/` — reusable layers and the GPT-2 model runner.
- `run.py` — GPT-2 command-line entry point.

## Current Scope

- Inference only; there is no autograd or training path.
- Shapes are static when graphs and executables are built.
- Backends favor a small lowering path over broad hardware coverage or a large
  optimization library.
- The recorded GPU evidence is a fixed-workload validation, not a general
  performance claim.
