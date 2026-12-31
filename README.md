# smol-jit

`smol-jit` is a minimal JIT compiler for lazy, static-shape tensor programs. It
compiles tensor graphs to native C kernels on CPU or Triton kernels on GPU.

[Quick start](#quick-start) · [Demos](#demos) · [Run a model](#run-a-model) · [How it works](#how-it-works)

## Quick start

Install [uv](https://docs.astral.sh/uv/), Python 3.14, and Clang (`clang` on your
`PATH`). Compile and run a softmax graph on CPU:

```sh
git clone https://github.com/DarkOnGithub/smol-jit.git
cd smol-jit
uv sync --locked
uv run --locked python example/backends/c_runtime_example.py --case softmax
```

No GPU or model checkpoint is needed. The example prints the generated C source,
then runs it on a deterministic `4 × 16` input. Look for `PASS: 1 (softmax)` in the
summary: that means the output matched NumPy. The reported timing is for the
kernel, not the full compile-and-run process. Omit `--case softmax` to run the
full [graph catalog](example/kernels.py).

## Demos

These token rates are from the recordings, not general benchmarks.

### GPT-2 — 113 tok/s recorded

![GPT-2 generating text at 113 tok/s](ressources/gpt2.gif)

### Qwen 3.5 — 40 tok/s recorded

![Qwen 3.5 generating text at 40 tok/s](ressources/qwen35.gif)

## Run a model

Run GPT-2 with the C backend and Clang, or Qwen 3.5 with the Triton backend on a
CUDA-capable NVIDIA GPU. `--extra triton` installs the optional GPU dependencies.

```sh
uv run --locked python run.py --model gpt2 --device cpu \
  --prompt "The capital of France is" --max-new-tokens 16

uv run --locked --extra triton python run.py --model qwen35 --device gpu \
  --dtype float16 --prompt "Explain kernel fusion in one sentence." --max-new-tokens 32
```

The first run downloads `gpt2` or `Qwen/Qwen3.5-0.8B` from Hugging Face. Pass
`--checkpoint` to use a local checkpoint directory or another compatible model ID.
See `uv run --locked python run.py --help` for sampling and replay options.

## How it works

The tinygrad-inspired pipeline starts with a lazy tensor graph. The C and Triton
backends share the graph, fusion, and memory-planning passes, but choose their
own kernel schedules.

1. **Build the graph.** Tensor operations record dependencies, shapes, dtypes,
   and views without launching kernels.
2. **Simplify the graph.** Normalize equivalent expressions, fold constants
   where possible, and share repeated subexpressions.
3. **Expose loops and fuse operations.** Turn tensor operations into indexed
   scalar expressions over explicit ranges. Combine compatible producers and
   consumers so intermediate values need not go through a separate buffer.
4. **Schedule and lower kernels.** Semantic IR describes the computation.
   Scheduled IR maps the ranges to CPU loops or GPU work. Linear IR makes
   control flow, arithmetic, loads, and stores explicit for code generation.
5. **Plan memory and execution.** Reuse arena space for intermediates whose
   lifetimes don't overlap. Record kernel calls, copies, and synchronization
   in execution order.
6. **Compile and run.** Render and compile native C or Triton kernels. Prepare
   buffers and constants once, then run with new input values of the same
   shape. Where supported, replay replaces repeated launches with a prepared
   backend dispatch.

For example, the CPU softmax demo generates one C kernel that finds the maximum
of each row, sums the shifted exponentials, and writes the normalized values.
You can see all three loops in the printed source.

See the [compiler guide](docs/compiler.md) for the IR contracts and source map.

## Current scope

Inference only: no autograd or training. Graph shapes are fixed at compilation.
The two backends are native C on CPU and Triton on NVIDIA GPUs.
