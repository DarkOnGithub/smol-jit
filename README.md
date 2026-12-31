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

The example compiles a native kernel, compares its output with NumPy, and prints
`PASS` with the kernel timing. No GPU or model checkpoint is needed. Omit
`--case softmax` to run the full [graph catalog](example/kernels.py).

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

Inspired by tinygrad, tensor operations build a graph instead of executing
immediately. Both backends share graph optimization, fusion, and memory planning.

```mermaid
flowchart LR
    A[Tensor operations] --> B[Lazy graph] --> C[Optimize and fuse]
    C --> D[Lower kernel IR] --> E[Plan memory and execution]
    E --> F[C or Triton compilation] --> G[Execute or replay]
```

- **Fusion** combines compatible operations so intermediate values don't need to be written to memory.
- **Memory planning** lets intermediates with non-overlapping lifetimes reuse the same storage.
- **Replay** can replace repeated kernel launches with one prepared backend dispatch.

See the [compiler guide](docs/compiler.md) for the IRs, lowering stages, and source map.

## Current scope

Inference only: no autograd or training. Graph shapes are fixed at compilation.
The two backends are native C on CPU and Triton on NVIDIA GPUs.
