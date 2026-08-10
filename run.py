"""Thin current-API command-line entrypoint for the C/Triton model runners."""

from __future__ import annotations

import argparse
import os
import resource
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any, ClassVar

# Keep Hugging Face snapshot/Xet transfer bars out of the CLI's timed progress.
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

_ROOT = Path(__file__).resolve().parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from observability import observer_scope, stage  # isort: skip


DEFAULT_CHECKPOINTS = {
    "gpt2": "gpt2",
    "qwen35": "Qwen/Qwen3.5-0.8B",
}

# These are the IDs used by the reference Qwen3.5 tokenizer/model.  Keeping
# them as fallbacks makes stopping deterministic when a tokenizer does not
# expose all of its special-token vocabulary entries.
QWEN_STOP_TOKEN_FALLBACKS = {
    "<|im_end|>": 248046,
    "<|im_start|>": 248045,
    "<|endoftext|>": 248044,
}


@dataclass(frozen=True)
class _GraphTimingSnapshot:
    kernels: int
    scheduling: float
    memory_planning: float
    native_compile: float


class StderrObserver:
    """Compact stage timer suitable for terminals and redirected logs."""

    _COMPILE_STAGES: ClassVar[tuple[str, ...]] = (
        "gpt2.runner.compile",
        "qwen.runner.compile",
    )
    _SCHEDULING_STAGES: ClassVar[tuple[str, ...]] = (
        "scheduler.canonicalization",
        "scheduler.rangeification",
        "scheduler.lowering",
        "scheduler.schedule_build",
        "execution.global_scheduling",
        "execution.linearization",
    )
    _PREPARATION_STAGES: ClassVar[tuple[str, ...]] = (
        "runtime.program_preparation",
        "runtime.prepare",
    )
    _GRAPH_LABELS: ClassVar[dict[str, str]] = {
        "embed": "Embedding graph",
        "embed_rope": "Embedding/RoPE graph",
        "block": "Transformer block graph",
        "full_block": "Full-attention graph",
        "delta_block": "Linear-attention graph",
        "head": "Output head graph",
    }
    _LABELS: ClassVar[dict[str, str]] = {
        "run.model_load": "Model loaded",
        "gpt2.runner.compile": "Kernels compiled",
        "qwen.runner.compile": "Kernels compiled",
        "run.tokenizer_load": "Tokenizer loaded",
    }

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self._started: dict[str, list[float]] = {}
        self._elapsed: dict[str, list[float]] = {}
        self._compiled_kernels = 0
        self._graph_snapshots: dict[str, list[_GraphTimingSnapshot]] = {}

    @staticmethod
    def _write(line: str) -> None:
        print(line, file=sys.stderr, flush=True)

    def on_stage_start(self, name: str, **_context: object) -> None:
        self._started.setdefault(name, []).append(time.perf_counter())
        if self._is_graph_stage(name):
            self._graph_snapshots.setdefault(name, []).append(self._graph_snapshot())

    def on_stage_end(self, name: str, **context: object) -> None:
        starts = self._started.get(name)
        elapsed = 0.0
        if starts:
            elapsed = time.perf_counter() - starts.pop()
            self._elapsed.setdefault(name, []).append(elapsed)
        if name == "execution.kernel_compilation":
            total = context.get("total")
            if isinstance(total, Integral) and not isinstance(total, bool):
                self._compiled_kernels += int(total)
        if not self.enabled:
            return
        error = context.get("error")
        status = "failed" if error else "done"
        if self._is_graph_stage(name):
            self._write_graph_completion(name, elapsed, status=status)
            return
        label = self._LABELS.get(name)
        if label is None:
            return
        if name in self._COMPILE_STAGES and not error:
            preparation = self.elapsed(*self._PREPARATION_STAGES) or 0.0
            self._write(f"[done] Runtime prepared ({preparation:.2f}s)")
        self._write(f"[{status}] {label} ({elapsed:.2f}s)")

    def on_progress(
        self, name: str, completed: int, total: int, **_context: object
    ) -> None:
        # Per-item updates are intentionally omitted. The enclosing stage emits
        # one useful, timed completion line instead of a stream of counters.
        del name, completed, total

    def elapsed(self, *names: str) -> float | None:
        """Return the total recorded time for the requested stage names."""
        durations = [value for name in names for value in self._elapsed.get(name, ())]
        return sum(durations) if durations else None

    @staticmethod
    def _is_graph_stage(name: str) -> bool:
        return name.startswith(("gpt2.graph.", "qwen.graph."))

    def _graph_snapshot(self) -> _GraphTimingSnapshot:
        return _GraphTimingSnapshot(
            kernels=self._compiled_kernels,
            scheduling=self.elapsed(*self._SCHEDULING_STAGES) or 0.0,
            memory_planning=self.elapsed("memory.planning") or 0.0,
            native_compile=self.elapsed("execution.kernel_compilation") or 0.0,
        )

    def _write_graph_completion(
        self,
        name: str,
        elapsed: float,
        *,
        status: str,
    ) -> None:
        snapshots = self._graph_snapshots.get(name)
        before = snapshots.pop() if snapshots else _GraphTimingSnapshot(0, 0.0, 0.0, 0.0)
        after = self._graph_snapshot()
        graph_name = name.rsplit(".", 1)[-1]
        label = self._GRAPH_LABELS.get(graph_name, graph_name.replace("_", " ").title())
        kernel_count = after.kernels - before.kernels
        self._write(
            f"[{status}] {label} ({elapsed:.2f}s, {kernel_count} kernels)"
        )
        self._write(
            "       "
            f"scheduling {after.scheduling - before.scheduling:.2f}s, "
            f"memory planning {after.memory_planning - before.memory_planning:.2f}s, "
            f"native compile {after.native_compile - before.native_compile:.2f}s"
        )


def _format_bytes(size: int | None) -> str:
    if size is None:
        return "unknown"
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            if unit in {"B", "KiB"}:
                return f"{value:.0f} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} TiB"


def _process_rss_bytes() -> int | None:
    """Return current resident memory on Linux, with a portable peak fallback."""
    try:
        with open("/proc/self/statm", encoding="ascii") as statm:
            resident_pages = int(statm.read().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        try:
            peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        except (OSError, ValueError):
            return None
        # Linux reports KiB; macOS and the BSDs report bytes.
        return peak * 1024 if sys.platform.startswith("linux") else peak


def _runner_summary(runner: Any) -> tuple[str | None, bool | None]:
    """Extract the backend and replay state without dumping full diagnostics."""
    try:
        diagnostics = runner.diagnostics
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None, None
    if not isinstance(diagnostics, Mapping):
        return None, None
    backend = diagnostics.get("backend")
    replay = diagnostics.get("replay_enabled_for_step")
    return (
        str(backend) if backend is not None else None,
        replay if isinstance(replay, bool) else None,
    )


def _memory_summary(runner: object, *, device: str) -> str:
    parts = [f"{_format_bytes(_process_rss_bytes())} RSS"]
    if device != "gpu":
        return " | ".join(parts)

    torch_module = getattr(runner, "_torch", None)
    cuda = getattr(torch_module, "cuda", None)
    allocated = getattr(cuda, "memory_allocated", None)
    reserved = getattr(cuda, "memory_reserved", None)
    if not callable(allocated) or not callable(reserved):
        return " | ".join(parts)
    try:
        allocated_bytes = int(allocated())
        reserved_bytes = int(reserved())
    except (RuntimeError, TypeError, ValueError):
        return " | ".join(parts)
    parts.append(
        f"{_format_bytes(allocated_bytes)} GPU allocated"
        f" ({_format_bytes(reserved_bytes)} reserved)"
    )
    return " | ".join(parts)


def _print_generation_header(
    args: argparse.Namespace,
    runner: object,
    *,
    prompt_tokens: int,
    compile_seconds: float,
) -> None:
    """Print a compact runtime summary immediately before token streaming."""
    kernels = getattr(runner, "compiled_kernel_count", None)
    kernel_text = str(kernels) if isinstance(kernels, Integral) else "unknown"
    backend, replay = _runner_summary(runner)
    runtime = f"{args.model} | {args.device} | {args.dtype}"
    if backend:
        runtime += f" | {backend}"
    replay_text = ""
    if replay is not None:
        replay_text = f" | replay {'on' if replay else 'off'}"
    sampling = "greedy" if args.temperature == 0 else f"temperature {args.temperature:g}"
    if args.top_k is not None:
        sampling += f" | top-k {args.top_k}"

    print(f"Ready: {runtime}{replay_text}")
    print(
        f"Compile: {kernel_text} kernels in {compile_seconds:.2f}s"
        f" | memory {_memory_summary(runner, device=args.device)}"
    )
    print(
        f"Prompt: {prompt_tokens} tokens | max new {args.max_new_tokens}"
        f" | {sampling}"
    )
    print("Output:")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a prompt through the current model runner.")
    parser.add_argument("--model", choices=("gpt2", "qwen35"), default="gpt2", help="model family")
    parser.add_argument(
        "--checkpoint",
        "--model-id",
        dest="checkpoint",
        default=None,
        help="local checkpoint directory or Hugging Face model ID",
    )
    parser.add_argument("--prompt", default="Hello", help="plain text prompt")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--max-complexity", type=int, default=100)
    parser.add_argument("--replay", choices=("auto", "off", "required"), default="auto")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--cache-capacity", type=int, default=1024)
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="disable progress and internal phase messages on stderr",
    )
    return parser


def resolve_checkpoint(model: str, checkpoint: str | None) -> str:
    """Return an explicit checkpoint or the default for ``model``."""
    if checkpoint is not None:
        return checkpoint
    return DEFAULT_CHECKPOINTS[model]


def _load_tokenizer(checkpoint: str, *, trust_remote_code: bool = False):
    """Load the tokenizer only after CLI parsing and model selection."""
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "tokenization requires optional dependency 'transformers'"
        ) from error
    try:
        if trust_remote_code:
            return AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
        return AutoTokenizer.from_pretrained(checkpoint)
    except Exception as error:
        raise RuntimeError(f"could not load tokenizer {checkpoint!r}") from error


def load_tokenizer(checkpoint: str, *, trust_remote_code: bool = False):
    with stage("run.tokenizer_load"):
        if trust_remote_code:
            return _load_tokenizer(checkpoint, trust_remote_code=True)
        return _load_tokenizer(checkpoint)


def encode_prompt(tokenizer: Any, prompt: str) -> list[int]:
    try:
        encoded = tokenizer(prompt, add_special_tokens=False)  # type: ignore[operator]
        values = encoded["input_ids"]  # type: ignore[index]
    except Exception as error:
        raise RuntimeError("tokenizer could not encode the prompt") from error
    if getattr(values, "ndim", None) == 2 or (
        len(values) > 0 and isinstance(values[0], (list, tuple))
    ):
        values = values[0]
    result = [int(value) for value in values]
    if not result:
        raise ValueError("prompt produced no token IDs")
    return result


def _normalize_qwen_prompt_ids(encoded: Any):
    """Normalize chat-template output to one non-empty int64 sequence."""
    import numpy as np

    if isinstance(encoded, Mapping):
        try:
            encoded = encoded["input_ids"]
        except KeyError as error:
            raise RuntimeError("Qwen chat template did not return input_ids") from error

    # Avoid requiring torch just to handle a tensor returned by transformers.
    detach = getattr(encoded, "detach", None)
    if callable(detach):
        encoded = detach()
    cpu = getattr(encoded, "cpu", None)
    if callable(cpu):
        encoded = cpu()
    as_numpy = getattr(encoded, "numpy", None)
    if callable(as_numpy):
        encoded = as_numpy()

    try:
        values = np.asarray(encoded, dtype=np.int64)
    except (TypeError, ValueError) as error:
        raise RuntimeError("Qwen chat template returned invalid input IDs") from error
    if values.ndim == 2:
        if values.shape[0] != 1:
            raise ValueError("Qwen chat template must return one prompt sequence")
        values = values[0]
    if values.ndim != 1:
        raise ValueError("Qwen chat template must return rank-1 input IDs")
    if values.size == 0:
        raise ValueError("prompt produced no token IDs")
    return np.asarray(values, dtype=np.int64)


def encode_qwen_prompt(tokenizer: Any, prompt: str):
    """Encode a user message using the tokenizer's Qwen chat template."""
    apply_chat_template = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply_chat_template):
        raise RuntimeError(  # noqa: TRY004 - surfaced as a CLI configuration error
            "Qwen tokenizer does not provide apply_chat_template"
        )
    messages = [{"role": "user", "content": prompt}]
    try:
        encoded = apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
        )
    except TypeError:
        encoded = apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
    return _normalize_qwen_prompt_ids(encoded)


def qwen_stop_tokens(tokenizer: Any) -> list[int]:
    """Return Qwen3.5 stop IDs, including reference-compatible fallbacks."""
    stop_tokens: list[int] = []
    vocabulary = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    for token, fallback in QWEN_STOP_TOKEN_FALLBACKS.items():
        value = vocabulary.get(token, fallback)
        if isinstance(value, bool) or not isinstance(value, Integral):
            value = fallback
        value = int(value)
        if value < 0:
            value = fallback
        if value not in stop_tokens:
            stop_tokens.append(value)
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, Integral) and not isinstance(eos, bool):
        eos = int(eos)
        if eos >= 0 and eos not in stop_tokens:
            stop_tokens.append(eos)
    return stop_tokens


def _stream_token_callback(tokenizer: Any) -> Callable[[int], None]:
    generated_ids: list[int] = []
    emitted = ""

    def on_token(token_id: int) -> None:
        nonlocal emitted
        generated_ids.append(int(token_id))
        decoded = tokenizer.decode(
            generated_ids.copy(),
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if decoded.startswith(emitted):
            suffix = decoded[len(emitted) :]
            if suffix:
                print(suffix, end="", flush=True)
                emitted = decoded

    return on_token


def _close_runner(runner: object, primary_error: BaseException | None) -> None:
    """Close a runner without replacing an active inference failure."""
    try:
        runner.close()  # type: ignore[attr-defined]
    except Exception as cleanup_error:
        if primary_error is None:
            raise
        primary_error.add_note(f"Runner cleanup also failed: {cleanup_error}")


def _run_qwen(
    args: argparse.Namespace,
    checkpoint: str,
    dtype: object,
    observer: StderrObserver,
) -> int:
    import numpy as np

    from nn.models import Qwen35Runner, load_qwen_pretrained

    with stage("run.model_load"):
        model = load_qwen_pretrained(
            checkpoint,
            cache_capacity=args.cache_capacity,
            dtype=dtype,
            device=args.device,
        )
    compile_started = time.perf_counter()
    runner = Qwen35Runner(
        model,
        max_complexity=args.max_complexity,
        replay=args.replay,
        device=args.device,
    )
    compile_seconds = time.perf_counter() - compile_started
    primary_error: BaseException | None = None
    try:
        tokenizer = load_tokenizer(checkpoint, trust_remote_code=True)
        prompt_ids = encode_qwen_prompt(tokenizer, args.prompt)
        rng = np.random.default_rng(args.seed) if args.seed is not None else None
        on_token = _stream_token_callback(tokenizer)
        compile_seconds = observer.elapsed("qwen.runner.compile") or compile_seconds
        _print_generation_header(
            args,
            runner,
            prompt_tokens=len(prompt_ids),
            compile_seconds=compile_seconds,
        )
        generation_started = time.perf_counter()
        with stage("run.generation"):
            generated = runner.generate(
                prompt_ids,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                rng=rng,
                stop_tokens=qwen_stop_tokens(tokenizer),
                on_token=on_token,
            )
        generation_seconds = time.perf_counter() - generation_started
        generated_ids = np.asarray(generated).reshape(-1)[len(prompt_ids) :]
        print()
        generated_count = len(generated_ids)
        rate = generated_count / generation_seconds if generation_seconds else 0.0
        print(
            f"Generated {generated_count} tokens in {generation_seconds:.2f}s "
            f"({rate:.1f} tok/s)"
        )
    except BaseException as error:
        primary_error = error
        raise
    finally:
        _close_runner(runner, primary_error)
    return 0


def _run(args: argparse.Namespace, observer: StderrObserver) -> int:
    import numpy as np

    if args.max_new_tokens < 0:
        raise ValueError("--max-new-tokens must be non-negative")
    if args.temperature < 0:
        raise ValueError("--temperature must be non-negative")
    if args.top_k is not None and args.top_k <= 0:
        raise ValueError("--top-k must be positive")
    if args.max_complexity <= 0:
        raise ValueError("--max-complexity must be positive")

    dtype = np.float16 if args.dtype == "float16" else np.float32
    model_name = getattr(args, "model", "gpt2")
    checkpoint = resolve_checkpoint(model_name, getattr(args, "checkpoint", None))
    if model_name == "qwen35":
        if args.cache_capacity <= 0:
            raise ValueError("--cache-capacity must be positive")
        return _run_qwen(args, checkpoint, dtype, observer)

    from nn.models import GPT2Runner, load_gpt2_pretrained

    with stage("run.model_load"):
        model = load_gpt2_pretrained(checkpoint, dtype=dtype, device=args.device)
    compile_started = time.perf_counter()
    runner = GPT2Runner(
        model,
        max_complexity=args.max_complexity,
        replay=args.replay,
        device=args.device,
    )
    compile_seconds = time.perf_counter() - compile_started
    primary_error: BaseException | None = None
    try:
        tokenizer = load_tokenizer(checkpoint)
        prompt_ids = encode_prompt(tokenizer, args.prompt)
        rng = np.random.default_rng(args.seed) if args.seed is not None else None
        on_token = _stream_token_callback(tokenizer)
        compile_seconds = observer.elapsed("gpt2.runner.compile") or compile_seconds
        _print_generation_header(
            args,
            runner,
            prompt_tokens=len(prompt_ids),
            compile_seconds=compile_seconds,
        )
        generation_started = time.perf_counter()
        with stage("run.generation"):
            generated = runner.generate(
                prompt_ids,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                rng=rng,
                on_token=on_token,
            )
        generation_seconds = time.perf_counter() - generation_started
        output_ids = generated[len(prompt_ids) :].tolist()
        print()
        generated_count = len(output_ids)
        rate = generated_count / generation_seconds if generation_seconds else 0.0
        print(
            f"Generated {generated_count} tokens in {generation_seconds:.2f}s "
            f"({rate:.1f} tok/s)"
        )
    except BaseException as error:
        primary_error = error
        raise
    finally:
        _close_runner(runner, primary_error)
    return 0


def run(args: argparse.Namespace) -> int:
    observer = StderrObserver(enabled=not getattr(args, "no_progress", False))
    with observer_scope(observer):
        return _run(args, observer)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (ImportError, RuntimeError, ValueError, KeyError) as error:
        parser.error(str(error))
        return 2


if __name__ == "__main__":
    sys.exit(main())
