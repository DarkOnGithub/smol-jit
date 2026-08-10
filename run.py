"""Thin current-API command-line entrypoint for the C/Triton model runners."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from numbers import Integral
from pathlib import Path
from typing import Any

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


class StderrObserver:
    """Plain deterministic observer suitable for terminals and redirected logs."""

    def __init__(self) -> None:
        self._last: dict[str, int] = {}

    @staticmethod
    def _write(line: str) -> None:
        print(line, file=sys.stderr, flush=True)

    def on_stage_start(self, name: str, **_context: object) -> None:
        self._write(f"progress start {name}")

    def on_stage_end(self, name: str, **context: object) -> None:
        suffix = context.get("error")
        self._write(f"progress {'failed' if suffix else 'done'} {name}")

    def on_progress(
        self, name: str, completed: int, total: int, **_context: object
    ) -> None:
        previous = self._last.get(name, -1)
        stride = max(1, total // 10) if total else 1
        if completed == total or (total > 10 and completed - previous >= stride):
            self._last[name] = completed
            self._write(f"progress {name} {completed}/{total}")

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


def _run_qwen(args: argparse.Namespace, checkpoint: str, dtype: object) -> int:
    import numpy as np

    from nn.models import Qwen35Runner

    with stage("run.model_load"):
        runner = Qwen35Runner.from_pretrained(
            checkpoint,
            cache_capacity=args.cache_capacity,
            dtype=dtype,
            max_complexity=args.max_complexity,
            replay=args.replay,
            device=args.device,
        )
    try:
        tokenizer = load_tokenizer(checkpoint, trust_remote_code=True)
        prompt_ids = encode_qwen_prompt(tokenizer, args.prompt)
        rng = np.random.default_rng(args.seed) if args.seed is not None else None
        on_token = _stream_token_callback(tokenizer)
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
    finally:
        runner.close()
    return 0


def _run(args: argparse.Namespace) -> int:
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
        return _run_qwen(args, checkpoint, dtype)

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
    try:
        tokenizer = load_tokenizer(checkpoint)
        prompt_ids = encode_prompt(tokenizer, args.prompt)
        rng = np.random.default_rng(args.seed) if args.seed is not None else None
        on_token = _stream_token_callback(tokenizer)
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
        print(f"Compiled 3 GPT-2 graph artifacts in {compile_seconds:.2f}s")
        print(
            f"Generated {generated_count} tokens in {generation_seconds:.2f}s "
            f"({rate:.1f} tok/s)"
        )
        if args.device == "gpu":
            print("GPU diagnostics:")
            print(json.dumps(runner.diagnostics, sort_keys=True))
    finally:
        runner.close()
    return 0


def run(args: argparse.Namespace) -> int:
    observer = None if getattr(args, "no_progress", False) else StderrObserver()
    with observer_scope(observer):
        return _run(args)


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
