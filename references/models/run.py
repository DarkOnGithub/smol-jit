"""Thin current-API command-line entrypoint for the C/Triton GPT-2 runner."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
from observability import observer_scope, stage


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
    parser = argparse.ArgumentParser(description="Run a prompt through the current GPT-2 runner.")
    parser.add_argument("--model", choices=("gpt2",), default="gpt2", help="model family")
    parser.add_argument(
        "--checkpoint",
        "--model-id",
        dest="checkpoint",
        default="gpt2",
        help="local GPT-2 checkpoint directory or Hugging Face model ID",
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
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="disable progress and internal phase messages on stderr",
    )
    return parser


def _load_tokenizer(checkpoint: str):
    """Load the tokenizer only after CLI parsing and model selection."""
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "tokenization requires optional dependency 'transformers'"
        ) from error
    try:
        return AutoTokenizer.from_pretrained(checkpoint)
    except Exception as error:
        raise RuntimeError(f"could not load tokenizer {checkpoint!r}") from error


def load_tokenizer(checkpoint: str):
    with stage("run.tokenizer_load"):
        return _load_tokenizer(checkpoint)


def encode_prompt(tokenizer: object, prompt: str) -> list[int]:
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


def _run(args: argparse.Namespace) -> int:
    import numpy as np

    from nn.models import GPT2Runner, load_gpt2_pretrained

    if args.max_new_tokens < 0:
        raise ValueError("--max-new-tokens must be non-negative")
    if args.temperature < 0:
        raise ValueError("--temperature must be non-negative")
    if args.top_k is not None and args.top_k <= 0:
        raise ValueError("--top-k must be positive")
    if args.max_complexity <= 0:
        raise ValueError("--max-complexity must be positive")

    dtype = np.float16 if args.dtype == "float16" else np.float32
    checkpoint = args.checkpoint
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
        generation_started = time.perf_counter()
        with stage("run.generation"):
            generated = runner.generate(
                prompt_ids,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                rng=rng,
            )
        generation_seconds = time.perf_counter() - generation_started
        output_ids = generated[len(prompt_ids) :].tolist()
        print(tokenizer.decode(output_ids, skip_special_tokens=True))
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
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root))
    sys.exit(main())
