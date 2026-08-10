"""Small text-only CLI for the local reference language models.

Optional Hugging Face dependencies are imported only after argument parsing and
model selection, so importing this module and displaying ``--help`` stay cheap.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import torch

if __package__:
    from .gpt2 import GPT
    from .qwen35 import Qwen3_5
else:
    # Support direct execution: ``uv run references/models/run.py``.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from references.models.gpt2 import GPT
    from references.models.qwen35 import Qwen3_5


DEFAULT_CHECKPOINTS = {
    "qwen35": "Qwen/Qwen3.5-0.8B",
    "gpt2": "gpt2",
}


class OptionalDependencyError(RuntimeError):
    """An actionable error for a package needed only by a selected loader."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a text prompt through a reference model.")
    parser.add_argument(
        "--model", choices=tuple(DEFAULT_CHECKPOINTS), default="qwen35",
        help="reference implementation to run (default: qwen35)",
    )
    parser.add_argument(
        "--checkpoint", "--model-id", dest="checkpoint", default=None,
        help="Hugging Face model ID or local checkpoint directory",
    )
    parser.add_argument("--prompt", default="Hello", help="plain text prompt")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="compile the reference model before generation (default: enabled)",
    )
    parser.add_argument(
        "--device", default="auto", help="torch device, or auto (default: auto)"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0,
        help="sampling temperature; zero selects greedy decoding",
    )
    parser.add_argument("--top-k", type=int, default=None, help="optional sampling cutoff")
    return parser


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        device = torch.device(requested)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"invalid --device value: {requested}") from exc
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this PyTorch installation")
    return device


def resolve_qwen_checkpoint(checkpoint: str) -> str:
    local_path = Path(checkpoint).expanduser()
    if local_path.is_dir():
        return str(local_path)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise OptionalDependencyError(
            "Qwen checkpoint IDs require 'huggingface_hub'. Install it with "
            "pip install huggingface_hub (local checkpoint paths need no extra package)."
        ) from exc
    try:
        return snapshot_download(repo_id=checkpoint)
    except Exception as exc:
        raise RuntimeError(f"could not download Qwen checkpoint {checkpoint!r}: {exc}") from exc


def load_tokenizer(checkpoint: str):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise OptionalDependencyError(
            "Tokenization requires the optional 'transformers' package. "
            "Install it with pip install transformers."
        ) from exc
    try:
        return AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    except Exception as exc:
        raise RuntimeError(f"could not load tokenizer {checkpoint!r}: {exc}") from exc


def encode_prompt(tokenizer, prompt: str, model_name: str) -> torch.Tensor:
    if model_name == "qwen35" and hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": prompt}]
        try:
            encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_tensors="pt",
            )
        except TypeError:
            encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
        # ``apply_chat_template`` may return a tensor or a BatchEncoding,
        # depending on the transformers version.
        if not isinstance(encoded, torch.Tensor):
            encoded = encoded["input_ids"]
        return encoded if encoded.ndim == 2 else encoded.unsqueeze(0)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    return encoded["input_ids"]


def qwen_stop_tokens(tokenizer) -> list[int]:
    stop_tokens = []
    vocabulary = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    for token in ("<|im_end|>", "<|im_start|>", "<|endoftext|>"):
        if token in vocabulary:
            stop_tokens.append(int(vocabulary[token]))
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int) and eos not in stop_tokens:
        stop_tokens.append(eos)
    return stop_tokens


def load_reference_model(model_name: str, checkpoint: str, device: torch.device):
    if model_name == "qwen35":
        local_checkpoint = resolve_qwen_checkpoint(checkpoint)
        return Qwen3_5.from_pretrained(local_checkpoint, device=device)
    return GPT.from_pretrained(checkpoint).to(device).eval()


def _build_generation_stream(model, input_ids: torch.Tensor, args, tokenizer, max_new_tokens: int):
    generation_args = {
        "max_new_tokens": max_new_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
    }
    if args.model == "qwen35":
        generation_args["stop_tokens"] = qwen_stop_tokens(tokenizer)
    return model.generate_stream(input_ids, **generation_args)


def _warm_up_generation(model, input_ids: torch.Tensor, args, tokenizer) -> None:
    cpu_rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if input_ids.is_cuda else None
    try:
        with torch.inference_mode():
            # Generate at least one token so the decode path is compiled even
            # when the requested generation is empty.
            stream = _build_generation_stream(
                model, input_ids, args, tokenizer, 1
            )
            for _ in stream:
                pass
    finally:
        torch.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)


def run(args: argparse.Namespace) -> int:
    if args.max_new_tokens < 0:
        raise ValueError("--max-new-tokens must be non-negative")
    if args.temperature < 0:
        raise ValueError("--temperature must be non-negative")
    if args.top_k is not None and args.top_k <= 0:
        raise ValueError("--top-k must be positive")

    checkpoint = args.checkpoint or DEFAULT_CHECKPOINTS[args.model]
    device = resolve_device(args.device)
    tokenizer_checkpoint = checkpoint
    model = load_reference_model(args.model, checkpoint, device)
    if args.compile:
        setattr(model, "forward", torch.compile(model.forward, dynamic=True))
    tokenizer = load_tokenizer(tokenizer_checkpoint)
    input_ids = encode_prompt(tokenizer, args.prompt, args.model).to(device)
    if args.compile:
        _warm_up_generation(model, input_ids, args, tokenizer)

    generation_start = time.perf_counter()
    generated_count = 0
    decoded = ""
    with torch.inference_mode():
        stream = _build_generation_stream(
            model, input_ids, args, tokenizer, args.max_new_tokens
        )
        for _, generated in stream:
            generated_count += 1
            output_ids = generated[0, input_ids.shape[1]:]
            current = tokenizer.decode(output_ids.tolist(), skip_special_tokens=True)
            if current.startswith(decoded):
                new_text = current[len(decoded):]
                if new_text:
                    print(new_text, end="", flush=True)
                decoded = current
    elapsed = time.perf_counter() - generation_start

    print()
    rate = generated_count / elapsed if elapsed > 0 else 0.0
    print(f"Generated {generated_count} tokens in {elapsed:.2f}s ({rate:.1f} tok/s)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (ImportError, OptionalDependencyError, RuntimeError, ValueError, KeyError) as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
