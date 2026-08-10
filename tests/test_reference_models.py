from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from references.models import gpt2, qwen35
from references.models import run as reference_runner


def test_reference_runner_selects_only_pytorch_reference_models() -> None:
    assert reference_runner.GPT is gpt2.GPT
    assert reference_runner.Qwen3_5 is qwen35.Qwen3_5
    assert reference_runner.DEFAULT_CHECKPOINTS == {
        "qwen35": "Qwen/Qwen3.5-0.8B",
        "gpt2": "gpt2",
    }

    parser = reference_runner.build_parser()
    assert parser.parse_args(["--model", "qwen35"]).model == "qwen35"
    assert parser.parse_args(["--model", "gpt2"]).model == "gpt2"
    assert parser.parse_args([]).compile is True
    assert parser.parse_args(["--no-compile"]).compile is False
    assert parser.parse_args(["--compile"]).compile is True


def test_reference_runner_has_no_smol_infer_engine_imports() -> None:
    source_path = ROOT / "references" / "models" / "run.py"
    source = source_path.read_text()
    tree = ast.parse(source, filename=str(source_path))
    imported_modules = {
        alias.name.split(".", 1)[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imported_modules.update(
        node.module.split(".", 1)[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        if node.module is not None
    )
    assert "nn" not in imported_modules
    assert "smol_infer" not in imported_modules
    assert "smol-infer" not in source


def test_reference_package_exports_are_importable() -> None:
    assert set(gpt2.__all__) == {
        "Block",
        "CausalSelfAttention",
        "GPT",
        "GPT2Inference",
        "GPTConfig",
        "KV",
        "KVCache",
        "MLP",
    }
    assert set(qwen35.__all__) == {
        "Block",
        "DenseMLP",
        "DeltaNetCache",
        "GatedDeltaNet",
        "GemmaRMSNorm",
        "InferenceCache",
        "KVCache",
        "Model",
        "ModelConfig",
        "Qwen35",
        "Qwen3_5",
        "RMSNorm",
        "RMSNormGated",
        "RotaryEmbedding",
        "SelfAttention",
    }
    for package in (gpt2, qwen35):
        for name in package.__all__:
            assert hasattr(package, name)


def test_qwen35_gemma_rms_norm_preserves_input_dtype() -> None:
    norm = qwen35.GemmaRMSNorm(4)

    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        output = norm(torch.ones((2, 4), dtype=dtype))

        assert output.dtype == dtype


def test_gpt2_generate_stream_matches_generate() -> None:
    torch.manual_seed(0)
    model = gpt2.GPT(
        gpt2.GPTConfig(
            context_length=8,
            vocab_size=7,
            num_layers=1,
            embd_size=4,
            num_heads=1,
        )
    )
    input_ids = torch.tensor([[1, 2]], dtype=torch.long)

    streamed = list(model.generate_stream(input_ids, max_new_tokens=3))
    generated = model.generate(input_ids, max_new_tokens=3)

    assert [token_id for token_id, _ in streamed] == [
        int(sequence[0, -1]) for _, sequence in streamed
    ]
    assert torch.equal(generated, streamed[-1][1])
    assert torch.equal(model.generate(input_ids, max_new_tokens=0), input_ids)


def test_reference_cli_decodes_accumulated_stream_text(
    monkeypatch, capsys
) -> None:
    class Tokenizer:
        def __init__(self) -> None:
            self.decoded: list[list[int]] = []

        def __call__(self, _prompt: str, **_kwargs: object) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.tensor([[1, 2]], dtype=torch.long)}

        def decode(self, values: list[int], **_kwargs: object) -> str:
            self.decoded.append(values)
            return "" if values == [7] else "answer"

    tokenizer = Tokenizer()

    class Model:
        def generate_stream(
            self, input_ids: torch.Tensor, max_new_tokens: int, **_kwargs: object
        ):
            generated = input_ids
            for token_id in (7, 8)[:max_new_tokens]:
                generated = torch.cat(
                    (generated, torch.tensor([[token_id]], dtype=torch.long)), dim=1
                )
                yield token_id, generated

    monkeypatch.setattr(reference_runner, "load_reference_model", lambda *_args: Model())
    monkeypatch.setattr(reference_runner, "load_tokenizer", lambda *_args: tokenizer)

    args = reference_runner.build_parser().parse_args(
        [
            "--model", "gpt2", "--max-new-tokens", "2", "--device", "cpu",
            "--no-compile",
        ]
    )
    assert reference_runner.run(args) == 0

    output = capsys.readouterr().out
    assert output.startswith("answer\nGenerated 2 tokens in ")
    assert tokenizer.decoded == [[7], [7, 8]]

    empty_args = reference_runner.build_parser().parse_args(
        [
            "--model", "gpt2", "--max-new-tokens", "0", "--device", "cpu",
            "--no-compile",
        ]
    )
    assert reference_runner.run(empty_args) == 0
    assert capsys.readouterr().out.startswith("\nGenerated 0 tokens in ")


def test_reference_runner_compiles_loaded_models(monkeypatch) -> None:
    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.forward_calls = 0
            self.eval()

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            self.forward_calls += 1
            return input_ids

        def generate_stream(self, input_ids: torch.Tensor, **_kwargs: object):
            self(input_ids)
            generated = torch.cat(
                (input_ids, torch.tensor([[2]], dtype=torch.long)), dim=1
            )
            yield 2, generated

    class Tokenizer:
        def __call__(self, _prompt: str, **_kwargs: object) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.tensor([[1]], dtype=torch.long)}

        def decode(self, _values: list[int], **_kwargs: object) -> str:
            return "answer"

    loaded: list[tuple[str, Model]] = []
    compile_calls: list[tuple[Any, bool]] = []
    compiled_forward_calls: list[Any] = []

    def load_model(model_name: str, _checkpoint: str, _device: torch.device) -> Model:
        model = Model()
        loaded.append((model_name, model))
        return model

    def compile_model(forward: Any, *, dynamic: bool) -> Any:
        compile_calls.append((forward, dynamic))

        def compiled_forward(*args: object, **kwargs: object):
            compiled_forward_calls.append(forward)
            return forward(*args, **kwargs)

        return compiled_forward

    monkeypatch.setattr(reference_runner, "load_reference_model", load_model)
    monkeypatch.setattr(reference_runner, "load_tokenizer", lambda *_args: Tokenizer())
    monkeypatch.setattr(reference_runner.torch, "compile", compile_model)

    parser = reference_runner.build_parser()
    for model_name in ("qwen35", "gpt2"):
        args = parser.parse_args(
            ["--model", model_name, "--max-new-tokens", "1", "--device", "cpu"]
        )
        assert reference_runner.run(args) == 0

    assert [name for name, _ in loaded] == ["qwen35", "gpt2"]
    assert [dynamic for _, dynamic in compile_calls] == [True, True]
    assert [forward.__self__ for forward, _ in compile_calls] == [
        model for _, model in loaded
    ]
    assert [forward.__self__ for forward in compiled_forward_calls] == [
        model for _, model in loaded for _ in range(2)
    ]
    assert [model.forward_calls for _, model in loaded] == [2, 2]
    assert all(not model.training for _, model in loaded)


def test_reference_runner_warmup_is_unmeasured_and_preserves_rng(
    monkeypatch, capsys
) -> None:
    events: list[str] = []

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.generated_tokens: list[int] = []
            self.requested_tokens: list[int] = []
            self.eval()

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            events.append("forward")
            return input_ids

        def generate_stream(
            self, input_ids: torch.Tensor, max_new_tokens: int, **_kwargs: object
        ):
            events.append("stream")
            self.requested_tokens.append(max_new_tokens)
            self(input_ids)
            generated = input_ids
            for _ in range(max_new_tokens):
                token_id = int(torch.randint(2, 10, (1,)).item())
                self.generated_tokens.append(token_id)
                generated = torch.cat(
                    (generated, torch.tensor([[token_id]], dtype=torch.long)), dim=1
                )
                yield token_id, generated

    class Tokenizer:
        def __init__(self) -> None:
            self.decode_calls = 0

        def __call__(self, _prompt: str, **_kwargs: object) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.tensor([[1]], dtype=torch.long)}

        def decode(self, _values: list[int], **_kwargs: object) -> str:
            self.decode_calls += 1
            return "answer"

    loaded: list[Model] = []
    tokenizers: list[Tokenizer] = []

    def load_model(_model_name: str, _checkpoint: str, _device: torch.device) -> Model:
        model = Model()
        loaded.append(model)
        return model

    def load_tokenizer(_checkpoint: str) -> Tokenizer:
        tokenizer = Tokenizer()
        tokenizers.append(tokenizer)
        return tokenizer

    def compile_model(forward: Any, *, dynamic: bool) -> Any:
        assert dynamic is True
        events.append("compile")

        def compiled_forward(*args: object, **kwargs: object):
            events.append("compiled-forward")
            return forward(*args, **kwargs)

        return compiled_forward

    def perf_counter() -> float:
        events.append("timer")
        return float(events.count("timer"))

    monkeypatch.setattr(reference_runner, "load_reference_model", load_model)
    monkeypatch.setattr(reference_runner, "load_tokenizer", load_tokenizer)
    monkeypatch.setattr(reference_runner.torch, "compile", compile_model)
    monkeypatch.setattr(reference_runner.time, "perf_counter", perf_counter)

    torch.manual_seed(123)
    parser = reference_runner.build_parser()
    compiled_args = parser.parse_args(
        ["--model", "gpt2", "--max-new-tokens", "3", "--device", "cpu"]
    )
    assert reference_runner.run(compiled_args) == 0

    first_timer = events.index("timer")
    second_timer = events.index("timer", first_timer + 1)
    assert events[:first_timer].count("stream") == 1
    assert events[first_timer + 1:second_timer].count("stream") == 1
    assert events.index("compile") < first_timer
    assert loaded[0].requested_tokens == [1, 3]
    assert tokenizers[0].decode_calls == 3
    compiled_model = loaded[0]
    assert compiled_model.generated_tokens[0] == compiled_model.generated_tokens[1]
    assert capsys.readouterr().out.startswith("answer\nGenerated 3 tokens in 1.00s (3.0 tok/s)")

    events.clear()
    torch.manual_seed(123)
    eager_args = parser.parse_args(
        [
            "--model", "gpt2", "--max-new-tokens", "3", "--device", "cpu",
            "--no-compile",
        ]
    )
    assert reference_runner.run(eager_args) == 0

    assert events.index("timer") < events.index("stream")
    assert events.count("stream") == 1
    assert "compile" not in events
    assert "compiled-forward" not in events
    assert loaded[1].requested_tokens == [3]
    assert loaded[1].generated_tokens == compiled_model.generated_tokens[1:]
    assert tokenizers[1].decode_calls == 3
    assert capsys.readouterr().out.startswith("answer\nGenerated 3 tokens in 1.00s (3.0 tok/s)")
