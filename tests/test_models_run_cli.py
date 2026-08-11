from __future__ import annotations

import sys
from collections import UserDict
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run as cli
from run import build_parser


def test_gpu_device_is_opt_in_and_cpu_remains_default() -> None:
    parser = build_parser()
    assert parser.parse_args([]).device == "cpu"
    assert parser.parse_args(["--device", "gpu"]).device == "gpu"


def test_cli_rejects_unknown_device_at_argument_boundary() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--device", "tpu"])


def test_model_defaults_and_checkpoint_resolution() -> None:
    parser = build_parser()
    args = parser.parse_args([])
    assert args.model == "gpt2"
    assert args.cache_capacity == 1024
    assert cli.resolve_checkpoint(args.model, args.checkpoint) == "gpt2"
    assert cli.resolve_checkpoint("qwen35", None) == "Qwen/Qwen3.5-0.8B"
    assert cli.resolve_checkpoint("qwen35", "local-qwen") == "local-qwen"


@pytest.mark.parametrize(
    "encoded",
    [
        np.asarray([3, 4], dtype=np.int64),
        {"input_ids": [[3, 4]]},
        UserDict({"input_ids": [[3, 4]]}),
        [[3, 4]],
    ],
)
def test_qwen_chat_template_fallback_and_prompt_normalization(encoded: object) -> None:
    class Tokenizer:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []
            self.eos_token_id = 248044
            self.get_vocab = lambda: {"<|im_end|>": 12}

        def apply_chat_template(self, _messages: object, **kwargs: object) -> object:
            self.calls.append(kwargs)
            if "enable_thinking" in kwargs:
                raise TypeError("old tokenizer")
            return encoded

    tokenizer = Tokenizer()
    prompt_ids = cli.encode_qwen_prompt(tokenizer, "hello")
    np.testing.assert_array_equal(prompt_ids, np.asarray([3, 4], dtype=np.int64))
    assert prompt_ids.ndim == 1
    assert prompt_ids.dtype == np.int64
    assert "enable_thinking" in tokenizer.calls[0]
    assert "enable_thinking" not in tokenizer.calls[1]

    assert cli.qwen_stop_tokens(tokenizer) == [12, 248045, 248044]


def test_qwen_dispatch_passes_runner_options_and_decodes_generated_ids(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from nn import models

    class Tokenizer:
        eos_token_id = 22

        def apply_chat_template(self, _messages: object, **_kwargs: object) -> list[list[int]]:
            return [[10, 11]]

        def get_vocab(self) -> dict[str, int]:
            return {"<|im_end|>": 20, "<|im_start|>": 21, "<|endoftext|>": 22}

        def decode(self, values: list[int], **_kwargs: object) -> str:
            assert values == [12]
            return "answer"

    calls: dict[str, object] = {}
    model = object()

    class FakeQwenRunner:
        def __init__(self, loaded_model: object, **kwargs: object) -> None:
            assert loaded_model is model
            calls["runner"] = kwargs

        def generate(self, prompt_ids: np.ndarray, **kwargs: object) -> np.ndarray:
            calls["prompt"] = prompt_ids
            calls["generate"] = kwargs
            callback = cast(Callable[[int], None], kwargs["on_token"])
            assert callable(callback)
            callback(12)
            return np.asarray([10, 11, 12], dtype=np.int64)

        def close(self) -> None:
            calls["closed"] = True

    monkeypatch.setattr(models, "Qwen35Runner", FakeQwenRunner)
    monkeypatch.setattr(
        models,
        "load_qwen_pretrained",
        lambda checkpoint, **kwargs: calls.update(
            checkpoint=checkpoint, load=kwargs
        )
        or model,
    )
    monkeypatch.setattr(cli, "load_tokenizer", lambda *_args, **_kwargs: Tokenizer())
    args = build_parser().parse_args(
        [
            "--model",
            "qwen35",
            "--checkpoint",
            "local-qwen",
            "--max-new-tokens",
            "3",
            "--temperature",
            "0.5",
            "--top-k",
            "7",
            "--seed",
            "9",
            "--dtype",
            "float16",
            "--max-complexity",
            "11",
            "--replay",
            "required",
            "--device",
            "cpu",
            "--cache-capacity",
            "17",
            "--no-progress",
        ]
    )

    assert cli.run(args) == 0
    assert calls["checkpoint"] == "local-qwen"
    assert calls["load"] == {
        "cache_capacity": 17,
        "dtype": np.float16,
        "device": "cpu",
    }
    assert calls["runner"] == {
        "max_complexity": 11,
        "replay": "required",
        "device": "cpu",
    }
    np.testing.assert_array_equal(calls["prompt"], np.asarray([10, 11], dtype=np.int64))
    generation = cast(dict[str, object], calls["generate"])
    assert generation["max_new_tokens"] == 3
    assert generation["temperature"] == 0.5
    assert generation["top_k"] == 7
    assert generation["stop_tokens"] == [20, 21, 22]
    assert isinstance(generation["rng"], np.random.Generator)
    assert calls["closed"] is True
    output = capsys.readouterr().out
    assert output.startswith("Ready: qwen35 | cpu | float16")
    assert output.count("answer") == 1
    assert "Output:\nanswer\nGenerated" in output


def test_gpt2_dispatch_remains_the_existing_path(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from nn import models

    calls: dict[str, object] = {}

    class Tokenizer:
        def __call__(self, _prompt: str, **_kwargs: object) -> dict[str, list[int]]:
            return {"input_ids": [1, 2]}

        def decode(self, values: list[int], **_kwargs: object) -> str:
            calls["decoded"] = values
            return "gpt"

    class FakeGPTRunner:
        def __init__(self, model: object, **kwargs: object) -> None:
            calls["runner"] = (model, kwargs)

        def generate(self, prompt_ids: list[int], **kwargs: object) -> np.ndarray:
            calls["generation"] = (prompt_ids, kwargs)
            callback = cast(Callable[[int], None], kwargs["on_token"])
            assert callable(callback)
            callback(3)
            return np.asarray([1, 2, 3], dtype=np.int64)

        def close(self) -> None:
            calls["closed"] = True

    monkeypatch.setattr(models, "load_gpt2_pretrained", lambda *args, **kwargs: calls.update(load=(args, kwargs)) or object())
    monkeypatch.setattr(models, "GPT2Runner", FakeGPTRunner)
    monkeypatch.setattr(cli, "load_tokenizer", lambda *_args, **_kwargs: Tokenizer())
    args = build_parser().parse_args(["--seed", "4", "--no-progress"])

    assert cli.run(args) == 0
    assert calls["load"] == (("gpt2",), {"dtype": np.float32, "device": "cpu"})
    runner_call = cast(tuple[object, dict[str, object]], calls["runner"])
    assert runner_call[1] == {"max_complexity": 100, "replay": "auto", "device": "cpu"}
    assert calls["decoded"] == [3]
    assert calls["closed"] is True
    output = capsys.readouterr().out
    assert output.startswith("Ready: gpt2 | cpu | float32")
    assert "Output:\ngpt\nGenerated" in output


def test_gpt_cli_prints_newline_for_zero_generated_tokens(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from nn import models

    class Tokenizer:
        def __call__(self, _prompt: str, **_kwargs: object) -> dict[str, list[int]]:
            return {"input_ids": [1]}

        def decode(self, values: list[int], **_kwargs: object) -> str:
            assert values == []
            return ""

    class FakeRunner:
        def __init__(self, _model: object, **_kwargs: object) -> None:
            pass

        def generate(self, prompt_ids: list[int], **kwargs: object) -> np.ndarray:
            assert kwargs["max_new_tokens"] == 0
            callback = kwargs["on_token"]
            assert callable(callback)
            return np.asarray(prompt_ids, dtype=np.int64)

        def close(self) -> None:
            pass

    monkeypatch.setattr(models, "load_gpt2_pretrained", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(models, "GPT2Runner", FakeRunner)
    monkeypatch.setattr(cli, "load_tokenizer", lambda *_args, **_kwargs: Tokenizer())
    args = build_parser().parse_args(["--max-new-tokens", "0", "--no-progress"])

    assert cli.run(args) == 0
    output = capsys.readouterr().out
    assert output.startswith("Ready: gpt2 | cpu | float32")
    assert "Output:\n\nGenerated 0 tokens" in output


def test_stream_token_callback_recovers_from_empty_decode_and_emits_suffixes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    class Tokenizer:
        def __init__(self) -> None:
            self.calls: list[tuple[list[int], dict[str, object]]] = []
            self.fragments = ["", "visible", "visible text"]

        def decode(self, values: list[int], **kwargs: object) -> str:
            self.calls.append((values, kwargs))
            return self.fragments[len(self.calls) - 1]

    tokenizer = Tokenizer()
    callback = cli._stream_token_callback(tokenizer)
    callback(3)
    callback(4)
    callback(5)

    assert capsys.readouterr().out == "visible text"
    assert [values for values, _kwargs in tokenizer.calls] == [[3], [3, 4], [3, 4, 5]]
    assert all(
        kwargs == {
            "skip_special_tokens": True,
            "clean_up_tokenization_spaces": False,
        }
        for _values, kwargs in tokenizer.calls
    )
