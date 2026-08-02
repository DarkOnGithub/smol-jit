from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from nn.models import (
    GPT,
    GPT2StateDictError,
    GPTConfig,
    LoadReport,
    load_gpt2_pretrained,
    load_gpt2_state_dict,
)


def _model(*, dtype: Any = np.float32) -> GPT:
    return GPT(
        GPTConfig(vocab_size=32, context_length=8, num_layers=2, embd_size=8, num_heads=2),
        dtype=dtype,
    )


def _source_state(model: GPT) -> dict[str, Any]:
    result: dict[str, Any] = {}
    tied: np.ndarray | None = None
    for key, parameter in model.state_dict().items():
        if key == "lm_head.weight":
            assert tied is not None
            result[key] = tied.copy()
            continue
        destination = np.arange(np.prod(parameter.shape), dtype=np.float32).reshape(parameter.shape)
        if key == "transformer.wte.weight":
            tied = destination
        if any(
            key.endswith(suffix)
            for suffix in (".attn.c_attn.weight", ".attn.c_proj.weight", ".mlp.c_fc.weight", ".mlp.c_proj.weight")
        ):
            destination = destination.T
        result[key] = destination
    return result


def _value(model: GPT, key: str) -> np.ndarray:
    value = model.state_dict()[key].node.attrs["value"]
    return np.asarray(value)


class _TorchLike:
    def __init__(self, value: np.ndarray) -> None:
        self.value = value

    def detach(self) -> _TorchLike:
        return self

    def cpu(self) -> _TorchLike:
        return self

    def numpy(self) -> np.ndarray:
        return self.value


def test_every_hf_key_maps_and_conv1d_weights_transpose() -> None:
    model = _model(dtype=np.dtype(np.float16))
    source = _source_state(model)
    source["transformer.wpe.weight"] = _TorchLike(source["transformer.wpe.weight"])

    report = load_gpt2_state_dict(model, source)

    assert isinstance(report, LoadReport)
    assert report.loaded == tuple(model.state_dict())
    assert not report.missing and not report.unexpected
    assert model.transformer.wte.weight is model.lm_head.weight
    for key, hf_value in source.items():
        original = hf_value.value if isinstance(hf_value, _TorchLike) else hf_value
        expected = original.T if key.endswith((".attn.c_attn.weight", ".attn.c_proj.weight", ".mlp.c_fc.weight", ".mlp.c_proj.weight")) else original
        np.testing.assert_array_equal(_value(model, key), expected.astype(np.float16))
    assert _value(model, "transformer.wte.weight").flags.c_contiguous


def test_ignored_buffers_and_explicit_non_strict_report() -> None:
    model = _model()
    source = _source_state(model)
    source.update(
        {
            "transformer.h.0.attn.bias": np.zeros((1,), dtype=np.float32),
            "transformer.h.0.attn.masked_bias": np.zeros((1,), dtype=np.float32),
            "not_a_gpt2_key": np.zeros((1,), dtype=np.float32),
        }
    )
    source.pop("transformer.ln_f.bias")

    report = load_gpt2_state_dict(model, source, strict=False)

    assert report.missing == ("transformer.ln_f.bias",)
    assert report.unexpected == ("not_a_gpt2_key",)
    assert report.ignored == (
        "transformer.h.0.attn.bias",
        "transformer.h.0.attn.masked_bias",
    )

    with pytest.raises(GPT2StateDictError) as error:
        load_gpt2_state_dict(_model(), source)
    assert error.value.report == report


@pytest.mark.parametrize("kind", ["shape", "tied"])
def test_invalid_mapping_is_transactional(kind: str) -> None:
    model = _model()
    source = _source_state(model)
    before = dict(model.state_dict())
    if kind == "shape":
        source["transformer.h.0.mlp.c_fc.bias"] = np.zeros((31,), dtype=np.float32)
    else:
        source["lm_head.weight"] = np.ones_like(source["lm_head.weight"])

    with pytest.raises(ValueError, match="shape mismatch|tied GPT-2 weights"):
        load_gpt2_state_dict(model, source)

    after = model.state_dict()
    assert all(after[key] is before[key] for key in before)


def test_unknown_shape_is_reported_before_model_mutation() -> None:
    model = _model()
    source = _source_state(model)
    source["transformer.h.0.attn.c_proj.weight"] = np.zeros((8, 9), dtype=np.float32)
    block = cast(Any, model.transformer.h[0])
    original = block.attn.c_proj.weight

    with pytest.raises(ValueError, match="transformer.h.0.attn.c_proj.weight"):
        load_gpt2_state_dict(model, source)
    assert block.attn.c_proj.weight is original


def test_pretrained_wrapper_reads_local_config_and_lazily_maps_external_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = {"n_positions": 8, "vocab_size": 32, "n_layer": 2, "n_embd": 8, "n_head": 2}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    external_source = _source_state(_model())
    calls: list[str] = []

    class FakeConfig:
        def to_dict(self) -> dict[str, int]:
            return config

    class FakeExternalModel:
        config = FakeConfig()

        def state_dict(self) -> dict[str, np.ndarray]:
            return external_source

    class FakeExternalClass:
        @classmethod
        def from_pretrained(cls, name: str) -> FakeExternalModel:
            calls.append(name)
            return FakeExternalModel()

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(GPT2LMHeadModel=FakeExternalClass))
    loaded = load_gpt2_pretrained(tmp_path)

    assert calls == [str(tmp_path)]
    assert loaded.config == GPTConfig.from_hf_config(config)
    assert loaded.device == loaded.transformer.device == "cpu"
    assert loaded.transformer.wte.weight is loaded.lm_head.weight
    np.testing.assert_array_equal(_value(loaded, "transformer.wte.weight"), external_source["transformer.wte.weight"])
    assert all(parameter.device == "cpu" for parameter in loaded.state_dict().values())


def test_pretrained_wrapper_constructs_gpu_specs_from_synthetic_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = {"n_positions": 8, "vocab_size": 32, "n_layer": 2, "n_embd": 8, "n_head": 2}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    external_source = _source_state(_model())

    class FakeExternalModel:
        config = types.SimpleNamespace(to_dict=lambda: config)

        def state_dict(self) -> dict[str, np.ndarray]:
            return external_source

    class FakeExternalClass:
        @classmethod
        def from_pretrained(cls, name: str) -> FakeExternalModel:
            return FakeExternalModel()

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(GPT2LMHeadModel=FakeExternalClass))
    loaded = load_gpt2_pretrained(tmp_path, device="gpu")

    assert loaded.device == loaded.transformer.device == "gpu"
    assert all(parameter.device == "gpu" for parameter in loaded.state_dict().values())
    assert loaded.transformer.wte.weight is loaded.lm_head.weight
    np.testing.assert_array_equal(_value(loaded, "transformer.wte.weight"), external_source["transformer.wte.weight"])


def test_pretrained_wrapper_rejects_invalid_device() -> None:
    with pytest.raises(ValueError, match="expected exactly 'cpu' or 'gpu'"):
        load_gpt2_pretrained("gpt2", device="tpu")  # type: ignore[arg-type]
