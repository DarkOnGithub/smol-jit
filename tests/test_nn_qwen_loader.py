from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from nn.models import qwen_loader
from nn.models.qwen import Qwen35, Qwen35Config
from nn.models.qwen_loader import (
    QWEN_LANGUAGE_MODEL_PREFIX,
    QwenStateDictError,
    load_qwen_pretrained,
    load_qwen_state_dict,
)

ROOT = Path(__file__).resolve().parents[1]


def _config_dict() -> dict[str, Any]:
    return {
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "hidden_size": 12,
        "num_attention_heads": 3,
        "num_key_value_heads": 1,
        "num_hidden_layers": 2,
        "intermediate_size": 20,
        "vocab_size": 24,
        "max_position_embeddings": 16,
        "head_dim": 8,
        "layer_types": ["linear_attention", "full_attention"],
        "tie_word_embeddings": True,
        "rope_theta": 1000.0,
        "partial_rotary_factor": 0.5,
        "rms_norm_eps": 1e-6,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 3,
        "linear_value_head_dim": 2,
        "linear_conv_kernel_dim": 4,
    }


def _model() -> Qwen35:
    return Qwen35(Qwen35Config.from_dict(_config_dict()), cache_capacity=5)


def _arrays(model: Qwen35) -> dict[str, np.ndarray]:
    return {
        name: np.full(tuple(parameter.shape), index + 1, dtype=np.float32)
        for index, (name, parameter) in enumerate(model.state_dict().items())
    }


def _official_mapping(model: Qwen35) -> dict[str, np.ndarray]:
    return {
        QWEN_LANGUAGE_MODEL_PREFIX + name: value
        for name, value in _arrays(model).items()
    }


def _tensor_value(tensor: Any) -> np.ndarray:
    return np.asarray(tensor.node.attrs["value"])


def test_state_dict_mapping_reports_official_keys_and_ignored_auxiliaries() -> None:
    model = _model()
    mapping: dict[str, Any] = _official_mapping(model)
    mapping["model.visual.patch_embed.weight"] = np.zeros((2, 2), dtype=np.float32)
    mapping["model.language_model.mtp.layers.0.weight"] = np.zeros(
        (2, 2), dtype=np.float32
    )
    report = load_qwen_state_dict(model, mapping)
    assert report.loaded == tuple(model.state_dict())
    assert report.missing == ()
    assert report.unexpected == ()
    assert report.ignored == (
        "model.visual.patch_embed.weight",
        "model.language_model.mtp.layers.0.weight",
    )
    assert np.all(_tensor_value(model.state_dict()["embed_tokens.weight"]) == 1)


def test_state_dict_mapping_accepts_torch_like_values_and_no_lm_head() -> None:
    class TorchLike:
        def __init__(self, value: np.ndarray) -> None:
            self.value = value

        def detach(self) -> TorchLike:
            return self

        def cpu(self) -> TorchLike:
            return self

        def numpy(self) -> np.ndarray:
            return self.value

    model = _model()
    mapping: dict[str, Any] = _official_mapping(model)
    mapping[QWEN_LANGUAGE_MODEL_PREFIX + "embed_tokens.weight"] = TorchLike(
        mapping[QWEN_LANGUAGE_MODEL_PREFIX + "embed_tokens.weight"]
    )
    mapping["lm_head.weight"] = np.zeros((24, 12), dtype=np.float32)
    with pytest.raises(QwenStateDictError) as raised:
        load_qwen_state_dict(model, mapping)
    assert "lm_head.weight" in raised.value.report.unexpected


@pytest.mark.parametrize(
    "mutation, message",
    [
        ("missing", "missing keys"),
        ("unexpected", "unexpected keys"),
        ("shape", "shape mismatch"),
        ("duplicate", "duplicate normalized"),
        ("integer", "floating point"),
    ],
)
def test_state_dict_validation_is_transactional(
    mutation: str, message: str
) -> None:
    model = _model()
    before = {name: id(value) for name, value in model.state_dict().items()}
    mapping = _official_mapping(model)
    first = QWEN_LANGUAGE_MODEL_PREFIX + "embed_tokens.weight"
    if mutation == "missing":
        mapping.pop(first)
    elif mutation == "unexpected":
        mapping["model.language_model.not_a_parameter"] = np.zeros((1,), dtype=np.float32)
    elif mutation == "shape":
        mapping[first] = np.zeros((1, 1), dtype=np.float32)
    elif mutation == "duplicate":
        mapping["embed_tokens.weight"] = mapping[first]
    else:
        mapping[first] = np.zeros((24, 12), dtype=np.int64)
    with pytest.raises(QwenStateDictError, match=message) as raised:
        load_qwen_state_dict(model, mapping)
    assert {name: id(value) for name, value in model.state_dict().items()} == before
    if mutation == "shape":
        assert "embed_tokens.weight" in raised.value.report.missing
        assert "embed_tokens.weight" not in raised.value.report.loaded
        assert raised.value.report.unexpected == ()
    if mutation == "missing":
        assert "embed_tokens.weight" in raised.value.report.missing
        assert set(raised.value.report.loaded) == set(model.state_dict()) - {
            "embed_tokens.weight"
        }


def _write_config(root: Path) -> None:
    (root / "config.json").write_text(json.dumps(_config_dict()), encoding="utf-8")


def _write_checkpoint(root: Path, *, indexed: bool, bf16: bool = True) -> dict[str, np.ndarray]:
    _write_config(root)
    model = _model()
    arrays = _arrays(model)
    raw = {QWEN_LANGUAGE_MODEL_PREFIX + name: value for name, value in arrays.items()}
    raw["model.visual.patch_embed.weight"] = np.zeros((2, 2), dtype=np.float32)
    raw["model.language_model.mtp.layers.0.weight"] = np.zeros((2, 2), dtype=np.float32)
    tensors = {
        key: torch.from_numpy(value).to(torch.bfloat16 if bf16 else torch.float32)
        for key, value in raw.items()
    }
    if indexed:
        items = list(tensors.items())
        shards = (dict(items[::2]), dict(items[1::2]))
        filenames = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
        weight_map: dict[str, str] = {}
        for shard, filename in zip(shards, filenames, strict=True):
            save_file(shard, str(root / filename))
            weight_map.update({key: filename for key in shard})
        (root / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
        )
    else:
        save_file(tensors, str(root / "model.safetensors"))
    return arrays


def test_pretrained_indexed_bfloat16_stream_loads_and_ignores_auxiliaries(
    tmp_path: Path,
) -> None:
    expected = _write_checkpoint(tmp_path, indexed=True)
    model = load_qwen_pretrained(tmp_path, cache_capacity=5, dtype=np.float32)
    for name, value in expected.items():
        np.testing.assert_allclose(_tensor_value(model.state_dict()[name]), value, atol=2e-2)


def test_pretrained_single_file_and_hf_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    expected = _write_checkpoint(tmp_path, indexed=False, bf16=False)
    monkeypatch.setattr(qwen_loader, "_snapshot_download", lambda repo: tmp_path)
    model = load_qwen_pretrained("Qwen/test", cache_capacity=5, dtype=np.float16)
    np.testing.assert_allclose(
        _tensor_value(model.state_dict()["norm.weight"]), expected["norm.weight"], atol=1e-3
    )
    assert model.dtype == np.dtype(np.float16)


def test_manifest_shape_failure_precedes_model_or_tensor_materialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_config(tmp_path)
    model = _model()
    arrays = _arrays(model)
    key = QWEN_LANGUAGE_MODEL_PREFIX + "embed_tokens.weight"
    tensors = {key: torch.zeros((1, 1), dtype=torch.bfloat16)}
    save_file(tensors, str(tmp_path / "model.safetensors"))
    streamed = False
    constructed = False

    def fail_stream(*args: Any, **kwargs: Any) -> None:
        nonlocal streamed
        streamed = True
        raise AssertionError("tensor materialization started")

    def fail_model(*args: Any, **kwargs: Any) -> None:
        nonlocal constructed
        constructed = True
        raise AssertionError("model construction started")

    monkeypatch.setattr(qwen_loader, "_stream_expected", fail_stream)
    monkeypatch.setattr(qwen_loader, "Qwen35", fail_model)
    with pytest.raises(QwenStateDictError, match="shape mismatch"):
        load_qwen_pretrained(tmp_path, cache_capacity=5)
    assert not streamed
    assert not constructed
    assert arrays["embed_tokens.weight"].shape == (24, 12)


def test_manifest_rejects_duplicate_normalized_key_and_path_escape(tmp_path: Path) -> None:
    _write_config(tmp_path)
    model = _model()
    value = torch.zeros(tuple(model.state_dict()["embed_tokens.weight"].shape))
    save_file(
        {
            "model.language_model.embed_tokens.weight": value,
            "embed_tokens.weight": value.clone(),
        },
        str(tmp_path / "model-00001.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.language_model.embed_tokens.weight": "model-00001.safetensors",
                    "embed_tokens.weight": "model-00001.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(QwenStateDictError, match="duplicate normalized"):
        load_qwen_pretrained(tmp_path, cache_capacity=5)

    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"embed_tokens.weight": "../escape.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(QwenStateDictError, match="escapes"):
        load_qwen_pretrained(tmp_path, cache_capacity=5)


@pytest.mark.parametrize(
    "relative",
    [None, "", "/tmp/escape.safetensors", "../escape.safetensors", "escape.bin"],
)
def test_safe_child_rejects_invalid_local_shard_paths(
    tmp_path: Path, relative: Any
) -> None:
    with pytest.raises(QwenStateDictError):
        qwen_loader._safe_child(tmp_path, relative)


def test_safe_child_rejects_local_external_symlink(tmp_path: Path) -> None:
    root = tmp_path / "snapshot"
    external = tmp_path / "blobs"
    root.mkdir()
    external.mkdir()
    blob = external / "hash-without-suffix"
    save_file({"weight": torch.zeros((2,))}, str(blob))
    (root / "model.safetensors").symlink_to(blob)

    with pytest.raises(QwenStateDictError, match="escapes"):
        qwen_loader._safe_child(root, "model.safetensors")


@pytest.mark.parametrize("indexed", [False, True])
def test_trusted_remote_external_symlink_manifest_and_header_work(
    tmp_path: Path, indexed: bool
) -> None:
    root = tmp_path / "snapshots" / "revision"
    blobs = tmp_path / "blobs"
    root.mkdir(parents=True)
    blobs.mkdir()
    blob = blobs / "hash-without-safetensors-suffix"
    save_file({"weight": torch.zeros((2,))}, str(blob))
    if indexed:
        (root / "model-00001-of-00001.safetensors").symlink_to(blob)
        (root / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "weight": "model-00001-of-00001.safetensors",
                    }
                }
            ),
            encoding="utf-8",
        )
    else:
        (root / "model.safetensors").symlink_to(blob)

    key_to_path, headers = qwen_loader._manifest(root, trusted_remote=True)
    assert key_to_path["weight"] == blob.resolve()
    assert headers["weight"] == ((2,), "F32")


def test_trusted_remote_provenance_is_only_set_by_snapshot_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = qwen_loader._resolve_checkpoint(tmp_path)
    assert local.root == tmp_path.resolve()
    assert local.trusted_remote is False

    remote_root = tmp_path / "remote"
    remote_root.mkdir()
    monkeypatch.setattr(qwen_loader, "_snapshot_download", lambda _repo: remote_root)
    remote = qwen_loader._resolve_checkpoint("Qwen/test")
    assert remote.root == remote_root.resolve()
    assert remote.trusted_remote is True


def test_index_manifest_rejects_extra_missing_and_cross_assigned_headers(
    tmp_path: Path,
) -> None:
    _write_config(tmp_path)
    model = _model()
    value = torch.zeros(tuple(model.state_dict()["embed_tokens.weight"].shape))
    save_file(
        {
            "model.language_model.embed_tokens.weight": value,
            "unindexed.extra": torch.zeros((1,)),
        },
        str(tmp_path / "shard-a.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.language_model.embed_tokens.weight": "shard-a.safetensors"
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(QwenStateDictError, match="unindexed header"):
        load_qwen_pretrained(tmp_path, cache_capacity=5)

    save_file(
        {"model.language_model.embed_tokens.weight": value},
        str(tmp_path / "shard-a.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.language_model.embed_tokens.weight": "shard-a.safetensors",
                    "norm.weight": "shard-a.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(QwenStateDictError, match="absent from shard"):
        load_qwen_pretrained(tmp_path, cache_capacity=5)

    save_file(
        {"first": torch.zeros((1,)), "second": torch.zeros((1,))},
        str(tmp_path / "shard-b.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "first": "shard-a.safetensors",
                    "second": "shard-b.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(QwenStateDictError, match="unindexed header"):
        load_qwen_pretrained(tmp_path, cache_capacity=5)


def test_index_discovery_rejects_standard_plus_extra_indexes(tmp_path: Path) -> None:
    _write_config(tmp_path)
    for name in ("model.safetensors.index.json", "extra.safetensors.index.json"):
        (tmp_path / name).write_text(json.dumps({"weight_map": {}}), encoding="utf-8")
    with pytest.raises(QwenStateDictError, match="multiple safetensors indexes"):
        load_qwen_pretrained(tmp_path, cache_capacity=5)


def test_production_missing_and_unexpected_fail_before_model_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_config(tmp_path)
    model = _model()
    arrays = _arrays(model)
    save_file(
        {QWEN_LANGUAGE_MODEL_PREFIX + "embed_tokens.weight": torch.from_numpy(arrays["embed_tokens.weight"])},
        str(tmp_path / "model.safetensors"),
    )
    constructed = False

    def fail_model(*args: Any, **kwargs: Any) -> None:
        nonlocal constructed
        constructed = True
        raise AssertionError("production constructed a model for an invalid manifest")

    monkeypatch.setattr(qwen_loader, "Qwen35", fail_model)
    with pytest.raises(QwenStateDictError) as missing:
        load_qwen_pretrained(tmp_path, cache_capacity=5)
    assert missing.value.report.missing
    assert not constructed

    all_tensors = {
        QWEN_LANGUAGE_MODEL_PREFIX + name: torch.from_numpy(value)
        for name, value in arrays.items()
    }
    all_tensors["model.language_model.not_a_parameter"] = torch.zeros((1,))
    save_file(all_tensors, str(tmp_path / "model.safetensors"))
    with pytest.raises(QwenStateDictError) as unexpected:
        load_qwen_pretrained(tmp_path, cache_capacity=5)
    assert "model.language_model.not_a_parameter" in unexpected.value.report.unexpected
    assert not constructed


def test_loader_has_no_transformers_or_reference_imports() -> None:
    source = (ROOT / "src" / "nn" / "models" / "qwen_loader.py").read_text()
    assert "import transformers" not in source
    assert "references.models" not in source
