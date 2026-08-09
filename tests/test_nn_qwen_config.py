from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from nn.models import Qwen35Config
from nn.models.qwen import QWEN_RECURRENT_STATE_DTYPE, QWEN_SUPPORTED_EXECUTION_DTYPES

FIXTURE = Path(__file__).parent / "fixtures" / "qwen35_0.8b_config.json"
ENGINE_CONFIG = FIXTURE.parents[2] / "src" / "nn" / "models" / "qwen.py"


def _live_config() -> Qwen35Config:
    return Qwen35Config.from_config_file(FIXTURE)


def test_engine_config_does_not_import_reference_or_pytorch_model() -> None:
    source = ENGINE_CONFIG.read_text(encoding="utf-8")
    assert "references.models" not in source
    assert "import torch" not in source
    assert "nn.models" not in source


def _tiny_config_dict() -> dict[str, object]:
    return {
        "architectures": ["Qwen3_5ForCausalLM"],
        "hidden_size": 12,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_hidden_layers": 4,
        "intermediate_size": 24,
        "vocab_size": 32,
        "max_position_embeddings": 16,
        "head_dim": 8,
        "model_type": "qwen3_5_text",
        "tie_word_embeddings": True,
        "rope_theta": 1000.0,
        "partial_rotary_factor": 0.5,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 6,
        "linear_conv_kernel_dim": 3,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 1000.0,
            "partial_rotary_factor": 0.5,
        },
        "torch_dtype": "float32",
    }


def test_live_qwen35_0_8b_contract_and_state_shapes() -> None:
    config = _live_config()

    assert config.layer_types == (
        ("linear_attention",) * 3 + ("full_attention",)
    ) * 6
    assert config.hidden_size == 1024
    assert config.num_attention_heads == 8
    assert config.head_dim == 256
    assert config.head_dim != config.hidden_size // config.num_attention_heads
    assert config.num_key_value_heads == 2
    assert config.linear_num_key_heads == 16
    assert config.linear_num_value_heads == 16
    assert config.linear_key_head_dim == 128
    assert config.linear_value_head_dim == 128
    assert config.intermediate_size == 3584
    assert config.vocab_size == 248320
    assert config.max_position_embeddings == 262144
    assert config.context_length == config.max_context == config.semantic_max_context == 262144
    assert config.rotary_dim == 64
    assert config.rms_norm_eps == 1e-6
    assert config.torch_dtype == "bfloat16"
    assert config.dtype == "bfloat16"
    assert config.attention_dropout == 0
    assert config.attn_output_gate is True
    assert config.full_attention_interval == 4
    assert config.mlp_only_layers == ()
    assert not hasattr(config, "mamba_ssm_dtype")
    assert not hasattr(config, "mamba_dtype")
    assert config.mrope_interleaved is True
    assert config.mrope_section == (11, 11, 10)
    assert config.mtp_num_hidden_layers == 1
    assert config.mtp_use_dedicated_embeddings is False
    assert config.mtp_metadata_keys == (
        "mtp_num_hidden_layers",
        "mtp_use_dedicated_embeddings",
    )
    assert config.tie_word_embeddings is True
    assert config.use_cache is True
    assert config.eos_token_id == 248044
    assert config.initializer_range == 0.02
    assert config.transformers_version == "4.57.0.dev0"

    assert config.full_attention_kv_shape == (1, 2, 262144, 256)
    assert config.full_attention_kv_shape_for(32) == (1, 2, 32, 256)
    assert config.delta_state_shape == (1, 16, 128, 128)
    assert config.conv_history_shape == (1, 6144, 3)

    with pytest.raises(ValueError, match="cache_capacity"):
        config.full_attention_kv_shape_for(262145)
    with pytest.raises(FrozenInstanceError):
        config.max_position_embeddings = 4  # type: ignore[misc]


def test_unmodified_checked_live_config_object_parses_directly() -> None:
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    config = Qwen35Config.from_dict(raw)

    assert raw["architectures"] == ["Qwen3_5ForConditionalGeneration"]
    assert raw["image_token_id"] == 248056
    assert raw["video_token_id"] == 248057
    assert raw["vision_start_token_id"] == 248053
    assert raw["vision_end_token_id"] == 248054
    assert raw["transformers_version"] == "4.57.0.dev0"
    assert raw["vision_config"]["depth"] == 12
    assert raw["text_config"]["dtype"] == "bfloat16"
    assert raw["text_config"]["mamba_ssm_dtype"] == "float32"
    assert raw["text_config"]["rope_parameters"]["mrope_interleaved"] is True
    assert raw["text_config"]["rope_parameters"]["mrope_section"] == [11, 11, 10]
    assert "num_nextn_predict_layers" not in raw["text_config"]
    assert "mamba_dtype" not in raw["text_config"]
    assert config.rotary_dim == 64
    assert config.mrope_section == (11, 11, 10)
    section = config.mrope_section
    assert section is not None
    assert 2 * sum(section) == config.rotary_dim


def test_tiny_config_parses_aliases_and_normalizes_layers(tmp_path: Path) -> None:
    values = _tiny_config_dict()
    config = Qwen35Config.from_hf_config(values)

    assert isinstance(config.layer_types, tuple)
    assert config.delta_state_shape == (1, 4, 4, 6)
    assert config.conv_history_shape == (1, 40, 2)
    assert config.rotary_dim == 4

    config_path = tmp_path / "qwen_tiny_config.json"
    config_path.write_text(json.dumps(values), encoding="utf-8")
    config_from_file = Qwen35Config.from_config_file(config_path)
    assert config_from_file == config


def test_wrapped_identity_uses_strict_outer_and_text_allowlists() -> None:
    wrapped = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": _tiny_config_dict(),
    }
    assert Qwen35Config.from_dict(wrapped).layer_types == (
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    )

    text_architecture = wrapped["text_config"]
    assert isinstance(text_architecture, dict)
    text_architecture["architectures"] = ["Qwen3_5TextModel"]
    assert Qwen35Config.from_dict(wrapped).hidden_size == 12

    invalid_cases = [
        {**wrapped, "model_type": "qwen3_5_text"},
        {**wrapped, "architectures": ["Qwen3_5ForCausalLM"]},
        {**wrapped, "architectures": ["Qwen3_5ForConditionalGenerationExtra"]},
        {
            **wrapped,
            "text_config": {**_tiny_config_dict(), "model_type": "qwen3_5"},
        },
        {
            **wrapped,
            "text_config": {
                **_tiny_config_dict(),
                "architectures": ["Qwen3_5ForConditionalGeneration"],
            },
        },
    ]
    for values in invalid_cases:
        with pytest.raises((TypeError, ValueError), match="Qwen3.5|model_type|architectures"):
            Qwen35Config.from_dict(values)


@pytest.mark.parametrize("missing", ["model_type", "architectures"])
def test_text_only_identity_fields_are_required(missing: str) -> None:
    values = _tiny_config_dict()
    values.pop(missing)
    with pytest.raises(ValueError, match="Qwen3.5|identity"):
        Qwen35Config.from_dict(values)


@pytest.mark.parametrize("missing", ["tie_word_embeddings", "rope_theta", "partial_rotary_factor"])
def test_load_bearing_semantics_are_required(missing: str) -> None:
    values = _tiny_config_dict()
    values.pop(missing)
    if missing in {"rope_theta", "partial_rotary_factor"}:
        rope_parameters = values["rope_parameters"]
        assert isinstance(rope_parameters, dict)
        rope_parameters.pop(missing, None)
    with pytest.raises(ValueError, match=missing):
        Qwen35Config.from_dict(values)


@pytest.mark.parametrize("field", ["rope_theta", "partial_rotary_factor"])
def test_duplicate_rope_fields_must_agree(field: str) -> None:
    values = _tiny_config_dict()
    values[field] = 2000.0 if field == "rope_theta" else 0.25
    with pytest.raises(ValueError, match="conflicting"):
        Qwen35Config.from_dict(values)


def test_execution_dtype_contract_is_narrow_and_backend_selected() -> None:
    config = _live_config()
    assert QWEN_SUPPORTED_EXECUTION_DTYPES == {"float16", "float32", "bfloat16"}
    assert QWEN_RECURRENT_STATE_DTYPE == "float32"
    assert config.resolve_execution_dtype() == "bfloat16"
    assert config.kv_cache_dtype() == "bfloat16"
    assert config.conv_history_dtype() == "bfloat16"
    assert config.recurrent_state_dtype == "float32"

    assert config.resolve_execution_dtype("float32") == "float32"
    assert config.kv_cache_dtype("float32") == "float32"
    assert config.conv_history_dtype("float32") == "float32"
    assert config.recurrent_state_dtype == "float32"
    with pytest.raises(ValueError, match="execution dtype"):
        config.resolve_execution_dtype("float64")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("head_dim", None, "head_dim"),
        ("hidden_act", "gelu", "hidden_act"),
        ("attention_bias", True, "attention bias"),
        ("attention_dropout", 0.1, "attention_dropout"),
        ("attn_output_gate", False, "attn_output_gate"),
        ("full_attention_interval", 3, "full_attention_interval"),
        ("mlp_only_layers", [0], "mlp_only_layers"),
        (
            "mtp_use_dedicated_embeddings",
            True,
            "dedicated MTP embeddings",
        ),
        ("layer_types", ["linear_attention"], "exactly one entry"),
        ("layer_types", ["sparse_attention"] * 4, "exactly 'full_attention'"),
        ("partial_rotary_factor", 0.625, "even rotary dimension"),
        ("linear_num_value_heads", 3, "divisible by linear_num_key_heads"),
    ],
)
def test_invalid_or_unsupported_tiny_contracts_fail(
    field: str, value: object, message: str
) -> None:
    values = _tiny_config_dict()
    if field == "head_dim":
        values.pop(field)
    elif field == "partial_rotary_factor":
        values["rope_parameters"] = {
            "rope_type": "default",
            "rope_theta": 1000.0,
            "partial_rotary_factor": value,
        }
        values["partial_rotary_factor"] = value
    else:
        values[field] = value
    with pytest.raises((TypeError, ValueError), match=message):
        Qwen35Config.from_dict(values)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda values: values.update({"text_config": "not a mapping"}),
        lambda values: values["text_config"].update({"vision_config": {}}),
        lambda values: values["text_config"].update({"num_experts": 4}),
        lambda values: values["text_config"].update({"rope_parameters": []}),
        lambda values: values.update({"text_config": {"text_config": {}}}),
    ],
)
def test_malformed_wrapper_vision_moe_and_nested_contracts_fail(mutation) -> None:
    values: dict[str, object] = {"text_config": _tiny_config_dict()}
    mutation(values)
    with pytest.raises((TypeError, ValueError), match="Qwen3.5|rope_parameters"):
        Qwen35Config.from_dict(values)


@pytest.mark.parametrize(
    ("location", "value"),
    [
        ("outer", "not_qwen"),
        ("text", "gpt2"),
    ],
)
def test_present_model_identity_must_be_qwen35(location: str, value: str) -> None:
    values: dict[str, object] = {"text_config": _tiny_config_dict()}
    if location == "outer":
        values["model_type"] = value
    else:
        text_config = values["text_config"]
        assert isinstance(text_config, dict)
        text_config["model_type"] = value
    with pytest.raises(ValueError, match="model_type"):
        Qwen35Config.from_dict(values)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda rope: rope.update({"mrope_section": [16, 24, 25]}),
        lambda rope: rope.update({"mrope_interleaved": False}),
        lambda rope: rope.update({"mrope_section": [32, 32]}),
    ],
)
def test_mrope_metadata_must_be_complete_and_rotary_compatible(mutation) -> None:
    values = _tiny_config_dict()
    rope = values["rope_parameters"]
    assert isinstance(rope, dict)
    mutation(rope)
    with pytest.raises((TypeError, ValueError), match="mrope|rotary"):
        Qwen35Config.from_dict(values)


def test_mtp_metadata_cannot_replace_main_text_stack() -> None:
    values = _tiny_config_dict()
    values["mtp_config"] = {"hidden_size": 999}
    with pytest.raises(ValueError, match="main text stack"):
        Qwen35Config.from_dict(values)


@pytest.mark.parametrize("value", ["float32", "", "bfloat16", 32])
def test_mamba_ssm_dtype_is_compatibility_metadata_only(value: object) -> None:
    values = _tiny_config_dict()
    values["mamba_ssm_dtype"] = value
    if value == "float32":
        config = Qwen35Config.from_dict(values)
        assert not hasattr(config, "mamba_ssm_dtype")
        assert not hasattr(config, "mamba_dtype")
    else:
        with pytest.raises((TypeError, ValueError), match="mamba_ssm_dtype"):
            Qwen35Config.from_dict(values)


def test_stale_mamba_dtype_alias_is_rejected() -> None:
    values = _tiny_config_dict()
    values["mamba_dtype"] = "float32"
    with pytest.raises(ValueError, match="mamba_ssm_dtype"):
        Qwen35Config.from_dict(values)
