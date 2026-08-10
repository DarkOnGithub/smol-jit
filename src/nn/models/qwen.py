"""Strict configuration contract for the dense text-only Qwen3.5 port.

This module deliberately contains no graph, layer, loader, or PyTorch code.  It
only translates the official language-model configuration into an immutable
engine contract.  The multimodal wrapper is accepted so that the text config
from a live checkpoint can be used, while vision and sparse/MoE text configs
are rejected rather than silently approximated.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

import numpy as np

from backends.backend import DeviceLike
from core import Tensor
from core.tensor import where

from .._validation import (
    _validate_device,
    _validate_float_dtype,
)
from ..containers import ModuleList
from ..core import Module
from ..layers import Embedding, GemmaRMSNorm, Linear, RMSNormGated

LayerType = Literal["full_attention", "linear_attention"]

QWEN_LANGUAGE_MODEL_PREFIX = "model.language_model."
QWEN_EMBEDDING_WEIGHT_NAME = "model.language_model.embed_tokens.weight"
QWEN_SUPPORTED_EXECUTION_DTYPES = frozenset(("float16", "float32", "bfloat16"))
QWEN_RECURRENT_STATE_DTYPE = "float32"

_OUTER_MODEL_TYPE = "qwen3_5"
_OUTER_ARCHITECTURE = "Qwen3_5ForConditionalGeneration"
_TEXT_MODEL_TYPE = "qwen3_5_text"
_TEXT_ARCHITECTURES = frozenset(("Qwen3_5ForCausalLM", "Qwen3_5TextModel"))

_MISSING = object()
_LAYER_TYPES = frozenset(("full_attention", "linear_attention"))
_VISION_KEYS = frozenset(
    {
        "vision_config",
        "visual",
        "image_token_id",
        "image_token_index",
        "video_token_id",
        "video_token_index",
        "vision_start_token_id",
        "vision_end_token_id",
        "vision_token_id",
        "audio_token_id",
        "audio_start_token_id",
        "audio_end_token_id",
    }
)
_MOE_KEYS = frozenset(
    {
        "num_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "num_shared_experts",
        "n_shared_experts",
        "expert_intermediate_size",
        "decoder_sparse_step",
        "router_aux_loss_coef",
        "shared_expert_gate",
    }
)
_MTP_KEYS = frozenset(
    {
        "num_nextn_predict_layers",
        "mtp_num_hidden_layers",
        "mtp_num_layers",
        "num_mtp_layers",
        "mtp_hidden_size",
        "mtp_intermediate_size",
        "mtp_num_heads",
        "mtp_num_key_value_heads",
        "mtp_vocab_size",
        "mtp_loss_weight",
        "mtp_dtype",
        "mtp_use_dedicated_embeddings",
        "mtp_config",
        "mtp",
    }
)


def _selected(
    values: Mapping[str, Any], names: Sequence[str], *, default: Any = _MISSING
) -> Any:
    """Select one canonical field while rejecting conflicting aliases."""
    present = [(name, values[name]) for name in names if name in values]
    if not present:
        if default is _MISSING:
            raise ValueError(f"missing required Qwen3.5 config field: {names[0]}")
        return default
    first_name, first_value = present[0]
    for name, value in present[1:]:
        if value != first_value:
            raise ValueError(
                f"conflicting Qwen3.5 config fields {first_name!r} and {name!r}"
            )
    return first_value


def _selected_from_sources(
    sources: Sequence[Mapping[str, Any]], names: Sequence[str], *, default: Any = _MISSING
) -> Any:
    """Select a field across an outer wrapper and its text config."""
    present = [(name, source[name]) for source in sources for name in names if name in source]
    if not present:
        if default is _MISSING:
            raise ValueError(f"missing required Qwen3.5 config field: {names[0]}")
        return default
    first_name, first_value = present[0]
    for name, value in present[1:]:
        if value != first_value:
            raise ValueError(
                f"conflicting Qwen3.5 config fields {first_name!r} and {name!r}"
            )
    return first_value


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _unwrap_text_config(
    config: Mapping[str, Any],
) -> tuple[Mapping[str, Any], tuple[Mapping[str, Any], ...]]:
    """Return the text config and sources used for metadata resolution."""
    if "text_config" not in config:
        if _VISION_KEYS.intersection(config):
            found = ", ".join(sorted(_VISION_KEYS.intersection(config)))
            raise ValueError(
                "Qwen3.5 text-only config contains unsupported vision fields: " + found
            )
        return config, (config,)

    nested = config["text_config"]
    if not isinstance(nested, Mapping):
        raise TypeError("Qwen3.5 text_config must be a mapping")
    if "text_config" in nested:
        raise ValueError("Qwen3.5 text_config must not contain another text_config")

    nested_vision = _VISION_KEYS.intersection(nested)
    if nested_vision:
        found = ", ".join(sorted(nested_vision))
        raise ValueError(
            "Qwen3.5 text_config contains unsupported vision fields: " + found
        )
    if "vision_config" in config and not isinstance(config["vision_config"], Mapping):
        raise ValueError("outer Qwen3.5 vision_config must be a mapping")
    return nested, (config, nested)


def _reject_unsupported_fields(
    outer: Mapping[str, Any], text: Mapping[str, Any], *, wrapped: bool
) -> None:
    sparse = _MOE_KEYS.intersection(set(outer) | set(text))
    if sparse:
        found = ", ".join(sorted(sparse))
        raise ValueError("Qwen3.5 sparse/MoE config is unsupported: " + found)

    if "mamba_dtype" in outer or "mamba_dtype" in text:
        raise ValueError(
            "Qwen3.5 accepts only the official mamba_ssm_dtype compatibility field"
        )

    if wrapped and "vision_config" in text:
        # Kept as a separate guard for an actionable text-side error if the
        # vision key set is expanded later.
        raise ValueError("Qwen3.5 text-side vision config is unsupported")

    _validate_mtp_metadata(outer, text)

    rope_scaling = text.get("rope_scaling")
    if rope_scaling not in (None, {}):
        raise ValueError("Qwen3.5 rope scaling is unsupported; use default RoPE")


def _validate_architecture_field(
    values: Mapping[str, Any], *, role: str, required: bool, allowed: frozenset[str]
) -> None:
    architectures = values.get("architectures", _MISSING)
    if architectures is _MISSING:
        if required:
            raise ValueError(f"Qwen3.5 {role} architectures are required")
        return
    if isinstance(architectures, (str, bytes)) or not isinstance(architectures, Sequence):
        raise TypeError(f"Qwen3.5 {role} architectures must be a sequence")
    if len(architectures) != 1 or architectures[0] not in allowed:
        raise ValueError(
            f"Qwen3.5 {role} architectures must be exactly one of {sorted(allowed)}, "
            f"got {architectures!r}"
        )


def _validate_qwen_identity(
    outer: Mapping[str, Any], text: Mapping[str, Any], *, wrapped: bool
) -> None:
    outer_model_type = outer.get("model_type", _MISSING)
    if wrapped:
        if outer_model_type != _OUTER_MODEL_TYPE:
            raise ValueError(
                "wrapped Qwen3.5 config model_type must be exactly 'qwen3_5'"
            )
        _validate_architecture_field(
            outer,
            role="outer",
            required=True,
            allowed=frozenset((_OUTER_ARCHITECTURE,)),
        )
        if text.get("model_type", _MISSING) != _TEXT_MODEL_TYPE:
            raise ValueError(
                "wrapped Qwen3.5 text_config model_type must be exactly "
                "'qwen3_5_text'"
            )
        _validate_architecture_field(
            text, role="text", required=False, allowed=_TEXT_ARCHITECTURES
        )
        return

    if outer_model_type != _TEXT_MODEL_TYPE:
        raise ValueError(
            "text-only Qwen3.5 config model_type must be exactly 'qwen3_5_text'"
        )
    _validate_architecture_field(
        outer, role="text-only", required=True, allowed=_TEXT_ARCHITECTURES
    )


def _validate_mtp_metadata(
    outer: Mapping[str, Any], text: Mapping[str, Any]
) -> None:
    """Accept auxiliary MTP metadata, but never let it replace the text stack."""
    metadata = {
        key: value
        for source in (outer, text)
        for key, value in source.items()
        if key in _MTP_KEYS or key.startswith("mtp_")
    }
    if not metadata:
        return

    stack_keys = {
        "hidden_size",
        "num_attention_heads",
        "num_key_value_heads",
        "num_hidden_layers",
        "intermediate_size",
        "vocab_size",
        "head_dim",
        "layer_types",
    }
    for key, value in metadata.items():
        if key in {"mtp", "mtp_config"}:
            if not isinstance(value, Mapping):
                raise TypeError(f"Qwen3.5 {key} must be a mapping")
            if stack_keys.intersection(value):
                raise ValueError(
                    f"Qwen3.5 {key} must not replace the main text stack"
                )
        elif key == "mtp_use_dedicated_embeddings":
            if not isinstance(value, bool):
                raise TypeError(f"Qwen3.5 {key} must be a boolean")
            if value:
                raise ValueError(
                    "Qwen3.5 dedicated MTP embeddings are unsupported"
                )
        elif key.endswith("dtype"):
            if not isinstance(value, str) or not value:
                raise ValueError(f"Qwen3.5 {key} must be a non-empty dtype string")
        elif key.endswith("loss_weight"):
            weight = _finite_float(key, value)
            if weight < 0:
                raise ValueError(f"Qwen3.5 {key} must not be negative")
        elif not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"Qwen3.5 {key} must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class Qwen35Config:
    """Immutable dense text-only Qwen3.5 configuration.

    ``max_position_embeddings`` is the model's semantic maximum context.  It
    is not an instruction to allocate a runner cache; later runners must pass
    an explicit bounded ``cache_capacity`` to
    :meth:`full_attention_kv_shape_for`.

    The official parameter prefix is ``model.language_model.`` and tied
    embeddings use ``model.language_model.embed_tokens.weight`` for both token
    embeddings and logits.  ``mrope_section`` and ``mrope_interleaved`` are
    retained as validated metadata: ordinary text positions use the
    text-only 1D interpretation in later phases, while vision/multiaxis
    execution remains unsupported.  No speculative full state-name map belongs
    here.
    """

    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    head_dim: int
    layer_types: Sequence[str]

    tie_word_embeddings: bool
    rope_theta: float
    partial_rotary_factor: float

    linear_num_key_heads: int | None = None
    linear_num_value_heads: int | None = None
    linear_key_head_dim: int | None = None
    linear_value_head_dim: int | None = None
    linear_conv_kernel_dim: int | None = None

    hidden_act: str = "silu"
    attention_bias: bool = False
    rms_norm_eps: float = 1e-6
    torch_dtype: str | None = None
    attention_dropout: float = 0.0
    attn_output_gate: bool = True
    full_attention_interval: int | None = None
    mlp_only_layers: Sequence[int] = ()
    mrope_interleaved: bool | None = None
    mrope_section: Sequence[int] | None = None
    mtp_num_hidden_layers: int | None = None
    mtp_use_dedicated_embeddings: bool | None = None
    mtp_metadata_keys: Sequence[str] = ()
    use_cache: bool = True
    eos_token_id: int | None = None
    initializer_range: float | None = None
    transformers_version: str | None = None

    LANGUAGE_MODEL_PREFIX: ClassVar[str] = QWEN_LANGUAGE_MODEL_PREFIX
    EMBEDDING_WEIGHT_NAME: ClassVar[str] = QWEN_EMBEDDING_WEIGHT_NAME

    def __post_init__(self) -> None:
        positive_fields = (
            ("hidden_size", self.hidden_size),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("num_hidden_layers", self.num_hidden_layers),
            ("intermediate_size", self.intermediate_size),
            ("vocab_size", self.vocab_size),
            ("max_position_embeddings", self.max_position_embeddings),
            ("head_dim", self.head_dim),
        )
        for name, value in positive_fields:
            _positive_int(name, value)

        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads for GQA"
            )

        if isinstance(self.layer_types, (str, bytes)) or not isinstance(
            self.layer_types, Sequence
        ):
            raise TypeError("layer_types must be a sequence of per-layer layout names")
        normalized_layers = tuple(self.layer_types)
        if len(normalized_layers) != self.num_hidden_layers:
            raise ValueError(
                "layer_types must contain exactly one entry per num_hidden_layers"
            )
        if any(layer not in _LAYER_TYPES for layer in normalized_layers):
            raise ValueError(
                "layer_types entries must be exactly 'full_attention' or 'linear_attention'"
            )
        object.__setattr__(self, "layer_types", normalized_layers)

        if self.hidden_act != "silu":
            raise ValueError(
                "Qwen3.5 engine supports only hidden_act='silu', got "
                f"{self.hidden_act!r}"
            )
        if not isinstance(self.attention_bias, bool):
            raise TypeError("attention_bias must be a boolean")
        if self.attention_bias:
            raise ValueError("Qwen3.5 attention bias is unsupported; expected false")
        if not isinstance(self.tie_word_embeddings, bool):
            raise TypeError("tie_word_embeddings must be a boolean")

        if not isinstance(self.use_cache, bool):
            raise TypeError("use_cache must be a boolean")
        if not self.use_cache:
            raise ValueError("Qwen3.5 inference contract requires use_cache=true")
        if self.eos_token_id is not None:
            _positive_int("eos_token_id", self.eos_token_id)
        if self.initializer_range is not None:
            initializer_range = _finite_float(
                "initializer_range", self.initializer_range
            )
            if initializer_range <= 0:
                raise ValueError("initializer_range must be positive")
            object.__setattr__(self, "initializer_range", initializer_range)
        if self.transformers_version is not None and (
            not isinstance(self.transformers_version, str)
            or not self.transformers_version
        ):
            raise ValueError(
                "transformers_version must be a non-empty string when present"
            )

        rope_theta = _finite_float("rope_theta", self.rope_theta)
        if rope_theta <= 0:
            raise ValueError("rope_theta must be positive")
        partial_factor = _finite_float("partial_rotary_factor", self.partial_rotary_factor)
        if not 0 < partial_factor <= 1:
            raise ValueError("partial_rotary_factor must be in the interval (0, 1]")
        raw_rotary_dim = self.head_dim * partial_factor
        rotary_dim = round(raw_rotary_dim)
        if not math.isclose(raw_rotary_dim, rotary_dim, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("partial_rotary_factor must produce an integer rotary dimension")
        if rotary_dim < 2 or rotary_dim > self.head_dim or rotary_dim % 2:
            raise ValueError(
                "partial_rotary_factor must produce an even rotary dimension"
            )
        object.__setattr__(self, "rope_theta", rope_theta)
        object.__setattr__(self, "partial_rotary_factor", partial_factor)

        rms_norm_eps = _finite_float("rms_norm_eps", self.rms_norm_eps)
        if rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be positive")
        object.__setattr__(self, "rms_norm_eps", rms_norm_eps)

        if self.torch_dtype is not None and (
            not isinstance(self.torch_dtype, str) or not self.torch_dtype
        ):
            raise ValueError("torch_dtype must be a non-empty string when present")
        if self.torch_dtype is not None and self.torch_dtype not in QWEN_SUPPORTED_EXECUTION_DTYPES:
            raise ValueError(
                "Qwen3.5 torch_dtype must be one of "
                f"{sorted(QWEN_SUPPORTED_EXECUTION_DTYPES)}"
            )

        attention_dropout = _finite_float("attention_dropout", self.attention_dropout)
        if attention_dropout != 0:
            raise ValueError(
                "Qwen3.5 inference contract requires attention_dropout=0"
            )
        object.__setattr__(self, "attention_dropout", attention_dropout)
        if not isinstance(self.attn_output_gate, bool):
            raise TypeError("attn_output_gate must be a boolean")
        if not self.attn_output_gate:
            raise ValueError(
                "Qwen3.5 inference contract requires attn_output_gate=true"
            )

        if self.full_attention_interval is not None:
            interval = _positive_int(
                "full_attention_interval", self.full_attention_interval
            )
            expected_layers = tuple(
                "full_attention" if (index + 1) % interval == 0 else "linear_attention"
                for index in range(self.num_hidden_layers)
            )
            if normalized_layers != expected_layers:
                raise ValueError(
                    "full_attention_interval contradicts the explicit layer_types schedule"
                )

        if isinstance(self.mlp_only_layers, (str, bytes)) or not isinstance(
            self.mlp_only_layers, Sequence
        ):
            raise TypeError("mlp_only_layers must be a sequence")
        normalized_mlp_only = tuple(self.mlp_only_layers)
        if normalized_mlp_only:
            raise ValueError(
                "Qwen3.5 supports only an empty mlp_only_layers list"
            )
        object.__setattr__(self, "mlp_only_layers", normalized_mlp_only)

        if self.mtp_num_hidden_layers is not None:
            _positive_int("mtp_num_hidden_layers", self.mtp_num_hidden_layers)
        if self.mtp_use_dedicated_embeddings is not None:
            if not isinstance(self.mtp_use_dedicated_embeddings, bool):
                raise TypeError("mtp_use_dedicated_embeddings must be a boolean")
            if self.mtp_use_dedicated_embeddings:
                raise ValueError(
                    "Qwen3.5 dedicated MTP embeddings are unsupported"
                )

        if (self.mrope_interleaved is None) != (self.mrope_section is None):
            raise ValueError(
                "mrope_interleaved and mrope_section must be provided together"
            )
        if self.mrope_interleaved is not None:
            if not isinstance(self.mrope_interleaved, bool):
                raise TypeError("mrope_interleaved must be a boolean")
            assert self.mrope_section is not None
            if isinstance(self.mrope_section, (str, bytes)) or not isinstance(
                self.mrope_section, Sequence
            ):
                raise TypeError("mrope_section must be a sequence")
            normalized_mrope = tuple(self.mrope_section)
            if len(normalized_mrope) != 3 or any(
                isinstance(section, bool)
                or not isinstance(section, int)
                or section <= 0
                for section in normalized_mrope
            ):
                raise ValueError("mrope_section must contain three positive integers")
            if 2 * sum(normalized_mrope) != rotary_dim:
                raise ValueError(
                    "mrope_section frequency pairs must cover half the rotary dimension"
                )
            object.__setattr__(self, "mrope_section", normalized_mrope)

        if isinstance(self.mtp_metadata_keys, (str, bytes)) or not isinstance(
            self.mtp_metadata_keys, Sequence
        ):
            raise TypeError("mtp_metadata_keys must be a sequence")
        if any(not isinstance(key, str) or not key for key in self.mtp_metadata_keys):
            raise ValueError("mtp_metadata_keys must contain non-empty strings")
        object.__setattr__(self, "mtp_metadata_keys", tuple(self.mtp_metadata_keys))

        has_linear = "linear_attention" in normalized_layers
        linear_values = (
            ("linear_num_key_heads", self.linear_num_key_heads),
            ("linear_num_value_heads", self.linear_num_value_heads),
            ("linear_key_head_dim", self.linear_key_head_dim),
            ("linear_value_head_dim", self.linear_value_head_dim),
            ("linear_conv_kernel_dim", self.linear_conv_kernel_dim),
        )
        supplied_linear = [value is not None for _, value in linear_values]
        if has_linear and not all(supplied_linear):
            missing = ", ".join(name for name, value in linear_values if value is None)
            raise ValueError(
                "linear-attention config fields are required for linear layers: " + missing
            )
        if any(supplied_linear) and not all(supplied_linear):
            missing = ", ".join(name for name, value in linear_values if value is None)
            raise ValueError("linear-attention config fields are incomplete: " + missing)
        if all(supplied_linear):
            for name, value in linear_values:
                _positive_int(name, value)
            assert self.linear_num_key_heads is not None
            assert self.linear_num_value_heads is not None
            if self.linear_num_value_heads % self.linear_num_key_heads:
                raise ValueError(
                    "linear_num_value_heads must be divisible by linear_num_key_heads"
                )

    @classmethod
    def from_dict(cls, config: Mapping[str, Any]) -> Qwen35Config:
        """Parse a text-only or official multimodal-wrapper config mapping."""
        if not isinstance(config, Mapping):
            raise TypeError("Qwen3.5 config must be a mapping")
        text, sources = _unwrap_text_config(config)
        _reject_unsupported_fields(config, text, wrapped=len(sources) == 2)
        _validate_qwen_identity(config, text, wrapped="text_config" in config)

        layer_types = _selected(text, ("layer_types",))
        if not isinstance(layer_types, Sequence) or isinstance(layer_types, (str, bytes)):
            raise TypeError("layer_types must be a sequence of per-layer layout names")

        rope_parameters = text.get("rope_parameters", _MISSING)
        if rope_parameters is _MISSING:
            rope_values: Mapping[str, Any] = {}
        elif not isinstance(rope_parameters, Mapping):
            raise ValueError("rope_parameters must be a mapping")
        else:
            rope_values = rope_parameters

        rope_type = _selected(rope_values, ("rope_type", "type"), default=None)
        if rope_type is not None and rope_type != "default":
            raise ValueError(
                "Qwen3.5 supports only default one-dimensional RoPE, got "
                f"{rope_type!r}"
            )

        dtype = _selected_from_sources(
            sources, ("torch_dtype", "dtype"), default=None
        )
        if dtype is not None and (not isinstance(dtype, str) or not dtype):
            raise ValueError("torch_dtype must be a non-empty string when present")

        def optional_linear(name: str, alias: str) -> int | None:
            value = _selected(text, (name, alias), default=None)
            return None if value is None else _positive_int(name, value)

        ignored_mamba_dtype = text.get("mamba_ssm_dtype", _MISSING)
        if ignored_mamba_dtype is not _MISSING:
            if not isinstance(ignored_mamba_dtype, str) or not ignored_mamba_dtype:
                raise ValueError(
                    "Qwen3.5 mamba_ssm_dtype must be a non-empty string"
                )
            if ignored_mamba_dtype != "float32":
                raise ValueError(
                    "Qwen3.5 mamba_ssm_dtype must be the official 'float32'"
                )

        return cls(
            hidden_size=_positive_int(
                "hidden_size", _selected(text, ("hidden_size", "n_embed"))
            ),
            num_attention_heads=_positive_int(
                "num_attention_heads",
                _selected(text, ("num_attention_heads", "n_heads")),
            ),
            num_key_value_heads=_positive_int(
                "num_key_value_heads",
                _selected(text, ("num_key_value_heads", "n_kv_heads")),
            ),
            num_hidden_layers=_positive_int(
                "num_hidden_layers", _selected(text, ("num_hidden_layers", "n_layer"))
            ),
            intermediate_size=_positive_int(
                "intermediate_size", _selected(text, ("intermediate_size", "n_mlp"))
            ),
            vocab_size=_positive_int(
                "vocab_size", _selected(text, ("vocab_size", "n_vocab"))
            ),
            max_position_embeddings=_positive_int(
                "max_position_embeddings",
                _selected(text, ("max_position_embeddings", "context_length")),
            ),
            # Deliberately required: unlike GPT-2, Qwen3.5's official head_dim
            # is not hidden_size / num_attention_heads.
            head_dim=_positive_int(
                "head_dim", _selected(text, ("head_dim", "d_head"))
            ),
            layer_types=tuple(layer_types),
            linear_num_key_heads=optional_linear("linear_num_key_heads", "n_linear_k_heads"),
            linear_num_value_heads=optional_linear(
                "linear_num_value_heads", "n_linear_v_heads"
            ),
            linear_key_head_dim=optional_linear("linear_key_head_dim", "d_linear_k"),
            linear_value_head_dim=optional_linear("linear_value_head_dim", "d_linear_v"),
            linear_conv_kernel_dim=optional_linear(
                "linear_conv_kernel_dim", "linear_conv_kernel"
            ),
            hidden_act=_selected(text, ("hidden_act",), default="silu"),
            attention_bias=_selected(text, ("attention_bias", "qkv_bias"), default=False),
            tie_word_embeddings=_selected_from_sources(
                sources, ("tie_word_embeddings",)
            ),
            rope_theta=_selected_from_sources(
                (rope_values, text), ("rope_theta",)
            ),
            partial_rotary_factor=_selected_from_sources(
                (rope_values, text), ("partial_rotary_factor",)
            ),
            rms_norm_eps=_selected(text, ("rms_norm_eps",), default=1e-6),
            torch_dtype=dtype,
            attention_dropout=_selected_from_sources(
                sources, ("attention_dropout",), default=0.0
            ),
            attn_output_gate=_selected(text, ("attn_output_gate",), default=True),
            full_attention_interval=_selected(
                text, ("full_attention_interval",), default=None
            ),
            mlp_only_layers=_selected(text, ("mlp_only_layers",), default=[]),
            mrope_interleaved=_selected_from_sources(
                (rope_values, text), ("mrope_interleaved",), default=None
            ),
            mrope_section=_selected_from_sources(
                (rope_values, text), ("mrope_section",), default=None
            ),
            mtp_num_hidden_layers=_selected(
                text, ("mtp_num_hidden_layers",), default=None
            ),
            mtp_use_dedicated_embeddings=_selected(
                text, ("mtp_use_dedicated_embeddings",), default=None
            ),
            mtp_metadata_keys=tuple(
                sorted(
                    {
                        key
                        for source in (config, text)
                        for key in source
                        if key in _MTP_KEYS or key.startswith("mtp_")
                    }
                )
            ),
            use_cache=_selected(text, ("use_cache",), default=True),
            eos_token_id=_selected(text, ("eos_token_id",), default=None),
            initializer_range=_selected(
                text, ("initializer_range",), default=None
            ),
            transformers_version=_selected_from_sources(
                sources, ("transformers_version",), default=None
            ),
        )

    @classmethod
    def from_hf_config(cls, config: Mapping[str, Any]) -> Qwen35Config:
        """Alias matching :class:`GPTConfig`'s Hugging Face parser."""
        return cls.from_dict(config)

    @classmethod
    def from_config_dict(cls, config: Mapping[str, Any]) -> Qwen35Config:
        """Alias matching the restored PyTorch reference's config parser."""
        return cls.from_dict(config)

    @classmethod
    def from_config_file(cls, path: str | Path) -> Qwen35Config:
        """Read a local JSON config without downloading or importing a loader."""
        config_path = Path(path).expanduser()
        try:
            with config_path.open(encoding="utf-8") as handle:
                value = json.load(handle)
        except OSError as error:
            raise ValueError(f"could not read Qwen3.5 config file: {config_path}") from error
        if not isinstance(value, Mapping):
            raise TypeError("Qwen3.5 config file must contain a JSON object")
        return cls.from_dict(value)

    @property
    def rotary_dim(self) -> int:
        """Number of rotated coordinates in full-attention Q/K heads."""
        return round(self.head_dim * self.partial_rotary_factor)

    @property
    def context_length(self) -> int:
        """Semantic model context; not a runner cache allocation."""
        return self.max_position_embeddings

    @property
    def max_context(self) -> int:
        """Explicit alias for the semantic maximum context."""
        return self.max_position_embeddings

    @property
    def semantic_max_context(self) -> int:
        """Name the model limit explicitly, distinct from runner capacity."""
        return self.max_position_embeddings

    @property
    def dtype(self) -> str | None:
        """Official ``dtype`` metadata, retained without importing PyTorch."""
        return self.torch_dtype

    def resolve_execution_dtype(self, execution_dtype: str | None = None) -> str:
        """Resolve a backend-selected model dtype without claiming CPU bf16 support.

        When omitted, the explicit checkpoint dtype is used, falling back to
        float32.  A CPU runner should pass ``"float32"`` explicitly; this
        config contract does not make a CPU bfloat16 claim.
        """
        selected = (
            execution_dtype
            if execution_dtype is not None
            else self.torch_dtype or "float32"
        )
        if selected not in QWEN_SUPPORTED_EXECUTION_DTYPES:
            raise ValueError(
                "Qwen3.5 execution dtype must be one of "
                f"{sorted(QWEN_SUPPORTED_EXECUTION_DTYPES)}"
            )
        return selected

    def kv_cache_dtype(self, execution_dtype: str | None = None) -> str:
        """Return the KV-cache dtype for the selected execution model."""
        return self.resolve_execution_dtype(execution_dtype)

    def conv_history_dtype(self, execution_dtype: str | None = None) -> str:
        """Return the DeltaNet convolution-history dtype."""
        return self.resolve_execution_dtype(execution_dtype)

    @property
    def recurrent_state_dtype(self) -> str:
        """DeltaNet recurrent matrices are accumulated and stored in float32."""
        return QWEN_RECURRENT_STATE_DTYPE

    # These read-only aliases preserve the restored reference's compact names
    # for the later graph/model phases without duplicating constructor state.
    @property
    def n_embed(self) -> int:
        return self.hidden_size

    @property
    def n_heads(self) -> int:
        return self.num_attention_heads

    @property
    def n_kv_heads(self) -> int:
        return self.num_key_value_heads

    @property
    def n_layer(self) -> int:
        return self.num_hidden_layers

    @property
    def n_mlp(self) -> int:
        return self.intermediate_size

    @property
    def n_vocab(self) -> int:
        return self.vocab_size

    @property
    def d_head(self) -> int:
        return self.head_dim

    @property
    def n_linear_k_heads(self) -> int | None:
        return self.linear_num_key_heads

    @property
    def n_linear_v_heads(self) -> int | None:
        return self.linear_num_value_heads

    @property
    def d_linear_k(self) -> int | None:
        return self.linear_key_head_dim

    @property
    def d_linear_v(self) -> int | None:
        return self.linear_value_head_dim

    @property
    def linear_conv_kernel(self) -> int | None:
        return self.linear_conv_kernel_dim

    @property
    def full_attention_kv_shape(self) -> tuple[int, int, int, int]:
        """Batch-one KV tensor shape at semantic maximum context."""
        return self.full_attention_kv_shape_for(self.max_position_embeddings)

    @property
    def batch_one_full_attention_kv_shape(self) -> tuple[int, int, int, int]:
        """Explicitly named batch-one form of :attr:`full_attention_kv_shape`."""
        return self.full_attention_kv_shape

    def full_attention_kv_shape_for(
        self, cache_capacity: int, *, batch_size: int = 1
    ) -> tuple[int, int, int, int]:
        """Return ``(batch, kv_heads, capacity, head_dim)`` for one KV tensor."""
        _positive_int("cache_capacity", cache_capacity)
        _positive_int("batch_size", batch_size)
        if cache_capacity > self.max_position_embeddings:
            raise ValueError(
                "cache_capacity must not exceed max_position_embeddings"
            )
        return (
            batch_size,
            self.num_key_value_heads,
            cache_capacity,
            self.head_dim,
        )

    def _require_linear_contract(self) -> tuple[int, int, int, int, int]:
        values = (
            self.linear_num_key_heads,
            self.linear_num_value_heads,
            self.linear_key_head_dim,
            self.linear_value_head_dim,
            self.linear_conv_kernel_dim,
        )
        if any(value is None for value in values):
            raise ValueError("this Qwen3.5 config has no linear-attention shape contract")
        key_heads, value_heads, key_dim, value_dim, kernel = values
        assert key_heads is not None
        assert value_heads is not None
        assert key_dim is not None
        assert value_dim is not None
        assert kernel is not None
        return key_heads, value_heads, key_dim, value_dim, kernel

    @property
    def delta_state_shape(self) -> tuple[int, int, int, int]:
        """Batch-one DeltaNet state ``(B, value_heads, key_dim, value_dim)``."""
        key_heads, value_heads, key_dim, value_dim, _ = self._require_linear_contract()
        del key_heads
        return (1, value_heads, key_dim, value_dim)

    @property
    def delta_net_state_shape(self) -> tuple[int, int, int, int]:
        """Alias naming the recurrent state by its DeltaNet implementation."""
        return self.delta_state_shape

    def delta_state_shape_for(self, *, batch_size: int = 1) -> tuple[int, int, int, int]:
        _positive_int("batch_size", batch_size)
        _, value_heads, key_dim, value_dim, _ = self._require_linear_contract()
        return (batch_size, value_heads, key_dim, value_dim)

    @property
    def conv_history_shape(self) -> tuple[int, int, int]:
        """Batch-one depthwise-convolution history ``(B, channels, kernel - 1)``."""
        key_heads, value_heads, key_dim, value_dim, kernel = self._require_linear_contract()
        channels = 2 * key_heads * key_dim + value_heads * value_dim
        return (1, channels, kernel - 1)

    def conv_history_shape_for(self, *, batch_size: int = 1) -> tuple[int, int, int]:
        _positive_int("batch_size", batch_size)
        _, _, _, _, kernel = self._require_linear_contract()
        return (batch_size, self.conv_channels, kernel - 1)

    @property
    def conv_channels(self) -> int:
        """Depthwise convolution channels for concatenated Q/K/V projections."""
        key_heads, value_heads, key_dim, value_dim, _ = self._require_linear_contract()
        return 2 * key_heads * key_dim + value_heads * value_dim


def _qwen_model_dtype(dtype: Any) -> np.dtype:
    result = _validate_float_dtype(dtype)
    if result not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise ValueError("Qwen3.5 engine dtype must be np.float16 or np.float32")
    return result


def _require_qwen_config(config: Qwen35Config) -> None:
    if not isinstance(config, Qwen35Config):
        raise TypeError("config must be a Qwen35Config")
    if not config.tie_word_embeddings:
        raise ValueError("untied Qwen logits are deferred; tied embeddings are required")


def _position_vector(position: Tensor, device: DeviceLike) -> Tensor:
    if not isinstance(position, Tensor):
        raise TypeError("position must be a Tensor")
    if position.device != device:
        raise ValueError(f"position must be on device {device!r}")
    if position.dtype != np.dtype(np.int64):
        raise ValueError("position must have dtype np.int64")
    if position.ndim not in (0, 1) or (position.ndim == 1 and position.shape != (1,)):
        raise ValueError("position must be an int64 scalar or a tensor with shape (1,)")
    return position if position.ndim == 1 else position.unsqueeze(0)


class _Qwen35Rotary(Module):
    """Parameter-free partial 1D RoPE owned by the top-level model."""

    device: DeviceLike
    _inverse_frequency: np.ndarray

    def __init__(self, config: Qwen35Config, *, device: DeviceLike = "cpu") -> None:
        super().__init__()
        self.device = _validate_device(device)
        positions = np.arange(0, config.rotary_dim, 2, dtype=np.float32)
        object.__setattr__(
            self,
            "_inverse_frequency",
            np.power(
                config.rope_theta, -(positions / float(config.rotary_dim))
            ).astype(np.float32),
        )

    def forward(self, position: Tensor) -> tuple[Tensor, Tensor]:
        position_vector = _position_vector(position, self.device)
        inverse_frequency = Tensor.tensor(
            self._inverse_frequency, dtype=np.float32, device=self.device
        )
        frequencies = position_vector.cast(np.float32).unsqueeze(-1) * inverse_frequency
        embedding = Tensor.concat((frequencies, frequencies), axis=-1)
        return embedding.cos(), embedding.sin()


class _Qwen35SelfAttention(Module):
    """One-token full attention with pure fixed-cache row proposals."""

    device: DeviceLike
    def __init__(
        self,
        config: Qwen35Config,
        cache_capacity: int,
        *,
        dtype: Any = np.float32,
        device: DeviceLike = "cpu",
    ) -> None:
        super().__init__()
        _require_qwen_config(config)
        device = _validate_device(device)
        self.config = config
        self.cache_capacity = _positive_int("cache_capacity", cache_capacity)
        if self.cache_capacity > config.max_position_embeddings:
            raise ValueError("cache_capacity must not exceed max_position_embeddings")
        self.dtype = _qwen_model_dtype(dtype)
        self.device = device
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.rotary_dim = config.rotary_dim
        self.q_proj = Linear(
            config.hidden_size,
            2 * self.num_heads * self.head_dim,
            bias=False,
            dtype=self.dtype,
            device=device,
        )
        self.k_proj = Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=False,
            dtype=self.dtype,
            device=device,
        )
        self.v_proj = Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=False,
            dtype=self.dtype,
            device=device,
        )
        self.o_proj = Linear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            dtype=self.dtype,
            device=device,
        )
        self.q_norm = GemmaRMSNorm(
            self.head_dim, eps=config.rms_norm_eps, dtype=self.dtype, device=device
        )
        self.k_norm = GemmaRMSNorm(
            self.head_dim, eps=config.rms_norm_eps, dtype=self.dtype, device=device
        )
    def apply_rotary(
        self, query: Tensor, key: Tensor, cos: Tensor, sin: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Apply partial 1D RoPE while passing the remaining head dimensions through."""
        if query.shape[-1] != self.head_dim or key.shape[-1] != self.head_dim:
            raise ValueError("Qwen attention heads have the wrong head_dim")
        if self.device == "gpu":
            pass_dim = self.head_dim - self.rotary_dim
            if pass_dim:
                ones = Tensor.full(
                    (1, pass_dim), 1.0, dtype=np.float32, device=self.device
                )
                zeros = Tensor.full(
                    (1, pass_dim), 0.0, dtype=np.float32, device=self.device
                )
                cos = Tensor.concat((cos, ones), axis=-1)
                sin = Tensor.concat((sin, zeros), axis=-1)
            half = self.rotary_dim // 2
            rotation = np.zeros((self.head_dim, self.head_dim), dtype=np.float32)
            for index in range(half):
                rotation[half + index, index] = -1.0
                rotation[index, half + index] = 1.0
            rotation_tensor = Tensor.tensor(
                # The rotation is a model operation, not a RoPE constant.  In
                # particular, keeping this matrix in fp32 makes the GPU
                # matmul promote fp16 query/key tensors and consequently
                # changes the proposal ABI.  cos/sin remain fp32, but the
                # actual rotation must use the query/model dtype.
                rotation, dtype=self.dtype, device=self.device
            )
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
            return (
                query * cos.cast(query.dtype)
                + query.matmul(rotation_tensor) * sin.cast(query.dtype),
                key * cos.cast(key.dtype)
                + key.matmul(rotation_tensor) * sin.cast(key.dtype),
            )
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        q_rot, q_pass = query[..., : self.rotary_dim], query[..., self.rotary_dim :]
        k_rot, k_pass = key[..., : self.rotary_dim], key[..., self.rotary_dim :]
        half = self.rotary_dim // 2
        q_rotate = Tensor.concat((-q_rot[..., half:], q_rot[..., :half]), axis=-1)
        k_rotate = Tensor.concat((-k_rot[..., half:], k_rot[..., :half]), axis=-1)
        q_rotated = q_rot * cos.cast(query.dtype) + q_rotate * sin.cast(query.dtype)
        k_rotated = k_rot * cos.cast(key.dtype) + k_rotate * sin.cast(key.dtype)
        return (
            Tensor.concat((q_rotated, q_pass), axis=-1),
            Tensor.concat((k_rotated, k_pass), axis=-1),
        )

    def _validate_inputs(
        self,
        x: Tensor,
        cache_position: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
    ) -> None:
        if x.device != self.device:
            raise ValueError(f"attention input must be on device {self.device!r}")
        if x.ndim != 2 or x.shape != (x.shape[0], self.hidden_size):
            raise ValueError(
                f"attention input must have shape (B, {self.hidden_size}), got {x.shape}"
            )
        if x.dtype != self.dtype:
            raise ValueError(f"attention input must use model dtype {self.dtype.name}")
        _position_vector(cache_position, self.device)
        expected = (
            x.shape[0],
            self.num_key_value_heads,
            self.cache_capacity,
            self.head_dim,
        )
        for name, cache in (("key", key_cache), ("value", value_cache)):
            if not isinstance(cache, Tensor):
                raise TypeError(f"{name}_cache must be a Tensor")
            if cache.shape != expected:
                raise ValueError(f"{name}_cache must have shape {expected}, got {cache.shape}")
            if cache.dtype != self.dtype:
                raise ValueError(f"{name}_cache must use model dtype {self.dtype.name}")
            if cache.device != self.device:
                raise ValueError(f"{name}_cache must be on device {self.device!r}")

    def _expand_kv(self, cache: Tensor, batch: int) -> Tensor:
        if self.num_heads == self.num_key_value_heads:
            return cache
        groups = self.num_heads // self.num_key_value_heads
        return cache.reshape(
            (batch, self.num_key_value_heads, 1, self.cache_capacity, self.head_dim)
        ).expand(
            (batch, self.num_key_value_heads, groups, self.cache_capacity, self.head_dim)
        ).reshape((batch, self.num_heads, self.cache_capacity, self.head_dim))

    def forward_step(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        *,
        cache_position: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return attention output plus proposed current K/V rows.

        ``key_cache`` and ``value_cache`` are immutable graph inputs.  The
        returned rows are the only state update information; a runner owns
        inserting them after the complete step succeeds.
        """
        self._validate_inputs(x, cache_position, key_cache, value_cache)
        batch = x.shape[0]
        projected = self.q_proj(x).reshape(
            (batch, self.num_heads, 2 * self.head_dim)
        )
        query, gate = projected.split((self.head_dim, self.head_dim), axis=-1)
        query = self.q_norm(query)
        key = self.k_norm(
            self.k_proj(x).reshape((batch, self.num_key_value_heads, self.head_dim))
        )
        value = self.v_proj(x).reshape(
            (batch, self.num_key_value_heads, self.head_dim)
        )
        query, key = self.apply_rotary(query, key, cos, sin)

        new_key = key.unsqueeze(2)
        new_value = value.unsqueeze(2)
        position_vector = _position_vector(cache_position, self.device)
        cache_positions = Tensor.arange(
            self.cache_capacity, dtype=np.int64, device=self.device
        )
        selector = cache_positions.eq(position_vector).cast(self.dtype).reshape(
            (1, 1, self.cache_capacity, 1)
        )
        updated_key = key_cache * (1 - selector) + new_key * selector
        updated_value = value_cache * (1 - selector) + new_value * selector

        query_heads = query.unsqueeze(2).cast(np.float32)
        key_heads = self._expand_kv(updated_key, batch).cast(np.float32)
        value_heads = self._expand_kv(updated_value, batch).cast(np.float32)
        scores = query_heads.matmul(key_heads.transpose(-2, -1)) / np.sqrt(self.head_dim)
        valid = cache_positions.le(position_vector).reshape(
            (1, 1, 1, self.cache_capacity)
        ).expand((batch, self.num_heads, 1, self.cache_capacity))
        scores = where(valid, scores, -np.finfo(np.float32).max)
        attended = scores.softmax(axis=-1).matmul(value_heads).cast(self.dtype)
        attended = attended.transpose(1, 2).reshape(
            (batch, self.num_heads * self.head_dim)
        )
        attended = attended * _qwen_sigmoid(
            gate.reshape((batch, self.num_heads * self.head_dim))
        )
        return self.o_proj(attended), new_key, new_value

    def forward(self, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor, Tensor]:
        return self.forward_step(*args, **kwargs)


class _Qwen35MLP(Module):
    """Dense gated SiLU gate/up/down MLP."""

    def __init__(
        self,
        config: Qwen35Config,
        *,
        dtype: Any = np.float32,
        device: DeviceLike = "cpu",
    ) -> None:
        super().__init__()
        model_dtype = _qwen_model_dtype(dtype)
        device = _validate_device(device)
        self.gate_proj = Linear(
            config.hidden_size, config.intermediate_size, bias=False,
            dtype=model_dtype, device=device
        )
        self.up_proj = Linear(
            config.hidden_size, config.intermediate_size, bias=False,
            dtype=model_dtype, device=device
        )
        self.down_proj = Linear(
            config.intermediate_size, config.hidden_size, bias=False,
            dtype=model_dtype, device=device
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(_qwen_silu(self.gate_proj(x)) * self.up_proj(x))


def _qwen_silu(input: Tensor) -> Tensor:
    """Evaluate GPU fp16 SiLU in fp32 while preserving the model ABI."""
    if input.device == "gpu" and input.dtype != np.dtype(np.float32):
        return input.cast(np.float32).silu().cast(input.dtype)
    return input.silu()


def _qwen_sigmoid(input: Tensor) -> Tensor:
    """Evaluate GPU fp16 sigmoid in fp32 while preserving the model ABI."""
    if input.device == "gpu" and input.dtype != np.dtype(np.float32):
        return input.cast(np.float32).sigmoid().cast(input.dtype)
    return input.sigmoid()


def _stable_softplus(input: Tensor) -> Tensor:
    """Stable ``max(x, 0) + log1p(exp(-abs(x)))`` Tensor composite."""
    source = input if input.dtype == np.dtype(np.float32) else input.cast(np.float32)
    magnitude = source.maximum(-source)
    return source.maximum(0) + (-magnitude).exp().log1p()


def _l2_normalize(input: Tensor, eps: float = 1e-6) -> Tensor:
    source = input if input.dtype == np.dtype(np.float32) else input.cast(np.float32)
    return source * ((source * source).sum(axis=-1, keepdims=True) + eps).rsqrt()


class _Qwen35DepthwiseConv1D(Module):
    """One-token depthwise causal correlation over explicit history."""

    weight: Tensor

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        *,
        dtype: np.dtype,
        device: DeviceLike,
    ) -> None:
        super().__init__()
        self.channels = _positive_int("channels", channels)
        self.kernel_size = _positive_int("kernel_size", kernel_size)
        self.dtype = dtype
        self.device = device
        self.register_parameter(
            "weight",
            Tensor.tensor(
                np.zeros((channels, 1, kernel_size), dtype=dtype),
                dtype=dtype,
                device=device,
            ),
        )

    def forward_step(
        self, qkv: Tensor, history: Tensor
    ) -> tuple[Tensor, Tensor]:
        if qkv.ndim != 2 or qkv.shape[1] != self.channels:
            raise ValueError(
                f"qkv must have shape (B, {self.channels}), got {qkv.shape}"
            )
        expected_history = (qkv.shape[0], self.channels, self.kernel_size - 1)
        if history.shape != expected_history:
            raise ValueError(
                f"conv history must have shape {expected_history}, got {history.shape}"
            )
        if qkv.dtype != self.dtype or history.dtype != self.dtype:
            raise ValueError("qkv and convolution history must use model dtype")
        if qkv.device != self.device or history.device != self.device:
            raise ValueError(f"qkv and convolution history must be on device {self.device!r}")

        combined = Tensor.concat((history, qkv.unsqueeze(-1)), axis=-1)
        output = combined[:, :, 0] * self.weight[:, 0, 0]
        for tap in range(1, self.kernel_size):
            output = output + combined[:, :, tap] * self.weight[:, 0, tap]
        proposed_history = (
            combined[:, :, -(self.kernel_size - 1) :]
            if self.kernel_size > 1
            else combined[:, :, :0]
        )
        return _qwen_silu(output), proposed_history


class _Qwen35GatedDeltaNet(Module):
    """One-token GatedDeltaNet with pure recurrent/history proposals."""

    device: DeviceLike

    def __init__(
        self,
        config: Qwen35Config,
        *,
        dtype: Any = np.float32,
        device: DeviceLike = "cpu",
    ) -> None:
        super().__init__()
        _require_qwen_config(config)
        if "linear_attention" not in config.layer_types:
            raise ValueError("linear-attention dimensions are required for GatedDeltaNet")
        model_dtype = _qwen_model_dtype(dtype)
        device = _validate_device(device)
        key_heads, value_heads, key_dim, value_dim, kernel = config._require_linear_contract()
        self.config = config
        self.dtype = model_dtype
        self.device = device
        self.key_heads = key_heads
        self.value_heads = value_heads
        self.key_head_dim = key_dim
        self.value_head_dim = value_dim
        self.key_width = key_heads * key_dim
        self.value_width = value_heads * value_dim
        self.conv_channels = self.key_width * 2 + self.value_width
        self.state_shape = (value_heads, key_dim, value_dim)
        self.in_proj_qkv = Linear(
            config.hidden_size,
            self.conv_channels,
            bias=False,
            dtype=model_dtype,
            device=device,
        )
        self.in_proj_z = Linear(
            config.hidden_size,
            self.value_width,
            bias=False,
            dtype=model_dtype,
            device=device,
        )
        self.in_proj_b = Linear(
            config.hidden_size,
            value_heads,
            bias=False,
            dtype=model_dtype,
            device=device,
        )
        self.in_proj_a = Linear(
            config.hidden_size,
            value_heads,
            bias=False,
            dtype=model_dtype,
            device=device,
        )
        self.out_proj = Linear(
            self.value_width,
            config.hidden_size,
            bias=False,
            dtype=model_dtype,
            device=device,
        )
        self.conv1d = _Qwen35DepthwiseConv1D(
            self.conv_channels, kernel, dtype=model_dtype, device=device
        )
        self.A_log = Tensor.tensor(
            np.zeros((value_heads,), dtype=model_dtype), dtype=model_dtype, device=device
        )
        self.dt_bias = Tensor.tensor(
            np.ones((value_heads,), dtype=model_dtype), dtype=model_dtype, device=device
        )
        self.norm = RMSNormGated(
            value_dim, eps=config.rms_norm_eps, dtype=model_dtype, device=device
        )

    def _validate_inputs(
        self, x: Tensor, state: Tensor, history: Tensor
    ) -> None:
        if x.ndim != 2 or x.shape[1] != self.config.hidden_size:
            raise ValueError("linear-attention input has the wrong hidden shape")
        if x.dtype != self.dtype or x.device != self.device:
            raise ValueError("linear-attention input must use model dtype and device")
        expected_state = (x.shape[0], *self.state_shape)
        if state.shape != expected_state or state.dtype != np.dtype(np.float32):
            raise ValueError(
                f"recurrent state must have shape {expected_state} and dtype float32"
            )
        expected_history = (x.shape[0], self.conv_channels, self.conv1d.kernel_size - 1)
        if history.shape != expected_history or history.dtype != self.dtype:
            raise ValueError(
                f"convolution history must have shape {expected_history} and model dtype"
            )
        if state.device != self.device or history.device != self.device:
            raise ValueError(f"linear-attention state/history must be on device {self.device!r}")

    def _repeat_key_heads(self, input: Tensor, batch: int) -> Tensor:
        if self.key_heads == self.value_heads:
            return input
        groups = self.value_heads // self.key_heads
        return input.reshape((batch, self.key_heads, 1, input.shape[-1])).expand(
            (batch, self.key_heads, groups, input.shape[-1])
        ).reshape((batch, self.value_heads, input.shape[-1]))

    def forward_step(
        self, x: Tensor, state: Tensor, history: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return mixer output and proposed recurrent/history state."""
        self._validate_inputs(x, state, history)
        batch = x.shape[0]
        qkv, proposed_history = self.conv1d.forward_step(
            self.in_proj_qkv(x), history
        )
        q, k, v = qkv.split((self.key_width, self.key_width, self.value_width), axis=-1)
        q = self._repeat_key_heads(q.reshape((batch, self.key_heads, self.key_head_dim)), batch)
        k = self._repeat_key_heads(k.reshape((batch, self.key_heads, self.key_head_dim)), batch)
        v = v.reshape((batch, self.value_heads, self.value_head_dim))
        z = self.in_proj_z(x).reshape((batch, self.value_heads, self.value_head_dim))
        beta = _qwen_sigmoid(self.in_proj_b(x)).cast(np.float32)
        a = self.in_proj_a(x).cast(np.float32) + self.dt_bias.cast(np.float32)
        decay_log = -self.A_log.cast(np.float32).exp() * _stable_softplus(a)

        q = _l2_normalize(q) / np.sqrt(self.key_head_dim)
        k = _l2_normalize(k)
        q = q.cast(np.float32)
        k = k.cast(np.float32)
        v = v.cast(np.float32)
        decayed_state = state * decay_log.exp().reshape(
            (batch, self.value_heads, 1, 1)
        )
        contraction = (decayed_state * k.unsqueeze(-1)).sum(axis=-2)
        delta = (v - contraction) * beta.unsqueeze(-1)
        proposed_state = decayed_state + k.unsqueeze(-1) * delta.unsqueeze(-2)
        output = (proposed_state * q.unsqueeze(-1)).sum(axis=-2)
        output = output.reshape((batch * self.value_heads, self.value_head_dim))
        gate = z.reshape((batch * self.value_heads, self.value_head_dim))
        output = self.norm(output.cast(self.dtype), gate).reshape(
            (batch, self.value_width)
        )
        return self.out_proj(output), proposed_state, proposed_history


class _Qwen35LinearBlock(Module):
    """Pre-norm GatedDeltaNet residual block with pure state proposals."""

    def __init__(
        self,
        config: Qwen35Config,
        *,
        dtype: Any = np.float32,
        device: DeviceLike = "cpu",
    ) -> None:
        super().__init__()
        _require_qwen_config(config)
        model_dtype = _qwen_model_dtype(dtype)
        device = _validate_device(device)
        self.input_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=model_dtype, device=device
        )
        self.linear_attn = _Qwen35GatedDeltaNet(
            config, dtype=model_dtype, device=device
        )
        self.post_attention_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=model_dtype, device=device
        )
        self.mlp = _Qwen35MLP(config, dtype=model_dtype, device=device)

    def forward_step(
        self, x: Tensor, state: Tensor, history: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        output, proposed_state, proposed_history = self.linear_attn.forward_step(
            self.input_layernorm(x), state, history
        )
        x = x + output
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, proposed_state, proposed_history


class _Qwen35Block(Module):
    """Pre-norm full-attention residual block with transactional KV proposals."""

    def __init__(
        self,
        config: Qwen35Config,
        cache_capacity: int,
        *,
        dtype: Any = np.float32,
        device: DeviceLike = "cpu",
    ) -> None:
        super().__init__()
        _require_qwen_config(config)
        model_dtype = _qwen_model_dtype(dtype)
        device = _validate_device(device)
        self.input_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=model_dtype, device=device
        )
        self.self_attn = _Qwen35SelfAttention(
            config, cache_capacity, dtype=model_dtype, device=device
        )
        self.post_attention_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=model_dtype, device=device
        )
        self.mlp = _Qwen35MLP(config, dtype=model_dtype, device=device)

    def forward_step(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        *,
        cache_position: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        attention, new_key, new_value = self.self_attn.forward_step(
            self.input_layernorm(x), cos, sin, key_cache, value_cache,
            cache_position=cache_position,
        )
        x = x + attention
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, new_key, new_value

    def forward(self, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor, Tensor]:
        return self.forward_step(*args, **kwargs)


class Qwen35(Module):
    """One-token mixed Qwen graph with tied embedding logits and pure state proposals."""

    device: DeviceLike

    def __init__(
        self,
        config: Qwen35Config,
        *,
        cache_capacity: int,
        dtype: Any = np.float32,
        device: DeviceLike = "cpu",
    ) -> None:
        super().__init__()
        _require_qwen_config(config)
        device = _validate_device(device)
        model_dtype = _qwen_model_dtype(dtype)
        cache_capacity = _positive_int("cache_capacity", cache_capacity)
        if cache_capacity > config.max_position_embeddings:
            raise ValueError("cache_capacity must not exceed max_position_embeddings")
        self.config = config
        self.cache_capacity = cache_capacity
        self.dtype = model_dtype
        self.device = device
        self.embed_tokens = Embedding(
            config.vocab_size, config.hidden_size, dtype=model_dtype, device=device
        )
        self.rotary_emb = _Qwen35Rotary(config, device=device)
        self.layers = ModuleList(
            (
                _Qwen35Block(config, cache_capacity, dtype=model_dtype, device=device)
                if layer_type == "full_attention"
                else _Qwen35LinearBlock(config, dtype=model_dtype, device=device)
            )
            for layer_type in config.layer_types
        )
        self.norm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=model_dtype, device=device
        )
        self.eval()

    def _validate_inputs(
        self,
        token_ids: Tensor,
        position: Tensor,
        full_key_cache: Sequence[Tensor],
        full_value_cache: Sequence[Tensor],
        linear_state_cache: Sequence[Tensor],
        linear_history_cache: Sequence[Tensor],
    ) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...], tuple[Tensor, ...], tuple[Tensor, ...]]:
        if not isinstance(token_ids, Tensor):
            raise TypeError("token_ids must be a Tensor")
        if token_ids.ndim != 1 or token_ids.dtype != np.dtype(np.int64):
            raise ValueError("token_ids must have shape (B,) and dtype np.int64")
        if token_ids.device != self.device:
            raise ValueError(f"token_ids must be on device {self.device!r}")
        _position_vector(position, self.device)
        try:
            keys = tuple(full_key_cache)
            values = tuple(full_value_cache)
            states = tuple(linear_state_cache)
            histories = tuple(linear_history_cache)
        except TypeError as error:
            raise TypeError(
                "Qwen state inputs must be per-layer Tensor sequences"
            ) from error
        full_layers = self.config.layer_types.count("full_attention")
        linear_layers = self.config.layer_types.count("linear_attention")
        if len(keys) != full_layers or len(values) != full_layers:
            raise ValueError(
                f"full K/V inputs must each contain {full_layers} physical layers"
            )
        if len(states) != linear_layers or len(histories) != linear_layers:
            raise ValueError(
                f"linear state/history inputs must each contain {linear_layers} physical layers"
            )
        expected = self.config.full_attention_kv_shape_for(
            self.cache_capacity, batch_size=token_ids.shape[0]
        )
        for index, (key, value) in enumerate(zip(keys, values, strict=True)):
            if not isinstance(key, Tensor) or not isinstance(value, Tensor):
                raise TypeError(f"cache layer {index} must contain Tensor key/value inputs")
            if key.shape != expected or value.shape != expected:
                raise ValueError(f"cache layer {index} must have key/value shape {expected}")
            if key.dtype != self.dtype or value.dtype != self.dtype:
                raise ValueError(f"cache layer {index} must use model dtype {self.dtype.name}")
            if key.device != self.device or value.device != self.device:
                raise ValueError(f"cache layer {index} must be on device {self.device!r}")
        if linear_layers:
            expected_state = self.config.delta_state_shape_for(batch_size=token_ids.shape[0])
            expected_history = self.config.conv_history_shape_for(batch_size=token_ids.shape[0])
            for index, (state, history) in enumerate(zip(states, histories, strict=True)):
                if not isinstance(state, Tensor) or not isinstance(history, Tensor):
                    raise TypeError(
                        f"linear layer {index} must contain Tensor state/history inputs"
                    )
                if state.shape != expected_state or state.dtype != np.dtype(np.float32):
                    raise ValueError(
                        f"linear state {index} must have shape {expected_state} and float32 dtype"
                    )
                if history.shape != expected_history or history.dtype != self.dtype:
                    raise ValueError(
                        f"linear history {index} must have shape {expected_history} and model dtype"
                    )
                if state.device != self.device or history.device != self.device:
                    raise ValueError(
                        f"linear state/history {index} must be on device {self.device!r}"
                    )
        return keys, values, states, histories

    def embed_rope(
        self, token_ids: Tensor, position: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return embedded tokens and one shared cos/sin DAG for all layers."""
        hidden = self.embed_tokens(token_ids)
        cos, sin = self.rotary_emb(position)
        return hidden, cos, sin

    def forward_step(
        self,
        token_ids: Tensor,
        position: Tensor,
        full_key_cache: Sequence[Tensor],
        full_value_cache: Sequence[Tensor],
        linear_state_cache: Sequence[Tensor] = (),
        linear_history_cache: Sequence[Tensor] = (),
    ) -> tuple[
        Tensor,
        tuple[Tensor, ...],
        tuple[Tensor, ...],
        tuple[Tensor, ...],
        tuple[Tensor, ...],
    ]:
        """Build one pure token step with deterministic per-type state sequences.

        ``full_key_cache``/``full_value_cache`` contain only full-attention layers
        in physical layer order.  ``linear_state_cache``/``linear_history_cache``
        contain only linear-attention layers in physical layer order.  The return
        value is ``(logits, full_keys, full_values, linear_states,
        linear_histories)``; none of the input state tensors is mutated.
        """
        keys, values, states, histories = self._validate_inputs(
            token_ids,
            position,
            full_key_cache,
            full_value_cache,
            linear_state_cache,
            linear_history_cache,
        )
        hidden, cos, sin = self.embed_rope(token_ids, position)
        new_keys: list[Tensor] = []
        new_values: list[Tensor] = []
        new_states: list[Tensor] = []
        new_histories: list[Tensor] = []
        full_index = 0
        linear_index = 0
        for index, layer in enumerate(self.layers):
            if self.config.layer_types[index] == "full_attention":
                full_layer = cast(_Qwen35Block, layer)
                hidden, new_key, new_value = full_layer.forward_step(
                    hidden,
                    cos,
                    sin,
                    keys[full_index],
                    values[full_index],
                    cache_position=position,
                )
                new_keys.append(new_key)
                new_values.append(new_value)
                full_index += 1
            else:
                linear_layer = cast(_Qwen35LinearBlock, layer)
                hidden, new_state, new_history = linear_layer.forward_step(
                    hidden, states[linear_index], histories[linear_index]
                )
                new_states.append(new_state)
                new_histories.append(new_history)
                linear_index += 1
        hidden = self.norm(hidden)
        logits = hidden.matmul(self.embed_tokens.weight.T)
        return (
            logits,
            tuple(new_keys),
            tuple(new_values),
            tuple(new_states),
            tuple(new_histories),
        )

    def forward(
        self, *args: Any, **kwargs: Any
    ) -> tuple[
        Tensor,
        tuple[Tensor, ...],
        tuple[Tensor, ...],
        tuple[Tensor, ...],
        tuple[Tensor, ...],
    ]:
        return self.forward_step(*args, **kwargs)


__all__ = [
    "Qwen35",
    "Qwen35Config",
]
