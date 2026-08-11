"""Dense text-only Qwen3.5 configuration and inference graph."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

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

QWEN_LANGUAGE_MODEL_PREFIX = "model.language_model."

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

_REQUIRED_INT_ALIASES = (
    ("hidden_size", "n_embed"),
    ("num_attention_heads", "n_heads"),
    ("num_key_value_heads", "n_kv_heads"),
    ("num_hidden_layers", "n_layer"),
    ("intermediate_size", "n_mlp"),
    ("vocab_size", "n_vocab"),
    ("max_position_embeddings", "context_length"),
    ("head_dim", "d_head"),
)
_LINEAR_INT_ALIASES = (
    ("linear_num_key_heads", "n_linear_k_heads"),
    ("linear_num_value_heads", "n_linear_v_heads"),
    ("linear_key_head_dim", "d_linear_k"),
    ("linear_value_head_dim", "d_linear_v"),
    ("linear_conv_kernel_dim", "linear_conv_kernel"),
)


def _selected(
    values: Mapping[str, Any], names: Sequence[str], *, default: Any = _MISSING
) -> Any:
    """Select one canonical field while rejecting conflicting aliases."""
    return _selected_from_sources((values,), names, default=default)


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


def _positive_alias_fields(
    values: Mapping[str, Any],
    aliases: Sequence[tuple[str, str]],
    *,
    optional: bool = False,
) -> dict[str, int | None]:
    result: dict[str, int | None] = {}
    for name, alias in aliases:
        value = _selected(values, (name, alias), default=None if optional else _MISSING)
        result[name] = None if value is None else _positive_int(name, value)
    return result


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
    outer: Mapping[str, Any], text: Mapping[str, Any]
) -> None:
    sparse = _MOE_KEYS.intersection(set(outer) | set(text))
    if sparse:
        found = ", ".join(sorted(sparse))
        raise ValueError("Qwen3.5 sparse/MoE config is unsupported: " + found)

    if "mamba_dtype" in outer or "mamba_dtype" in text:
        raise ValueError(
            "Qwen3.5 accepts only the official mamba_ssm_dtype compatibility field"
        )
    for values in (outer, text):
        if "mamba_ssm_dtype" in values and values["mamba_ssm_dtype"] != "float32":
            raise ValueError("Qwen3.5 mamba_ssm_dtype must be the official 'float32'")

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


def _validate_execution_metadata(
    config: Qwen35Config,
    sources: Sequence[Mapping[str, Any]],
    text: Mapping[str, Any],
    rope: Mapping[str, Any],
) -> None:
    if _selected(text, ("use_cache",), default=True) is not True:
        raise ValueError("Qwen3.5 inference requires use_cache=true")
    dtype = _selected_from_sources(sources, ("torch_dtype", "dtype"), default=None)
    if dtype is not None and (
        not isinstance(dtype, str)
        or dtype not in {"bfloat16", "float16", "float32"}
    ):
        raise ValueError("Qwen3.5 dtype must be bfloat16, float16, or float32")

    dropout = _finite_float(
        "attention_dropout",
        _selected_from_sources(sources, ("attention_dropout",), default=0.0),
    )
    if dropout != 0:
        raise ValueError("Qwen3.5 inference requires attention_dropout=0")

    interval = _selected(text, ("full_attention_interval",), default=None)
    if interval is not None:
        interval = _positive_int("full_attention_interval", interval)
        expected = tuple(
            "full_attention" if (index + 1) % interval == 0 else "linear_attention"
            for index in range(config.num_hidden_layers)
        )
        if config.layer_types != expected:
            raise ValueError("full_attention_interval contradicts layer_types")

    interleaved = _selected_from_sources(
        (rope, text), ("mrope_interleaved",), default=None
    )
    sections = _selected_from_sources((rope, text), ("mrope_section",), default=None)
    if (interleaved is None) != (sections is None):
        raise ValueError("mrope_interleaved and mrope_section must be provided together")
    if interleaved is not None:
        if not isinstance(interleaved, bool):
            raise TypeError("mrope_interleaved must be a boolean")
        if isinstance(sections, (str, bytes)) or not isinstance(sections, Sequence):
            raise TypeError("mrope_section must be a sequence")
        if len(sections) != 3 or any(
            isinstance(section, bool) or not isinstance(section, int) or section <= 0
            for section in sections
        ):
            raise ValueError("mrope_section must contain three positive integers")
        if 2 * sum(sections) != config.rotary_dim:
            raise ValueError("mrope_section must cover the rotary dimension")

    stack_fields = {
        "hidden_size",
        "num_attention_heads",
        "num_key_value_heads",
        "num_hidden_layers",
        "intermediate_size",
        "vocab_size",
        "head_dim",
        "layer_types",
    }
    for source in sources:
        for name in ("mtp", "mtp_config"):
            if name not in source:
                continue
            value = source[name]
            if not isinstance(value, Mapping):
                raise TypeError(f"Qwen3.5 {name} must be a mapping")
            if stack_fields.intersection(value):
                raise ValueError(f"Qwen3.5 {name} must not replace the main text stack")
    dedicated = _selected_from_sources(
        sources, ("mtp_use_dedicated_embeddings",), default=False
    )
    if not isinstance(dedicated, bool):
        raise TypeError("mtp_use_dedicated_embeddings must be a boolean")
    if dedicated:
        raise ValueError("Qwen3.5 dedicated MTP embeddings are unsupported")


@dataclass(frozen=True, slots=True)
class Qwen35Config:
    """Immutable dense text-only Qwen3.5 configuration.

    ``max_position_embeddings`` is the model's semantic maximum context.  It
    does not allocate runner storage; callers choose an explicit bounded
    ``cache_capacity`` with :meth:`full_attention_kv_shape_for`.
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

    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        for name, _alias in _REQUIRED_INT_ALIASES:
            _positive_int(name, getattr(self, name))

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

        if not isinstance(self.tie_word_embeddings, bool):
            raise TypeError("tie_word_embeddings must be a boolean")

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


        has_linear = "linear_attention" in normalized_layers
        linear_values = tuple(
            (name, getattr(self, name)) for name, _alias in _LINEAR_INT_ALIASES
        )
        missing = tuple(name for name, value in linear_values if value is None)
        if missing and (has_linear or len(missing) != len(linear_values)):
            reason = (
                "required for linear layers" if has_linear else "incomplete"
            )
            raise ValueError(
                f"linear-attention config fields are {reason}: " + ", ".join(missing)
            )
        if not missing:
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
        _reject_unsupported_fields(config, text)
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

        if _selected(text, ("hidden_act",), default="silu") != "silu":
            raise ValueError("Qwen3.5 supports only hidden_act='silu'")
        if _selected(text, ("attention_bias", "qkv_bias"), default=False) is not False:
            raise ValueError("Qwen3.5 attention bias is unsupported")
        if _selected(text, ("attn_output_gate",), default=True) is not True:
            raise ValueError("Qwen3.5 requires attn_output_gate=true")
        mlp_only = _selected(text, ("mlp_only_layers",), default=[])
        if isinstance(mlp_only, (str, bytes)) or not isinstance(mlp_only, Sequence):
            raise TypeError("mlp_only_layers must be a sequence")
        if mlp_only:
            raise ValueError("Qwen3.5 does not support mlp_only_layers")

        required_fields = _positive_alias_fields(text, _REQUIRED_INT_ALIASES)
        linear_fields = _positive_alias_fields(
            text, _LINEAR_INT_ALIASES, optional=True
        )
        result = cls(
            **required_fields,
            # Deliberately required: unlike GPT-2, Qwen3.5's official head_dim
            # is not hidden_size / num_attention_heads.
            layer_types=tuple(layer_types),
            **linear_fields,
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
        )
        _validate_execution_metadata(result, sources, text, rope_values)
        return result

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

    def delta_state_shape_for(self, *, batch_size: int = 1) -> tuple[int, int, int, int]:
        _positive_int("batch_size", batch_size)
        _, value_heads, key_dim, value_dim, _ = self._require_linear_contract()
        return (batch_size, value_heads, key_dim, value_dim)

    def conv_history_shape_for(self, *, batch_size: int = 1) -> tuple[int, int, int]:
        _positive_int("batch_size", batch_size)
        key_heads, value_heads, key_dim, value_dim, kernel = self._require_linear_contract()
        channels = 2 * key_heads * key_dim + value_heads * value_dim
        return (batch_size, channels, kernel - 1)


def _qwen_model_dtype(dtype: Any) -> np.dtype:
    return _validate_float_dtype(dtype)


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
