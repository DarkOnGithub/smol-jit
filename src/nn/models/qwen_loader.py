"""Transactional Qwen3.5 checkpoint mapping and safetensors loading."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np
from safetensors import safe_open

from backends.backend import DeviceLike

from .qwen import QWEN_LANGUAGE_MODEL_PREFIX, Qwen35, Qwen35Config

_VISUAL_KEY = re.compile(
    r"^(?:model\.)?(?:visual|vision|vision_tower|visual_encoder)(?:\.|$)"
)
_MTP_KEY = re.compile(
    r"^(?:model\.)?language_model\.(?:mtp|mtp_layers|mtp_head)(?:\.|$)"
    r"|^(?:model\.)?(?:mtp|mtp_layers|mtp_head)(?:\.|$)"
)
_ALLOWED_SAFE_DTYPES = frozenset(("F16", "F32", "F64", "BF16"))


@dataclass(frozen=True, slots=True)
class _ResolvedCheckpoint:
    root: Path
    trusted_remote: bool


@dataclass(frozen=True, slots=True)
class QwenLoadReport:
    """Immutable result metadata for a Qwen state mapping."""

    loaded: tuple[str, ...]
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]
    ignored: tuple[str, ...]

    @property
    def loaded_keys(self) -> tuple[str, ...]:
        return self.loaded

    @property
    def missing_keys(self) -> tuple[str, ...]:
        return self.missing

    @property
    def unexpected_keys(self) -> tuple[str, ...]:
        return self.unexpected

    @property
    def ignored_keys(self) -> tuple[str, ...]:
        return self.ignored


class QwenStateDictError(RuntimeError):
    """Raised when a Qwen checkpoint cannot be loaded transactionally."""

    def __init__(self, message: str, report: QwenLoadReport) -> None:
        super().__init__(message)
        self.report = report


def _error(
    message: str,
    expected: tuple[str, ...],
    *,
    loaded: tuple[str, ...] = (),
    unexpected: tuple[str, ...] = (),
    ignored: tuple[str, ...] = (),
) -> QwenStateDictError:
    report = QwenLoadReport(
        loaded=loaded,
        missing=tuple(name for name in expected if name not in loaded),
        unexpected=unexpected,
        ignored=ignored,
    )
    return QwenStateDictError(message, report)


def _strict_error(report: QwenLoadReport) -> QwenStateDictError:
    details: list[str] = []
    if report.missing:
        details.append("missing keys: " + ", ".join(report.missing))
    if report.unexpected:
        details.append("unexpected keys: " + ", ".join(report.unexpected))
    return QwenStateDictError(
        "Qwen3.5 checkpoint does not match model: " + "; ".join(details), report
    )


def _as_numpy(value: Any, key: str) -> np.ndarray:
    """Convert NumPy and torch-like values without importing Transformers."""
    candidate = value
    detach = getattr(candidate, "detach", None)
    if callable(detach):
        candidate = detach()
    cpu = getattr(candidate, "cpu", None)
    if callable(cpu):
        candidate = cpu()
    to_numpy = getattr(candidate, "numpy", None)
    if callable(to_numpy):
        try:
            candidate = to_numpy()
        except (TypeError, RuntimeError):
            # torch.bfloat16 cannot be converted directly by some torch/NumPy
            # combinations.  float() is transport-only and the destination
            # engine dtype conversion happens below.
            as_float = getattr(candidate, "float", None)
            if not callable(as_float):
                raise
            float_value: Any = as_float()
            candidate = float_value.numpy()
    try:
        array = np.asarray(candidate)
    except (TypeError, ValueError) as error:
        raise QwenStateDictError(
            f"checkpoint value for {key!r} is not array-like",
            QwenLoadReport((), (), (key,), ()),
        ) from error
    if array.dtype.kind != "f":
        raise QwenStateDictError(
            f"checkpoint value for {key!r} must be floating point, got {array.dtype}",
            QwenLoadReport((), (), (key,), ()),
        )
    return array


def _canonical_key(key: str) -> str:
    if key.startswith(QWEN_LANGUAGE_MODEL_PREFIX):
        return key.removeprefix(QWEN_LANGUAGE_MODEL_PREFIX)
    return key


def _is_ignored(key: str) -> bool:
    return bool(_VISUAL_KEY.match(key) or _MTP_KEY.match(key))


def _normalize_value(
    key: str,
    value: Any,
    expected_shape: tuple[int, ...],
    target_dtype: np.dtype,
) -> np.ndarray:
    array = _as_numpy(value, key)
    if array.shape != expected_shape:
        raise ValueError(
            f"shape mismatch for {key!r}: expected {expected_shape}, got {array.shape}"
        )
    return np.ascontiguousarray(array, dtype=target_dtype)


def _restore_handles(model: Qwen35, originals: Mapping[str, Any]) -> None:
    for name, tensor in originals.items():
        owner, leaf = model._owner_for_parameter(name)
        setattr(owner, leaf, tensor)


def _apply_transaction(
    model: Qwen35, normalized: Mapping[str, np.ndarray]
) -> None:
    originals = model.state_dict()
    try:
        model.load_state_dict(normalized, strict=False)
    except Exception:
        _restore_handles(model, originals)
        raise


def load_qwen_state_dict(
    model: Qwen35,
    mapping: Mapping[str, Any],
    *,
    strict: bool = True,
) -> QwenLoadReport:
    """Validate and transactionally load canonical or official Qwen keys.

    Official names are accepted only with the exact
    ``model.language_model.`` prefix and are normalized to the engine suffix.
    Qwen's tied checkpoint contains ``embed_tokens.weight`` only; any supplied
    ``lm_head.weight`` is unexpected and can never override the tied embedding.
    """
    if not isinstance(model, Qwen35):
        raise TypeError("model must be a Qwen35")
    if not isinstance(mapping, Mapping):
        raise TypeError("mapping must be a mapping of checkpoint names to arrays")
    if not isinstance(strict, bool):
        raise TypeError("strict must be a bool")

    expected = model.state_dict()
    expected_names = tuple(expected)
    target_dtype = np.dtype(model.dtype)
    normalized: dict[str, np.ndarray] = {}
    supplied_keys: dict[str, str] = {}
    unexpected: list[str] = []
    ignored: list[str] = []

    for raw_key, value in mapping.items():
        if not isinstance(raw_key, str):
            raise TypeError("checkpoint state keys must be strings")
        if _is_ignored(raw_key):
            ignored.append(raw_key)
            continue
        canonical = _canonical_key(raw_key)
        if canonical not in expected:
            unexpected.append(raw_key)
            continue
        if canonical in supplied_keys:
            loaded = tuple(name for name in expected_names if name in normalized)
            report = QwenLoadReport(
                loaded=loaded,
                missing=tuple(name for name in expected_names if name not in normalized),
                unexpected=tuple(unexpected) + (raw_key, supplied_keys[canonical]),
                ignored=tuple(ignored),
            )
            raise QwenStateDictError(
                f"duplicate normalized Qwen key {canonical!r} from "
                f"{supplied_keys[canonical]!r} and {raw_key!r}",
                report,
            )
        try:
            normalized[canonical] = _normalize_value(
                raw_key, value, tuple(expected[canonical].shape), target_dtype
            )
        except (QwenStateDictError, ValueError, TypeError) as error:
            loaded = tuple(name for name in expected_names if name in normalized)
            report = QwenLoadReport(
                loaded=loaded,
                missing=tuple(name for name in expected_names if name not in normalized),
                unexpected=tuple(unexpected),
                ignored=tuple(ignored),
            )
            if isinstance(error, QwenStateDictError):
                raise QwenStateDictError(str(error), report) from error
            raise QwenStateDictError(str(error), report) from error
        supplied_keys[canonical] = raw_key

    loaded = tuple(name for name in expected_names if name in normalized)
    report = QwenLoadReport(
        loaded=loaded,
        missing=tuple(name for name in expected_names if name not in normalized),
        unexpected=tuple(unexpected),
        ignored=tuple(ignored),
    )
    if strict and (report.missing or report.unexpected):
        raise _strict_error(report)
    _apply_transaction(model, normalized)
    return report


def _engine_dtype(dtype: Any) -> np.dtype:
    try:
        result = np.dtype(dtype)
    except TypeError as error:
        raise TypeError("Qwen engine dtype must be float16 or float32") from error
    if result not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise ValueError("Qwen engine dtype must be float16 or float32")
    return result


def _expected_shapes(config: Qwen35Config) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        "embed_tokens.weight": (config.vocab_size, config.hidden_size)
    }
    for index, layer_type in enumerate(config.layer_types):
        prefix = f"layers.{index}"
        shapes[f"{prefix}.input_layernorm.weight"] = (config.hidden_size,)
        if layer_type == "full_attention":
            shapes.update(
                {
                    f"{prefix}.self_attn.q_proj.weight": (
                        2 * config.num_attention_heads * config.head_dim,
                        config.hidden_size,
                    ),
                    f"{prefix}.self_attn.k_proj.weight": (
                        config.num_key_value_heads * config.head_dim,
                        config.hidden_size,
                    ),
                    f"{prefix}.self_attn.v_proj.weight": (
                        config.num_key_value_heads * config.head_dim,
                        config.hidden_size,
                    ),
                    f"{prefix}.self_attn.o_proj.weight": (
                        config.hidden_size,
                        config.num_attention_heads * config.head_dim,
                    ),
                    f"{prefix}.self_attn.q_norm.weight": (config.head_dim,),
                    f"{prefix}.self_attn.k_norm.weight": (config.head_dim,),
                }
            )
        else:
            key_heads, value_heads, key_dim, value_dim, kernel = config._require_linear_contract()
            key_width = key_heads * key_dim
            value_width = value_heads * value_dim
            linear_prefix = f"{prefix}.linear_attn"
            shapes.update(
                {
                    f"{linear_prefix}.in_proj_qkv.weight": (
                        key_width * 2 + value_width,
                        config.hidden_size,
                    ),
                    f"{linear_prefix}.in_proj_z.weight": (value_width, config.hidden_size),
                    f"{linear_prefix}.in_proj_b.weight": (value_heads, config.hidden_size),
                    f"{linear_prefix}.in_proj_a.weight": (value_heads, config.hidden_size),
                    f"{linear_prefix}.out_proj.weight": (config.hidden_size, value_width),
                    f"{linear_prefix}.conv1d.weight": (
                        key_width * 2 + value_width,
                        1,
                        kernel,
                    ),
                    f"{linear_prefix}.A_log": (value_heads,),
                    f"{linear_prefix}.dt_bias": (value_heads,),
                    f"{linear_prefix}.norm.weight": (value_dim,),
                }
            )
        shapes[f"{prefix}.post_attention_layernorm.weight"] = (config.hidden_size,)
        shapes[f"{prefix}.mlp.gate_proj.weight"] = (
            config.intermediate_size,
            config.hidden_size,
        )
        shapes[f"{prefix}.mlp.up_proj.weight"] = (
            config.intermediate_size,
            config.hidden_size,
        )
        shapes[f"{prefix}.mlp.down_proj.weight"] = (
            config.hidden_size,
            config.intermediate_size,
        )
    shapes["norm.weight"] = (config.hidden_size,)
    return shapes


def _snapshot_download(repo_id: str) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise ImportError(
            "loading Qwen checkpoints by model ID requires huggingface-hub"
        ) from error
    return Path(
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=["config.json", "*.safetensors", "*.index.json"],
        )
    )


def _resolve_checkpoint(checkpoint: str | Path) -> _ResolvedCheckpoint:
    source = Path(checkpoint).expanduser()
    if source.exists():
        if not source.is_dir():
            raise ValueError("Qwen checkpoint path must be a directory")
        return _ResolvedCheckpoint(source.resolve(), trusted_remote=False)
    return _ResolvedCheckpoint(
        _snapshot_download(str(checkpoint)).expanduser().resolve(), trusted_remote=True
    )


def _safe_child(root: Path, relative: str, *, trusted_remote: bool = False) -> Path:
    if not isinstance(relative, str) or not relative:
        raise QwenStateDictError(
            "safetensors index contains an invalid shard path",
            QwenLoadReport((), (), (), ()),
        )

    relative_path = Path(relative)
    if (
        relative_path.is_absolute()
        or PureWindowsPath(relative).is_absolute()
        or ".." in relative_path.parts
        or ".." in PureWindowsPath(relative).parts
    ):
        raise QwenStateDictError(
            f"safetensors shard escapes checkpoint directory: {relative!r}",
            QwenLoadReport((), (), (relative,), ()),
        )
    if relative_path.suffix != ".safetensors" or not relative.endswith(".safetensors"):
        raise QwenStateDictError(
            f"safetensors shard path has an invalid suffix: {relative!r}",
            QwenLoadReport((), (), (relative,), ()),
        )

    checkpoint_root = root.resolve()
    candidate = checkpoint_root / relative_path
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise QwenStateDictError(
            f"safetensors shard does not exist: {relative!r}",
            QwenLoadReport((), (), (relative,), ()),
        ) from error
    if not resolved.is_file():
        raise QwenStateDictError(
            f"safetensors shard does not exist: {relative!r}",
            QwenLoadReport((), (), (relative,), ()),
        )
    if not trusted_remote and checkpoint_root not in resolved.parents:
        raise QwenStateDictError(
            f"safetensors shard escapes checkpoint directory: {relative!r}",
            QwenLoadReport((), (), (relative,), ()),
        )
    return resolved


def _header(path: Path) -> dict[str, tuple[tuple[int, ...], str]]:
    try:
        with safe_open(str(path), framework="np", device="cpu") as handle:
            result: dict[str, tuple[tuple[int, ...], str]] = {}
            keys = handle.keys()
            for key in keys:
                tensor_slice = handle.get_slice(key)
                result[key] = (
                    tuple(tensor_slice.get_shape()),
                    tensor_slice.get_dtype(),
                )
            return result
    except Exception as error:
        raise QwenStateDictError(
            f"could not read safetensors header {str(path)!r}",
            QwenLoadReport((), (), (str(path),), ()),
        ) from error


def _reject_duplicate_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _manifest_error(message: str, *, unexpected: tuple[str, ...] = ()) -> QwenStateDictError:
    return QwenStateDictError(
        message,
        QwenLoadReport(loaded=(), missing=(), unexpected=unexpected, ignored=()),
    )


def _manifest(
    root: Path, *, trusted_remote: bool = False
) -> tuple[dict[str, Path], dict[str, tuple[tuple[int, ...], str]]]:
    indexes = sorted(root.glob("*.safetensors.index.json"))
    if len(indexes) > 1:
        raise _manifest_error(
            "checkpoint contains multiple safetensors indexes",
            unexpected=tuple(str(path.name) for path in indexes),
        )

    key_to_path: dict[str, Path] = {}
    headers: dict[str, tuple[tuple[int, ...], str]] = {}
    paths: set[Path] = set()
    if indexes:
        try:
            index = json.loads(
                indexes[0].read_text(encoding="utf-8"),
                object_pairs_hook=_reject_duplicate_json_pairs,
            )
            weight_map = index["weight_map"]
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError("invalid safetensors index manifest") from error
        if not isinstance(weight_map, Mapping):
            raise ValueError("safetensors index weight_map must be a mapping")
        for key, relative in weight_map.items():
            if not isinstance(key, str) or not key or not isinstance(relative, str):
                raise TypeError("safetensors index keys and shard paths must be strings")
            path = _safe_child(root, relative, trusted_remote=trusted_remote)
            key_to_path[key] = path
            paths.add(path)
    else:
        single = root / "model.safetensors"
        if single.is_file():
            single = _safe_child(root, "model.safetensors", trusted_remote=trusted_remote)
        else:
            candidates = sorted(root.glob("*.safetensors"))
            if len(candidates) != 1:
                raise FileNotFoundError("expected one model.safetensors or an index manifest")
            single = _safe_child(
                root, candidates[0].name, trusted_remote=trusted_remote
            )
        paths.add(single)

    if indexes:
        for path in sorted(paths):
            shard_header = _header(path)
            assigned = {key for key, assigned_path in key_to_path.items() if assigned_path == path}
            actual = set(shard_header)
            if actual != assigned:
                extras = tuple(sorted(actual - assigned))
                missing = tuple(sorted(assigned - actual))
                details: list[str] = []
                if extras:
                    details.append("unindexed header tensors: " + ", ".join(extras))
                if missing:
                    details.append("indexed tensors absent from shard: " + ", ".join(missing))
                raise _manifest_error("; ".join(details), unexpected=extras)
            headers.update(shard_header)
    else:
        path = next(iter(paths))
        shard_header = _header(path)
        key_to_path = {key: path for key in shard_header}
        headers.update(shard_header)
    return key_to_path, headers


def _classify_manifest(
    key_to_path: Mapping[str, Path],
    headers: Mapping[str, tuple[tuple[int, ...], str]],
    expected: Mapping[str, tuple[int, ...]],
) -> tuple[QwenLoadReport, dict[str, tuple[str, Path]]]:
    expected_raw: dict[str, tuple[str, Path]] = {}
    unexpected: list[str] = []
    ignored: list[str] = []
    for raw_key, path in key_to_path.items():
        if _is_ignored(raw_key):
            ignored.append(raw_key)
            continue
        canonical = _canonical_key(raw_key)
        if canonical not in expected:
            unexpected.append(raw_key)
            continue
        if canonical in expected_raw:
            loaded = tuple(name for name in expected if name in expected_raw)
            previous_raw = expected_raw[canonical][0]
            raise QwenStateDictError(
                f"duplicate normalized Qwen key {canonical!r} from {previous_raw!r} and {raw_key!r}",
                QwenLoadReport(
                    loaded,
                    tuple(name for name in expected if name not in expected_raw),
                    tuple(unexpected) + (raw_key, previous_raw),
                    tuple(ignored),
                ),
            )
        shape, dtype = headers[raw_key]
        loaded = tuple(name for name in expected if name in expected_raw)
        if shape != expected[canonical]:
            raise QwenStateDictError(
                f"shape mismatch for {raw_key!r}: expected {expected[canonical]}, got {shape}",
                QwenLoadReport(
                    loaded,
                    tuple(name for name in expected if name not in expected_raw),
                    tuple(unexpected),
                    tuple(ignored),
                ),
            )
        if str(dtype).upper() not in _ALLOWED_SAFE_DTYPES:
            raise QwenStateDictError(
                f"unsupported floating dtype {dtype!r} for {raw_key!r}",
                QwenLoadReport(
                    loaded,
                    tuple(name for name in expected if name not in expected_raw),
                    tuple(unexpected),
                    tuple(ignored),
                ),
            )
        expected_raw[canonical] = (raw_key, path)
    loaded = tuple(name for name in expected if name in expected_raw)
    report = QwenLoadReport(
        loaded=loaded,
        missing=tuple(name for name in expected if name not in expected_raw),
        unexpected=tuple(unexpected),
        ignored=tuple(ignored),
    )
    if report.missing or report.unexpected:
        raise _strict_error(report)
    return report, expected_raw


def _stream_expected(
    model: Qwen35,
    expected_raw: Mapping[str, tuple[str, Path]],
    expected_names: tuple[str, ...],
) -> None:
    by_path: dict[Path, list[tuple[str, str]]] = {}
    for canonical in expected_names:
        if canonical in expected_raw:
            raw_key, path = expected_raw[canonical]
            by_path.setdefault(path, []).append((canonical, raw_key))
    for path, entries in by_path.items():
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for canonical, raw_key in entries:
                value = handle.get_tensor(raw_key)
                array = _normalize_value(
                    raw_key,
                    value,
                    tuple(model.state_dict()[canonical].shape),
                    np.dtype(model.dtype),
                )
                model.load_state_dict({canonical: array}, strict=False)


def load_qwen_pretrained(
    checkpoint: str | Path,
    *,
    cache_capacity: int,
    dtype: Any = np.float32,
    device: DeviceLike = "cpu",
) -> Qwen35:
    """Resolve, manifest-validate, stream, and return a private Qwen model."""
    if not isinstance(cache_capacity, int) or isinstance(cache_capacity, bool):
        raise TypeError("cache_capacity must be an integer")
    if cache_capacity <= 0:
        raise ValueError("cache_capacity must be positive")
    target_dtype = _engine_dtype(dtype)
    resolved_checkpoint = _resolve_checkpoint(checkpoint)
    root = resolved_checkpoint.root
    config = Qwen35Config.from_config_file(root / "config.json")
    if cache_capacity > config.max_position_embeddings:
        raise ValueError("cache_capacity must not exceed max_position_embeddings")
    expected_shapes = _expected_shapes(config)
    key_to_path, headers = _manifest(
        root, trusted_remote=resolved_checkpoint.trusted_remote
    )
    _report, expected_raw = _classify_manifest(key_to_path, headers, expected_shapes)
    model = Qwen35(
        config,
        cache_capacity=cache_capacity,
        dtype=target_dtype,
        device=device,
    )
    actual_shapes = {name: tuple(tensor.shape) for name, tensor in model.state_dict().items()}
    if actual_shapes != expected_shapes:
        raise RuntimeError("Qwen loader shape contract disagrees with Qwen35 model")
    _stream_expected(model, expected_raw, tuple(expected_shapes))
    return model


__all__ = [
    "QwenLoadReport",
    "QwenStateDictError",
    "load_qwen_pretrained",
    "load_qwen_state_dict",
]
