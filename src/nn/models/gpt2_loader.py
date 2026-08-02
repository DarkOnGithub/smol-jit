"""Checkpoint mapping and optional external GPT-2 checkpoint loading."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

from backends.backend import DeviceLike

from .gpt2 import GPT, GPTConfig, _model_dtype

_TRANSPOSED_SUFFIXES = frozenset(
    {
        ".attn.c_attn.weight",
        ".attn.c_proj.weight",
        ".mlp.c_fc.weight",
        ".mlp.c_proj.weight",
    }
)
_IGNORED_ATTENTION_BUFFER = re.compile(
    r"^transformer\.h\.\d+\.attn\.(?:bias|masked_bias)$"
)


@dataclass(frozen=True, slots=True)
class LoadReport:
    """Immutable result metadata for a GPT-2 state mapping."""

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


class GPT2StateDictError(RuntimeError):
    """Raised when strict GPT-2 state loading cannot complete."""

    def __init__(self, message: str, report: LoadReport) -> None:
        super().__init__(message)
        self.report = report


def _as_numpy(value: Any, key: str) -> np.ndarray:
    """Convert NumPy and torch-like values without importing torch."""
    candidate = value
    detach = getattr(candidate, "detach", None)
    if callable(detach):
        candidate = detach()
    cpu = getattr(candidate, "cpu", None)
    if callable(cpu):
        candidate = cpu()
    to_numpy = getattr(candidate, "numpy", None)
    if callable(to_numpy):
        candidate = to_numpy()
    try:
        array = np.asarray(candidate)
    except (TypeError, ValueError) as error:
        raise TypeError(f"checkpoint value for {key!r} is not array-like") from error
    if array.dtype.kind != "f":
        raise TypeError(
            f"checkpoint value for {key!r} must be floating point, got {array.dtype}"
        )
    return array


def _normalize_value(
    key: str,
    value: Any,
    expected_shape: tuple[int, ...],
    dtype: np.dtype,
    *,
    transpose: bool,
) -> np.ndarray:
    array = _as_numpy(value, key)
    source_shape = expected_shape[::-1] if transpose else expected_shape
    if array.shape != source_shape:
        orientation = " before Conv1D transpose" if transpose else ""
        raise ValueError(
            f"shape mismatch for {key!r}{orientation}: expected {source_shape}, "
            f"got {array.shape}"
        )
    result = array.T if transpose else array
    return np.ascontiguousarray(result, dtype=dtype)


def _strict_error(report: LoadReport) -> GPT2StateDictError:
    details: list[str] = []
    if report.missing:
        details.append("missing keys: " + ", ".join(report.missing))
    if report.unexpected:
        details.append("unexpected keys: " + ", ".join(report.unexpected))
    return GPT2StateDictError("GPT-2 checkpoint does not match model: " + "; ".join(details), report)


def load_gpt2_state_dict(
    model: GPT,
    state_mapping: Mapping[str, Any],
    *,
    strict: bool = True,
) -> LoadReport:
    """Map an HF GPT-2 state mapping into ``model`` transactionally.

    HF's Conv1D projections use ``(in, out)`` storage.  They are transposed
    into this model's standard ``Linear`` ``(out, in)`` layout.  All values and
    shapes are validated before the model's registered Tensor handles change.
    """
    if not isinstance(model, GPT):
        raise TypeError("model must be a GPT or GPT2LMHeadModel")
    if not isinstance(state_mapping, Mapping):
        raise TypeError("state_mapping must be a mapping of checkpoint names to arrays")
    if not isinstance(strict, bool):
        raise TypeError("strict must be a bool")

    target_dtype = _model_dtype(model.dtype)
    expected = model.state_dict()
    expected_names = tuple(expected)
    ignored: list[str] = []
    unexpected: list[str] = []
    supplied: list[str] = []
    normalized: dict[str, np.ndarray] = {}

    for key, value in state_mapping.items():
        if not isinstance(key, str):
            raise TypeError("checkpoint state keys must be strings")
        if _IGNORED_ATTENTION_BUFFER.fullmatch(key):
            ignored.append(key)
            continue
        if key not in expected:
            unexpected.append(key)
            continue
        supplied.append(key)
        transpose = any(key.endswith(suffix) for suffix in _TRANSPOSED_SUFFIXES)
        normalized[key] = _normalize_value(
            key,
            value,
            tuple(expected[key].shape),
            target_dtype,
            transpose=transpose,
        )

    tied_names = ("transformer.wte.weight", "lm_head.weight")
    tied_values = [normalized[name] for name in tied_names if name in normalized]
    if len(tied_values) == 2:
        if not np.array_equal(tied_values[0], tied_values[1]):
            raise ValueError(
                "tied GPT-2 weights 'transformer.wte.weight' and 'lm_head.weight' "
                "differ in shape or content"
            )
        normalized[tied_names[1]] = tied_values[0]

    missing = tuple(name for name in expected_names if name not in normalized)
    report = LoadReport(
        loaded=tuple(name for name in expected_names if name in normalized),
        missing=missing,
        unexpected=tuple(unexpected),
        ignored=tuple(ignored),
    )
    if strict and (report.missing or report.unexpected):
        raise _strict_error(report)

    # Every conversion, transpose, shape check, and strict check is complete
    # before this call. Module.load_state_dict then preserves tied identity.
    model.load_state_dict(normalized, strict=False)
    return report


def _external_config(external_model: Any) -> dict[str, Any]:
    config = getattr(external_model, "config", None)
    if config is None:
        raise ValueError("external GPT-2 model did not expose a config")
    to_dict = getattr(config, "to_dict", None)
    value = to_dict() if callable(to_dict) else config
    if not isinstance(value, dict):
        raise TypeError("external GPT-2 config could not be converted to a dictionary")
    return value


def load_gpt2_pretrained(
    checkpoint_or_model_id: str | Path,
    *,
    dtype: Any = np.float32,
    device: DeviceLike = "cpu",
) -> GPT:
    """Load a local GPT-2 directory or Hugging Face model ID.

    ``transformers`` is imported only when this optional external-loading API
    is called.  The pure ``load_gpt2_state_dict`` path has no such dependency.
    """
    if not isinstance(device, str) or device not in {"cpu", "gpu"}:
        raise ValueError(
            f"invalid GPT-2 checkpoint device {device!r}; expected exactly 'cpu' or 'gpu'"
        )
    model_dtype = _model_dtype(dtype)
    source = Path(checkpoint_or_model_id).expanduser()
    local = source.is_dir()
    config: GPTConfig | None = None
    if local:
        config = GPTConfig.from_config_file(source / "config.json")
        model_name = str(source)
    else:
        model_name = str(checkpoint_or_model_id)

    try:
        transformers = import_module("transformers")
        ExternalGPT2LMHeadModel = transformers.GPT2LMHeadModel
    except ImportError as error:
        raise ImportError(
            "loading GPT-2 checkpoints requires optional dependency 'transformers'"
        ) from error

    external_model: Any = None
    external_state: Mapping[str, Any] = {}
    try:
        external_model = ExternalGPT2LMHeadModel.from_pretrained(model_name)
    except Exception as error:
        raise RuntimeError(f"could not load GPT-2 checkpoint {model_name!r}") from error

    try:
        if config is None:
            config = GPTConfig.from_hf_config(_external_config(external_model))
        external_state = external_model.state_dict()
        model = GPT(config, dtype=model_dtype, device=device)
        load_gpt2_state_dict(model, external_state, strict=True)
    finally:
        # Do not retain an external model or its state tensors after mapping.
        external_model = None
        external_state = {}
    return model


__all__ = [
    "GPT2StateDictError",
    "LoadReport",
    "load_gpt2_pretrained",
    "load_gpt2_state_dict",
]
