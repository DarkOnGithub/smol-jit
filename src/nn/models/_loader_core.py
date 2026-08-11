"""Shared checkpoint-loader value and report helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class LoadReportBase:
    loaded: tuple[str, ...]
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]
    ignored: tuple[str, ...]


def mismatch_details(report: LoadReportBase) -> str:
    details: list[str] = []
    if report.missing:
        details.append("missing keys: " + ", ".join(report.missing))
    if report.unexpected:
        details.append("unexpected keys: " + ", ".join(report.unexpected))
    return "; ".join(details)


def as_float_array(
    value: Any,
    key: str,
    *,
    allow_float_fallback: bool = False,
) -> np.ndarray:
    """Convert NumPy and torch-like floating-point values without importing torch."""
    candidate = value
    for method_name in ("detach", "cpu"):
        method = getattr(candidate, method_name, None)
        if callable(method):
            candidate = method()

    to_numpy = getattr(candidate, "numpy", None)
    if callable(to_numpy):
        try:
            candidate = to_numpy()
        except (TypeError, RuntimeError):
            if not allow_float_fallback:
                raise
            as_float = getattr(candidate, "float", None)
            if not callable(as_float):
                raise
            candidate = as_float().numpy()

    try:
        array = np.asarray(candidate)
    except (TypeError, ValueError) as error:
        raise TypeError(f"checkpoint value for {key!r} is not array-like") from error
    if array.dtype.kind != "f":
        raise TypeError(
            f"checkpoint value for {key!r} must be floating point, got {array.dtype}"
        )
    return array
