"""Small private helpers shared by concrete backend boundaries."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum

import numpy as np

SYMBOL = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
TARGET = re.compile(r"[A-Za-z0-9_.+:-]+\Z")
IDENTITY = re.compile(r"[0-9a-f]{64}\Z")


def canonical(value: object) -> object:
    """Convert backend metadata to deterministic, JSON-safe data."""
    if isinstance(value, np.dtype):
        return {"dtype": value.str}
    if isinstance(value, Enum):
        return {"enum": f"{type(value).__name__}.{value.name}"}
    if isinstance(value, (str, bool, int)) or value is None:
        return value
    if isinstance(value, float):
        return {"float": value.hex()}
    if isinstance(value, (tuple, list)):
        return [canonical(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [canonical(item) for item in value]
        items.sort(key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
        kind = "frozenset" if isinstance(value, frozenset) else "set"
        return {kind: items}
    if isinstance(value, Mapping):
        return {str(key): canonical(value[key]) for key in sorted(value, key=str)}
    if is_dataclass(value):
        return {item.name: canonical(getattr(value, item.name)) for item in fields(value)}
    attrs = getattr(value, "__dict__", None)
    if isinstance(attrs, dict):
        return {str(key): canonical(item) for key, item in sorted(attrs.items())}
    raise TypeError(f"cannot canonicalize {type(value).__name__}")


def json_identity(value: object) -> str:
    """Hash canonical metadata without reprs or object addresses."""
    payload = json.dumps(canonical(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
