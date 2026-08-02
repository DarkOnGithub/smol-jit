from __future__ import annotations

from typing import Any

import ml_dtypes
import numpy as np

DType = np.dtype
BOOL_DTYPE = np.dtype(np.bool_)
DEFAULT_DTYPE = np.dtype(np.float32)
BFLOAT16_DTYPE = np.dtype(ml_dtypes.bfloat16)


def normalize_dtype(dtype: Any | None) -> np.dtype:
    """Return a supported canonical NumPy dtype, rejecting object-like types."""
    if dtype is None:
        return DEFAULT_DTYPE
    try:
        result = np.dtype(dtype)
    except (TypeError, ValueError) as error:
        raise ValueError(f"unsupported dtype: {dtype!r}") from error
    if result == BFLOAT16_DTYPE:
        return result
    if result.kind in {"O", "S", "U", "M", "m", "c", "V"}:
        raise ValueError(f"unsupported dtype: {dtype!r}")
    return result


def is_bool_dtype(dtype: Any) -> bool:
    """Return whether ``dtype`` is the boolean tensor dtype."""
    return normalize_dtype(dtype) == BOOL_DTYPE


def is_bfloat16_dtype(dtype: Any) -> bool:
    """Return whether ``dtype`` is the canonical ml-dtypes bfloat16 dtype."""
    return normalize_dtype(dtype) == BFLOAT16_DTYPE


def is_integer_dtype(dtype: Any) -> bool:
    """Return whether ``dtype`` is an integer dtype."""
    return np.issubdtype(normalize_dtype(dtype), np.integer)


def is_float_dtype(dtype: Any) -> bool:
    """Return whether ``dtype`` is a floating-point dtype."""
    result = normalize_dtype(dtype)
    return is_bfloat16_dtype(result) or np.issubdtype(result, np.floating)


def is_numeric_dtype(dtype: Any) -> bool:
    """Return whether ``dtype`` is boolean, integer, or floating point."""
    result = normalize_dtype(dtype)
    return is_bool_dtype(result) or is_integer_dtype(result) or is_float_dtype(result)


def is_scalar_value(value: Any) -> bool:
    """Return whether ``value`` can be used as a scalar tensor operand."""
    return isinstance(value, (bool, int, float, complex, np.generic))


def promote_dtype(*dtypes: Any) -> np.dtype:
    """Apply ordinary NumPy-compatible promotion to one or more dtypes."""
    if not dtypes:
        raise ValueError("at least one dtype is required")
    try:
        return np.result_type(*(normalize_dtype(dtype) for dtype in dtypes))
    except TypeError as error:
        raise ValueError("dtypes cannot be promoted") from error


def reduction_accumulator_dtype(dtype: Any) -> np.dtype:
    """Choose the stable accumulator dtype used by general reductions."""
    dtype = normalize_dtype(dtype)
    if is_bool_dtype(dtype) or (is_integer_dtype(dtype) and dtype.itemsize < 8):
        return np.dtype(np.int64)
    if is_float_dtype(dtype) and dtype.itemsize < 4:
        return DEFAULT_DTYPE
    return dtype


def dtype_name(dtype: Any) -> str:
    """Return the canonical name of a dtype."""
    return normalize_dtype(dtype).name


def dtype_bit_width(dtype: Any) -> int:
    """Return the physical bit width of a dtype."""
    return normalize_dtype(dtype).itemsize * 8


def dtype_itemsize(dtype: Any) -> int:
    """Return the physical byte size of a dtype."""
    return normalize_dtype(dtype).itemsize


def reduction_accumulator(dtype: Any) -> np.dtype:
    """Compatibility alias for :func:`reduction_accumulator_dtype`."""
    return reduction_accumulator_dtype(dtype)
