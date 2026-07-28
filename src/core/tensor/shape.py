from __future__ import annotations

from math import prod
from numbers import Integral
from typing import TypeAlias

Shape: TypeAlias = tuple[int, ...]
ShapeDim: TypeAlias = int
ShapeLike: TypeAlias = int | tuple[int, ...] | list[int]


def _dimension(value: object, *, allow_minus_one: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"shape dimensions must be Python integers: {value!r}")
    value = int(value)
    if value < 0 and not (allow_minus_one and value == -1):
        raise ValueError(f"shape dimensions must be non-negative: {value}")
    return value


def normalize_shape(shape: object, *, allow_minus_one: bool = False) -> Shape:
    """Normalize a concrete shape and reject booleans, negatives, and symbolic values."""
    if isinstance(shape, (str, bytes)):
        raise TypeError(f"unsupported shape: {shape!r}")
    if isinstance(shape, Integral) and not isinstance(shape, bool):
        values = (shape,)
    elif isinstance(shape, (tuple, list)):
        values = tuple(shape)
        if len(values) == 1 and isinstance(values[0], (tuple, list)):
            values = tuple(values[0])
    else:
        raise TypeError(f"unsupported shape: {shape!r}")
    return tuple(_dimension(value, allow_minus_one=allow_minus_one) for value in values)


def shape_key(shape: Shape) -> tuple[int, ...]:
    """Return the immutable cache key for a concrete shape."""
    return tuple(shape)


def same_shape(left: Shape, right: Shape) -> bool:
    """Return whether two concrete shapes match exactly."""
    return tuple(left) == tuple(right)


def is_concrete_shape(shape: Shape) -> bool:
    """Return whether every dimension is a non-negative Python integer."""
    return all(type(value) is int and value >= 0 for value in shape)


def require_concrete_dim(value: int) -> int:
    """Validate and return one concrete non-negative dimension."""
    return _dimension(value)


def require_concrete_shape(shape: Shape) -> Shape:
    """Validate and return a concrete shape."""
    return normalize_shape(shape)


def numel(shape: Shape) -> int:
    """Return the number of logical elements in a concrete shape."""
    return prod(shape)


def concrete_numel(shape: Shape) -> int:
    """Validate a shape and return its element count."""
    return numel(require_concrete_shape(shape))


def contiguous_strides(shape: Shape) -> Shape:
    """Compute row-major strides for a concrete logical shape."""
    result: list[int] = []
    stride = 1
    for dimension in reversed(shape):
        result.append(stride)
        stride *= dimension
    return tuple(reversed(result))


def broadcast_shapes(*shapes: Shape) -> Shape:
    """Return NumPy-style right-aligned broadcast shape or raise on mismatch."""
    if not shapes:
        return ()
    result: list[int] = []
    for offset in range(1, max(map(len, shapes)) + 1):
        dimensions = tuple(
            shape[-offset] if offset <= len(shape) else 1 for shape in shapes
        )
        non_singletons = {dimension for dimension in dimensions if dimension != 1}
        if len(non_singletons) > 1:
            raise ValueError(f"shapes are not broadcastable: {shapes!r}")
        result.append(next(iter(non_singletons), 1))
    return tuple(reversed(result))


def normalize_axis(axis: int, rank: int, *, allow_end: bool = False) -> int:
    """Normalize one possibly negative axis, optionally allowing the insertion end."""
    if isinstance(axis, bool) or not isinstance(axis, Integral):
        raise TypeError("axis must be an integer")
    axis = int(axis)
    if axis < 0:
        axis += rank + int(allow_end)
    limit = rank if allow_end else rank - 1
    if axis < 0 or axis > limit:
        raise IndexError(f"axis {axis} out of bounds for rank {rank}")
    return axis


def normalize_axes(
    axis: int | tuple[int, ...] | list[int] | None, rank: int
) -> tuple[int, ...]:
    """Normalize an axis list, expanding ``None`` to all axes and rejecting duplicates."""
    if axis is None:
        return tuple(range(rank))
    values = (
        (axis,)
        if isinstance(axis, Integral) and not isinstance(axis, bool)
        else tuple(axis)
    )
    axes = tuple(normalize_axis(value, rank) for value in values)
    if len(set(axes)) != len(axes):
        raise ValueError(f"duplicate axes: {axis!r}")
    return axes


def reduction_shape(
    shape: Shape, axis: int | tuple[int, ...] | None, keepdims: bool
) -> Shape:
    """Compute the static shape left by a reduction with optional singleton axes."""
    axes = set(normalize_axes(axis, len(shape)))
    return tuple(
        1 if keepdims and i in axes else value
        for i, value in enumerate(shape)
        if keepdims or i not in axes
    )


def infer_reshape(old_shape: Shape, requested: ShapeLike) -> Shape:
    """Resolve one ``-1`` reshape dimension and verify element-count preservation."""
    old = normalize_shape(old_shape)
    wanted = normalize_shape(requested, allow_minus_one=True)
    unknown = [i for i, value in enumerate(wanted) if value == -1]
    if len(unknown) > 1:
        raise ValueError("only one reshape dimension may be inferred")
    known = prod(value for value in wanted if value != -1)
    total = numel(old)
    if unknown:
        if known == 0:
            raise ValueError(
                "cannot infer a reshape dimension with zero known elements"
            )
        if total % known:
            raise ValueError(f"cannot reshape {old!r} to {wanted!r}")
        wanted = wanted[: unknown[0]] + (total // known,) + wanted[unknown[0] + 1 :]
    if prod(wanted) != total:
        raise ValueError(f"cannot reshape {old!r} to {wanted!r}")
    return wanted
