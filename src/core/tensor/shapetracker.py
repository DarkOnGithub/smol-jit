from __future__ import annotations

import builtins
from dataclasses import dataclass

from .shape import (
    Shape,
    contiguous_strides,
    concrete_numel,
    infer_reshape,
    normalize_axes,
    normalize_axis,
    require_concrete_shape,
)

IndexExpr = int


def _unravel(flat: int, shape: Shape) -> tuple[int, ...]:
    shape = require_concrete_shape(shape)
    if flat < 0 or flat >= concrete_numel(shape):
        raise IndexError(f"flat index {flat} is outside shape {shape!r}")
    result: list[int] = []
    for stride, dimension in zip(contiguous_strides(shape), shape, strict=True):
        result.append(0 if dimension == 0 else (flat // stride) % dimension)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class View:
    """Immutable affine view mapping logical indices to storage offsets."""

    shape: Shape
    strides: Shape
    offset: int = 0
    mask: tuple[tuple[int, int], ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", require_concrete_shape(self.shape))
        if any(isinstance(x, bool) or not isinstance(x, int) for x in self.strides):
            raise TypeError("view strides must be concrete Python integers")
        object.__setattr__(self, "strides", tuple(self.strides))
        if len(self.shape) != len(self.strides):
            raise ValueError("shape and strides must have the same rank")
        if isinstance(self.offset, bool) or not isinstance(self.offset, int):
            raise TypeError("view offset must be an integer")

    @classmethod
    def contiguous(cls, shape: Shape) -> View:
        """Create a zero-offset row-major view for ``shape``."""
        shape = require_concrete_shape(shape)
        return cls(shape, contiguous_strides(shape))

    @property
    def is_contiguous(self) -> bool:
        return (
            self.offset == 0
            and self.mask is None
            and self.strides == contiguous_strides(self.shape)
        )

    @property
    def is_dense(self) -> bool:
        return self.mask is None and tuple(
            abs(x) for x in self.strides
        ) == contiguous_strides(self.shape)

    def linear_index(self, indices: tuple[int, ...]) -> int:
        if len(indices) != len(self.shape):
            raise IndexError(f"expected {len(self.shape)} indices, got {len(indices)}")
        for index, dimension in zip(indices, self.shape, strict=True):
            if isinstance(index, bool) or not isinstance(index, int):
                raise TypeError("indices must be integers")
            if index < 0 or index >= dimension:
                raise IndexError(f"index {indices!r} is outside shape {self.shape!r}")
        return self.offset + sum(
            index * stride for index, stride in zip(indices, self.strides, strict=True)
        )

    def valid(self, indices: tuple[int, ...]) -> bool:
        return self.mask is None or all(
            left <= index < right
            for index, (left, right) in zip(indices, self.mask, strict=True)
        )

    def reshape(self, shape: Shape) -> View | None:
        """Reshape without copying when the current affine layout permits it."""
        output = infer_reshape(self.shape, shape)
        if self.is_contiguous:
            return View.contiguous(output)
        if self.mask is not None:
            return None
        # Singleton dimensions do not affect the address calculation.
        old_core = tuple(
            (d, s) for d, s in zip(self.shape, self.strides, strict=True) if d != 1
        )
        new_core = tuple(d for d in output if d != 1)
        if len(old_core) != len(new_core) or any(
            a != b[0] for a, b in zip(new_core, old_core, strict=True)
        ):
            return None
        iterator = iter(stride for _, stride in old_core)
        expanded: list[int] = []
        for d in output:
            expanded.append(0 if d == 1 else next(iterator))
        return View(output, tuple(expanded), self.offset)

    def permute(self, axes: tuple[int, ...]) -> View:
        """Reorder dimensions and strides without changing storage."""
        if len(axes) != len(self.shape) or sorted(axes) != list(range(len(self.shape))):
            raise ValueError(f"invalid permutation {axes!r}")
        mask = None if self.mask is None else tuple(self.mask[i] for i in axes)
        return View(
            tuple(self.shape[i] for i in axes),
            tuple(self.strides[i] for i in axes),
            self.offset,
            mask,
        )

    def expand(self, shape: Shape) -> View:
        """Broadcast singleton dimensions using zero strides rather than materializing."""
        shape = require_concrete_shape(shape)
        if len(shape) < len(self.shape):
            raise ValueError(f"cannot expand {self.shape!r} to {shape!r}")
        padding = len(shape) - len(self.shape)
        old_shape = (1,) * padding + self.shape
        old_strides = (0,) * padding + self.strides
        strides: list[int] = []
        for old, new, stride in zip(old_shape, shape, old_strides, strict=True):
            if old == new:
                strides.append(stride)
            elif old == 1:
                strides.append(0)
            else:
                raise ValueError(f"cannot expand {self.shape!r} to {shape!r}")
        return View(shape, tuple(strides), self.offset)

    def slice(self, slices: tuple[builtins.slice, ...]) -> View:
        """Apply concrete Python slices, updating offset, length, and signed stride."""
        if len(slices) != len(self.shape):
            raise IndexError(f"expected {len(self.shape)} slices, got {len(slices)}")
        output: list[int] = []
        strides: list[int] = []
        offset = self.offset
        for item, dimension, stride in zip(
            slices, self.shape, self.strides, strict=True
        ):
            start, stop, step = item.indices(dimension)
            length = len(range(start, stop, step))
            output.append(length)
            strides.append(stride * step)
            offset += start * stride
        return View(tuple(output), tuple(strides), offset)


@dataclass(frozen=True, slots=True)
class ShapeTracker:
    """Immutable logical layout tracker for a lazy chain of tensor views."""

    views: tuple[View, ...]

    @classmethod
    def from_shape(cls, shape: Shape) -> ShapeTracker:
        """Start tracking a contiguous logical buffer with ``shape``."""
        return cls((View.contiguous(shape),))

    @property
    def shape(self) -> Shape:
        return self.views[-1].shape

    @property
    def strides(self) -> Shape:
        return self.views[-1].strides

    @property
    def offset(self) -> int:
        return self.views[-1].offset

    @property
    def is_contiguous(self) -> bool:
        return len(self.views) == 1 and self.views[0].is_contiguous

    def linear_index(self, indices: tuple[int, ...]) -> int:
        """Map concrete logical indices through the current affine view."""
        # View chains only occur when a reshape cannot be represented by the
        # previous layout; that operation starts a fresh logical buffer.
        return self.views[-1].linear_index(indices)

    def valid(self, indices: tuple[int, ...]) -> bool:
        """Return whether indices are valid for the current view mask, if any."""
        return self.views[-1].valid(indices)

    def reshape(self, shape: Shape) -> ShapeTracker:
        """Track a reshape, appending a logical view when fusion is impossible."""
        output = infer_reshape(self.shape, shape)
        view = self.views[-1].reshape(output)
        return (
            ShapeTracker(self.views[:-1] + (view,))
            if view is not None
            else ShapeTracker(self.views + (View.contiguous(output),))
        )

    def permute(self, axes: tuple[int, ...]) -> ShapeTracker:
        """Track a dimension permutation as a view operation."""
        return ShapeTracker(self.views[:-1] + (self.views[-1].permute(axes),))

    def expand(self, shape: Shape) -> ShapeTracker:
        """Track broadcast expansion with zero-stride singleton dimensions."""
        return ShapeTracker(self.views[:-1] + (self.views[-1].expand(shape),))

    def slice(self, slices: tuple[builtins.slice, ...]) -> ShapeTracker:
        """Track Python slicing, including offsets and negative strides."""
        return ShapeTracker(self.views[:-1] + (self.views[-1].slice(slices),))

    def squeeze(self, axis: int | tuple[int, ...] | None = None) -> ShapeTracker:
        """Remove singleton axes, validating explicitly selected axes."""
        axes = (
            tuple(i for i, value in enumerate(self.shape) if value == 1)
            if axis is None
            else normalize_axes(axis, len(self.shape))
        )
        if any(self.shape[i] != 1 for i in axes):
            raise ValueError("cannot squeeze non-singleton dimensions")
        return self.reshape(
            tuple(value for i, value in enumerate(self.shape) if i not in set(axes))
        )

    def unsqueeze(self, axis: int) -> ShapeTracker:
        """Insert a singleton axis at a normalized insertion position."""
        axis = normalize_axis(axis, len(self.shape), allow_end=True)
        return self.reshape(self.shape[:axis] + (1,) + self.shape[axis:])

    def flip(self, axis: int | tuple[int, ...]) -> ShapeTracker:
        """Reverse one or more axes by tracking full-length negative-step slices."""
        axes = normalize_axes(axis, len(self.shape))
        slices = [slice(None)] * len(self.shape)
        for index in axes:
            slices[index] = slice(None, None, -1)
        return self.slice(tuple(slices))

    def simplify(self) -> ShapeTracker:
        """Return this immutable tracker; its current view is already canonical enough."""
        return self


unravel = _unravel
