from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

from graph.ops import GraphOp

from ..dtypes import promote_dtype
from ..shape import (
    infer_reshape,
    normalize_axes,
    normalize_axis,
    normalize_shape,
    require_concrete_dim,
)

if TYPE_CHECKING:
    from ..tensor import Tensor


def _unpack_args(args: tuple[Any, ...]) -> Any:
    return args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args


class MovementTensorMixin:
    """Lazy shape and layout operations."""

    def reshape(self: Tensor, *shape: Any) -> Tensor:
        """Reshape while preserving element count and inferring at most one ``-1``."""
        output = infer_reshape(self.shape, _unpack_args(shape))
        return type(self)._from_op(
            GraphOp.RESHAPE,
            (self,),
            shape=output,
            dtype=self.dtype,
            device=self.device,
            attrs={"shape": output},
        )

    def permute(self: Tensor, *dims: Any) -> Tensor:
        """Reorder axes and strides without materializing the tensor."""
        axes = tuple(normalize_axis(axis, self.ndim) for axis in _unpack_args(dims))
        if len(axes) != self.ndim or sorted(axes) != list(range(self.ndim)):
            raise ValueError(f"invalid permutation {axes!r}")
        return type(self)._from_op(
            GraphOp.PERMUTE,
            (self,),
            shape=tuple(self.shape[axis] for axis in axes),
            dtype=self.dtype,
            device=self.device,
            attrs={"dims": axes},
        )

    def transpose(self: Tensor, dim0: int = -2, dim1: int = -1) -> Tensor:
        """Swap two axes through a lazy permutation."""
        axes = list(range(self.ndim))
        left, right = normalize_axis(dim0, self.ndim), normalize_axis(dim1, self.ndim)
        axes[left], axes[right] = axes[right], axes[left]
        return self.permute(axes)

    @property
    def T(self: Tensor) -> Tensor:
        return self.permute(tuple(reversed(range(self.ndim))))

    def expand(self: Tensor, *shape: Any) -> Tensor:
        """Broadcast singleton dimensions using zero-stride views."""
        output = normalize_shape(_unpack_args(shape))
        padding = len(output) - self.ndim
        if padding < 0 or any(
            old != new and old != 1
            for old, new in zip((1,) * padding + self.shape, output, strict=True)
        ):
            raise ValueError(f"cannot expand {self.shape!r} to {output!r}")
        return type(self)._from_op(
            GraphOp.EXPAND,
            (self,),
            shape=output,
            dtype=self.dtype,
            device=self.device,
            attrs={"shape": output},
        )

    def squeeze(self: Tensor, axis: int | tuple[int, ...] | None = None) -> Tensor:
        """Remove selected or all singleton dimensions."""
        axes = (
            {index for index, value in enumerate(self.shape) if value == 1}
            if axis is None
            else set(normalize_axes(axis, self.ndim))
        )
        if any(self.shape[index] != 1 for index in axes):
            raise ValueError("cannot squeeze non-singleton dimensions")
        return self.reshape(
            tuple(value for index, value in enumerate(self.shape) if index not in axes)
        )

    def unsqueeze(self: Tensor, axis: int) -> Tensor:
        """Insert one singleton dimension at ``axis``."""
        axis = normalize_axis(axis, self.ndim, allow_end=True)
        return self.reshape(self.shape[:axis] + (1,) + self.shape[axis:])

    def flip(self: Tensor, axis: int | tuple[int, ...]) -> Tensor:
        """Reverse axes lazily with negative-stride slices."""
        axes = normalize_axes(axis, self.ndim)
        slices = [slice(None)] * self.ndim
        for index in axes:
            slices[index] = slice(None, None, -1)
        return self._slice(tuple(slices))

    def _slice(self: Tensor, slices: tuple[slice, ...]) -> Tensor:
        """Create a slice node with a statically derived output shape."""
        if len(slices) != self.ndim:
            raise IndexError(f"expected {self.ndim} slices, got {len(slices)}")
        output = tuple(
            len(range(*item.indices(dimension)))
            for item, dimension in zip(slices, self.shape, strict=True)
        )
        return type(self)._from_op(
            GraphOp.SLICE,
            (self,),
            shape=output,
            dtype=self.dtype,
            device=self.device,
            attrs={"slices": slices},
        )

    @classmethod
    def concat(cls: type[Tensor], tensors: Iterable[Any], axis: int = 0) -> Tensor:
        """Concatenate tensors; unlike views, this combines multiple graph inputs."""
        items = tuple(cls._ensure_tensor(value) for value in tensors)
        if not items:
            raise ValueError("concat expects at least one tensor")
        axis = normalize_axis(axis, items[0].ndim)
        if any(item.device != items[0].device for item in items):
            raise ValueError("device mismatch")
        outside = items[0].shape[:axis] + items[0].shape[axis + 1 :]
        if any(
            item.ndim != items[0].ndim
            or item.shape[:axis] + item.shape[axis + 1 :] != outside
            for item in items[1:]
        ):
            raise ValueError("concat shapes must match outside axis")
        dtype = promote_dtype(*(item.dtype for item in items))
        items = tuple(
            item if item.dtype == dtype else item.cast(dtype) for item in items
        )
        output = list(items[0].shape)
        output[axis] = sum(item.shape[axis] for item in items)
        return cls._from_op(
            GraphOp.CONCAT,
            items,
            shape=tuple(output),
            dtype=dtype,
            device=items[0].device,
            attrs={"axis": axis},
        )

    @classmethod
    def stack(cls: type[Tensor], tensors: Iterable[Any], axis: int = 0) -> Tensor:
        """Insert an axis in each input and concatenate them."""
        items = tuple(cls._ensure_tensor(value) for value in tensors)
        if not items or any(item.shape != items[0].shape for item in items[1:]):
            raise ValueError("stack expects equally shaped tensors")
        return cls.concat(
            (item.unsqueeze(axis) for item in items),
            normalize_axis(axis, items[0].ndim, allow_end=True),
        )

    def split(
        self: Tensor, sections: int | Sequence[int], axis: int = 0
    ) -> tuple[Tensor, ...]:
        """Return statically sized slices from one axis."""
        axis = normalize_axis(axis, self.ndim)
        size = require_concrete_dim(self.shape[axis])
        if isinstance(sections, bool):
            raise TypeError("split sections must be an integer or sequence")
        if isinstance(sections, int):
            if sections <= 0 or size % sections:
                raise ValueError("split sections must evenly divide dimension")
            sizes = (size // sections,) * sections
        else:
            sizes = tuple(require_concrete_dim(value) for value in sections)
            if sum(sizes) != size:
                raise ValueError("split sizes must sum to dimension")
        result: list[Tensor] = []
        offset = 0
        for length in sizes:
            slices = [slice(None)] * self.ndim
            slices[axis] = slice(offset, offset + length)
            result.append(self._slice(tuple(slices)))
            offset += length
        return tuple(result)

    def chunk(self: Tensor, chunks: int, axis: int = 0) -> tuple[Tensor, ...]:
        """Partition one axis into at most ``chunks`` balanced slices."""
        if isinstance(chunks, bool) or chunks <= 0:
            raise ValueError("chunks must be positive")
        size = require_concrete_dim(self.shape[normalize_axis(axis, self.ndim)])
        if not size:
            return ()
        width = (size + chunks - 1) // chunks
        return self.split(
            tuple(min(width, size - start) for start in range(0, size, width)), axis
        )
