from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from graph.ops import GraphOp

from ..dtypes import is_integer_dtype
from ..shape import broadcast_shapes, normalize_axis, require_concrete_dim

if TYPE_CHECKING:
    from ..tensor import Tensor


class IndexingTensorMixin:
    """Lazy indexed access with statically inferable output shapes."""

    def gather(self: Tensor, axis: int, index: Any) -> Tensor:
        """Gather integer indices along ``axis`` with broadcast validation."""
        indices = type(self)._ensure_tensor(index, device=self.device)
        if not is_integer_dtype(indices.dtype):
            raise TypeError("gather indices must use an integer dtype")
        axis = normalize_axis(axis, self.ndim)
        if indices.ndim == self.ndim:
            output = list(indices.shape)
            for current, (source, selected) in enumerate(
                zip(self.shape, indices.shape, strict=True)
            ):
                if current != axis:
                    broadcast_shapes((source,), (selected,))
        else:
            output = list(self.shape[:axis] + indices.shape + self.shape[axis + 1 :])
        return type(self)._from_op(
            GraphOp.GATHER,
            (self, indices),
            shape=tuple(output),
            dtype=self.dtype,
            device=self.device,
            attrs={"axis": axis},
        )

    def embedding(self: Tensor, indices: Any) -> Tensor:
        """Look up vocabulary rows and append the table's feature dimensions."""
        values = type(self)._ensure_tensor(indices, device=self.device)
        if not is_integer_dtype(values.dtype):
            raise TypeError("embedding indices must use an integer dtype")
        return type(self)._from_op(
            GraphOp.GATHER,
            (self, values),
            shape=values.shape + self.shape[1:],
            dtype=self.dtype,
            device=self.device,
            attrs={"axis": 0},
        )

    def __getitem__(self: Tensor, index: Any) -> Tensor:
        """Lower basic integer, slice, ellipsis, and singleton insertion indexing."""
        from ..tensor import Tensor

        values = index if isinstance(index, tuple) else (index,)
        if any(isinstance(value, Tensor) for value in values):
            raise TypeError("tensor indexing is represented by gather()")
        if sum(value is Ellipsis for value in values) > 1:
            raise IndexError("only one ellipsis is allowed")
        consumed = sum(value is not None and value is not Ellipsis for value in values)
        expanded: list[Any] = []
        for value in values:
            expanded.extend(
                [slice(None)] * (self.ndim - consumed) if value is Ellipsis else [value]
            )
        expanded.extend(
            [slice(None)] * (self.ndim - sum(value is not None for value in expanded))
        )
        slices: list[slice] = []
        source_axis = 0
        for value in expanded:
            if value is None:
                continue
            if isinstance(value, (bool, np.bool_)):
                raise TypeError("boolean indexing is not supported")
            if isinstance(value, (int, np.integer)):
                dimension = require_concrete_dim(self.shape[source_axis])
                if dimension == 0:
                    raise IndexError("index out of bounds")
                current = int(value)
                if current < 0:
                    current += dimension
                if current < 0 or current >= dimension:
                    raise IndexError("index out of bounds")
                slices.append(slice(current, current + 1))
            elif isinstance(value, slice):
                slices.append(value)
            else:
                raise TypeError(f"unsupported index: {value!r}")
            source_axis += 1
        result = self._slice(tuple(slices))
        result_axis = 0
        for value in expanded:
            if value is None:
                result = result.unsqueeze(result_axis)
                result_axis += 1
            elif isinstance(value, (int, np.integer)):
                result = result.squeeze(result_axis)
            else:
                result_axis += 1
        return result
