from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from graph.ops import GraphOp

from ..dtypes import (
    DEFAULT_DTYPE,
    is_float_dtype,
    normalize_dtype,
    reduction_accumulator_dtype,
)
from ..shape import normalize_axes, normalize_axis, numel

if TYPE_CHECKING:
    from ..tensor import Tensor


class ReductionTensorMixin:
    """Lazy reductions and numerically stable composite normalizations."""

    def sum(
        self: Tensor,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
        dtype: Any | None = None,
    ) -> Tensor:
        """Reduce selected axes using the general reduction accumulator policy."""
        axes = normalize_axes(axis, self.ndim)
        if not axes:
            return self if dtype is None else self.cast(dtype)
        output_dtype = (
            normalize_dtype(dtype)
            if dtype is not None
            else reduction_accumulator_dtype(self.dtype)
        )
        accumulator = reduction_accumulator_dtype(output_dtype)
        source = self if self.dtype == accumulator else self.cast(accumulator)
        return source._reduce(GraphOp.SUM, axes, keepdims, output_dtype)

    def max(
        self: Tensor, axis: int | tuple[int, ...] | None = None, keepdims: bool = False
    ) -> Tensor:
        """Reduce selected axes by maximum, optionally retaining singleton axes."""
        if axis == ():
            return self
        return self._reduce(GraphOp.MAX, axis, keepdims)

    def mean(
        self: Tensor, axis: int | tuple[int, ...] | None = None, keepdims: bool = False
    ) -> Tensor:
        """Lower mean to sum divided by the statically known reduction size."""
        axes = normalize_axes(axis, self.ndim)
        output_dtype = self.dtype if is_float_dtype(self.dtype) else DEFAULT_DTYPE
        total = self.sum(axes, keepdims).cast(output_dtype)
        return total / type(self).full(
            (),
            numel(tuple(self.shape[index] for index in axes)),
            dtype=output_dtype,
            device=self.device,
        )

    def argmax(self: Tensor, axis: int | None = None, keepdims: bool = False) -> Tensor:
        """Return integer indices of maxima over one axis or the flattened tensor."""
        if axis is None:
            result = self.reshape(-1)._reduce(
                GraphOp.ARGMAX, 0, False, np.dtype(np.int64)
            )
            return result.reshape((1,) * self.ndim) if keepdims else result
        return self._reduce(GraphOp.ARGMAX, axis, keepdims, np.dtype(np.int64))

    def softmax(self: Tensor, axis: int = -1) -> Tensor:
        """Lower stable softmax to MAX, SUB, EXP, SUM, and DIV primitives."""
        axis = normalize_axis(axis, self.ndim)
        source = self if is_float_dtype(self.dtype) else self.cast(DEFAULT_DTYPE)
        shifted = source - source.max(axis, keepdims=True)
        exponent = shifted.exp()
        return exponent / exponent.sum(axis, keepdims=True)
