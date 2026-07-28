from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from backends.backend import DeviceLike
from graph.ops import GraphOp

from ..dtypes import DEFAULT_DTYPE, normalize_dtype
from ..shape import normalize_shape
from ..shapetracker import ShapeTracker

if TYPE_CHECKING:
    from ..tensor import Tensor


class CreationTensorMixin:
    """Lazy constructors for inputs, constants, and integer ranges."""

    @classmethod
    def input(
        cls: type[Tensor],
        name: str,
        shape: Any,
        dtype: Any = DEFAULT_DTYPE,
        device: DeviceLike = "cpu",
    ) -> Tensor:
        """Create a named graph input with a validated concrete shape."""
        normalized = normalize_shape(shape)
        return cls._from_op(
            GraphOp.INPUT,
            shape=normalized,
            dtype=dtype,
            device=device,
            tracker=ShapeTracker.from_shape(normalized),
            name=name,
        )

    @classmethod
    def tensor(
        cls: type[Tensor],
        value: Any,
        dtype: Any | None = None,
        device: DeviceLike = "cpu",
    ) -> Tensor:
        """Create a scalar or array constant without executing a backend."""
        array = np.asarray(
            value, dtype=None if dtype is None else normalize_dtype(dtype)
        )
        if array.dtype.kind in {"O", "U", "S", "V", "M", "m", "c"}:
            raise ValueError(f"unsupported tensor value dtype: {array.dtype}")
        stored = array.item() if array.ndim == 0 else array.copy()
        return cls._from_op(
            GraphOp.CONST,
            shape=array.shape,
            dtype=array.dtype,
            device=device,
            attrs={"value": stored},
            tracker=ShapeTracker.from_shape(array.shape),
        )

    constant = tensor

    @classmethod
    def scalar(
        cls: type[Tensor],
        value: Any,
        dtype: Any | None = None,
        device: DeviceLike = "cpu",
    ) -> Tensor:
        """Create a rank-zero constant, rejecting non-scalar values."""
        result = cls.tensor(value, dtype, device)
        if result.shape:
            raise ValueError("scalar() requires a scalar-like value")
        return result

    @classmethod
    def full(
        cls: type[Tensor],
        shape: Any,
        fill_value: Any,
        dtype: Any | None = None,
        device: DeviceLike = "cpu",
    ) -> Tensor:
        """Create a lazily represented constant filled to a concrete shape."""
        shape = normalize_shape(shape)
        output_dtype = normalize_dtype(
            dtype if dtype is not None else np.asarray(fill_value).dtype
        )
        return cls._from_op(
            GraphOp.CONST,
            shape=shape,
            dtype=output_dtype,
            device=device,
            attrs={"value": np.asarray(fill_value, dtype=output_dtype).item()},
            tracker=ShapeTracker.from_shape(shape),
        )

    @classmethod
    def zeros(
        cls: type[Tensor],
        shape: Any,
        dtype: Any = DEFAULT_DTYPE,
        device: DeviceLike = "cpu",
    ) -> Tensor:
        """Create a filled zero constant."""
        return cls.full(shape, 0, dtype, device)

    @classmethod
    def ones(
        cls: type[Tensor],
        shape: Any,
        dtype: Any = DEFAULT_DTYPE,
        device: DeviceLike = "cpu",
    ) -> Tensor:
        """Create a filled one constant."""
        return cls.full(shape, 1, dtype, device)

    @classmethod
    def arange(
        cls: type[Tensor],
        start: int | float,
        stop: int | float | None = None,
        step: int | float = 1,
        dtype: Any | None = None,
        device: DeviceLike = "cpu",
    ) -> Tensor:
        """Create a lazy range source whose length is determined statically."""
        if stop is None:
            start, stop = 0, start
        if isinstance(step, bool) or step == 0:
            raise ValueError("arange step cannot be zero")
        array = np.arange(
            start, stop, step, dtype=None if dtype is None else normalize_dtype(dtype)
        )
        return cls._from_op(
            GraphOp.ARANGE,
            shape=array.shape,
            dtype=array.dtype,
            device=device,
            attrs={"start": start, "stop": stop, "step": step},
            tracker=ShapeTracker.from_shape(array.shape),
        )
