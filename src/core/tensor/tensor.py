from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Self, cast

import numpy as np

from backends.backend import DeviceLike
from graph.ops import SEMANTIC_ATTR, GraphOp, GraphSemantic

from .dtypes import (
    DEFAULT_DTYPE,
    is_bool_dtype,
    is_float_dtype,
    is_scalar_value,
    normalize_dtype,
    promote_dtype,
)
from .mixins import (
    CreationTensorMixin,
    ElementwiseTensorMixin,
    GraphTensorMixin,
    IndexingTensorMixin,
    LinearAlgebraTensorMixin,
    MovementTensorMixin,
    ReductionTensorMixin,
)
from .shape import (
    Shape,
    broadcast_shapes,
    normalize_axes,
    normalize_shape,
    reduction_shape,
)
from .shapetracker import ShapeTracker


def _normalize_device(value: object) -> DeviceLike:
    if not isinstance(value, str):
        raise TypeError("device must be the string 'cpu' or 'gpu'")
    normalized = value.strip().lower()
    if normalized not in {"cpu", "gpu"}:
        raise ValueError(f"invalid device kind: {normalized!r}")
    return cast(DeviceLike, normalized)


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, np.ndarray):
        result = value.copy()
        result.setflags(write=False)
        return result
    return value


@dataclass(frozen=True, slots=True)
class TensorSpec:
    """Immutable static metadata describing a tensor's shape, dtype, and device."""

    shape: Shape
    dtype: np.dtype = field(default_factory=lambda: DEFAULT_DTYPE)
    device: DeviceLike = "cpu"

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", normalize_shape(self.shape))
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))
        object.__setattr__(self, "device", _normalize_device(self.device))


@dataclass(frozen=True, slots=True, eq=False)
class TensorNode:
    """One lazy graph operation and its immutable inputs and metadata."""

    op: GraphOp
    inputs: tuple[TensorNode, ...] = ()
    spec: TensorSpec = field(default_factory=lambda: TensorSpec(()))
    attrs: Mapping[str, Any] = field(default_factory=dict)
    shape_tracker: ShapeTracker | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "inputs", tuple(self.inputs))
        attrs = dict(self.attrs)
        semantic = attrs.get(SEMANTIC_ATTR)
        if semantic is not None:
            if semantic != GraphSemantic.NONLINEAR_ACTIVATION:
                raise ValueError(f"unsupported graph semantic marker: {semantic!r}")
            attrs[SEMANTIC_ATTR] = GraphSemantic.NONLINEAR_ACTIVATION
        object.__setattr__(
            self,
            "attrs",
            MappingProxyType(
                {key: _freeze(value) for key, value in attrs.items()}
            ),
        )

    @property
    def shape(self) -> Shape:
        return self.spec.shape

    @property
    def dtype(self) -> np.dtype:
        return self.spec.dtype

    @property
    def device(self) -> DeviceLike:
        return self.spec.device


class Tensor(
    CreationTensorMixin,
    ElementwiseTensorMixin,
    MovementTensorMixin,
    ReductionTensorMixin,
    LinearAlgebraTensorMixin,
    IndexingTensorMixin,
    GraphTensorMixin,
):
    """Immutable handle to a statically shaped, lazy tensor expression."""

    __slots__ = ("node",)

    def __init__(self, node: TensorNode) -> None:
        self.node = node

    @classmethod
    def _wrap(cls, node: TensorNode) -> Self:
        return cls(node)

    def _mark_semantic(self, semantic: GraphSemantic) -> Self:
        """Return this root with one validated immutable graph marker."""
        return type(self)._wrap(
            replace(
                self.node,
                attrs={**self.node.attrs, SEMANTIC_ATTR: semantic},
            )
        )

    @property
    def shape(self) -> Shape:
        return self.node.shape

    @property
    def dtype(self) -> np.dtype:
        return self.node.dtype

    @property
    def device(self) -> DeviceLike:
        return self.node.device

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def shape_tracker(self) -> ShapeTracker | None:
        return self.node.shape_tracker

    @classmethod
    def _from_op(
        cls,
        op: GraphOp,
        inputs: Iterable[Tensor | TensorNode] = (),
        *,
        shape: Shape | Sequence[int] | int,
        dtype: Any,
        device: DeviceLike,
        attrs: Mapping[str, Any] | None = None,
        tracker: ShapeTracker | None = None,
        name: str | None = None,
    ) -> Self:
        """Construct a node after validating inputs, metadata, and device consistency."""
        nodes = tuple(
            value.node if isinstance(value, Tensor) else value for value in inputs
        )
        spec = TensorSpec(
            normalize_shape(shape), normalize_dtype(dtype), _normalize_device(device)
        )
        if any(node.device != spec.device for node in nodes):
            raise ValueError("device mismatch: all tensor inputs must share a device")
        return cls(TensorNode(op, nodes, spec, attrs or {}, tracker, name))

    @classmethod
    def _ensure_tensor(
        cls,
        value: Any,
        *,
        device: DeviceLike | None = None,
        dtype: Any | None = None,
    ) -> Tensor:
        """Coerce a scalar/array-like value to a tensor on the requested device."""
        if isinstance(value, Tensor):
            result = value if type(value) is cls else cls._wrap(value.node)
            if device is not None and result.device != _normalize_device(device):
                raise ValueError("device mismatch: tensor devices must match")
            return (
                result
                if dtype is None or result.dtype == normalize_dtype(dtype)
                else result.cast(dtype)
            )
        return cls.tensor(
            value, dtype=dtype, device=device if device is not None else "cpu"
        )

    @classmethod
    def _binary(
        cls, op: GraphOp, left: Any, right: Any, *, dtype: Any | None = None
    ) -> Tensor:
        """Build a broadcasted binary node, including scalar dtype coercion."""
        reference = (
            left
            if isinstance(left, Tensor)
            else right
            if isinstance(right, Tensor)
            else None
        )
        device: DeviceLike = reference.device if reference is not None else "cpu"
        lhs = cls._ensure_tensor(
            left,
            device=device,
            dtype=reference.dtype
            if reference is not None and is_scalar_value(left)
            else None,
        )
        rhs = cls._ensure_tensor(
            right,
            device=device,
            dtype=reference.dtype
            if reference is not None and is_scalar_value(right)
            else None,
        )
        output_dtype = (
            normalize_dtype(dtype)
            if dtype is not None
            else promote_dtype(lhs.dtype, rhs.dtype)
        )
        if op is GraphOp.DIV and not is_float_dtype(output_dtype):
            output_dtype = DEFAULT_DTYPE
        return cls._from_op(
            op,
            (lhs, rhs),
            shape=broadcast_shapes(lhs.shape, rhs.shape),
            dtype=output_dtype,
            device=device,
        )

    def _unary(self, op: GraphOp, *, dtype: Any | None = None, **attrs: Any) -> Tensor:
        return type(self)._from_op(
            op,
            (self,),
            shape=self.shape,
            dtype=dtype or self.dtype,
            device=self.device,
            attrs=attrs,
        )

    def _reduce(
        self,
        op: GraphOp,
        axis: int | tuple[int, ...] | None,
        keepdims: bool,
        dtype: Any | None = None,
    ) -> Tensor:
        """Build a reduction node with normalized axes and its static output shape."""
        axes = normalize_axes(axis, self.ndim)
        return type(self)._from_op(
            op,
            (self,),
            shape=reduction_shape(self.shape, axes, keepdims),
            dtype=dtype or self.dtype,
            device=self.device,
            attrs={"axis": axes, "keepdims": bool(keepdims)},
        )


def _where(condition: Any, x: Any, y: Any) -> Tensor:
    """Build a broadcasted conditional-select primitive."""
    branch_reference = x if isinstance(x, Tensor) else y if isinstance(y, Tensor) else None
    reference = (
        x
        if isinstance(x, Tensor)
        else y
        if isinstance(y, Tensor)
        else condition
        if isinstance(condition, Tensor)
        else None
    )
    device: DeviceLike = reference.device if reference is not None else "cpu"
    cond = Tensor._ensure_tensor(condition, device=device)
    if not is_bool_dtype(cond.dtype):
        raise TypeError("where condition must have boolean dtype")
    lhs = Tensor._ensure_tensor(
        x,
        device=device,
        dtype=branch_reference.dtype
        if branch_reference is not None and is_scalar_value(x)
        else None,
    )
    rhs = Tensor._ensure_tensor(
        y,
        device=device,
        dtype=branch_reference.dtype
        if branch_reference is not None and is_scalar_value(y)
        else None,
    )
    return Tensor._from_op(
        GraphOp.WHERE,
        (cond, lhs, rhs),
        shape=broadcast_shapes(cond.shape, lhs.shape, rhs.shape),
        dtype=promote_dtype(lhs.dtype, rhs.dtype),
        device=device,
    )


where = _where


def matmul(left: Any, right: Any) -> Tensor:
    """Delegate matrix multiplication to the lazy Tensor implementation."""
    return Tensor._ensure_tensor(left).matmul(right)


def bmm(left: Any, right: Any) -> Tensor:
    """Delegate rank-three batched matrix multiplication."""
    return Tensor._ensure_tensor(left).bmm(right)


def concat(tensors: Iterable[Any], axis: int = 0) -> Tensor:
    """Concatenate tensors lazily along one existing axis."""
    return Tensor.concat(tensors, axis)


cat = concat


def stack(tensors: Iterable[Any], axis: int = 0) -> Tensor:
    """Insert an axis and concatenate tensors lazily to form a stack."""
    return Tensor.stack(tensors, axis)


def split(
    value: Any, sections: int | Sequence[int], axis: int = 0
) -> tuple[Tensor, ...]:
    """Split a tensor into statically sized lazy slices."""
    return Tensor._ensure_tensor(value).split(sections, axis)


def chunk(value: Any, chunks: int, axis: int = 0) -> tuple[Tensor, ...]:
    """Split a tensor into at most ``chunks`` lazily sliced pieces."""
    return Tensor._ensure_tensor(value).chunk(chunks, axis)


def softmax(value: Any, axis: int = -1) -> Tensor:
    """Delegate numerically stable softmax decomposition to Tensor."""
    return Tensor._ensure_tensor(value).softmax(axis)
