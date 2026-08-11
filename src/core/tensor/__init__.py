"""Concrete-shape lazy tensors, dtypes, and constructors."""

from .dtypes import (
    BOOL_DTYPE,
    DEFAULT_DTYPE,
    is_bool_dtype,
    is_float_dtype,
    is_integer_dtype,
    is_numeric_dtype,
    normalize_dtype,
    promote_dtype,
    reduction_accumulator_dtype,
)
from .shape import (
    Shape,
    ShapeLike,
    broadcast_shapes,
    infer_reshape,
    normalize_axes,
    normalize_axis,
    normalize_shape,
    numel,
    reduction_shape,
    require_concrete_dim,
)
from .tensor import Tensor, TensorNode, TensorSpec, where

tensor = Tensor.tensor
constant = Tensor.constant
scalar = Tensor.scalar
full = Tensor.full
zeros = Tensor.zeros
ones = Tensor.ones
arange = Tensor.arange

__all__ = [
    "BOOL_DTYPE",
    "DEFAULT_DTYPE",
    "Shape",
    "ShapeLike",
    "Tensor",
    "TensorNode",
    "TensorSpec",
    "arange",
    "broadcast_shapes",
    "constant",
    "full",
    "infer_reshape",
    "is_bool_dtype",
    "is_float_dtype",
    "is_integer_dtype",
    "is_numeric_dtype",
    "normalize_axes",
    "normalize_axis",
    "normalize_dtype",
    "normalize_shape",
    "numel",
    "ones",
    "promote_dtype",
    "reduction_accumulator_dtype",
    "reduction_shape",
    "require_concrete_dim",
    "scalar",
    "tensor",
    "where",
    "zeros",
]
