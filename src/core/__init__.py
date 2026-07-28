"""Static-shape lazy tensor core."""

from backends.backend import DeviceLike
from .tensor import (
    DType,
    Shape,
    ShapeDim,
    ShapeLike,
    ShapeTracker,
    Tensor,
    TensorNode,
    TensorSpec,
    View,
    arange,
    constant,
    full,
    ones,
    scalar,
    tensor,
    zeros,
)

as_tensor = tensor

__all__ = [
    "DType",
    "DeviceLike",
    "Shape",
    "ShapeDim",
    "ShapeLike",
    "ShapeTracker",
    "Tensor",
    "TensorNode",
    "TensorSpec",
    "View",
    "arange",
    "as_tensor",
    "constant",
    "full",
    "ones",
    "scalar",
    "tensor",
    "zeros",
]
