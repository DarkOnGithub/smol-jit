"""Static-shape lazy tensor core."""

from backends.backend import DeviceLike

from .tensor import (
    Shape,
    ShapeLike,
    Tensor,
    TensorNode,
    TensorSpec,
    arange,
    constant,
    full,
    ones,
    scalar,
    tensor,
    zeros,
)

__all__ = [
    "DeviceLike",
    "Shape",
    "ShapeLike",
    "Tensor",
    "TensorNode",
    "TensorSpec",
    "arange",
    "constant",
    "full",
    "ones",
    "scalar",
    "tensor",
    "zeros",
]
