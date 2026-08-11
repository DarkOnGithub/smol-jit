from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..dtypes import promote_dtype
from ..shape import broadcast_shapes

if TYPE_CHECKING:
    from ..tensor import Tensor


class LinearAlgebraTensorMixin:
    """Lazy linear algebra composites lowered to views, MUL, and SUM nodes."""

    def matmul(
        self: Tensor,
        other: Any,
    ) -> Tensor:
        """Lower vector, matrix, and batched matmul through broadcasted views and MUL/SUM."""
        rhs = type(self)._ensure_tensor(other, device=self.device)
        if self.ndim == 0 or rhs.ndim == 0:
            raise ValueError("matmul expects rank-one or higher tensors")
        lhs_vector, rhs_vector = self.ndim == 1, rhs.ndim == 1
        lhs = self.unsqueeze(0) if lhs_vector else self
        rhs = rhs.unsqueeze(-1) if rhs_vector else rhs
        if lhs.shape[-1] != rhs.shape[-2]:
            raise ValueError("matmul contraction dimensions must match")
        output_dtype = promote_dtype(lhs.dtype, rhs.dtype)
        lhs = lhs if lhs.dtype == output_dtype else lhs.cast(output_dtype)
        rhs = rhs if rhs.dtype == output_dtype else rhs.cast(output_dtype)
        batch = broadcast_shapes(lhs.shape[:-2], rhs.shape[:-2])
        m, k, n = lhs.shape[-2], lhs.shape[-1], rhs.shape[-1]
        lhs = lhs.expand(batch + (m, k))
        rhs = rhs.expand(batch + (k, n))
        product = lhs.unsqueeze(-1) * rhs.unsqueeze(-3)
        result = product.sum(-2)
        if lhs_vector:
            result = result.squeeze(-2)
        if rhs_vector:
            result = result.squeeze(-1)
        return result if result.dtype == output_dtype else result.cast(output_dtype)

    def dot(self: Tensor, other: Any) -> Tensor:
        """Alias vector or matrix multiplication to :meth:`matmul`."""
        return self.matmul(other)

    def bmm(self: Tensor, other: Any) -> Tensor:
        """Validate rank-three inputs and delegate to batched matmul."""
        if self.ndim != 3:
            raise ValueError("bmm expects rank-three tensors")
        rhs = type(self)._ensure_tensor(other, device=self.device)
        if rhs.ndim != 3:
            raise ValueError("bmm expects rank-three tensors")
        return self.matmul(rhs)
