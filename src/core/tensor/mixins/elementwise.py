from __future__ import annotations

from typing import TYPE_CHECKING, Any

from graph.ops import GraphOp, GraphSemantic

from ..dtypes import BOOL_DTYPE, DEFAULT_DTYPE, is_float_dtype, normalize_dtype

if TYPE_CHECKING:
    from ..tensor import Tensor


class ElementwiseTensorMixin:
    """Arithmetic, comparisons, math composites, and Python operator lowering."""

    def cast(self: Tensor, dtype: Any) -> Tensor:
        """Insert an explicit dtype conversion node."""
        output = normalize_dtype(dtype)
        return self._unary(GraphOp.CAST, dtype=output, to_dtype=output)

    def neg(self: Tensor) -> Tensor:
        """Negate each logical element."""
        return self._unary(GraphOp.NEG)

    def _float_unary(self: Tensor, op: GraphOp) -> Tensor:
        return (
            self if is_float_dtype(self.dtype) else self.cast(DEFAULT_DTYPE)
        )._unary(op)

    def exp(self: Tensor) -> Tensor:
        """Apply exponential elementwise, casting non-floats to the default float."""
        return self._float_unary(GraphOp.EXP)

    def log(self: Tensor) -> Tensor:
        """Apply natural logarithm elementwise."""
        return self._float_unary(GraphOp.LOG)

    def log1p(self: Tensor) -> Tensor:
        return (self + 1).log()

    def rsqrt(self: Tensor) -> Tensor:
        """Apply reciprocal square root elementwise."""
        return self._float_unary(GraphOp.RSQRT)

    def sqrt(self: Tensor) -> Tensor:
        """Lower square root through multiplication and reciprocal square root."""
        return self * self.rsqrt()

    def sin(self: Tensor) -> Tensor:
        """Apply sine elementwise."""
        return self._float_unary(GraphOp.SIN)

    def cos(self: Tensor) -> Tensor:
        """Apply cosine elementwise."""
        return self._float_unary(GraphOp.COS)

    def tanh(self: Tensor) -> Tensor:
        """Lower stable tanh to MAXIMUM, EXP, comparisons, and WHERE primitives."""
        source = self if is_float_dtype(self.dtype) else self.cast(DEFAULT_DTYPE)
        magnitude = source.maximum(-source)
        decay = (-2 * magnitude).exp()
        positive = (1 - decay) / (1 + decay)
        # Local import breaks the Tensor/mixin import cycle during module load.
        from ..tensor import _where

        sign = _where(source >= 0, 1, -1)
        if sign.dtype != source.dtype:
            sign = sign.cast(source.dtype)
        return sign * positive

    def maximum(self: Tensor, other: Any) -> Tensor:
        """Compute the broadcasted elementwise maximum."""
        return type(self)._binary(GraphOp.MAXIMUM, self, other)

    def add(self: Tensor, other: Any) -> Tensor:
        """Compute broadcasted addition."""
        return type(self)._binary(GraphOp.ADD, self, other)

    def eq(self: Tensor, other: Any) -> Tensor:
        """Compare broadcasted operands for equality."""
        return self._compare(GraphOp.EQ, other)

    def ne(self: Tensor, other: Any) -> Tensor:
        """Compare broadcasted operands for inequality using available primitives."""
        return self.eq(other).eq(False)

    def lt(self: Tensor, other: Any) -> Tensor:
        """Compare broadcasted operands with less-than."""
        return self._compare(GraphOp.LT, other)

    def le(self: Tensor, other: Any) -> Tensor:
        """Compare broadcasted operands with less-than-or-equal."""
        return self._compare(GraphOp.LE, other)

    def gt(self: Tensor, other: Any) -> Tensor:
        """Compare broadcasted operands with greater-than."""
        return self._compare(GraphOp.GT, other)

    def ge(self: Tensor, other: Any) -> Tensor:
        """Compare broadcasted operands with greater-than-or-equal."""
        return self._compare(GraphOp.GE, other)

    def _compare(self: Tensor, op: GraphOp, other: Any) -> Tensor:
        return type(self)._binary(op, self, other, dtype=BOOL_DTYPE)

    def relu(self: Tensor) -> Tensor:
        """Lower ReLU through MAXIMUM with zero."""
        return self.maximum(0)._mark_semantic(GraphSemantic.NONLINEAR_ACTIVATION)

    def _sigmoid_unmarked(self: Tensor) -> Tensor:
        """Lower sigmoid through negation, EXP, addition, and division."""
        return 1 / (1 + (-self).exp())

    def sigmoid(self: Tensor) -> Tensor:
        return self._sigmoid_unmarked()._mark_semantic(
            GraphSemantic.NONLINEAR_ACTIVATION
        )

    def silu(self: Tensor) -> Tensor:
        """Compute the SiLU composite ``x * sigmoid(x)``."""
        return (self * self._sigmoid_unmarked())._mark_semantic(
            GraphSemantic.NONLINEAR_ACTIVATION
        )

    def gelu(self: Tensor) -> Tensor:
        """Compute the tanh-approximated GELU composite lazily."""
        cube = self * self * self
        inner = 0.7978845608028654 * (self + 0.044715 * cube)
        return (0.5 * self * (1 + inner.tanh()))._mark_semantic(
            GraphSemantic.NONLINEAR_ACTIVATION
        )

    def __bool__(self: Tensor) -> bool:
        raise TypeError("lazy Tensor truth value is ambiguous")

    def __neg__(self: Tensor) -> Tensor:
        return self.neg()

    def __add__(self: Tensor, other: Any) -> Tensor:
        return self.add(other)

    def __radd__(self: Tensor, other: Any) -> Tensor:
        return type(self)._binary(GraphOp.ADD, other, self)

    def __sub__(self: Tensor, other: Any) -> Tensor:
        return type(self)._binary(GraphOp.SUB, self, other)

    def __rsub__(self: Tensor, other: Any) -> Tensor:
        return type(self)._binary(GraphOp.SUB, other, self)

    def __mul__(self: Tensor, other: Any) -> Tensor:
        return type(self)._binary(GraphOp.MUL, self, other)

    def __rmul__(self: Tensor, other: Any) -> Tensor:
        return type(self)._binary(GraphOp.MUL, other, self)

    def __truediv__(self: Tensor, other: Any) -> Tensor:
        return type(self)._binary(GraphOp.DIV, self, other)

    def __rtruediv__(self: Tensor, other: Any) -> Tensor:
        return type(self)._binary(GraphOp.DIV, other, self)

    def __eq__(self: Tensor, other: object) -> Tensor:
        return self.eq(other)

    def __ne__(self: Tensor, other: object) -> Tensor:
        return self.ne(other)

    def __lt__(self: Tensor, other: Any) -> Tensor:
        return self.lt(other)

    def __le__(self: Tensor, other: Any) -> Tensor:
        return self.le(other)

    def __gt__(self: Tensor, other: Any) -> Tensor:
        return self.gt(other)

    def __ge__(self: Tensor, other: Any) -> Tensor:
        return self.ge(other)
