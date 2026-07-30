"""Lower canonical graph regions into validated :class:`RangeKernel` values."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, cast

import numpy as np

from core.tensor.dtypes import normalize_dtype
from graph.ops import (
    ELEMENTWISE_OPS,
    INDEXING_OPS,
    MOVEMENT_OPS,
    REDUCTION_OPS,
    SOURCE_OPS,
    GraphOp,
)
from graph.traversal import topological_order_outputs

from ..ir import Materialization
from .indexing import (
    broadcast_coordinates,
    concat_coordinates,
    contiguous_coordinates,
    gather_coordinates,
    permute_coordinates,
    reduction_source_coordinates,
    reshape_coordinates,
    slice_coordinates,
)
from .ir import (
    BoundsCheck,
    Expr,
    ExprFactory,
    ExprOp,
    Range,
    RangeKernel,
    ReduceOp,
    Store,
    _predicate_and,
    _predicate_not,
)
from .rangeify import KernelGroup, RangeifyResult

if TYPE_CHECKING:
    from core.tensor.tensor import TensorNode


@dataclass(frozen=True, slots=True)
class LoweringResult:
    """Kernels plus the retained loads needed to construct schedule edges."""

    kernels: tuple[RangeKernel, ...]
    materializations: tuple[Materialization, ...]
    materialized_loads: tuple[tuple[TensorNode, ...], ...]
    external_inputs: tuple[tuple[TensorNode, ...], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "kernels", tuple(self.kernels))
        object.__setattr__(self, "materializations", tuple(self.materializations))
        object.__setattr__(
            self,
            "materialized_loads",
            tuple(tuple(values) for values in self.materialized_loads),
        )
        object.__setattr__(
            self,
            "external_inputs",
            tuple(tuple(values) for values in self.external_inputs),
        )
        if len(self.kernels) != len(self.materialized_loads) or len(
            self.kernels
        ) != len(self.external_inputs):
            raise ValueError(
                "lowering result per-kernel metadata must match kernel count"
            )


@dataclass
class _KernelContext:
    factory: ExprFactory
    materialized: tuple[TensorNode, ...]
    outputs: tuple[TensorNode, ...]
    loop_ranges: tuple[Range, ...]
    next_range_id: int
    inputs: list[TensorNode]
    values: list[Expr]
    memo: dict[tuple[object, ...], Expr]
    loaded_materialized: list[TensorNode]
    external_inputs: list[TensorNode]

    def add_input(self, node: TensorNode) -> None:
        if not any(node is value for value in self.inputs):
            self.inputs.append(node)

    def add_loaded_materialized(self, node: TensorNode) -> None:
        if not any(node is value for value in self.loaded_materialized):
            self.loaded_materialized.append(node)

    def add_external_input(self, node: TensorNode) -> None:
        if not any(node is value for value in self.external_inputs):
            self.external_inputs.append(node)

    def add_value(self, value: Expr) -> None:
        if not any(value is previous for previous in self.values):
            self.values.append(value)


def _identity_in(node: TensorNode, values: tuple[TensorNode, ...]) -> bool:
    return any(node is value for value in values)


def _load(
    context: _KernelContext,
    node: TensorNode,
    coordinates: tuple[Expr, ...],
    predicate: Expr | None,
    bounds: tuple[BoundsCheck, ...],
) -> Expr:
    context.add_input(node)
    if _identity_in(node, context.materialized):
        context.add_loaded_materialized(node)
    else:
        context.add_external_input(node)
    return context.factory.load(
        node,
        coordinates,
        dtype=node.dtype,
        predicate=predicate,
        bounds_checks=bounds,
    )


def _memo_key(
    node: TensorNode,
    coordinates: tuple[Expr, ...],
    predicate: Expr | None,
    bounds: tuple[BoundsCheck, ...],
    reduction_scope: tuple[Range, ...],
) -> tuple[object, ...]:
    # A reduction scope only matters when one of its ranges is referenced by
    # the demanded coordinates, predicate, or bounds check.  Omitting unused
    # ranges keeps equivalent demands hash-consed without changing their
    # effective expression scope.
    used_ranges: set[int] = set()

    def collect(value: Expr) -> None:
        if value.op is ExprOp.AXIS and isinstance(value.arg, Range):
            used_ranges.add(value.arg.id)
        for child in value.inputs:
            collect(child)

    for value in coordinates:
        collect(value)
    if predicate is not None:
        collect(predicate)
    for check in bounds:
        collect(check.index)
    return (
        id(node),
        coordinates,
        predicate,
        bounds,
        tuple(scope for scope in reduction_scope if scope.id in used_ranges),
    )


def _attr(node: TensorNode, key: str, default: object = None) -> object:
    return node.attrs.get(key, default)


def _identity_for_max(dtype: np.dtype) -> object:
    if dtype.kind == "b":
        return False
    if dtype.kind in "iu":
        return np.iinfo(dtype).min
    if dtype.kind == "f":
        return np.finfo(dtype).min
    raise ValueError(f"MAX does not support dtype {dtype.name}")


def _lower_source(
    node: TensorNode,
    coordinates: tuple[Expr, ...],
    predicate: Expr | None,
    bounds: tuple[BoundsCheck, ...],
    reduction_scope: tuple[Range, ...],
    context: _KernelContext,
) -> Expr:
    del reduction_scope
    if node.op is GraphOp.INPUT:
        return _load(context, node, coordinates, predicate, bounds)
    if node.op is GraphOp.CONST:
        value = _attr(node, "value")
        array = np.asarray(value)
        if array.ndim == 0:
            return context.factory.constant(value, dtype=node.dtype)
        return _load(context, node, coordinates, predicate, bounds)
    if node.op is GraphOp.ARANGE:
        if len(coordinates) != 1:
            raise ValueError("ARANGE lowering requires one coordinate")
        dtype = normalize_dtype(node.dtype)
        index = context.factory.cast(coordinates[0], dtype)
        step = context.factory.constant(_attr(node, "step"), dtype=dtype)
        start = context.factory.constant(_attr(node, "start"), dtype=dtype)
        return context.factory.add(
            start, context.factory.mul(index, step, dtype=dtype), dtype=dtype
        )
    raise ValueError(f"unsupported source operation {node.op.name}")


def _lower_elementwise(
    node: TensorNode,
    coordinates: tuple[Expr, ...],
    predicate: Expr | None,
    bounds: tuple[BoundsCheck, ...],
    reduction_scope: tuple[Range, ...],
    context: _KernelContext,
) -> Expr:
    if node.op is GraphOp.WHERE:
        condition = _lower_node(
            context,
            node.inputs[0],
            broadcast_coordinates(
                coordinates, node.inputs[0].shape, node.shape, context.factory
            ),
            predicate,
            bounds,
            reduction_scope,
        )
        true_value = _lower_node(
            context,
            node.inputs[1],
            broadcast_coordinates(
                coordinates, node.inputs[1].shape, node.shape, context.factory
            ),
            _predicate_and(context.factory, predicate, condition),
            bounds,
            reduction_scope,
        )
        false_value = _lower_node(
            context,
            node.inputs[2],
            broadcast_coordinates(
                coordinates, node.inputs[2].shape, node.shape, context.factory
            ),
            _predicate_and(
                context.factory, predicate, _predicate_not(context.factory, condition)
            ),
            bounds,
            reduction_scope,
        )
        return context.factory.select(
            condition, true_value, false_value, dtype=node.dtype
        )
    values: list[Expr] = []
    for child in node.inputs:
        child_coordinates = broadcast_coordinates(
            coordinates, child.shape, node.shape, context.factory
        )
        values.append(
            _lower_node(
                context, child, child_coordinates, predicate, bounds, reduction_scope
            )
        )
    op = node.op
    if op is GraphOp.CAST:
        return context.factory.cast(values[0], node.dtype)
    if op in {
        GraphOp.NEG,
        GraphOp.EXP,
        GraphOp.LOG,
        GraphOp.RSQRT,
        GraphOp.SIN,
        GraphOp.COS,
    }:
        return context.factory.unary(_EXPR_UNARY[op], values[0], dtype=node.dtype)
    if len(values) != 2:
        raise ValueError(f"{op.name} requires two inputs")
    return context.factory.binary(
        _EXPR_BINARY[op], values[0], values[1], dtype=node.dtype
    )


def _lower_movement(
    node: TensorNode,
    coordinates: tuple[Expr, ...],
    predicate: Expr | None,
    bounds: tuple[BoundsCheck, ...],
    reduction_scope: tuple[Range, ...],
    context: _KernelContext,
) -> Expr:
    if node.op is GraphOp.RESHAPE:
        mapped = reshape_coordinates(
            coordinates, node.inputs[0].shape, node.shape, context.factory
        )
        return _lower_node(
            context, node.inputs[0], mapped, predicate, bounds, reduction_scope
        )
    if node.op is GraphOp.PERMUTE:
        mapped = permute_coordinates(
            coordinates,
            cast(tuple[int, ...], _attr(node, "dims")),
            node.inputs[0].shape,
        )
        return _lower_node(
            context, node.inputs[0], mapped, predicate, bounds, reduction_scope
        )
    if node.op is GraphOp.EXPAND:
        mapped = broadcast_coordinates(
            coordinates, node.inputs[0].shape, node.shape, context.factory
        )
        return _lower_node(
            context, node.inputs[0], mapped, predicate, bounds, reduction_scope
        )
    if node.op is GraphOp.SLICE:
        mapped = slice_coordinates(
            coordinates,
            node.inputs[0].shape,
            cast(tuple[slice, ...], _attr(node, "slices")),
            context.factory,
        )
        return _lower_node(
            context, node.inputs[0], mapped, predicate, bounds, reduction_scope
        )
    if node.op is GraphOp.CONCAT:
        mapping = concat_coordinates(
            coordinates,
            tuple(child.shape for child in node.inputs),
            int(cast(int, _attr(node, "axis"))),
            context.factory,
        )
        result: Expr | None = None
        for branch in mapping.branches:
            branch_value = _lower_node(
                context,
                node.inputs[branch.input_index],
                branch.coordinates,
                _predicate_and(context.factory, predicate, branch.predicate),
                bounds,
                reduction_scope,
            )
            result = (
                branch_value
                if result is None
                else context.factory.select(
                    branch.predicate,
                    branch_value,
                    result,
                    dtype=node.dtype,
                )
            )
        if result is None:
            raise ValueError("CONCAT requires at least one input")
        return result
    raise ValueError(f"unsupported movement operation {node.op.name}")


def _lower_gather(
    node: TensorNode,
    coordinates: tuple[Expr, ...],
    predicate: Expr | None,
    bounds: tuple[BoundsCheck, ...],
    reduction_scope: tuple[Range, ...],
    context: _KernelContext,
) -> Expr:
    data, index = node.inputs
    axis = int(cast(int, _attr(node, "axis")))
    mapping = gather_coordinates(
        coordinates,
        data.shape,
        index.shape,
        axis,
        context.factory.constant(0, dtype=index.dtype),
        context.factory,
    )
    index_value = _lower_node(
        context,
        index,
        mapping.index_coordinates,
        predicate,
        bounds,
        reduction_scope,
    )
    # Rebuild the coordinate map with the actual dynamic scalar.  The helper
    # supplies the convention, output shape, and correctly sized bounds check.
    mapping = gather_coordinates(
        coordinates,
        data.shape,
        index.shape,
        axis,
        index_value,
        context.factory,
    )
    return _lower_node(
        context,
        data,
        mapping.data_coordinates,
        predicate,
        bounds + mapping.bounds_checks,
        reduction_scope,
    )


def _lower_reduction(
    node: TensorNode,
    coordinates: tuple[Expr, ...],
    predicate: Expr | None,
    bounds: tuple[BoundsCheck, ...],
    reduction_scope: tuple[Range, ...],
    context: _KernelContext,
) -> Expr:
    source = node.inputs[0]
    axes = cast(tuple[int, ...], _attr(node, "axis"))
    keepdims = bool(_attr(node, "keepdims"))
    if node.op in {GraphOp.MAX, GraphOp.ARGMAX} and any(
        source.shape[axis] == 0 for axis in axes
    ):
        raise ValueError(f"{node.op.name} reduction over an empty domain")
    mapping = reduction_source_coordinates(
        coordinates,
        source.shape,
        axes,
        keepdims,
        context.factory,
        range_start=context.next_range_id,
    )
    context.next_range_id += len(mapping.ranges)
    scope = reduction_scope + mapping.ranges
    value = _lower_node(
        context, source, mapping.source_coordinates, predicate, bounds, scope
    )
    if node.op is GraphOp.ARGMAX:
        result = context.factory.arg_reduce(mapping.ranges, value, dtype=node.dtype)
    else:
        op = ReduceOp.SUM if node.op is GraphOp.SUM else ReduceOp.MAX
        identity: object = (
            0 if op is ReduceOp.SUM else _identity_for_max(normalize_dtype(node.dtype))
        )
        result = context.factory.reduce(
            op, mapping.ranges, value, identity, dtype=node.dtype
        )
    # A reduction nested inside another reduction is scoped by the enclosing
    # range and must remain reachable through the parent expression.  Only
    # reductions evaluated at the kernel loop scope are valid standalone
    # kernel values.
    if not reduction_scope:
        context.add_value(result)
    return result


def _lower_node(
    context: _KernelContext,
    node: TensorNode,
    coordinates: tuple[Expr, ...],
    predicate: Expr | None,
    bounds: tuple[BoundsCheck, ...],
    reduction_scope: tuple[Range, ...],
) -> Expr:
    key = _memo_key(node, coordinates, predicate, bounds, reduction_scope)
    cached = context.memo.get(key)
    if cached is not None:
        return cached
    if _identity_in(node, context.materialized) and not _identity_in(
        node, context.outputs
    ):
        result = _load(context, node, coordinates, predicate, bounds)
    elif node.op in SOURCE_LOWERING_RULES:
        result = SOURCE_LOWERING_RULES[node.op](
            node, coordinates, predicate, bounds, reduction_scope, context
        )
    else:
        result = LOWERING_RULES[node.op](
            node, coordinates, predicate, bounds, reduction_scope, context
        )
    context.memo[key] = result
    return result


def _make_kernel(
    group: KernelGroup, result: RangeifyResult
) -> tuple[RangeKernel, tuple[TensorNode, ...], tuple[TensorNode, ...]]:
    factory = ExprFactory()
    loop_map = contiguous_coordinates(group.outputs[0].shape, factory)
    context = _KernelContext(
        factory=factory,
        materialized=tuple(item.node for item in result.materializations),
        outputs=group.outputs,
        loop_ranges=loop_map.ranges,
        next_range_id=(max((item.id for item in loop_map.ranges), default=-1) + 1),
        inputs=[],
        values=[],
        memo={},
        loaded_materialized=[],
        external_inputs=[],
    )
    stores: list[Store] = []
    for output in group.outputs:
        coordinates = loop_map.coordinates
        value = _lower_node(context, output, coordinates, None, (), ())
        stores.append(Store(output, coordinates, value))
    graph_order = {
        id(node): index
        for index, node in enumerate(topological_order_outputs(group.outputs))
    }
    ordered_inputs = tuple(
        sorted(
            context.inputs, key=lambda node: graph_order.get(id(node), len(graph_order))
        )
    )
    ordered_loaded = tuple(
        sorted(
            context.loaded_materialized,
            key=lambda node: graph_order.get(id(node), len(graph_order)),
        )
    )
    ordered_external = tuple(
        sorted(
            context.external_inputs,
            key=lambda node: graph_order.get(id(node), len(graph_order)),
        )
    )
    kernel = RangeKernel(
        context.loop_ranges,
        ordered_inputs,
        group.outputs,
        tuple(stores),
        tuple(context.values),
    )
    kernel.validate()
    return kernel, ordered_loaded, ordered_external


def lower_rangeified(result: RangeifyResult) -> LoweringResult:
    """Lower every rangeified kernel group in stable dependency order."""
    kernels: list[RangeKernel] = []
    materialized_loads: list[tuple[TensorNode, ...]] = []
    external_inputs: list[tuple[TensorNode, ...]] = []
    for group in result.kernel_groups:
        kernel, loads, externals = _make_kernel(group, result)
        kernels.append(kernel)
        materialized_loads.append(loads)
        external_inputs.append(externals)
    return LoweringResult(
        tuple(kernels),
        result.materializations,
        tuple(materialized_loads),
        tuple(external_inputs),
    )


_EXPR_BINARY = {
    GraphOp.ADD: ExprOp.ADD,
    GraphOp.SUB: ExprOp.SUB,
    GraphOp.MUL: ExprOp.MUL,
    GraphOp.DIV: ExprOp.DIV,
    GraphOp.MAXIMUM: ExprOp.MAXIMUM,
    GraphOp.EQ: ExprOp.EQ,
    GraphOp.LT: ExprOp.LT,
    GraphOp.LE: ExprOp.LE,
    GraphOp.GT: ExprOp.GT,
    GraphOp.GE: ExprOp.GE,
}

_EXPR_UNARY = {
    GraphOp.NEG: ExprOp.NEG,
    GraphOp.EXP: ExprOp.EXP,
    GraphOp.LOG: ExprOp.LOG,
    GraphOp.RSQRT: ExprOp.RSQRT,
    GraphOp.SIN: ExprOp.SIN,
    GraphOp.COS: ExprOp.COS,
}


SOURCE_LOWERING_RULES: dict[GraphOp, Callable[..., Expr]] = {
    op: _lower_source for op in SOURCE_OPS
}

LOWERING_RULES: dict[GraphOp, Callable[..., Expr]] = {
    **{op: _lower_elementwise for op in ELEMENTWISE_OPS},
    **{op: _lower_movement for op in MOVEMENT_OPS},
    **{op: _lower_gather for op in INDEXING_OPS},
    **{op: _lower_reduction for op in REDUCTION_OPS},
}


if set(SOURCE_LOWERING_RULES) | set(LOWERING_RULES) != set(GraphOp):
    raise RuntimeError("fusion lowering registry does not cover every GraphOp")
if set(SOURCE_LOWERING_RULES) & set(LOWERING_RULES):
    raise RuntimeError("source and ordinary lowering registries overlap")


__all__ = [
    "LOWERING_RULES",
    "LoweringResult",
    "SOURCE_LOWERING_RULES",
    "lower_rangeified",
]
