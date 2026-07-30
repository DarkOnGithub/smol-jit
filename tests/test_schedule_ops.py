import itertools
from typing import Callable, cast

import numpy as np
import pytest

from core import Tensor
from core.tensor import where
from graph.ops import GraphOp
from schedule import create_schedule
from schedule.fusion.ir import (
    ArgReduce,
    Expr,
    ExprOp,
    Load,
    Range,
    RangeKind,
    Reduce,
    ReduceOp,
    TieBreak,
)


def _walk(expression: Expr):
    """Walk expression inputs without interpreting loads or reductions."""

    seen: set[int] = set()

    def visit(value: Expr):
        if id(value) in seen:
            return
        seen.add(id(value))
        yield value
        for child in value.inputs:
            yield from visit(child)

    yield from visit(expression)


def _loads(expression: Expr) -> list[Load]:
    return [
        cast(Load, value.arg) for value in _walk(expression) if value.op is ExprOp.LOAD
    ]


def _eval_index(expression: Expr, axes: dict[int, int]) -> int | bool:
    if expression.op is ExprOp.CONST:
        value = expression.arg
        return cast(int | bool, int(value) if isinstance(value, np.generic) else value)
    if expression.op is ExprOp.AXIS:
        return axes[cast(Range, expression.arg).id]
    values = [_eval_index(value, axes) for value in expression.inputs]
    if expression.op is ExprOp.CAST:
        return values[0]
    if expression.op is ExprOp.ADD:
        return values[0] + values[1]
    if expression.op is ExprOp.SUB:
        return values[0] - values[1]
    if expression.op is ExprOp.MUL:
        return values[0] * values[1]
    if expression.op is ExprOp.DIV:
        return values[0] // values[1]
    if expression.op is ExprOp.MOD:
        return values[0] % values[1]
    if expression.op is ExprOp.EQ:
        return values[0] == values[1]
    if expression.op is ExprOp.LT:
        return values[0] < values[1]
    if expression.op is ExprOp.LE:
        return values[0] <= values[1]
    if expression.op is ExprOp.GT:
        return values[0] > values[1]
    if expression.op is ExprOp.GE:
        return values[0] >= values[1]
    if expression.op is ExprOp.MINIMUM:
        return min(values)
    raise AssertionError(f"unexpected index operation {expression.op}")


def _single_kernel(value: Tensor):
    schedule = create_schedule(value, use_cache=False)
    assert len(schedule.kernels) == 1
    schedule.validate()
    return schedule.kernels[0], value.node


def _case_builders() -> tuple[tuple[GraphOp, Callable[[], Tensor], ExprOp | None], ...]:
    def binary(op: GraphOp) -> Tensor:
        left = Tensor.input("left", (2, 3), dtype="float32")
        right = Tensor.input("right", (1, 3), dtype="float32")
        return {
            GraphOp.ADD: left + right,
            GraphOp.SUB: left - right,
            GraphOp.MUL: left * right,
            GraphOp.DIV: left / (right + 2),
            GraphOp.MAXIMUM: left.maximum(right),
            GraphOp.EQ: left.eq(right),
            GraphOp.LT: left.lt(right),
            GraphOp.LE: left.le(right),
            GraphOp.GT: left.gt(right),
            GraphOp.GE: left.ge(right),
        }[op]

    def unary(op: GraphOp) -> Tensor:
        source = Tensor.input("unary", (2, 3), dtype="float32")
        return {
            GraphOp.NEG: source.neg(),
            GraphOp.EXP: source.exp(),
            GraphOp.LOG: source.log(),
            GraphOp.RSQRT: source.rsqrt(),
            GraphOp.SIN: source.sin(),
            GraphOp.COS: source.cos(),
        }[op]

    cases: list[tuple[GraphOp, Callable[[], Tensor], ExprOp | None]] = [
        (GraphOp.INPUT, lambda: Tensor.input("input", (2, 3), dtype="float32"), None),
        (GraphOp.CONST, lambda: Tensor.scalar(7, dtype="int32"), ExprOp.CONST),
        (GraphOp.ARANGE, lambda: Tensor.arange(2, 8, 2, dtype="int32"), ExprOp.ADD),
    ]
    cases.extend(
        (
            op,
            lambda op=op: binary(op),
            {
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
            }[op],
        )
        for op in (
            GraphOp.ADD,
            GraphOp.SUB,
            GraphOp.MUL,
            GraphOp.DIV,
            GraphOp.MAXIMUM,
            GraphOp.EQ,
            GraphOp.LT,
            GraphOp.LE,
            GraphOp.GT,
            GraphOp.GE,
        )
    )
    cases.extend(
        (
            op,
            lambda op=op: unary(op),
            {
                GraphOp.NEG: ExprOp.NEG,
                GraphOp.EXP: ExprOp.EXP,
                GraphOp.LOG: ExprOp.LOG,
                GraphOp.RSQRT: ExprOp.RSQRT,
                GraphOp.SIN: ExprOp.SIN,
                GraphOp.COS: ExprOp.COS,
            }[op],
        )
        for op in (
            GraphOp.NEG,
            GraphOp.EXP,
            GraphOp.LOG,
            GraphOp.RSQRT,
            GraphOp.SIN,
            GraphOp.COS,
        )
    )
    cases.extend(
        [
            (
                GraphOp.CAST,
                lambda: Tensor.input("cast", (2, 3), dtype="float32").cast("int32"),
                ExprOp.CAST,
            ),
            (
                GraphOp.WHERE,
                lambda: where(
                    Tensor.input("condition", (2, 3), dtype="float32").gt(0),
                    Tensor.input("true", (2, 3), dtype="float32"),
                    Tensor.input("false", (2, 3), dtype="float32"),
                ),
                ExprOp.SELECT,
            ),
            (
                GraphOp.RESHAPE,
                lambda: Tensor.input("reshape", (2, 3), dtype="float32").reshape(3, 2),
                ExprOp.LOAD,
            ),
            (
                GraphOp.PERMUTE,
                lambda: Tensor.input("permute", (2, 3), dtype="float32").permute(1, 0),
                ExprOp.LOAD,
            ),
            (
                GraphOp.EXPAND,
                lambda: Tensor.input("expand", (1, 3), dtype="float32").expand(2, 3),
                ExprOp.LOAD,
            ),
            (
                GraphOp.SLICE,
                lambda: Tensor.input("slice", (2, 4), dtype="float32")._slice(
                    (slice(None), slice(None, None, -1))
                ),
                ExprOp.LOAD,
            ),
            (
                GraphOp.CONCAT,
                lambda: Tensor.concat(
                    (
                        Tensor.input("concat_left", (2, 2), dtype="float32"),
                        Tensor.input("concat_right", (2, 1), dtype="float32"),
                    ),
                    axis=1,
                ),
                ExprOp.SELECT,
            ),
            (
                GraphOp.GATHER,
                lambda: Tensor.input("gather_data", (2, 5), dtype="float32").gather(
                    1, Tensor.input("gather_indices", (2, 3), dtype="int64")
                ),
                ExprOp.LOAD,
            ),
            (
                GraphOp.SUM,
                lambda: Tensor.input("sum", (2, 3), dtype="float32").sum(1),
                ExprOp.REDUCE,
            ),
            (
                GraphOp.MAX,
                lambda: Tensor.input("max", (2, 3), dtype="float32").max(1),
                ExprOp.REDUCE,
            ),
            (
                GraphOp.ARGMAX,
                lambda: Tensor.input("argmax", (2, 3), dtype="float32").argmax(1),
                ExprOp.ARG_REDUCE,
            ),
        ]
    )
    return tuple(cases)


def test_structural_cases_cover_all_graphops() -> None:
    assert {graph_op for graph_op, _, _ in _case_builders()} == set(GraphOp)


@pytest.mark.parametrize(
    "graph_op,builder,expected_expr",
    _case_builders(),
    ids=lambda item: item.name if isinstance(item, GraphOp) else None,
)
def test_every_graphop_has_structural_lowering(
    graph_op, builder, expected_expr
) -> None:
    value = builder()
    assert value.node.op is graph_op
    if graph_op is GraphOp.INPUT:
        schedule = create_schedule(value, use_cache=False)
        assert schedule.kernels == ()
        assert schedule.buffers[0].node is value.node
        return

    kernel, node = _single_kernel(value)
    stored = kernel.stores[0].value
    assert stored.op is expected_expr
    assert stored.dtype == node.dtype
    assert all(isinstance(expression.dtype, np.dtype) for expression in _walk(stored))


def test_sources_load_literals_and_lower_arange_arithmetic() -> None:
    source = Tensor.input("source_literal", (2, 3), dtype="float32")
    scalar = Tensor.scalar(3, dtype="float32")
    kernel, _ = _single_kernel(source + scalar)
    loads = _loads(kernel.stores[0].value)
    assert any(load.buffer is source.node for load in loads)
    constants = [
        value.arg for value in _walk(kernel.stores[0].value) if value.op is ExprOp.CONST
    ]
    assert 3.0 in constants

    arange = Tensor.arange(2, 8, 2, dtype="int32")
    kernel, _ = _single_kernel(arange)
    assert kernel.stores[0].value.op is ExprOp.ADD
    ops = {value.op for value in _walk(kernel.stores[0].value)}
    assert {ExprOp.CONST, ExprOp.MUL, ExprOp.ADD} <= ops
    assert kernel.stores[0].value.dtype == np.dtype("int32")


def test_broadcast_coordinates_are_exact_for_both_inputs() -> None:
    left = Tensor.input("broadcast_left", (1, 3), dtype="float32")
    right = Tensor.input("broadcast_right", (2, 1), dtype="float32")
    kernel, _ = _single_kernel(left + right)
    loads = _loads(kernel.stores[0].value)
    by_buffer = {load.buffer: load for load in loads}
    assert set(by_buffer) == {left.node, right.node}
    for row, column in itertools.product(range(2), range(3)):
        axes = {
            item.id: value for item, value in zip(kernel.loop_ranges, (row, column))
        }
        assert tuple(
            _eval_index(index, axes) for index in by_buffer[left.node].indices
        ) == (0, column)
        assert tuple(
            _eval_index(index, axes) for index in by_buffer[right.node].indices
        ) == (row, 0)


def test_cast_is_explicit_and_where_branches_are_lazy() -> None:
    source = Tensor.input("cast_source", (2, 3), dtype="float32")
    kernel, node = _single_kernel(source.cast("int32"))
    value = kernel.stores[0].value
    assert node.dtype == np.dtype("int32")
    assert value.op is ExprOp.CAST
    assert value.inputs[0].dtype == np.dtype("float32")
    assert value.dtype == np.dtype("int32")

    condition = Tensor.input("where_condition", (2, 3), dtype="float32").gt(0)
    true_value = Tensor.input("where_true", (2, 3), dtype="float32")
    false_value = Tensor.input("where_false", (2, 3), dtype="float32")
    kernel, _ = _single_kernel(where(condition, true_value, false_value))
    selected = kernel.stores[0].value
    assert selected.op is ExprOp.SELECT
    assert selected.inputs[0].dtype == np.dtype(np.bool_)
    assert selected.inputs[1].op is ExprOp.LOAD
    assert selected.inputs[2].op is ExprOp.LOAD
    true_load = cast(Load, selected.inputs[1].arg)
    false_load = cast(Load, selected.inputs[2].arg)
    assert true_load.predicate is not None
    assert false_load.predicate is not None


@pytest.mark.parametrize(
    "name,source_shape,make_view,expected",
    [
        (
            "reshape",
            (2, 3),
            lambda source: source.reshape(3, 2),
            lambda row, column: (row * 2 + column) // 3,  # completed below
        ),
        (
            "permute",
            (2, 3),
            lambda source: source.permute(1, 0),
            lambda row, column: (column, row),
        ),
        (
            "expand",
            (1, 3),
            lambda source: source.expand(2, 3),
            lambda row, column: (0, column),
        ),
        (
            "negative_slice",
            (2, 4),
            lambda source: source._slice((slice(None), slice(None, None, -1))),
            lambda row, column: (row, 3 - column),
        ),
    ],
)
def test_each_view_transform_produces_exact_source_coordinates(
    name, source_shape, make_view, expected
) -> None:
    source = Tensor.input(f"view_{name}", source_shape, dtype="float32")
    value = make_view(source)
    kernel, _ = _single_kernel(value)
    load = next(
        load for load in _loads(kernel.stores[0].value) if load.buffer is source.node
    )
    for assignment in itertools.product(
        *(range(item.extent) for item in kernel.loop_ranges)
    ):
        axes = {
            item.id: coordinate
            for item, coordinate in zip(kernel.loop_ranges, assignment)
        }
        output = tuple(_eval_index(index, axes) for index in kernel.stores[0].indices)
        if name == "reshape":
            flat = output[0] * 2 + output[1]
            want = (flat // 3, flat % 3)
        else:
            want = expected(*output)
        actual = tuple(_eval_index(index, axes) for index in load.indices)
        assert actual == want


def test_concat_has_disjoint_guarded_branch_loads() -> None:
    left = Tensor.input("concat_guard_left", (2, 2), dtype="float32")
    right = Tensor.input("concat_guard_right", (2, 1), dtype="float32")
    kernel, _ = _single_kernel(Tensor.concat((left, right), axis=1))
    value = kernel.stores[0].value
    assert value.op is ExprOp.SELECT
    loads = [load for load in _loads(value) if load.buffer in {left.node, right.node}]
    assert len(loads) == 2
    assert all(load.predicate is not None for load in loads)
    for row, column in itertools.product(range(2), range(3)):
        axes = {
            item.id: coordinate
            for item, coordinate in zip(kernel.loop_ranges, (row, column))
        }
        selected = [
            bool(_eval_index(cast(Expr, load.predicate), axes)) for load in loads
        ]
        assert sum(selected) == 1


@pytest.mark.parametrize(
    "data_shape,index_shape,axis,expected_shape",
    [((2, 5), (2, 3), 1, (2, 3)), ((2, 5, 4), (2, 3), 1, (2, 2, 3, 4))],
)
def test_gather_conventions_have_dynamic_coordinates_and_bounds(
    data_shape, index_shape, axis, expected_shape
) -> None:
    data = Tensor.input("gather_structural_data", data_shape, dtype="float32")
    indices = Tensor.input("gather_structural_indices", index_shape, dtype="int64")
    value = data.gather(axis, indices)
    assert value.shape == expected_shape
    kernel, _ = _single_kernel(value)
    loads = _loads(kernel.stores[0].value)
    index_load = next(load for load in loads if load.buffer is indices.node)
    data_load = next(load for load in loads if load.buffer is data.node)
    assert len(index_load.indices) == len(index_shape)
    assert len(data_load.indices) == len(data_shape)
    checks = data_load.bounds_checks
    assert len(checks) == 1
    assert checks[0].extent == data_shape[axis]
    assert checks[0].index is data_load.indices[axis]
    assert checks[0].index.op is ExprOp.LOAD


def test_reductions_have_ordered_ranges_typed_identities_and_first_ties() -> None:
    source = Tensor.input("ordered_reduce", (2, 3, 4), dtype="float32")
    sum_kernel, _ = _single_kernel(source.sum((2, 0), keepdims=True))
    sum_value = sum_kernel.stores[0].value
    assert sum_value.op is ExprOp.REDUCE
    sum_metadata = sum_value.arg
    assert isinstance(sum_metadata, Reduce)
    assert sum_metadata.op is ReduceOp.SUM
    assert tuple(item.extent for item in sum_metadata.ranges) == (4, 2)
    assert all(item.kind is RangeKind.REDUCE for item in sum_metadata.ranges)
    assert sum_metadata.identity.op is ExprOp.CONST
    assert sum_metadata.identity.arg == np.float32(0)
    assert sum_metadata.identity.dtype == np.dtype("float32")

    max_source = Tensor.input("max_identity", (2, 3), dtype="float32")
    max_kernel, _ = _single_kernel(max_source.max(1))
    max_metadata = max_kernel.stores[0].value.arg
    assert isinstance(max_metadata, Reduce)
    assert max_metadata.op is ReduceOp.MAX
    assert max_metadata.identity.arg == np.finfo(np.float32).min
    assert max_metadata.identity.dtype == np.dtype("float32")

    arg_source = Tensor.input("arg_first", (2, 3), dtype="float32")
    arg_kernel, arg_node = _single_kernel(arg_source.argmax(1))
    arg_value = arg_kernel.stores[0].value
    assert arg_value.op is ExprOp.ARG_REDUCE
    assert arg_value.dtype == np.dtype("int64") == arg_node.dtype
    arg_metadata = arg_value.arg
    assert isinstance(arg_metadata, ArgReduce)
    assert arg_metadata.tie_break is TieBreak.FIRST
    assert tuple(item.extent for item in arg_metadata.ranges) == (3,)


def test_zero_extent_outputs_keep_a_zero_sized_loop_range() -> None:
    empty = Tensor.input("zero_extent", (0, 3), dtype="float32") + 1
    kernel, _ = _single_kernel(empty)
    assert any(
        item.extent == 0 and item.kind is RangeKind.LOOP for item in kernel.loop_ranges
    )
    assert kernel.stores[0].indices[0].op is ExprOp.AXIS
