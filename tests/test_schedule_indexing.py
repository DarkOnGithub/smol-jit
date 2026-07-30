import itertools
from typing import cast

import numpy as np
import pytest

from schedule.fusion import Expr, ExprFactory, ExprOp, Range
from schedule.fusion.indexing import (
    concat_coordinates,
    contiguous_coordinates,
    expand_coordinates,
    flatten_reduction_index,
    gather_coordinates,
    normalize_slices,
    permute_coordinates,
    reduction_source_coordinates,
    reshape_coordinates,
    slice_coordinates,
)


def eval_int(expression: Expr, axes: dict[int, int]) -> int | bool:
    """A deliberately test-only evaluator for coordinate expressions."""

    if expression.op is ExprOp.CONST:
        value = (
            expression.arg.item()
            if isinstance(expression.arg, np.generic)
            else expression.arg
        )
        return cast(int | bool, value)
    if expression.op is ExprOp.AXIS:
        return axes[cast(Range, expression.arg).id]
    values = [eval_int(item, axes) for item in expression.inputs]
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
    if expression.op is ExprOp.MAXIMUM:
        return max(values)
    raise AssertionError(f"unexpected expression operation: {expression.op}")


def coords_for(map_coordinates, ranges):
    values = []
    for assignment in itertools.product(*(range(item.extent) for item in ranges)):
        values.append(
            tuple(
                eval_int(item, dict(zip((r.id for r in ranges), assignment)))
                for item in map_coordinates
            )
        )
    return values


def walk_expr(expression: Expr):
    yield expression
    for child in expression.inputs:
        yield from walk_expr(child)


def test_contiguous_coordinates_keep_extent_one_and_zero_domains() -> None:
    mapping = contiguous_coordinates((2, 1, 0, 3), ExprFactory())
    assert tuple(item.extent for item in mapping.ranges) == (2, 0, 3)
    assert len(mapping.coordinates) == 4
    assert coords_for(mapping.coordinates, mapping.ranges) == []
    assert mapping.coordinates[1].op is ExprOp.CONST


def test_broadcast_and_expand_are_right_aligned() -> None:
    factory = ExprFactory()
    output = contiguous_coordinates((2, 3, 4), factory)
    mapped = expand_coordinates(output.coordinates, (1, 3, 1), (2, 3, 4), factory)
    for values in itertools.product(range(2), range(3), range(4)):
        axes = dict(zip((r.id for r in output.ranges), values))
        assert tuple(eval_int(item, axes) for item in mapped) == (0, values[1], 0)


@pytest.mark.parametrize(
    "source_shape, output_shape",
    [((2, 3), (3, 2)), ((2, 2, 3), (4, 3)), ((6,), (2, 3))],
)
def test_reshape_matches_independent_row_major_mapping(
    source_shape, output_shape
) -> None:
    factory = ExprFactory()
    output = contiguous_coordinates(output_shape, factory)
    mapped = reshape_coordinates(
        output.coordinates, source_shape, output_shape, factory
    )
    assert not any(
        item.op is ExprOp.DIV
        and item.inputs[1].op is ExprOp.CONST
        and item.inputs[1].arg == 1
        for coordinate in mapped
        for item in walk_expr(coordinate)
    )
    for values in itertools.product(*(range(extent) for extent in output_shape)):
        axes = dict(zip((r.id for r in output.ranges), values))
        flat = 0
        for value, extent in zip(values, output_shape):
            flat = flat * extent + value
        expected = []
        for axis, extent in enumerate(source_shape):
            stride = int(np.prod(source_shape[axis + 1 :], dtype=np.int64))
            expected.append((flat // stride) % extent)
        assert tuple(eval_int(item, axes) for item in mapped) == tuple(expected)


def test_permute_and_negative_slice_maps() -> None:
    factory = ExprFactory()
    output = contiguous_coordinates((4, 2, 3), factory)
    mapped = permute_coordinates(output.coordinates, (2, 0, 1), (2, 3, 4))
    for values in itertools.product(range(4), range(2), range(3)):
        axes = dict(zip((r.id for r in output.ranges), values))
        assert tuple(eval_int(item, axes) for item in mapped) == (
            values[1],
            values[2],
            values[0],
        )

    sliced_output = contiguous_coordinates((3, 2), factory)
    mapped_slice = slice_coordinates(
        sliced_output.coordinates, (5, 4), (slice(None, None, -2), slice(1, 4)), factory
    )
    for values in itertools.product(range(3), range(2)):
        axes = dict(zip((r.id for r in sliced_output.ranges), values))
        assert tuple(eval_int(item, axes) for item in mapped_slice) == (
            4 - 2 * values[0],
            1 + values[1],
        )
    assert normalize_slices((5,), (slice(None, None, -2),)) == (slice(4, -1, -2),)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_concat_branches_cover_disjoint_intervals_on_every_axis(axis) -> None:
    factory = ExprFactory()
    shapes = (
        ((2, 3, 2), (2, 1, 2))
        if axis == 1
        else ((2, 3, 2), (1, 3, 2))
        if axis == 0
        else ((2, 3, 2), (2, 3, 1))
    )
    output_shape = list(shapes[0])
    output_shape[axis] = sum(shape[axis] for shape in shapes)
    output = contiguous_coordinates(output_shape, factory)
    mapping = concat_coordinates(output.coordinates, shapes, axis, factory)
    for values in itertools.product(*(range(extent) for extent in output_shape)):
        axes = dict(zip((r.id for r in output.ranges), values))
        selected = [
            branch for branch in mapping.branches if eval_int(branch.predicate, axes)
        ]
        assert len(selected) == 1
        branch = selected[0]
        expected = list(values)
        expected[axis] -= branch.start
        assert tuple(eval_int(item, axes) for item in branch.coordinates) == tuple(
            expected
        )


def test_gather_same_rank_and_rank_changing_conventions() -> None:
    factory = ExprFactory()
    same = contiguous_coordinates((2, 3, 4), factory)
    dynamic = factory.add(
        same.coordinates[1], factory.constant(1, np.int64), dtype=np.int64
    )
    mapping = gather_coordinates(
        same.coordinates, (1, 3, 4), (2, 3, 4), 1, dynamic, factory
    )
    assert mapping.convention == "same-rank"
    for values in itertools.product(range(2), range(3), range(4)):
        axes = dict(zip((r.id for r in same.ranges), values))
        assert tuple(eval_int(item, axes) for item in mapping.data_coordinates) == (
            0,
            values[1] + 1,
            values[2],
        )
    assert mapping.bounds_check.index is dynamic and mapping.bounds_check.extent == 3

    source_axis = contiguous_coordinates((2, 3), factory)
    selected_axis = gather_coordinates(
        source_axis.coordinates,
        (2, 5),
        (2, 3),
        1,
        source_axis.coordinates[1],
        factory,
    )
    assert selected_axis.output_shape == (2, 3)
    assert selected_axis.data_coordinates == (
        source_axis.coordinates[0],
        source_axis.coordinates[1],
    )
    assert selected_axis.bounds_check.extent == 5

    changing = contiguous_coordinates((2, 5, 3, 4), factory)
    changing_map = gather_coordinates(
        changing.coordinates, (2, 7, 4), (3, 4), 1, dynamic, factory
    )
    assert changing_map.output_shape == (2, 3, 4, 4)
    assert changing_map.index_coordinates == changing.coordinates[1:3]
    assert tuple(
        eval_int(item, {r.id: 0 for r in changing.ranges})
        for item in changing_map.data_coordinates
    ) == (0, 1, 0)


def test_reduction_keepdims_and_ordered_axes() -> None:
    factory = ExprFactory()
    output = contiguous_coordinates((1, 3, 1), factory)
    mapping = reduction_source_coordinates(
        output.coordinates, (2, 3, 4), (2, 0), True, factory
    )
    assert tuple(item.extent for item in mapping.ranges) == (4, 2)
    axes = {r.id: 0 for r in output.ranges}
    axes[output.ranges[0].id] = 2
    axes.update({mapping.ranges[0].id: 3, mapping.ranges[1].id: 1})
    assert tuple(eval_int(item, axes) for item in mapping.source_coordinates) == (
        1,
        2,
        3,
    )

    reduced = contiguous_coordinates((3,), factory)
    mapping_without = reduction_source_coordinates(
        reduced.coordinates, (2, 3, 4), (0, 2), False, factory
    )
    axes = {
        reduced.ranges[0].id: 2,
        mapping_without.ranges[0].id: 1,
        mapping_without.ranges[1].id: 3,
    }
    assert tuple(
        eval_int(item, axes) for item in mapping_without.source_coordinates
    ) == (1, 2, 3)
    flattened = flatten_reduction_index(
        (
            factory.axis(mapping_without.ranges[0]),
            factory.axis(mapping_without.ranges[1]),
        ),
        (2, 4),
        factory,
    )
    assert (
        eval_int(
            flattened,
            {mapping_without.ranges[0].id: 1, mapping_without.ranges[1].id: 3},
        )
        == 7
    )


def test_indexing_validation_errors_are_specific() -> None:
    factory = ExprFactory()
    output = contiguous_coordinates((2, 3), factory)
    with pytest.raises(ValueError, match="permutation"):
        permute_coordinates(output.coordinates, (0, 0))
    with pytest.raises(ValueError, match="not broadcastable"):
        expand_coordinates(output.coordinates, (4,), (2, 3), factory)
    with pytest.raises(ValueError, match="duplicate"):
        reduction_source_coordinates(
            output.coordinates, (2, 3), (1, -1), False, factory
        )
    with pytest.raises(ValueError, match="integer dtype"):
        gather_coordinates(
            output.coordinates, (2, 3), (2, 3), 1, factory.constant(1.0), factory
        )
