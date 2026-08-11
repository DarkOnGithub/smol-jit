"""Pure symbolic coordinate transforms used by fusion lowering.

The functions in this module only construct :class:`~.ir.Expr` values.  They
do not inspect or rewrite the semantic graph, and in particular they never
evaluate a dynamic index.  Shapes are concrete (as they are in the current
tensor API), while coordinates may be arbitrary expression DAGs.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import prod
from typing import Any

import numpy as np

from core.tensor.dtypes import normalize_dtype
from core.tensor.shape import (
    broadcast_shapes,
    normalize_axes,
    normalize_axis,
    normalize_shape,
    reduction_shape,
)

from .ir import (
    BoundsCheck,
    Expr,
    ExprFactory,
    ExprOp,
    Range,
    RangeKind,
    default_factory,
)

Shape = tuple[int, ...]


def _factory(value: ExprFactory | None) -> ExprFactory:
    return default_factory if value is None else value


def _coordinates(value: Iterable[Expr], rank: int, name: str) -> tuple[Expr, ...]:
    result = tuple(value)
    if len(result) != rank:
        raise ValueError(f"{name} has rank {len(result)}; expected rank {rank}")
    return result


def _max_axis_id(coordinates: Iterable[Expr]) -> int:
    """Find axis IDs already present so nested domains cannot collide by default."""

    maximum = -1
    seen: set[int] = set()

    def visit(expression: Expr) -> None:
        nonlocal maximum
        if id(expression) in seen:
            return
        seen.add(id(expression))
        if expression.op is ExprOp.AXIS and isinstance(expression.arg, Range):
            maximum = max(maximum, expression.arg.id)
        for child in expression.inputs:
            visit(child)

    for coordinate in coordinates:
        visit(coordinate)
    return maximum


def _const(factory: ExprFactory, value: int, dtype: np.dtype) -> Expr:
    return factory.constant(value, dtype=dtype)


def _add(factory: ExprFactory, left: Expr, right: int | Expr) -> Expr:
    right = _const(factory, right, left.dtype) if isinstance(right, int) else right
    return factory.add(left, right, dtype=left.dtype)


def _sub(factory: ExprFactory, left: Expr, right: int | Expr) -> Expr:
    right = _const(factory, right, left.dtype) if isinstance(right, int) else right
    return factory.sub(left, right, dtype=left.dtype)


def _mul(factory: ExprFactory, left: Expr, right: int | Expr) -> Expr:
    right = _const(factory, right, left.dtype) if isinstance(right, int) else right
    return factory.mul(left, right, dtype=left.dtype)


def _div(factory: ExprFactory, left: Expr, right: int) -> Expr:
    if right == 1:
        return left
    return factory.div(left, _const(factory, right, left.dtype), dtype=left.dtype)


def _mod(factory: ExprFactory, left: Expr, right: int) -> Expr:
    return factory.mod(left, _const(factory, right, left.dtype), dtype=left.dtype)


@dataclass(frozen=True, slots=True)
class CoordinateMap:
    """A contiguous output domain and its symbolic coordinates."""

    shape: Shape
    ranges: tuple[Range, ...]
    coordinates: tuple[Expr, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(self.shape))
        object.__setattr__(self, "ranges", tuple(self.ranges))
        object.__setattr__(self, "coordinates", tuple(self.coordinates))


def contiguous_coordinates(
    shape: Sequence[int],
    factory: ExprFactory | None = None,
    *,
    range_start: int = 0,
    dtype: Any = np.int64,
) -> CoordinateMap:
    """Create loop coordinates for a fresh contiguous output.

    Extent-one axes have no physical loop and map to a typed zero.  An extent
    of zero is deliberately *not* treated as extent one: it gets a zero-sized
    loop range, keeping empty outputs structurally representable.
    """

    shape = normalize_shape(shape)
    range_start = normalize_shape((range_start,))[0]
    dtype = normalize_dtype(dtype)
    maker = _factory(factory)
    ranges: list[Range] = []
    coordinates: list[Expr] = []
    for axis, extent in enumerate(shape):
        if extent == 1:
            coordinates.append(maker.constant(0, dtype=dtype))
        else:
            range_ = Range(int(range_start) + axis, extent, RangeKind.LOOP)
            ranges.append(range_)
            coordinates.append(maker.axis(range_, dtype))
    return CoordinateMap(shape, tuple(ranges), tuple(coordinates))


def broadcast_coordinates(
    output_coordinates: Iterable[Expr],
    input_shape: Sequence[int],
    output_shape: Sequence[int],
    factory: ExprFactory | None = None,
) -> tuple[Expr, ...]:
    """Map coordinates in a broadcasted output to one input tensor."""

    input_shape = normalize_shape(input_shape)
    output_shape = normalize_shape(output_shape)
    output_coordinates = _coordinates(
        output_coordinates, len(output_shape), "output_coordinates"
    )
    if broadcast_shapes(input_shape, output_shape) != output_shape:
        raise ValueError(
            f"input shape {input_shape} is not broadcastable to {output_shape}"
        )
    maker = _factory(factory)
    result: list[Expr] = []
    offset = len(output_shape) - len(input_shape)
    for input_axis, extent in enumerate(input_shape):
        output_axis = offset + input_axis
        result.append(
            maker.constant(0, dtype=output_coordinates[output_axis].dtype)
            if extent == 1
            else output_coordinates[output_axis]
        )
    return tuple(result)


def reshape_coordinates(
    output_coordinates: Iterable[Expr],
    source_shape: Sequence[int],
    output_shape: Sequence[int],
    factory: ExprFactory | None = None,
) -> tuple[Expr, ...]:
    """Flatten output coordinates row-major and unravel into ``source_shape``."""

    source_shape = normalize_shape(source_shape)
    output_shape = normalize_shape(output_shape)
    output_coordinates = _coordinates(
        output_coordinates, len(output_shape), "output_coordinates"
    )
    source_size = prod(source_shape)
    output_size = prod(output_shape)
    if source_size != output_size:
        raise ValueError(
            f"cannot reshape {source_shape} (size {source_size}) to {output_shape} (size {output_size})"
        )
    maker = _factory(factory)
    dtype = output_coordinates[0].dtype if output_coordinates else np.dtype(np.int64)
    source_core = tuple(extent for extent in source_shape if extent != 1)
    output_core = tuple(extent for extent in output_shape if extent != 1)
    if source_core == output_core:
        coordinates = iter(
            coordinate
            for coordinate, extent in zip(
                output_coordinates, output_shape, strict=True
            )
            if extent != 1
        )
        return tuple(
            maker.constant(0, dtype=dtype) if extent == 1 else next(coordinates)
            for extent in source_shape
        )
    flat = maker.constant(0, dtype=dtype)
    for coordinate, extent in zip(output_coordinates, output_shape):
        flat = _add(maker, _mul(maker, flat, extent), coordinate)

    # There are no valid coordinates in a zero-sized domain.  Still return a
    # total symbolic map rather than constructing division by zero expressions.
    if source_size == 0:
        return tuple(maker.constant(0, dtype=dtype) for _ in source_shape)
    result: list[Expr] = []
    for axis, extent in enumerate(source_shape):
        stride = prod(source_shape[axis + 1 :])
        result.append(
            _mod(maker, _div(maker, flat, stride), extent)
            if extent != 1
            else maker.constant(0, dtype=dtype)
        )
    return tuple(result)


def permute_coordinates(
    output_coordinates: Iterable[Expr],
    dims: Sequence[int],
    source_shape: Sequence[int] | None = None,
) -> tuple[Expr, ...]:
    """Map output axis ``i`` to source axis ``dims[i]``."""

    dims = tuple(dims)
    try:
        dims = tuple(normalize_axis(axis, len(dims)) for axis in dims)
    except (TypeError, IndexError) as error:
        raise ValueError(f"dims must contain integer axes, got {dims!r}") from error
    if sorted(dims) != list(range(len(dims))):
        raise ValueError(
            f"dims must be a permutation of range({len(dims)}), got {dims!r}"
        )
    if source_shape is not None and len(normalize_shape(source_shape)) != len(dims):
        raise ValueError("dims rank must match source rank")
    output_coordinates = _coordinates(
        output_coordinates, len(dims), "output_coordinates"
    )
    result: list[Expr | None] = [None] * len(dims)
    for output_axis, source_axis in enumerate(dims):
        result[source_axis] = output_coordinates[output_axis]
    return tuple(result_item for result_item in result if result_item is not None)


def expand_coordinates(
    output_coordinates: Iterable[Expr],
    source_shape: Sequence[int],
    output_shape: Sequence[int],
    factory: ExprFactory | None = None,
) -> tuple[Expr, ...]:
    """Map an expanded tensor coordinate to its right-aligned source."""

    return broadcast_coordinates(
        output_coordinates, source_shape, output_shape, factory
    )


def normalize_slices(
    source_shape: Sequence[int], slices: Sequence[slice]
) -> tuple[slice, ...]:
    """Normalize Python slices against concrete source extents."""

    source_shape = normalize_shape(source_shape)
    slices = tuple(slices)
    if len(slices) != len(source_shape):
        raise ValueError(
            f"slices has rank {len(slices)}; expected rank {len(source_shape)}"
        )
    normalized: list[slice] = []
    for axis, (extent, item) in enumerate(zip(source_shape, slices)):
        if not isinstance(item, slice):
            raise TypeError(f"slices[{axis}] must be a slice")
        start, stop, step = item.indices(extent)
        normalized.append(slice(start, stop, step))
    return tuple(normalized)


def slice_output_shape(normalized_slices: Sequence[slice]) -> Shape:
    """Return the extents of normalized slices."""

    result: list[int] = []
    for axis, item in enumerate(normalized_slices):
        if not isinstance(item, slice) or item.step in (None, 0):
            raise ValueError(f"normalized_slices[{axis}] must have a non-zero step")
        if item.start is None or item.stop is None:
            raise ValueError("slice_output_shape requires normalized slices")
        result.append(len(range(item.start, item.stop, item.step)))
    return tuple(result)


def slice_coordinates(
    output_coordinates: Iterable[Expr],
    source_shape: Sequence[int],
    slices: Sequence[slice],
    factory: ExprFactory | None = None,
) -> tuple[Expr, ...]:
    """Map output coordinates through normalized Python slices, including negative steps."""

    source_shape = normalize_shape(source_shape)
    normalized = normalize_slices(source_shape, slices)
    output_shape = slice_output_shape(normalized)
    output_coordinates = _coordinates(
        output_coordinates, len(output_shape), "output_coordinates"
    )
    maker = _factory(factory)
    return tuple(
        _add(maker, _mul(maker, output, item.step or 0), item.start or 0)
        for output, item in zip(output_coordinates, normalized)
    )


@dataclass(frozen=True, slots=True)
class ConcatBranch:
    input_index: int
    coordinates: tuple[Expr, ...]
    predicate: Expr
    start: int
    stop: int


@dataclass(frozen=True, slots=True)
class ConcatMap:
    output_shape: Shape
    branches: tuple[ConcatBranch, ...]


def concat_coordinates(
    output_coordinates: Iterable[Expr],
    input_shapes: Sequence[Sequence[int]],
    axis: int,
    factory: ExprFactory | None = None,
) -> ConcatMap:
    """Build mutually-exclusive guarded coordinate maps for every concat input."""

    shapes = tuple(normalize_shape(shape) for shape in input_shapes)
    if not shapes:
        raise ValueError("concat requires at least one input")
    rank = len(shapes[0])
    if any(len(shape) != rank for shape in shapes):
        raise ValueError("all concat inputs must have the same rank")
    axis = normalize_axis(axis, rank)
    for input_axis in range(rank):
        if input_axis != axis and any(
            shape[input_axis] != shapes[0][input_axis] for shape in shapes[1:]
        ):
            raise ValueError(
                f"concat input shapes disagree at non-concat axis {input_axis}"
            )
    output_shape = list(shapes[0])
    output_shape[axis] = sum(shape[axis] for shape in shapes)
    output_shape = tuple(output_shape)
    output_coordinates = _coordinates(output_coordinates, rank, "output_coordinates")
    maker = _factory(factory)
    out_axis = output_coordinates[axis]
    branches: list[ConcatBranch] = []
    prefix = 0
    for input_index, shape in enumerate(shapes):
        stop = prefix + shape[axis]
        lower = maker.ge(out_axis, _const(maker, prefix, out_axis.dtype))
        upper = maker.lt(out_axis, _const(maker, stop, out_axis.dtype))
        # MINIMUM on bool is the IR's AND operation; unlike a host-language
        # boolean it remains symbolic and is safe to use as a load predicate.
        predicate = maker.minimum(lower, upper, dtype=np.bool_)
        coordinates = list(output_coordinates)
        coordinates[axis] = _sub(maker, out_axis, prefix)
        branches.append(
            ConcatBranch(input_index, tuple(coordinates), predicate, prefix, stop)
        )
        prefix = stop
    return ConcatMap(output_shape, tuple(branches))


@dataclass(frozen=True, slots=True)
class GatherMap:
    output_shape: Shape
    index_coordinates: tuple[Expr, ...]
    data_coordinates: tuple[Expr, ...]
    bounds_check: BoundsCheck
    convention: str

    @property
    def bounds_checks(self) -> tuple[BoundsCheck, ...]:
        return (self.bounds_check,)


def gather_coordinates(
    output_coordinates: Iterable[Expr],
    source_shape: Sequence[int],
    index_shape: Sequence[int],
    axis: int,
    index_value: Expr,
    factory: ExprFactory | None = None,
) -> GatherMap:
    """Map both supported gather conventions and attach an axis bounds check."""

    source_shape = normalize_shape(source_shape)
    index_shape = normalize_shape(index_shape)
    rank = len(source_shape)
    axis = normalize_axis(axis, rank)
    if not isinstance(index_value, Expr):
        raise TypeError("gather index value must be an Expr")
    if index_value.dtype.kind not in "iu":
        raise ValueError(
            f"gather index value must have an integer dtype, got {index_value.dtype.name}"
        )
    maker = _factory(factory)
    if len(index_shape) == rank:
        output_shape = index_shape
        # The selected source axis is chosen by dynamic index values, so only
        # the remaining axes participate in broadcast compatibility.
        source_nonaxis = source_shape[:axis] + source_shape[axis + 1 :]
        output_nonaxis = output_shape[:axis] + output_shape[axis + 1 :]
        if broadcast_shapes(source_nonaxis, output_nonaxis) != output_nonaxis:
            raise ValueError(
                f"source shape {source_shape} cannot broadcast to gather output {output_shape} "
                f"outside axis {axis}"
            )
        output_coordinates = _coordinates(
            output_coordinates, rank, "output_coordinates"
        )
        index_coordinates = output_coordinates
        data_coordinates = tuple(
            index_value
            if dimension == axis
            else (
                maker.constant(0, dtype=output_coordinates[dimension].dtype)
                if extent == 1
                else output_coordinates[dimension]
            )
            for dimension, extent in enumerate(source_shape)
        )
        convention = "same-rank"
    else:
        output_shape = source_shape[:axis] + index_shape + source_shape[axis + 1 :]
        output_coordinates = _coordinates(
            output_coordinates, len(output_shape), "output_coordinates"
        )
        index_rank = len(index_shape)
        index_coordinates = output_coordinates[axis : axis + index_rank]
        data_coordinates = tuple(
            index_value
            if dimension == axis
            else (
                output_coordinates[dimension]
                if dimension < axis
                else output_coordinates[dimension + index_rank - 1]
            )
            for dimension in range(rank)
        )
        convention = "rank-changing"
    return GatherMap(
        output_shape,
        tuple(index_coordinates),
        tuple(data_coordinates),
        BoundsCheck(index_value, source_shape[axis]),
        convention,
    )


@dataclass(frozen=True, slots=True)
class ReductionMap:
    source_shape: Shape
    output_shape: Shape
    axes: tuple[int, ...]
    ranges: tuple[Range, ...]
    source_coordinates: tuple[Expr, ...]
    keepdims: bool


def reduction_source_coordinates(
    output_coordinates: Iterable[Expr],
    source_shape: Sequence[int],
    axes: int | Iterable[int],
    keepdims: bool,
    factory: ExprFactory | None = None,
    *,
    range_start: int | None = None,
) -> ReductionMap:
    """Insert ordered reduction ranges into source-axis coordinates."""

    source_shape = normalize_shape(source_shape)
    if not isinstance(keepdims, (bool, np.bool_)):
        raise ValueError("keepdims must be a boolean")  # noqa: TRY004
    axes = normalize_axes(
        axes if isinstance(axes, int) else tuple(axes), len(source_shape)
    )
    if not axes:
        raise ValueError("reduction axes must not be empty")
    reduced = set(axes)
    output_shape = reduction_shape(source_shape, axes, keepdims)
    output_coordinates = _coordinates(
        output_coordinates, len(output_shape), "output_coordinates"
    )
    if range_start is None:
        range_start = _max_axis_id(output_coordinates) + 1
    range_start = normalize_shape((range_start,))[0]
    maker = _factory(factory)
    dtype = output_coordinates[0].dtype if output_coordinates else np.dtype(np.int64)
    ranges = tuple(
        Range(int(range_start) + position, source_shape[axis], RangeKind.REDUCE)
        for position, axis in enumerate(axes)
    )
    reduction_coordinates = {
        axis: maker.axis(range_, dtype) for axis, range_ in zip(axes, ranges)
    }
    source_coordinates: list[Expr] = []
    output_axis = 0
    for source_axis in range(len(source_shape)):
        if source_axis in reduced:
            source_coordinates.append(reduction_coordinates[source_axis])
            if keepdims:
                # Consume the extent-one output coordinate.
                output_axis += 1
        else:
            source_coordinates.append(output_coordinates[output_axis])
            output_axis += 1
    return ReductionMap(
        source_shape,
        output_shape,
        axes,
        ranges,
        tuple(source_coordinates),
        bool(keepdims),
    )


def flatten_reduction_index(
    coordinates: Iterable[Expr],
    shape: Sequence[int],
    factory: ExprFactory | None = None,
) -> Expr:
    """Return a row-major flattened index for ordered reduction coordinates."""

    shape = normalize_shape(shape)
    coordinates = _coordinates(coordinates, len(shape), "reduction_coordinates")
    maker = _factory(factory)
    dtype = coordinates[0].dtype if coordinates else np.dtype(np.int64)
    result = maker.constant(0, dtype=dtype)
    for coordinate, extent in zip(coordinates, shape):
        result = _add(maker, _mul(maker, result, extent), coordinate)
    return result


__all__ = [
    "ConcatBranch",
    "ConcatMap",
    "CoordinateMap",
    "GatherMap",
    "ReductionMap",
    "broadcast_coordinates",
    "concat_coordinates",
    "contiguous_coordinates",
    "expand_coordinates",
    "flatten_reduction_index",
    "gather_coordinates",
    "normalize_slices",
    "permute_coordinates",
    "reduction_source_coordinates",
    "reshape_coordinates",
    "slice_coordinates",
    "slice_output_shape",
]
