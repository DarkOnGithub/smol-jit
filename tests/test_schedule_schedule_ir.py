from typing import Any

import numpy as np
import pytest

from core import Tensor
from schedule.fusion import ExprFactory, Range, RangeKernel, RangeKind, Store
from schedule.ir import (
    Materialization,
    MaterializationReason,
    Schedule,
    SymbolicBuffer,
    render_schedule,
)


def _chain() -> tuple[Schedule, Any, Any, Any]:
    source = Tensor.input("source", (4,), dtype="int32").node
    middle = (Tensor._wrap(source) + 1).node
    output = (Tensor._wrap(middle) * 2).node
    factory = ExprFactory()
    axis = Range(0, 4, RangeKind.LOOP)
    index = factory.axis(axis)
    source_load = factory.load(source, (index,), dtype=np.int32)
    middle_load = factory.load(middle, (index,), dtype=np.int32)
    first = RangeKernel(
        (axis,),
        (source,),
        (middle,),
        (
            Store(
                middle,
                (index,),
                factory.add(source_load, factory.constant(1, np.int32)),
            ),
        ),
    )
    second = RangeKernel(
        (axis,),
        (middle,),
        (output,),
        (
            Store(
                output,
                (index,),
                factory.mul(middle_load, factory.constant(2, np.int32)),
            ),
        ),
    )
    schedule = Schedule(
        (first, second),
        ((), (0,)),
        (
            SymbolicBuffer(source, read_only=True),
            SymbolicBuffer(middle, owner=0),
            SymbolicBuffer(output, owner=1),
        ),
        (Materialization(output, MaterializationReason.REQUESTED_OUTPUT),),
    )
    return schedule, source, middle, output


def test_two_kernel_schedule_validates_and_renders_deterministically() -> None:
    schedule, _, _, _ = _chain()
    schedule.validate()
    assert render_schedule(schedule) == render_schedule(schedule)
    assert "kernel1 dependencies=[0]" in render_schedule(schedule)
    assert "reason=REQUESTED_OUTPUT" in render_schedule(schedule)


def test_external_input_buffer_is_read_only_and_unowned() -> None:
    schedule, source, _, _ = _chain()
    assert next(
        buffer for buffer in schedule.buffers if buffer.node is source
    ).read_only

    malformed = Schedule(
        schedule.kernels,
        schedule.dependencies,
        (SymbolicBuffer(source, owner=0), *schedule.buffers[1:]),
        schedule.boundaries,
    )
    with pytest.raises(ValueError, match="source TensorNode"):
        malformed.validate()


def test_schedule_rejects_dependency_shape_and_order_errors() -> None:
    schedule, _, _, _ = _chain()
    with pytest.raises(ValueError, match="dependency count"):
        Schedule(
            schedule.kernels, ((),), schedule.buffers, schedule.boundaries
        ).validate()
    with pytest.raises(ValueError, match="duplicate dependency"):
        Schedule(
            schedule.kernels, ((), (0, 0)), schedule.buffers, schedule.boundaries
        ).validate()
    with pytest.raises(ValueError, match="earlier kernel"):
        Schedule(
            schedule.kernels, ((1,), ()), schedule.buffers, schedule.boundaries
        ).validate()


def test_schedule_rejects_missing_materialized_load_dependency() -> None:
    schedule, _, _, _ = _chain()
    malformed = Schedule(
        schedule.kernels,
        ((), ()),
        schedule.buffers,
        schedule.boundaries,
    )
    with pytest.raises(ValueError, match="without dependency"):
        malformed.validate()


def test_store_flat_offset_cannot_hide_loads_from_dependency_validation() -> None:
    schedule, _, middle, output = _chain()
    second = schedule.kernels[1]
    store = second.stores[0]
    factory = ExprFactory()
    middle_offset = factory.cast(
        factory.load(middle, store.indices, dtype=np.int32), np.int64
    )
    hidden_load = Store(
        output,
        store.indices,
        factory.constant(1, np.int32),
        middle_offset,
    )
    malformed = RangeKernel(
        second.loop_ranges,
        second.inputs,
        second.outputs,
        (hidden_load,),
    )
    with pytest.raises(ValueError, match="canonical row-major"):
        malformed.validate()


def test_materialization_details_are_immutable_and_sorted_in_rendering() -> None:
    schedule, _, _, output = _chain()
    boundary = Materialization(
        output,
        MaterializationReason.FUTURE_SIDE_EFFECT,
        details={"z": 2, "a": "dynamic indexing"},
    )
    rendered = render_schedule(
        Schedule(schedule.kernels, schedule.dependencies, schedule.buffers, (boundary,))
    )
    assert rendered.index("a='dynamic indexing'") < rendered.index("z=2")
    with pytest.raises(TypeError):
        boundary.details["new"] = "value"  # type: ignore[index]
