import numpy as np
import pytest

from core import Tensor
from schedule import (
    BufferLifetime,
    BufferPlacement,
    MemoryArena,
    MemoryConstraints,
    MemoryPlan,
    plan_memory,
    render_memory_plan,
    validate_memory_plan,
)
from schedule.fusion import ExprFactory, Range, RangeKernel, RangeKind, Store
from schedule.ir import Materialization, MaterializationReason, Schedule, SymbolicBuffer


def _chain(*, device: str = "cpu") -> Schedule:
    source = Tensor.input(
        "memory_source",
        (4,),
        dtype="float32",
        device="gpu" if device == "gpu" else "cpu",
    ).node
    middle = (Tensor._wrap(source) + 1).node
    output = (Tensor._wrap(middle) * 2).node
    factory = ExprFactory()
    axis = Range(0, 4, RangeKind.LOOP)
    index = factory.axis(axis)
    first = RangeKernel(
        (axis,),
        (source,),
        (middle,),
        (
            Store(
                middle,
                (index,),
                factory.add(
                    factory.load(source, (index,)),
                    factory.constant(1.0, np.float32),
                ),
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
                factory.mul(
                    factory.load(middle, (index,)),
                    factory.constant(2.0, np.float32),
                ),
            ),
        ),
    )
    return Schedule(
        (first, second),
        ((), (0,)),
        (
            SymbolicBuffer(source, read_only=True),
            SymbolicBuffer(middle, owner=0),
            SymbolicBuffer(output, owner=1),
        ),
        (Materialization(output, MaterializationReason.REQUESTED_OUTPUT),),
    )


def _owned_view_node(
    name: str,
    source_shape: tuple[int, ...],
    output_shape: tuple[int, ...],
    dtype: object,
):
    source = Tensor.input(name, source_shape, dtype=dtype).node
    return Tensor._wrap(source).reshape(output_shape).node


def _mixed_dtype_schedule() -> Schedule:
    values = (
        _owned_view_node("mixed_bool", (1, 25), (25,), np.bool_),
        _owned_view_node("mixed_int8", (1, 17), (17,), np.int8),
        _owned_view_node("mixed_float32", (1, 2), (2,), np.float32),
        _owned_view_node("mixed_int64", (1, 1), (1,), np.int64),
    )
    return Schedule(
        (RangeKernel((), (), values, ()),),
        ((),),
        tuple(SymbolicBuffer(value, owner=0) for value in values),
        (),
    )


def test_external_only_schedule_splits_inputs_and_constants() -> None:
    source = Tensor.input("only_input", (2,), dtype="float32").node
    constant = Tensor.constant(np.ones((3,), dtype=np.float32)).node
    schedule = Schedule(
        (),
        (),
        (SymbolicBuffer(source, read_only=True), SymbolicBuffer(constant, read_only=True)),
        (),
    )

    plan = plan_memory(schedule)
    assert plan.buffer_count == 2
    assert plan.external_input_buffer_ids == (0,)
    assert plan.external_constant_buffer_ids == (1,)
    assert plan.lifetimes == ()
    assert plan.placements == ()
    assert plan.arena == MemoryArena("cpu", 1, 0)


def test_lifetimes_are_inclusive_and_requested_outputs_extend_to_plan_end() -> None:
    plan = plan_memory(_chain(), constraints=MemoryConstraints(16))
    assert [(item.buffer_id, item.first_use, item.last_use) for item in plan.lifetimes] == [
        (1, 0, 1),
        (2, 1, 2),
    ]
    assert plan.requested_output_buffer_ids == (2,)
    assert plan.peak_live_bytes == 32
    assert plan.logical_bytes == 32
    assert all(item.offset % 16 == 0 for item in plan.placements)
    validate_memory_plan(plan)


def test_scalar_and_zero_extent_sizes_use_python_integer_rules() -> None:
    scalar = BufferLifetime(0, 0, 0, 0, (), np.dtype("float32"), "cpu", 1, 4)
    zero = BufferLifetime(1, 0, 0, 0, (2, 0, 4), np.dtype("float64"), "cpu", 1, 0)
    assert scalar.size_bytes == 4
    assert zero.size_bytes == 0
    with pytest.raises(ValueError, match="size_bytes"):
        BufferLifetime(2, 0, 0, 0, (2,), np.dtype("float32"), "cpu", 1, 4)


def test_alignment_and_bool_integer_validation_are_strict() -> None:
    with pytest.raises(ValueError, match="power-of-two"):
        MemoryConstraints(3)
    with pytest.raises(TypeError, match="integer"):
        MemoryConstraints(True)
    with pytest.raises(TypeError, match="integer"):
        BufferPlacement(True, 0, 0)
    with pytest.raises(ValueError, match="non-negative"):
        BufferLifetime(0, 0, 0, 0, (1,), np.dtype(np.float32), "cpu", 1, -1)


def test_equal_end_and_birth_intervals_cannot_share_but_dead_values_can() -> None:
    first = BufferLifetime(0, 0, 0, 1, (4,), np.dtype(np.float32), "cpu", 1, 16)
    second = BufferLifetime(1, 1, 1, 1, (4,), np.dtype(np.float32), "cpu", 1, 16)
    shared = BufferLifetime(2, 2, 2, 2, (4,), np.dtype(np.float32), "cpu", 1, 16)
    plan = MemoryPlan(
        3,
        3,
        "cpu",
        (),
        (),
        (),
        (first, second, shared),
        (BufferPlacement(0, 0, 16), BufferPlacement(1, 16, 16), BufferPlacement(2, 0, 16)),
        MemoryArena("cpu", 4, 32),
        48,
        32,
    )
    assert plan.placements[-1].offset == 0


def test_rendering_is_canonical_and_repeated_planning_is_deterministic() -> None:
    first = render_memory_plan(plan_memory(_chain()))
    second = plan_memory(_chain()).render()
    assert first == second
    assert "device=cpu" in first
    assert "dtype=float32" in first
    assert "external_inputs=[0]" in first
    assert "requested=[2]" in first


def test_empty_schedule_and_mixed_devices_are_rejected() -> None:
    with pytest.raises(ValueError, match="common device"):
        plan_memory(Schedule((), (), (), ()))
    with pytest.raises(ValueError, match="device"):
        schedule = _chain()
        gpu_constant = Tensor.constant(np.ones((2,), dtype=np.float32), device="gpu").node
        mixed = Schedule(
            schedule.kernels,
            schedule.dependencies,
            (*schedule.buffers, SymbolicBuffer(gpu_constant, read_only=True)),
            schedule.boundaries,
        )
        plan_memory(mixed, constraints=MemoryConstraints(1))


class _Policy:
    def constraints_for(self, spec):
        return MemoryConstraints(8 if spec.shape == (4,) else 1)


def test_policy_alignments_are_applied_only_to_owned_values() -> None:
    plan = plan_memory(_chain(), constraints=_Policy())
    assert plan.arena.alignment == 8
    assert all(item.alignment == 8 for item in plan.lifetimes)


def test_requested_output_ids_follow_boundary_order() -> None:
    source = Tensor.input("boundary_source", (1,), dtype="float32").node
    left = (Tensor._wrap(source) + 1).node
    right = (Tensor._wrap(source) + 2).node
    schedule = Schedule(
        (RangeKernel((), (), (left, right), ()),),
        ((),),
        (SymbolicBuffer(left, owner=0), SymbolicBuffer(right, owner=0)),
        (
            Materialization(right, MaterializationReason.REQUESTED_OUTPUT),
            Materialization(left, MaterializationReason.REQUESTED_OUTPUT),
        ),
    )
    plan = plan_memory(schedule)
    assert plan.requested_output_buffer_ids == (1, 0)
    assert all(item.last_use == 1 for item in plan.lifetimes)


def test_zero_size_owned_values_have_explicit_zero_placement_and_arena() -> None:
    value = BufferLifetime(0, 0, 0, 0, (0, 4), np.dtype("float32"), "cpu", 16, 0)
    plan = MemoryPlan(
        1,
        1,
        "cpu",
        (),
        (),
        (),
        (value,),
        (BufferPlacement(0, 0, 0),),
        MemoryArena("cpu", 16, 0),
        0,
        0,
    )
    assert plan.placements == (BufferPlacement(0, 0, 0),)
    assert plan.arena.size_bytes == 0


def test_alignment_one_uses_dtype_lcm_and_pads_mixed_odd_sizes() -> None:
    plan = plan_memory(_mixed_dtype_schedule(), constraints=MemoryConstraints(1))
    lifetimes = {item.buffer_id: item for item in plan.lifetimes}
    placements = {item.buffer_id: item for item in plan.placements}

    assert [(buffer_id, placements[buffer_id].offset) for buffer_id in range(4)] == [
        (0, 0),
        (1, 25),
        (2, 44),
        (3, 56),
    ]
    assert lifetimes[0].alignment == 1
    assert lifetimes[1].alignment == 1
    assert lifetimes[2].alignment == 4
    assert lifetimes[3].alignment == 8
    assert all(
        placement.offset % lifetime.dtype.itemsize == 0
        for buffer_id, placement in placements.items()
        if (lifetime := lifetimes[buffer_id]).size_bytes
    )
    assert plan.arena.alignment == 8
    assert plan.arena.size_bytes == 64
    assert plan.logical_bytes == 58


def test_alignment_padding_skips_a_too_small_reusable_gap() -> None:
    large_first = _owned_node("aligned_gap_first", (25,))
    large_second = _owned_node("aligned_gap_second", (25,))
    zero = _owned_node("aligned_gap_zero", (0,))
    target = _owned_node("aligned_gap_target", (8,))
    schedule = Schedule(
        (
            RangeKernel((), (), (large_first, large_second), ()),
            RangeKernel((), (), (zero,), ()),
            RangeKernel((), (large_first, large_second), (target,), ()),
        ),
        ((), (0,), (0,)),
        (
            SymbolicBuffer(large_first, owner=0),
            SymbolicBuffer(large_second, owner=0),
            SymbolicBuffer(zero, owner=1),
            SymbolicBuffer(target, owner=2),
        ),
        (),
    )

    class GapPolicy:
        def constraints_for(self, spec):
            return MemoryConstraints(128 if spec.shape == (25,) else 1)

    plan = plan_memory(schedule, constraints=GapPolicy())
    assert [(item.buffer_id, item.offset) for item in plan.placements] == [
        (0, 0),
        (1, 128),
        (2, 0),
        (3, 228),
    ]
    assert plan.arena.alignment == 128
    assert plan.arena.size_bytes == 384


def test_effective_alignment_uses_lcm_and_configured_alignment_is_power_two() -> None:
    lifetime = BufferLifetime(
        0, 0, 0, 0, (1,), np.dtype(np.int64), "cpu", 4, 8
    )
    assert lifetime.alignment == 8
    with pytest.raises(ValueError, match="power-of-two"):
        MemoryConstraints(3)


def test_memory_validation_rejects_forged_dtype_misaligned_placement() -> None:
    lifetime = BufferLifetime(0, 0, 0, 0, (1,), np.dtype(np.float32), "cpu", 1, 4)
    with pytest.raises(ValueError, match="maximum lifetime alignment|aligned"):
        MemoryPlan(
            1,
            1,
            "cpu",
            (),
            (),
            (),
            (lifetime,),
            (BufferPlacement(0, 2, 4),),
            MemoryArena("cpu", 4, 8),
            4,
            4,
        )


def test_zero_output_and_kernel_device_mismatches_are_rejected() -> None:
    source = Tensor.input("no_output_source", (1,), dtype="float32").node
    empty = Schedule(
        (RangeKernel((), (source,), (), ()),),
        ((),),
        (SymbolicBuffer(source, read_only=True),),
        (),
    )
    with pytest.raises(ValueError, match="zero outputs"):
        plan_memory(empty)

    cpu_source = Tensor.input("cpu_source", (1,), dtype="float32").node
    gpu_source = Tensor.input("gpu_source", (1,), dtype="float32", device="gpu").node
    output = (Tensor._wrap(cpu_source) + 1).node
    input_mismatch = Schedule(
        (RangeKernel((), (gpu_source,), (output,), ()),),
        ((),),
        (SymbolicBuffer(output, owner=0),),
        (),
    )
    with pytest.raises(ValueError, match="input device"):
        plan_memory(input_mismatch)

    gpu_output = (Tensor._wrap(gpu_source) + 1).node
    output_mismatch = Schedule(
        (RangeKernel((), (), (output, gpu_output), ()),),
        ((),),
        (SymbolicBuffer(output, owner=0), SymbolicBuffer(gpu_output, owner=0)),
        (),
    )
    with pytest.raises(ValueError, match="outputs span"):
        plan_memory(output_mismatch)


def _owned_node(name: str, shape: tuple[int, ...]):
    source = Tensor.input(f"{name}_source", shape, dtype="float32").node
    return (Tensor._wrap(source) + 1).node


def test_plan_memory_gives_unconsumed_owned_values_an_inclusive_single_event_lifetime() -> None:
    value = _owned_node("unconsumed", (4,))
    schedule = Schedule(
        (RangeKernel((), (), (value,), ()),),
        ((),),
        (SymbolicBuffer(value, owner=0),),
        (),
    )

    plan = plan_memory(schedule)
    assert [(item.buffer_id, item.first_use, item.last_use) for item in plan.lifetimes] == [
        (0, 0, 0)
    ]


def test_plan_memory_enforces_equal_end_birth_overlap_but_reuses_strictly_dead_ranges() -> None:
    first = _owned_node("inclusive_first", (4,))
    second = _owned_node("inclusive_second", (4,))
    third = _owned_node("strictly_dead_third", (4,))
    schedule = Schedule(
        (
            RangeKernel((), (), (first,), ()),
            RangeKernel((), (first,), (second,), ()),
            RangeKernel((), (), (third,), ()),
        ),
        ((), (0,), ()),
        (
            SymbolicBuffer(first, owner=0),
            SymbolicBuffer(second, owner=1),
            SymbolicBuffer(third, owner=2),
        ),
        (),
    )

    plan = plan_memory(schedule)
    placements = {item.buffer_id: item.offset for item in plan.placements}
    assert placements == {0: 0, 1: 16, 2: 0}
    assert [(item.first_use, item.last_use) for item in plan.lifetimes] == [
        (0, 1),
        (1, 1),
        (2, 2),
    ]


def test_plan_memory_requested_output_reuses_dead_storage_and_lives_through_end() -> None:
    intermediate = _owned_node("dead_intermediate", (4,))
    requested = _owned_node("requested_output", (4,))
    schedule = Schedule(
        (
            RangeKernel((), (), (intermediate,), ()),
            RangeKernel((), (), (requested,), ()),
        ),
        ((), ()),
        (
            SymbolicBuffer(intermediate, owner=0),
            SymbolicBuffer(requested, owner=1),
        ),
        (Materialization(requested, MaterializationReason.REQUESTED_OUTPUT),),
    )

    plan = plan_memory(schedule)
    assert plan.requested_output_buffer_ids == (1,)
    assert [(item.buffer_id, item.first_use, item.last_use) for item in plan.lifetimes] == [
        (0, 0, 0),
        (1, 1, 2),
    ]
    assert {item.buffer_id: item.offset for item in plan.placements} == {0: 0, 1: 0}


def test_plan_memory_uses_descending_ties_and_packs_a_differently_sized_gap() -> None:
    large_first = _owned_node("large_first", (25,))
    large_second = _owned_node("large_second", (25,))
    zero = _owned_node("zero", (0,))
    small = _owned_node("small_gap", (4,))
    schedule = Schedule(
        (
            RangeKernel((), (), (large_first, large_second), ()),
            RangeKernel((), (), (zero,), ()),
            RangeKernel((), (large_first, large_second), (small,), ()),
        ),
        ((), (0,), (0,)),
        (
            SymbolicBuffer(large_first, owner=0),
            SymbolicBuffer(large_second, owner=0),
            SymbolicBuffer(zero, owner=1),
            SymbolicBuffer(small, owner=2),
        ),
        (),
    )

    class GapPolicy:
        def constraints_for(self, spec):
            return MemoryConstraints(128 if spec.shape == (25,) else 1)

    plan = plan_memory(schedule, constraints=GapPolicy())
    assert [(item.buffer_id, item.size_bytes, item.first_use, item.last_use) for item in plan.lifetimes] == [
        (0, 100, 0, 2),
        (1, 100, 0, 2),
        (2, 0, 1, 1),
        (3, 16, 2, 2),
    ]
    assert [(item.buffer_id, item.offset, item.size_bytes) for item in plan.placements] == [
        (0, 0, 100),
        (1, 128, 100),
        (2, 0, 0),
        (3, 100, 16),
    ]
    assert plan.arena.alignment == 128
    assert plan.arena.size_bytes == 256
