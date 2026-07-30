import numpy as np
import pytest

from core import Tensor
from backends import Backend, FusionCapabilities
from schedule import (
    BackendCapabilities,
    KernelLimits,
    MaterializationReason,
    Schedule,
    create_schedule,
)
from schedule.scheduler import clear_schedule_cache, schedule_cache_info


def test_create_schedule_builds_valid_dependency_chain_and_external_buffers() -> None:
    source = Tensor.input("source", (2, 3), dtype="float32")
    shared = source + 1
    left = shared.sum(1)
    right = shared.max(0)
    schedule = create_schedule((left, right))
    schedule.validate()
    assert isinstance(schedule, Schedule)
    assert len(schedule.kernels) == 3
    assert schedule.dependencies[-1] or schedule.dependencies[1]
    assert any(
        buffer.node is source.node and buffer.read_only for buffer in schedule.buffers
    )
    assert all(boundary.reason is not None for boundary in schedule.boundaries)


def test_source_only_requested_output_is_external_without_a_kernel() -> None:
    source = Tensor.input("source", (4,), dtype="float32")
    schedule = create_schedule(source)
    assert schedule.kernels == ()
    assert schedule.boundaries == ()
    assert len(schedule.buffers) == 1
    assert schedule.buffers[0].node is source.node
    schedule.validate()


def test_requested_source_classification_is_explicit_and_fused_sources_stay_inline() -> (
    None
):
    ndarray = Tensor.tensor(np.array([1, 2], dtype=np.int32))
    scalar = Tensor.scalar(3, dtype="int32")
    fill = Tensor.full((2, 3), 4, dtype="int32")
    arange = Tensor.arange(0, 3, dtype="int32")

    array_schedule = create_schedule(ndarray)
    assert array_schedule.kernels == ()
    assert array_schedule.buffers[0].read_only

    for value in (scalar, fill, arange):
        schedule = create_schedule(value)
        schedule.validate()
        assert len(schedule.kernels) == 1
        assert schedule.kernels[0].inputs == ()
        assert schedule.boundaries[0].reason is MaterializationReason.REQUESTED_OUTPUT
        assert schedule.kernels[0].outputs[0] is schedule.buffers[-1].node

    source = Tensor.input("source", (3,), dtype="int32")
    fused = create_schedule(source + scalar + fill + arange)
    fused.validate()
    assert [buffer.node.op.name for buffer in fused.buffers] == ["INPUT", "ADD"]
    assert all(buffer.node.op.name != "CONST" for buffer in fused.buffers[:-1])


def test_backend_capabilities_are_aggregated_and_constructor_compatible() -> None:
    backend = Backend("cpu", "cpu")
    assert backend.capabilities.fusion == FusionCapabilities()
    configured = Backend(
        "cpu",
        "cpu",
        BackendCapabilities(fusion=FusionCapabilities(dynamic_indexing=False)),
    )
    assert not configured.capabilities.fusion.dynamic_indexing


def test_compatible_multi_output_shares_one_kernel() -> None:
    source = Tensor.input("source", (4,), dtype="float32")
    schedule = create_schedule((source + 1, source * 2))
    assert len(schedule.kernels) == 1
    assert len(schedule.kernels[0].outputs) == 2
    assert schedule.boundaries[0].reason is MaterializationReason.REQUESTED_OUTPUT


def test_backend_capability_and_limit_boundaries_are_deterministic() -> None:
    data = Tensor.input("data", (2, 5, 4), dtype="float32")
    indices = Tensor.input("indices", (2, 4), dtype="int64")
    gather = data.gather(1, indices) + 1
    schedule = create_schedule(
        gather,
        capabilities=BackendCapabilities(
            fusion=FusionCapabilities(dynamic_indexing=False)
        ),
    )
    assert any(
        boundary.reason is MaterializationReason.BACKEND_CAPABILITY
        for boundary in schedule.boundaries
    )

    inputs = [Tensor.input(str(index), (2,), dtype="float32") for index in range(4)]
    expression = (inputs[0] + inputs[1]) + (inputs[2] + inputs[3])
    limited = create_schedule(expression, limits=KernelLimits(max_inputs=2))
    assert any(
        boundary.reason is MaterializationReason.KERNEL_INPUT_LIMIT
        for boundary in limited.boundaries
    )
    assert limited.render() == limited.render()


def test_cache_hits_for_same_identity_but_not_unrelated_graphs() -> None:
    clear_schedule_cache()
    source = Tensor.input("source", (4,), dtype="float32")
    output = source + 1
    first = create_schedule(output)
    second = create_schedule(output)
    assert first is second
    assert schedule_cache_info()["hits"] == 1

    configured = create_schedule(
        output,
        capabilities=BackendCapabilities(
            fusion=FusionCapabilities(predicated_loads=False)
        ),
    )
    assert configured is not first

    unrelated = create_schedule(Tensor.input("source", (4,), dtype="float32") + 1)
    assert unrelated is not first
    assert unrelated.kernels[0].inputs[0] is not first.kernels[0].inputs[0]


def test_create_schedule_rejects_empty_and_invalid_outputs() -> None:
    with pytest.raises(ValueError, match="at least one output"):
        create_schedule(())
    with pytest.raises(TypeError, match="Tensor"):
        create_schedule((object(),))
