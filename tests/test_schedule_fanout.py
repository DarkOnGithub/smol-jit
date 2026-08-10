from collections.abc import Mapping
from typing import cast

from backends import BackendCapabilities, FusionCapabilities
from core import Tensor
from schedule import (
    KernelLimits,
    MaterializationReason,
    create_schedule,
)
from schedule.scheduler import clear_schedule_cache, schedule_cache_info


def _source(shape: tuple[int, ...] = (2, 3)) -> Tensor:
    return Tensor.input("fanout_source", shape, dtype="float32")


def test_compatible_diamond_and_same_shape_outputs_share_one_kernel() -> None:
    source = _source((4,))
    producer = source + 1
    left = producer + 2
    right = producer * 3
    schedule = create_schedule((left, right))
    schedule.validate()

    assert len(schedule.kernels) == 1
    assert schedule.kernels[0].outputs == (left.node, right.node)
    assert not any(
        boundary.reason is MaterializationReason.INCOMPATIBLE_FANOUT
        for boundary in schedule.boundaries
    )


def test_same_shape_outputs_split_around_requested_different_shape_boundary() -> None:
    source = _source((4,))
    x = source + 1
    qkv = x.reshape(2, 2)
    out = qkv.reshape(4)

    schedule = create_schedule((x, qkv, out))
    schedule.validate()

    assert len(schedule.kernels) == 3
    assert all(
        not (x.node in kernel.outputs and out.node in kernel.outputs)
        for kernel in schedule.kernels
    )
    assert schedule.dependencies == ((), (0,), (1,))


def test_nonrequested_movement_intermediate_recomputes_across_shape_groups() -> None:
    source = _source((4,))
    x = source + 1
    intermediate = x.reshape(2, 2)
    out = intermediate.reshape(4)
    reduction = intermediate.sum(1)

    schedule = create_schedule((x, out, reduction))
    schedule.validate()

    assert len(schedule.kernels) == 2
    assert all(
        dependency < kernel_index
        for kernel_index, dependencies in enumerate(schedule.dependencies)
        for dependency in dependencies
    )
    assert schedule.kernels[0].outputs == (x.node, out.node)
    assert schedule.kernels[1].outputs == (reduction.node,)
    assert not any(
        boundary.node is intermediate.node
        for boundary in schedule.boundaries
    )
    assert not any(buffer.node is intermediate.node for buffer in schedule.buffers)


def test_concat_and_slice_fanout_recomputes_unrequested_movement_ancestry() -> None:
    history_source = _source((2, 3))
    current_source = Tensor.input("fanout_current", (2, 1), dtype="float32")
    concatenated = Tensor.concat((history_source, current_source), axis=1)
    history = concatenated._slice((slice(None), slice(0, 3)))
    proposal = concatenated._slice((slice(None), slice(3, 4)))
    reduced = (proposal + 1).sum(1)

    schedule = create_schedule((history, reduced))
    schedule.validate()

    assert len(schedule.kernels) == 2
    assert all(
        output in (history.node, reduced.node)
        for kernel in schedule.kernels
        for output in kernel.outputs
    )
    assert all(
        buffer.node not in (concatenated.node, proposal.node)
        for buffer in schedule.buffers
    )
    assert tuple(item.node for item in schedule.boundaries) == (
        history.node,
        reduced.node,
    )
    assert all(
        item.reason is not MaterializationReason.INCOMPATIBLE_FANOUT
        for item in schedule.boundaries
    )


def test_chained_reshape_permute_expand_recomputes_in_each_output_group() -> None:
    source = _source((2, 3))
    reshaped = source.reshape(3, 2)
    permuted = reshaped.permute(1, 0)
    expanded = permuted.expand(4, 2, 3)
    left = expanded._slice((slice(0, 2), slice(None), slice(None)))
    right = expanded.reshape(4, 6)

    schedule = create_schedule((left, right))
    schedule.validate()

    assert len(schedule.kernels) == 2
    assert all(
        kernel.outputs in ((left.node,), (right.node,)) for kernel in schedule.kernels
    )
    movement_nodes = (reshaped.node, permuted.node, expanded.node)
    assert all(
        node not in {buffer.node for buffer in schedule.buffers}
        for node in movement_nodes
    )
    assert all(
        node not in {boundary.node for boundary in schedule.boundaries}
        for node in movement_nodes
    )


def test_gather_remains_a_materialized_fanout_boundary() -> None:
    data = _source((2, 3))
    indices = Tensor.input("fanout_indices", (2, 3), dtype="int64")
    gathered = data.gather(1, indices)
    reshaped = gathered.reshape(3, 2)
    reduced = gathered.sum(1)

    schedule = create_schedule((reshaped, reduced))
    schedule.validate()

    boundary = next(
        item
        for item in schedule.boundaries
        if item.node is gathered.node
    )
    assert boundary.reason is MaterializationReason.INCOMPATIBLE_FANOUT
    assert any(
        gathered.node in kernel.outputs for kernel in schedule.kernels
    )


def test_direct_same_shape_requested_chain_stays_one_kernel() -> None:
    source = _source((4,))
    left = source + 1
    right = left + 2

    schedule = create_schedule((left, right))
    schedule.validate()

    assert len(schedule.kernels) == 1
    assert schedule.kernels[0].outputs == (left.node, right.node)


def test_same_shape_ancestor_outputs_keep_order_and_one_kernel() -> None:
    source = _source((4,))
    out = source + 1
    key = out + 2
    value = key + 3

    schedule = create_schedule((out, key, value))
    schedule.validate()

    assert len(schedule.kernels) == 1
    assert schedule.kernels[0].outputs == (out.node, key.node, value.node)
    assert tuple(item.node for item in schedule.boundaries) == (
        out.node,
        key.node,
        value.node,
    )


def test_refined_schedule_is_deterministic_and_cached() -> None:
    clear_schedule_cache()
    source = _source((4,))
    x = source + 1
    middle = x.reshape(2, 2)
    out = middle.reshape(4)

    first = create_schedule((x, middle, out))
    second = create_schedule((x, middle, out))

    assert first is second
    assert first.render() == second.render()
    assert schedule_cache_info()["hits"] == 1


def test_shared_reduction_epilogues_remain_one_multi_output_kernel() -> None:
    source = _source()
    reduction = source.sum(1)
    schedule = create_schedule((reduction + 1, reduction * 2))
    schedule.validate()

    assert len(schedule.kernels) == 1
    assert len(schedule.kernels[0].outputs) == 2
    text = schedule.render()
    assert text.count("reduce(sum") == 1


def test_incompatible_diamond_records_reason_consumer_and_details() -> None:
    source = _source()
    producer = source + 1
    row_sum = producer.sum(1)
    column_max = producer.max(0)
    schedule = create_schedule((row_sum, column_max))
    schedule.validate()

    assert len(schedule.kernels) == 3
    boundaries = [
        boundary
        for boundary in schedule.boundaries
        if boundary.reason is MaterializationReason.INCOMPATIBLE_FANOUT
    ]
    assert len(boundaries) == 1
    boundary = boundaries[0]
    assert boundary.node is producer.node
    assert boundary.consumer is not None
    assert isinstance(boundary.details, Mapping)
    assert boundary.details == {}


def test_different_loop_domains_and_incompatible_views_materialize_shared_producers() -> (
    None
):
    source = _source()
    different_domains = create_schedule((source.sum(1), source.sum(0)))
    different_domains.validate()
    assert len(different_domains.kernels) == 2
    assert different_domains.dependencies == ((), ())

    producer = _source((2, 3, 4)) + 1
    reshaped = producer.reshape(6, 4).sum(1)
    permuted = producer.permute(1, 0, 2).sum(1)
    incompatible_views = create_schedule((reshaped, permuted))
    incompatible_views.validate()
    assert len(incompatible_views.kernels) == 3
    assert any(
        boundary.reason is MaterializationReason.INCOMPATIBLE_FANOUT
        and boundary.consumer is not None
        and isinstance(boundary.details, Mapping)
        for boundary in incompatible_views.boundaries
    )


def test_dependency_order_and_rendering_are_stable() -> None:
    source = _source()
    producer = source + 1
    schedule = create_schedule((producer.sum(1), producer.max(0)))
    schedule.validate()

    assert schedule.dependencies == ((), (0,), (0,))
    assert all(
        dependency < kernel_index
        for kernel_index, dependencies in enumerate(schedule.dependencies)
        for dependency in dependencies
    )
    assert schedule.render() == schedule.render()


def test_source_only_and_mixed_requested_outputs_keep_sources_external() -> None:
    source = _source((4,))
    source_schedule = create_schedule(source)
    source_schedule.validate()
    assert source_schedule.kernels == ()
    assert source_schedule.boundaries == ()
    assert source_schedule.buffers[0].node is source.node
    assert source_schedule.buffers[0].read_only

    mixed = create_schedule((source, source + 1))
    mixed.validate()
    assert len(mixed.kernels) == 1
    assert any(
        buffer.node is source.node and buffer.read_only for buffer in mixed.buffers
    )
    assert all(boundary.node is not source.node for boundary in mixed.boundaries)


def test_capabilities_record_deterministic_boundaries_and_features() -> None:
    data = _source((2, 5, 4))
    indices = Tensor.input("dynamic_indices", (2, 4), dtype="int64")
    gather = data.gather(1, indices) + 1
    no_dynamic = create_schedule(
        gather,
        capabilities=BackendCapabilities(
            fusion=FusionCapabilities(dynamic_indexing=False)
        ),
    )
    no_dynamic.validate()
    dynamic_boundary = next(
        boundary
        for boundary in no_dynamic.boundaries
        if boundary.reason is MaterializationReason.BACKEND_CAPABILITY
    )
    assert dynamic_boundary.details == {"feature": "dynamic_indexing"}

    left = _source((2,))
    right = Tensor.input("concat_right", (2,), dtype="float32")
    no_predicates = create_schedule(
        Tensor.concat((left, right)) + 1,
        capabilities=BackendCapabilities(
            fusion=FusionCapabilities(predicated_loads=False)
        ),
    )
    no_predicates.validate()
    assert any(
        boundary.reason is MaterializationReason.BACKEND_CAPABILITY
        and boundary.details == {"feature": "predicated_loads"}
        for boundary in no_predicates.boundaries
    )

    no_compound = create_schedule(
        _source().softmax() + 1,
        capabilities=BackendCapabilities(
            fusion=FusionCapabilities(compound_reductions=False)
        ),
    )
    no_compound.validate()
    assert any(
        boundary.reason is MaterializationReason.BACKEND_CAPABILITY
        and boundary.details == {"feature": "compound_reductions"}
        for boundary in no_compound.boundaries
    )


def test_input_and_complexity_limits_materialize_with_evidence() -> None:
    inputs = [Tensor.input(str(index), (2,), dtype="float32") for index in range(4)]
    expression = (inputs[0] + inputs[1]) + (inputs[2] + inputs[3])
    input_limited = create_schedule(expression, limits=KernelLimits(max_inputs=2))
    input_limited.validate()
    input_boundaries = [
        boundary
        for boundary in input_limited.boundaries
        if boundary.reason is MaterializationReason.KERNEL_INPUT_LIMIT
    ]
    assert input_boundaries
    assert all(
        cast(int, boundary.details["limit"]) == 2
        and cast(int, boundary.details["observed"])
        > cast(int, boundary.details["limit"])
        for boundary in input_boundaries
    )

    chain = _source((2,)) + 1 + 2 + 3
    complexity_limited = create_schedule(chain, limits=KernelLimits(max_complexity=4))
    complexity_limited.validate()
    assert any(
        boundary.reason is MaterializationReason.KERNEL_COMPLEXITY_LIMIT
        and cast(int, boundary.details["limit"]) == 4
        for boundary in complexity_limited.boundaries
    )


def test_cache_is_separated_by_capabilities_and_limits() -> None:
    clear_schedule_cache()
    source = _source((4,))
    output = source + 1
    baseline = create_schedule(output)
    configured_capabilities = create_schedule(
        output,
        capabilities=BackendCapabilities(
            fusion=FusionCapabilities(predicated_loads=False)
        ),
    )
    configured_limits = create_schedule(output, limits=KernelLimits(max_inputs=1))

    assert baseline is not configured_capabilities
    assert baseline is not configured_limits
    assert schedule_cache_info()["size"] == 3
