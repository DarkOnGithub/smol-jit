import numpy as np
import pytest

from backends import Backend, FusionCapabilities
from core import Tensor
from nn.models import Block, GPTConfig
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


def test_chained_matmul_reduction_intermediate_is_materialized() -> None:
    source = Tensor.input("chain_source", (2, 3, 4), dtype="float32")
    first_weight = Tensor.input("chain_first_weight", (8, 4), dtype="float32")
    second_weight = Tensor.input("chain_second_weight", (4, 8), dtype="float32")
    intermediate = source.matmul(first_weight.transpose(1, 0)).gelu()
    output = intermediate.matmul(second_weight.transpose(1, 0))

    schedule = create_schedule(output)
    schedule.validate()

    assert len(schedule.kernels) == 2
    boundary = next(
        item
        for item in schedule.boundaries
        if item.reason is MaterializationReason.INCOMPATIBLE_REDUCTION_SCOPE
    )
    assert boundary.node.op.name == "SUM"
    assert boundary.reason is MaterializationReason.INCOMPATIBLE_REDUCTION_SCOPE
    assert boundary.details == {}
    assert boundary.consumer is None
    assert schedule.kernels[0].outputs == (boundary.node,)


def test_nested_reduction_without_activation_is_materialized() -> None:
    source = Tensor.input("nested_reduction_source", (2, 3, 4), dtype="float32")
    upstream = source.sum(axis=2)
    output = (upstream + 1).sum(axis=1)

    schedule = create_schedule(output)
    schedule.validate()

    assert len(schedule.kernels) == 2
    assert any(
        item.node is upstream.node
        and item.reason is MaterializationReason.INCOMPATIBLE_REDUCTION_SCOPE
        for item in schedule.boundaries
    )


@pytest.mark.parametrize(
    ("name", "activation"),
    [
        ("gelu", lambda value: value.gelu()),
        ("relu", lambda value: value.relu()),
        ("sigmoid", lambda value: value.sigmoid()),
        ("silu", lambda value: value.silu()),
    ],
)
def test_square_matmul_supported_activation_has_incompatible_scope(
    name: str, activation
) -> None:
    source = Tensor.input(f"square_{name}_source", (4, 4), dtype="float32")
    first_weight = Tensor.input(f"square_{name}_first", (4, 4), dtype="float32")
    second_weight = Tensor.input(f"square_{name}_second", (4, 4), dtype="float32")
    output = activation(source.matmul(first_weight.transpose(1, 0))).matmul(
        second_weight.transpose(1, 0)
    )

    schedule = create_schedule(output)
    schedule.validate()

    assert len(schedule.kernels) == 2, name
    assert any(
        item.reason is MaterializationReason.INCOMPATIBLE_REDUCTION_SCOPE
        and item.node.shape == (4, 4)
        for item in schedule.boundaries
    ), name


def test_arbitrary_comparison_still_exposes_incompatible_reduction_scope() -> None:
    source = Tensor.input("comparison_source", (4, 4), dtype="float32")
    first_weight = Tensor.input("comparison_first", (4, 4), dtype="float32")
    second_weight = Tensor.input("comparison_second", (4, 4), dtype="float32")
    output = source.matmul(first_weight.transpose(1, 0)).ge(0).matmul(
        second_weight.transpose(1, 0)
    )

    schedule = create_schedule(output)
    schedule.validate()

    assert len(schedule.kernels) == 2
    assert any(
        item.reason is MaterializationReason.INCOMPATIBLE_REDUCTION_SCOPE
        and item.node.op.name == "SUM"
        for item in schedule.boundaries
    )


def test_marked_reduction_scope_through_permute_is_unproven() -> None:
    source = Tensor.input("view_scope_source", (2, 2, 2), dtype="float32")
    base = source.sum(axis=2, keepdims=True)
    permuted = base.relu().permute(0, 2, 1)
    other = Tensor.input("view_scope_other", (2, 2, 2), dtype="float32")
    output = (permuted * other).sum(axis=2)

    schedule = create_schedule(output)
    schedule.validate()

    assert any(
        item.node is base.node
        and item.reason is MaterializationReason.INCOMPATIBLE_REDUCTION_SCOPE
        for item in schedule.boundaries
    )


def test_reduction_scope_through_reshape_is_unproven() -> None:
    source = Tensor.input("reshape_scope_source", (2, 2, 2), dtype="float32")
    base = source.sum(axis=2, keepdims=True)
    reshaped = base.relu().reshape(2, 2)
    other = Tensor.input("reshape_scope_other", (2, 2), dtype="float32")
    output = (reshaped * other).sum(axis=1)

    schedule = create_schedule(output)
    schedule.validate()

    assert any(
        item.node is base.node
        and item.reason is MaterializationReason.INCOMPATIBLE_REDUCTION_SCOPE
        for item in schedule.boundaries
    )


def test_scheduler_map_reduce_cascade_does_not_retain_sole_use_product() -> None:
    config = GPTConfig(
        vocab_size=32,
        context_length=8,
        num_layers=1,
        embd_size=8,
        num_heads=2,
    )
    block = Block(config)
    hidden = Tensor.input("cascade_hidden", (1, 8), dtype="float32")
    position = Tensor.input("cascade_position", (1,), dtype="int64")
    key_cache = Tensor.input("cascade_key_cache", (1, 2, 8, 4), dtype="float32")
    value_cache = Tensor.input("cascade_value_cache", (1, 2, 8, 4), dtype="float32")
    output = block.forward_step(hidden, position, key_cache, value_cache)[0]
    nodes = tuple(item.node for item in output.topo_sort())
    attention_product = next(
        node
        for node in nodes
        if node.op.name == "MUL"
        and node.shape == (1, 2, 1, 8, 4)
        and sum(node is child for candidate in nodes for child in candidate.inputs) == 1
    )

    schedule = create_schedule(output, use_cache=False)
    schedule.validate()

    assert not any(
        boundary.node.op.name == "MUL"
        and boundary.node.shape == attention_product.shape
        for boundary in schedule.boundaries
    )


def test_tiny_gpt2_block_splits_mlp_reduction_at_complexity_limit() -> None:
    config = GPTConfig(
        vocab_size=32,
        context_length=8,
        num_layers=1,
        embd_size=8,
        num_heads=2,
    )
    block = Block(config)
    hidden = Tensor.input("block_hidden", (1, 8), dtype="float32")
    position = Tensor.input("block_position", (1,), dtype="int64")
    key_cache = Tensor.input("block_key_cache", (1, 2, 8, 4), dtype="float32")
    value_cache = Tensor.input("block_value_cache", (1, 2, 8, 4), dtype="float32")
    output = block.forward_step(hidden, position, key_cache, value_cache)[0]

    schedule = create_schedule(
        output,
        limits=KernelLimits(max_complexity=100),
        use_cache=False,
    )
    schedule.validate()

    mlp_boundaries = [
        item
        for item in schedule.boundaries
        if item.reason is MaterializationReason.INCOMPATIBLE_REDUCTION_SCOPE
        and item.node.op.name == "SUM"
        and item.node.shape == (1, 32)
    ]
    assert len(mlp_boundaries) == 1
    assert mlp_boundaries[0].consumer is not None
    assert mlp_boundaries[0].consumer.op.name == "ADD"
    assert sum(kernel.render().count("reduce(") for kernel in schedule.kernels) == 12


def test_tiny_gpt2_attention_product_renders_inside_its_reduction() -> None:
    config = GPTConfig(
        vocab_size=32,
        context_length=8,
        num_layers=1,
        embd_size=8,
        num_heads=2,
    )
    block = Block(config)
    hidden = Tensor.input("attention_hidden", (1, 8), dtype="float32")
    position = Tensor.input("attention_position", (1,), dtype="int64")
    key_cache = Tensor.input("attention_key_cache", (1, 2, 8, 4), dtype="float32")
    value_cache = Tensor.input("attention_value_cache", (1, 2, 8, 4), dtype="float32")
    output = block.forward_step(hidden, position, key_cache, value_cache)[0]
    nodes = tuple(item.node for item in output.topo_sort())
    attention_product = next(
        node
        for node in nodes
        if node.op.name == "MUL" and node.shape == (1, 2, 1, 8, 4)
    )
    attention_reduction = next(
        node
        for node in nodes
        if node.op.name == "SUM" and any(child is attention_product for child in node.inputs)
    )

    schedule = create_schedule(output, use_cache=False)
    schedule.validate()
    reduction_kernel = next(
        kernel
        for kernel in schedule.kernels
        if any(
            output.op.name == "SUM" and output.shape == attention_reduction.shape
            for output in kernel.outputs
        )
    )
    rendered = reduction_kernel.render()

    assert not any(
        boundary.node.op.name == "MUL"
        and boundary.node.shape == attention_product.shape
        for boundary in schedule.boundaries
    )
    assert "mul(" in rendered
    assert "reduce(sum" in rendered


def test_simple_elementwise_chain_still_fuses() -> None:
    source = Tensor.input("simple_chain_source", (4,), dtype="float32")
    output = (source + 1) * 2

    schedule = create_schedule(output)
    schedule.validate()

    assert len(schedule.kernels) == 1
    assert schedule.kernels[0].outputs == (output.node,)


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
