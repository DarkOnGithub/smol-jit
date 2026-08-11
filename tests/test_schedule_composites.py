import pytest

from core import Tensor
from schedule import MaterializationReason, create_schedule
from schedule.fusion.ir import ExprOp
from schedule.fusion.lower import lower_rangeified
from schedule.fusion.rangeify import rangeify
from schedule.ir import Materialization

SPECIALIZED_OP_NAMES = {
    "LOG1P",
    "SQRT",
    "TANH",
    "RELU",
    "SIGMOID",
    "SILU",
    "GELU",
    "MEAN",
    "SOFTMAX",
    "MATMUL",
    "DOT",
    "BMM",
    "EMBEDDING",
}


def _float_input(name: str, shape: tuple[int, ...]) -> Tensor:
    return Tensor.input(name, shape, dtype="float32")


@pytest.mark.parametrize(
    ("name", "build"),
    [
        ("log1p", lambda: _float_input("log1p", (2, 3)).log1p()),
        ("sqrt", lambda: _float_input("sqrt", (2, 3)).sqrt()),
        ("tanh", lambda: _float_input("tanh", (2, 3)).tanh()),
        ("relu", lambda: _float_input("relu", (2, 3)).relu()),
        ("sigmoid", lambda: _float_input("sigmoid", (2, 3)).sigmoid()),
        ("silu", lambda: _float_input("silu", (2, 3)).silu()),
        ("gelu", lambda: _float_input("gelu", (2, 3)).gelu()),
    ],
)
def test_elementwise_composites_are_primitive_single_kernel(name, build) -> None:
    value = build()
    schedule = create_schedule(value)
    schedule.validate()

    assert len(schedule.kernels) == 1, name
    graph_ops = {node.node.op.name for node in value.topo_sort()}
    assert graph_ops.isdisjoint(SPECIALIZED_OP_NAMES)
    assert schedule.render() == schedule.render()


def test_linear_bias_gelu_has_exactly_one_logical_reduction() -> None:
    x = _float_input("linear_bias_x", (2, 8))
    weight = _float_input("linear_bias_weight", (16, 8))
    bias = _float_input("linear_bias_bias", (16,))
    value = (x.matmul(weight.transpose(1, 0)) + bias).gelu()
    schedule = create_schedule(value)
    schedule.validate()
    assert len(schedule.kernels) == 1
    reductions = [
        expression
        for expression in schedule.kernels[0].values
        if expression.op is ExprOp.REDUCE
    ]
    assert len(reductions) == 1
    assert schedule.render().count("reduce(") == 1


def test_forced_map_boundary_before_reduce_has_no_dead_singleton_group() -> None:
    source = _float_input("forced_map_boundary", (2, 3))
    mapped = source + 1
    reduced = mapped.sum(1)
    forced = Materialization(mapped.node, MaterializationReason.FUTURE_SIDE_EFFECT)

    rangeified = rangeify(reduced.node, forced_materializations=(forced,))
    lowered = lower_rangeified(rangeified)

    assert tuple(item.node for item in rangeified.materializations) == (
        reduced.node,
        mapped.node,
    )
    assert all(group.outputs for group in rangeified.kernel_groups)
    assert [kernel.outputs for kernel in lowered.kernels] == [
        (mapped.node,),
        (reduced.node,),
    ]
    assert "reduce(sum" in lowered.kernels[-1].render()


def test_mean_and_stable_softmax_keep_reductions_in_one_kernel() -> None:
    source = _float_input("reductions", (2, 3))

    mean_schedule = create_schedule(source.mean(1))
    mean_schedule.validate()
    assert len(mean_schedule.kernels) == 1
    mean_text = mean_schedule.render()
    assert "reduce(sum" in mean_text
    assert "div(" in mean_text
    assert "r1:3:reduce" in mean_text
    assert {node.node.op.name for node in source.mean(1).topo_sort()}.isdisjoint(
        SPECIALIZED_OP_NAMES
    )

    softmax_schedule = create_schedule(source.softmax())
    softmax_schedule.validate()
    assert len(softmax_schedule.kernels) == 1
    softmax_text = softmax_schedule.render()
    assert "reduce(max" in softmax_text
    assert "reduce(sum" in softmax_text
    assert "softmax" not in softmax_text.lower()
    assert {node.node.op.name for node in source.softmax().topo_sort()}.isdisjoint(
        SPECIALIZED_OP_NAMES
    )
    assert {"MAX", "SUM"}.issubset(
        {node.node.op.name for node in source.softmax().topo_sort()}
    )


def test_attention_nested_reductions_materialize_incompatible_scopes() -> None:
    query = _float_input("nested_q", (2, 4, 8))
    key = _float_input("nested_k", (2, 4, 8))
    value = _float_input("nested_v", (2, 4, 8))
    attention = query.matmul(key.transpose(-2, -1)).softmax().matmul(value)

    schedule = create_schedule(attention)
    schedule.validate()

    assert len(schedule.kernels) > 1
    assert any(
        item.node.op.name == "SUM"
        and item.node.shape == (2, 4, 4)
        and item.reason is MaterializationReason.INCOMPATIBLE_REDUCTION_SCOPE
        for item in schedule.boundaries
    )
    rendered = schedule.render()
    assert rendered.count("reduce(") >= 4
    assert "reduce(max" in rendered
    assert "reduce(sum" in rendered
    assert any(
        any(item.op.name == "REDUCE" for item in kernel.values)
        for kernel in schedule.kernels
    )


def test_transformer_shaped_nested_attention_and_mlp_schedule() -> None:
    hidden = _float_input("nested_hidden", (1, 4, 16))
    wq, wk, wv, wo = (
        _float_input(name, (16, 16))
        for name in ("nested_wq", "nested_wk", "nested_wv", "nested_wo")
    )
    w1, w2 = _float_input("nested_w1", (32, 16)), _float_input("nested_w2", (16, 32))

    def split_heads(weighted: Tensor) -> Tensor:
        return weighted.reshape(1, 4, 2, 8).permute(0, 2, 1, 3)

    query = split_heads(hidden.matmul(wq.transpose(1, 0)))
    key = split_heads(hidden.matmul(wk.transpose(1, 0)))
    value = split_heads(hidden.matmul(wv.transpose(1, 0)))
    attended = query.matmul(key.transpose(-2, -1)).softmax().matmul(value)
    projected = (
        attended.permute(0, 2, 1, 3).reshape(1, 4, 16).matmul(wo.transpose(1, 0))
    )
    mlp = hidden.matmul(w1.transpose(1, 0)).gelu().matmul(w2.transpose(1, 0))

    schedule = create_schedule(projected + mlp)
    schedule.validate()

    assert any(
        boundary.node.shape == (1, 4, 32)
        and boundary.reason is MaterializationReason.INCOMPATIBLE_REDUCTION_SCOPE
        for boundary in schedule.boundaries
    )
    assert schedule.render().count("reduce(") >= 10


@pytest.mark.parametrize(
    ("name", "build", "expected_rank"),
    [
        (
            "vector matmul",
            lambda: _float_input("vector_left", (3,)).matmul(
                _float_input("vector_right", (3,))
            ),
            0,
        ),
        (
            "matrix matmul",
            lambda: _float_input("matrix_left", (2, 3)).matmul(
                _float_input("matrix_right", (3, 4))
            ),
            2,
        ),
        (
            "dot",
            lambda: _float_input("dot_left", (3,)).dot(_float_input("dot_right", (3,))),
            0,
        ),
        (
            "bmm",
            lambda: _float_input("bmm_left", (2, 2, 3)).bmm(
                _float_input("bmm_right", (2, 3, 4))
            ),
            3,
        ),
    ],
)
def test_matmul_family_is_reduction_fused_without_specialized_nodes(
    name, build, expected_rank
) -> None:
    value = build()
    schedule = create_schedule(value)
    schedule.validate()

    assert len(schedule.kernels) == 1, name
    assert value.ndim == expected_rank
    assert "reduce(sum" in schedule.render()
    assert {node.node.op.name for node in value.topo_sort()}.isdisjoint(
        SPECIALIZED_OP_NAMES
    )


@pytest.mark.parametrize(
    "name,build",
    [
        ("transpose", lambda: _float_input("transpose", (2, 3)).transpose()),
        ("T", lambda: _float_input("T", (2, 3)).T),
        ("squeeze", lambda: _float_input("squeeze", (1, 2, 1)).squeeze()),
        ("unsqueeze", lambda: _float_input("unsqueeze", (2, 3)).unsqueeze(1)),
        ("flip", lambda: _float_input("flip", (2, 3)).flip(1)),
    ],
)
def test_view_composites_are_symbolic_single_kernels(name, build) -> None:
    schedule = create_schedule(build())
    schedule.validate()
    assert len(schedule.kernels) == 1, name
    assert "load(" in schedule.render()


def test_stack_split_chunk_and_basic_indexing_are_structural_views() -> None:
    left = _float_input("stack_left", (2,))
    right = _float_input("stack_right", (2,))
    stacked = Tensor.stack((left, right), axis=0)
    stack_schedule = create_schedule(stacked)
    stack_schedule.validate()
    assert len(stack_schedule.kernels) == 1
    assert "predicate=" in stack_schedule.render()

    source = _float_input("partitioned", (4, 2))
    for value in (*source.split(2, axis=0), *source.chunk(2, axis=0)):
        schedule = create_schedule(value)
        schedule.validate()
        assert len(schedule.kernels) == 1
        assert (
            "SLICE" not in {node.node.op.name for node in value.topo_sort()}
            or "load(" in schedule.render()
        )

    # This intentionally exercises the public indexing API rather than its
    # internal _slice primitive.
    indexed = source[1, :, None]
    indexed_schedule = create_schedule(indexed)
    indexed_schedule.validate()
    assert len(indexed_schedule.kernels) == 1


def test_embedding_fuses_table_and_index_producers_with_dynamic_bounds() -> None:
    table = _float_input("table", (5, 3))
    indices = Tensor.input("indices", (2,), dtype="int64") + 0
    value = table.embedding(indices)
    schedule = create_schedule(value)
    schedule.validate()

    assert len(schedule.kernels) == 1
    kernel = schedule.kernels[0]
    assert {node for node in kernel.inputs} == {table.node, indices.node.inputs[0]}
    text = schedule.render()
    assert "bounds=" in text
    assert "ERROR" in text
    assert "load(indices" in text
