import pytest

from core import Tensor
from graph.ops import GraphOp
from schedule.fusion import Expr, ExprOp, Load
from schedule.fusion.lower import (
    LOWERING_RULES,
    SOURCE_LOWERING_RULES,
    lower_rangeified,
)
from schedule.fusion.rangeify import rangeify
from schedule.ir import MaterializationReason


def _lower(value):
    return lower_rangeified(rangeify((value.node,))).kernels


def _walk(expression: Expr):
    yield expression
    for child in expression.inputs:
        yield from _walk(child)


def _load_flat_ops(value: Tensor) -> set[ExprOp]:
    load = next(
        expression.arg
        for expression in _walk(_lower(value)[0].stores[0].value)
        if expression.op is ExprOp.LOAD and isinstance(expression.arg, Load)
    )
    assert load.flat_offset is not None
    return {expression.op for expression in _walk(load.flat_offset)}


def test_lowering_registry_covers_every_graph_operation_once() -> None:
    assert set(SOURCE_LOWERING_RULES) | set(LOWERING_RULES) == set(GraphOp)
    assert not set(SOURCE_LOWERING_RULES) & set(LOWERING_RULES)


def test_source_and_elementwise_chain_is_one_kernel() -> None:
    source = Tensor.input("source", (4,), dtype="float32")
    kernels = _lower((source + 1).exp())
    assert len(kernels) == 1
    rendered = kernels[0].render()
    assert "inputs=[source]" in rendered
    assert "load(source" in rendered
    assert "outputs=[EXP" in rendered


@pytest.mark.parametrize(
    "value",
    [
        Tensor.input("reshape", (2, 3), dtype="float32").reshape(3, 2),
        Tensor.input("permute", (2, 3), dtype="float32").permute(1, 0),
        Tensor.input("expand", (1, 3), dtype="float32").expand(2, 3),
        Tensor.input("slice", (2, 3), dtype="float32")._slice(
            (slice(None), slice(None, None, -1))
        ),
    ],
)
def test_movement_views_lower_to_symbolic_input_coordinates(value) -> None:
    kernels = _lower(value)
    assert len(kernels) == 1
    kernels[0].validate()
    assert "load(" in kernels[0].render()


def test_flat_offset_provenance_only_crosses_row_major_affine_views() -> None:
    slice_source = Tensor.input("affine_slice", (1, 12), dtype="float32")
    split_rows = Tensor.input("split_rows", (2, 5), dtype="float32")
    singleton = Tensor.input("singleton_permute", (2, 1, 3), dtype="float32")
    transposed = Tensor.input("transposed", (2, 3), dtype="float32")
    divide_free = (
        slice_source._slice((slice(None), slice(3, 9))).reshape(2, 3),
        singleton.permute(1, 0, 2).reshape(6),
    )
    fallback = (
        split_rows._slice((slice(None), slice(1, 4))).reshape(3, 2),
        transposed.permute(1, 0).reshape(6),
    )

    projection_ops = {ExprOp.DIV, ExprOp.MOD}
    assert all(_load_flat_ops(value).isdisjoint(projection_ops) for value in divide_free)
    assert all(_load_flat_ops(value) & projection_ops for value in fallback)


def test_concat_and_gather_keep_guards_in_the_range_ir() -> None:
    left = Tensor.input("left", (2, 3), dtype="float32")
    right = Tensor.input("right", (2, 3), dtype="float32")
    concat_kernel = _lower(Tensor.concat((left, right), axis=0))[0]
    concat_text = concat_kernel.render()
    assert "predicate=" in concat_text
    assert "select(" in concat_text

    data = Tensor.input("data", (2, 5, 4), dtype="float32")
    indices = Tensor.input("indices", (2, 4), dtype="int64")
    gather_kernel = _lower(data.gather(1, indices))[0]
    gather_text = gather_kernel.render()
    assert "bounds=" in gather_text
    assert "ERROR" in gather_text
    assert "load(indices" in gather_text


def test_reductions_have_ordered_scopes_and_typed_identities() -> None:
    source = Tensor.input("source", (2, 3), dtype="float32")
    sum_kernel, max_kernel, argmax_kernel = (
        _lower(source.sum(1))[0],
        _lower(source.max(1))[0],
        _lower(source.argmax(1))[0],
    )
    assert "reduce(sum" in sum_kernel.render()
    assert "identity=e" in max_kernel.render()
    assert "arg_reduce" in argmax_kernel.render()
    assert "r1:3:reduce" in sum_kernel.render()


def test_empty_max_and_argmax_are_rejected() -> None:
    source = Tensor.input("empty", (0, 3), dtype="float32")
    with pytest.raises(ValueError, match="MAX reduction over an empty domain"):
        _lower(source.max(0))
    with pytest.raises(ValueError, match="ARGMAX reduction over an empty domain"):
        _lower(source.argmax(0))


def test_reduction_epilogue_softmax_and_matmul_stay_single_kernel() -> None:
    source = Tensor.input("source", (2, 3), dtype="float32")
    epilogue = source.sum(1) + 1
    epilogue_kernel = _lower(epilogue)[0]
    assert "reduce(sum" in epilogue_kernel.render()
    assert "add(" in epilogue_kernel.render()

    softmax_kernel = _lower(source.softmax())[0]
    softmax_text = softmax_kernel.render()
    assert "reduce(max" in softmax_text
    assert "reduce(sum" in softmax_text
    assert len(_lower(source.softmax())) == 1

    left = Tensor.input("left_matrix", (2, 3), dtype="float32")
    right = Tensor.input("right_matrix", (3, 4), dtype="float32")
    matmul_kernel = _lower(left.matmul(right))[0]
    assert len(matmul_kernel.loop_ranges) == 2
    assert "reduce(sum" in matmul_kernel.render()


def test_multi_output_domain_sharing_and_incompatible_fanout() -> None:
    source = Tensor.input("source", (4,), dtype="float32")
    left = source + 1
    right = source * 2
    shared = rangeify((left.node, right.node))
    lowered = lower_rangeified(shared)
    assert len(lowered.kernels) == 1
    assert len(lowered.kernels[0].outputs) == 2

    matrix = Tensor.input("matrix", (2, 3), dtype="float32")
    producer = matrix + 1
    row_sum = producer.sum(1)
    column_max = producer.max(0)
    incompatible = rangeify((row_sum.node, column_max.node))
    assert any(
        item.reason is MaterializationReason.INCOMPATIBLE_FANOUT
        for item in incompatible.materializations
    )
    lowered_incompatible = lower_rangeified(incompatible)
    assert len(lowered_incompatible.kernels) == 3
