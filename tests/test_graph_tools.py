from core import Tensor
from graph import (
    GraphOp,
    canonicalize_graph,
    canonicalize_graph_outputs,
    rewrite_graph,
    rewrite_graph_outputs,
)
from graph.canonicalize import _value_key


def test_rewrite_is_bottom_up_and_preserves_distinct_inputs_and_sources() -> None:
    left = Tensor.input("left", (2,), dtype="int32")
    right = Tensor.input("right", (2,), dtype="int32")
    unchanged = rewrite_graph(left.node)
    assert unchanged is left.node

    simplified = rewrite_graph(((left * 1) * 1).node)
    assert simplified is left.node
    assert rewrite_graph((-(-left)).node) is left.node  # noqa: B002

    distinct = rewrite_graph((left + right).node)
    assert distinct.op is GraphOp.ADD
    assert distinct.inputs == (left.node, right.node)
    assert distinct.inputs[0] is not distinct.inputs[1]

    first, second = rewrite_graph_outputs((left.node, (left * 1).node))
    assert first is left.node
    assert second is left.node


def test_rewrite_preserves_metadata_on_rebuilt_nodes_and_folds_small_constants() -> (
    None
):
    value = Tensor.tensor([1, 2], dtype="int32")
    folded = rewrite_graph((value + Tensor.tensor([3, 4], dtype="int32")).node)
    assert folded.op is GraphOp.CONST
    assert folded.shape == (2,)
    assert folded.dtype.name == "int32"
    assert list(folded.attrs["value"]) == [4, 6]

    cast = Tensor.input("x", (2,), dtype="float32").cast("float32").node
    assert rewrite_graph(cast) is cast.inputs[0]


def test_canonicalize_cse_and_integer_commutativity_are_per_call() -> None:
    left = Tensor.input("left", (2,), dtype="int32")
    right = Tensor.input("right", (2,), dtype="int32")

    repeated = canonicalize_graph(((left + right) * (left + right)).node)
    assert repeated.inputs[0] is repeated.inputs[1]

    first, second = canonicalize_graph_outputs(
        ((left + right).node, (right + left).node)
    )
    assert first is second

    float_left = Tensor.input("left", (2,), dtype="float32")
    float_right = Tensor.input("right", (2,), dtype="float32")
    ordered, reversed_order = canonicalize_graph_outputs(
        ((float_left + float_right).node, (float_right + float_left).node)
    )
    assert ordered is not reversed_order
    assert ordered.inputs == (float_left.node, float_right.node)
    assert reversed_order.inputs == (float_right.node, float_left.node)

    separate_one = canonicalize_graph((left + right).node)
    separate_two = canonicalize_graph((left + right).node)
    assert separate_one is not separate_two


def test_canonicalize_never_merges_distinct_inputs() -> None:
    first_input = Tensor.input("same", (2,), dtype="int32")
    second_input = Tensor.input("same", (2,), dtype="int32")
    first, second = canonicalize_graph_outputs(
        ((first_input + first_input).node, (second_input + second_input).node)
    )

    assert first is not second
    assert first.inputs[0] is first.inputs[1] is first_input.node
    assert second.inputs[0] is second.inputs[1] is second_input.node


def test_canonicalization_key_handles_frozen_attribute_values() -> None:
    assert _value_key({"beta", "alpha"}) == (
        "set",
        (("str", "alpha"), ("str", "beta")),
    )
    assert _value_key(1 + 2j)[0] == "complex"


def test_canonicalize_runs_safe_rewrites_before_cse() -> None:
    source = Tensor.input("source", (2,), dtype="int32")
    result = canonicalize_graph((source * 1).node)
    assert result is source.node
