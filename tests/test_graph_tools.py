import re

import numpy as np

from core import Tensor
from graph import (
    GraphOp,
    GraphPattern,
    canonicalize_graph,
    canonicalize_graph_outputs,
    find_matches,
    graph_cache_key,
    match_pattern,
    rewrite_graph,
    rewrite_graph_outputs,
    to_dot,
)
from graph.canonicalize import graph_cache_key_outputs


def test_patterns_match_recursively_and_capture_by_identity() -> None:
    value = Tensor.input('a"\\\nname', (2, 3))
    expression = (value + 1).neg()
    pattern = GraphPattern(
        GraphOp.NEG,
        (
            GraphPattern(
                GraphOp.ADD, (GraphPattern(name="x"), GraphPattern(GraphOp.CONST))
            ),
        ),
    )

    captures = match_pattern(expression.node, pattern)
    assert captures == {"x": value.node}
    assert match_pattern(value.node, GraphPattern(GraphOp.ADD)) is None

    matches = find_matches(expression.node, GraphPattern(GraphOp.INPUT, name="input"))
    assert [(node, found["input"]) for node, found in matches] == [
        (value.node, value.node)
    ]


def test_pattern_operation_sets_and_repeated_captures_are_identity_based() -> None:
    left = Tensor.input("left", (2,))
    right = Tensor.input("right", (2,))
    add = (left + right).node
    pattern = GraphPattern(
        frozenset({GraphOp.ADD, GraphOp.SUB}),
        (GraphPattern(name="same"), GraphPattern(name="same")),
    )
    assert match_pattern(add, pattern) is None
    assert match_pattern(
        (left + left).node,
        pattern,
    ) == {"same": left.node}


def test_rewrite_is_bottom_up_and_preserves_distinct_inputs_and_sources() -> None:
    left = Tensor.input("left", (2,), dtype="int32")
    right = Tensor.input("right", (2,), dtype="int32")
    unchanged = rewrite_graph(left.node)
    assert unchanged is left.node

    simplified = rewrite_graph(((left * 1) * 1).node)
    assert simplified is left.node
    assert rewrite_graph((-(-left)).node) is left.node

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


def test_dot_is_deterministic_and_escapes_labels() -> None:
    value = Tensor.input('a"\\\nname', (2, 3), dtype="float32", device="gpu")
    output = (value + 1).reshape(3, 2).node
    first = to_dot(output)
    assert first == to_dot(output)
    assert 'a\\"\\\\\\nname' in first
    assert "ADD" in first and "RESHAPE" in first
    assert "shape=(3, 2)" in first
    assert "dtype=float32" in first
    assert "device=gpu" in first
    assert re.match(r"^digraph tensor_graph \{\n.*\n\}\n$", first, re.S)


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


def test_graph_cache_key_is_repeatable_structural_and_hashable() -> None:
    def build() -> object:
        source = Tensor.input("source", (2,), dtype="int32")
        values = Tensor.tensor(np.array([1, 2], dtype=np.int32))
        return (source + values).node

    first_key = graph_cache_key(build())
    second_key = graph_cache_key(build())
    assert first_key == second_key == graph_cache_key(build())
    hash(first_key)

    left = Tensor.input("left", (2,), dtype="int32")
    right = Tensor.input("right", (2,), dtype="int32")
    other_left = Tensor.input("left", (2,), dtype="int32")
    other_right = Tensor.input("right", (2,), dtype="int32")
    assert graph_cache_key((left + right).node) == graph_cache_key(
        (other_right + other_left).node
    )

    source = Tensor.input("source", (2, 3), dtype="int32")
    full = source._slice((slice(None), slice(None))).node
    bounded = source._slice((slice(0, 2), slice(None))).node
    assert graph_cache_key(full) != graph_cache_key(bounded)
    assert graph_cache_key(source.reshape(3, 2).node) != graph_cache_key(
        source.permute(1, 0).node
    )

    shared = Tensor.input("same", (2,), dtype="int32")
    distinct_left = Tensor.input("same", (2,), dtype="int32")
    distinct_right = Tensor.input("same", (2,), dtype="int32")
    assert graph_cache_key((shared + shared).node) != graph_cache_key(
        (distinct_left + distinct_right).node
    )


def test_multi_output_graph_cache_key_shares_one_input_ordinal_table() -> None:
    def build() -> tuple[object, object]:
        source = Tensor.input("source", (2,), dtype="int32")
        shared = source + 1
        return (shared.node, (shared * 2).node)

    first = graph_cache_key_outputs(build())
    second = graph_cache_key_outputs(build())
    assert first == second
    assert hash(first)

    source = Tensor.input("source", (2,), dtype="int32")
    shared = source + 1
    shared_key = graph_cache_key_outputs((shared.node, (shared * 2).node))
    duplicated_left = Tensor.input("source", (2,), dtype="int32")
    duplicated_right = Tensor.input("source", (2,), dtype="int32")
    duplicated_key = graph_cache_key_outputs(
        ((duplicated_left + 1).node, (duplicated_right * 2).node)
    )
    assert shared_key != duplicated_key


def test_canonicalize_runs_safe_rewrites_before_cse() -> None:
    source = Tensor.input("source", (2,), dtype="int32")
    result = canonicalize_graph((source * 1).node)
    assert result is source.node
