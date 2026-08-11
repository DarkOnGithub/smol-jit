import inspect

import numpy as np
import pytest

import core
from core import Tensor
from core.tensor import where
from core.tensor.shape import infer_reshape
from core.tensor.tensor import TensorSpec
from graph import ops as graph_ops
from graph.ops import GraphOp


def ops(value: Tensor) -> list[GraphOp]:
    return [item.node.op for item in value.topo_sort()]


def test_primitive_set_and_classification() -> None:
    assert "MATMUL" not in GraphOp.__members__
    assert "SOFTMAX" not in GraphOp.__members__
    assert "TANH" not in GraphOp.__members__
    assert GraphOp.EQ in graph_ops.ELEMENTWISE_OPS
    assert GraphOp.CONCAT in graph_ops.MOVEMENT_OPS
    assert GraphOp.RESHAPE in graph_ops.VIEW_OPS
    assert GraphOp.GATHER in graph_ops.INDEXING_OPS
    assert GraphOp.SUM in graph_ops.REDUCTION_OPS
    assert GraphOp.INPUT in graph_ops.SOURCE_OPS


def test_device_is_a_validated_plain_string() -> None:
    assert not hasattr(core, "Device")
    assert not hasattr(TensorSpec, "Device")
    assert type(TensorSpec((2,)).device) is str
    assert Tensor.input("cpu", (2,)).device == "cpu"
    assert type(Tensor.input("gpu", (2,), device="gpu").device) is str
    with pytest.raises(ValueError):
        Tensor.input("bad", (2,), device="tpu")
    with pytest.raises(TypeError):
        Tensor.input("bad", (2,), device=object())


def test_static_shapes_and_reshape_inference() -> None:
    assert infer_reshape((2, 3, 4), (2, -1)) == (2, 12)
    with pytest.raises(TypeError):
        Tensor.input("bad", (2, True))
    with pytest.raises(ValueError):
        Tensor.input("bad", (2, -1))
    with pytest.raises(ValueError):
        infer_reshape((2, 3), (-1, -1))


def test_movement_shapes_and_invalid_contracts() -> None:
    source = Tensor.input("movement", (2, 3))
    assert source.permute(1, 0).shape == (3, 2)
    assert Tensor.input("expand", (1, 3)).expand(4, 3).shape == (4, 3)
    assert source._slice((slice(1, 2), slice(None, None, 2))).shape == (1, 2)

    with pytest.raises(ValueError, match="invalid permutation"):
        source.permute(0, 0)
    with pytest.raises(ValueError, match="cannot expand"):
        source.expand(2, 4)
    with pytest.raises(ValueError, match="cannot squeeze"):
        source.squeeze(0)
    with pytest.raises(IndexError, match="expected 2 slices"):
        source._slice((slice(None),))


def test_broadcasting_and_comparisons() -> None:
    left = Tensor.input("left", (2, 1, 3))
    right = Tensor.input("right", (1, 4, 3))
    assert (left + right).shape == (2, 4, 3)
    assert (left < right).dtype.name == "bool"
    assert (left >= right).node.op is GraphOp.GE


def test_where_scalar_branches_follow_tensor_condition_device() -> None:
    condition = Tensor.input("gpu_condition", (2, 1), dtype="bool", device="gpu")
    result = where(condition, 1.0, -1.0)

    assert result.device == "gpu"
    assert all(node.device == "gpu" for node in result.topo_sort())
    assert tuple(node.node.op for node in result.topo_sort()).count(GraphOp.CONST) == 2

    cpu_result = where(Tensor.input("cpu_condition", (2, 1), dtype="bool"), 1.0, -1.0)
    assert cpu_result.device == "cpu"
    assert all(node.device == "cpu" for node in cpu_result.topo_sort())


def test_where_preserves_mixed_device_validation() -> None:
    condition = Tensor.input("gpu_condition_mixed", (2,), dtype="bool", device="gpu")
    cpu_branch = Tensor.input("cpu_branch", (2,))

    with pytest.raises(ValueError, match="device"):
        where(condition, cpu_branch, 0.0)
    with pytest.raises(ValueError, match="device"):
        where(condition, Tensor.input("gpu_branch", (2,), device="gpu"), cpu_branch)


def test_tanh_and_gelu_keep_one_device_for_cpu_and_gpu_graphs() -> None:
    cpu_value = Tensor.input("cpu_activation", (2, 4))
    gpu_value = Tensor.input("gpu_activation", (2, 4), device="gpu")
    cpu_tanh, gpu_tanh = cpu_value.tanh(), gpu_value.tanh()
    cpu_gelu, gpu_gelu = cpu_value.gelu(), gpu_value.gelu()

    assert all(node.device == "cpu" for node in cpu_tanh.topo_sort())
    assert all(node.device == "gpu" for node in gpu_tanh.topo_sort())
    assert all(node.device == "cpu" for node in cpu_gelu.topo_sort())
    assert all(node.device == "gpu" for node in gpu_gelu.topo_sort())
    assert [node.node.op for node in cpu_tanh.topo_sort()] == [
        node.node.op for node in gpu_tanh.topo_sort()
    ]
    assert [node.node.op for node in cpu_gelu.topo_sort()] == [
        node.node.op for node in gpu_gelu.topo_sort()
    ]


def test_matmul_and_softmax_are_primitive_composites() -> None:
    result = Tensor.input("a", (2, 3, 4)).matmul(Tensor.input("b", (4, 5)))
    assert result.shape == (2, 3, 5)
    assert GraphOp.MUL in ops(result)
    assert GraphOp.SUM in ops(result)
    assert all(op not in ops(result) for op in (GraphOp.RESHAPE,)) is False
    assert not any(op.name in {"MATMUL", "SOFTMAX"} for op in ops(result))

    stable = Tensor.input("logits", (2, 4)).softmax()
    stable_ops = ops(stable)
    assert all(
        op in stable_ops
        for op in (GraphOp.MAX, GraphOp.SUB, GraphOp.EXP, GraphOp.SUM, GraphOp.DIV)
    )
    assert stable_ops.count(GraphOp.EXP) == 1
    assert not any(op.name == "SOFTMAX" for op in stable_ops)


def test_matmul_uses_ordinary_dtype_promotion() -> None:
    left = Tensor.input("left", (2, 3), dtype="float32")
    right = Tensor.input("right", (3, 4), dtype="float32")
    same_dtype = left.matmul(right)
    assert same_dtype.dtype.name == "float32"
    assert GraphOp.CAST not in ops(same_dtype)

    mixed = Tensor.input("mixed_left", (2, 3), dtype="float16").matmul(right)
    assert mixed.dtype.name == "float32"
    assert ops(mixed).count(GraphOp.CAST) == 1

    assert tuple(inspect.signature(Tensor.matmul).parameters) == ("self", "other")
    with pytest.raises(TypeError):
        left.matmul(right, dtype="float32")
    with pytest.raises(TypeError):
        left.matmul(right, accumulator_dtype="float32")


def test_bmm_converts_array_inputs_on_the_left_operand_device() -> None:
    left = Tensor.input("gpu_bmm", (2, 3, 4), device="gpu")
    result = left.bmm(np.ones((2, 4, 5), dtype=np.float32))

    assert result.shape == (2, 3, 5)
    assert all(node.device == "gpu" for node in result.topo_sort())


def test_tanh_and_gelu_are_available_composites() -> None:
    value = Tensor.input("value", (2, 4))
    tanh = value.tanh()
    tanh_ops = ops(tanh)
    assert all(op.name != "TANH" for op in tanh_ops)
    assert all(op in GraphOp for op in tanh_ops)
    assert {GraphOp.MAXIMUM, GraphOp.EXP, GraphOp.GE, GraphOp.WHERE} <= set(tanh_ops)
    assert tanh.node.op is GraphOp.MUL
    where = next(node for node in tanh.topo_sort() if node.node.op is GraphOp.WHERE)
    assert tuple(child.op for child in where.node.inputs) == (
        GraphOp.GE,
        GraphOp.CONST,
        GraphOp.CONST,
    )
    assert tuple(child.attrs["value"] for child in where.node.inputs[1:]) == (1, -1)
    assert tanh.node.inputs[0].op is GraphOp.CAST
    assert tanh.node.inputs[0].dtype == value.dtype

    gelu_ops = ops(value.gelu())
    assert all(op.name != "TANH" for op in gelu_ops)
    assert {GraphOp.MAXIMUM, GraphOp.EXP, GraphOp.GE, GraphOp.WHERE} <= set(gelu_ops)
    assert GraphOp.CAST in gelu_ops
    assert GraphOp.MUL in gelu_ops


def test_operations_live_in_their_family_mixins() -> None:
    assert Tensor.reshape.__module__.endswith("mixins.movement")
    assert Tensor.tanh.__module__.endswith("mixins.elementwise")
    assert Tensor.sum.__module__.endswith("mixins.reduction")
    assert Tensor.matmul.__module__.endswith("mixins.linear_algebra")
    assert Tensor.gather.__module__.endswith("mixins.indexing")


def test_gather_shape_and_integer_indices() -> None:
    source = Tensor.input("table", (2, 6, 4))
    indices = Tensor.input("indices", (2, 3, 4), dtype="int64")
    assert source.gather(1, indices).shape == (2, 3, 4)
    assert Tensor.input("embedding", (10, 8)).embedding(
        Tensor.input("ids", (2, 3), dtype="int64")
    ).shape == (2, 3, 8)
    with pytest.raises(TypeError):
        source.gather(1, Tensor.input("bad", (2, 3, 4), dtype="float32"))
