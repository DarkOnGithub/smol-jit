from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from core import Tensor
from graph.ops import GraphOp
from nn import (
    Conv1D,
    Embedding,
    LayerNorm,
    Linear,
    Module,
    ModuleList,
    normal,
    scaled_dot_product_attention,
    uniform,
)
from nn.containers.modulelist import ModuleList as FamilyModuleList
from nn.core.module import Module as FamilyModule
from nn.layers.linear.linear import Conv1D as FamilyConv1D
from nn.layers.linear.linear import Linear as FamilyLinear
from nn.layers.normalization.layernorm import LayerNorm as FamilyLayerNorm
from nn.layers.normalization.rmsnorm import (
    GemmaRMSNorm,
    RMSNorm,
    RMSNormGated,
)
from nn.layers.sparse.embedding import Embedding as FamilyEmbedding
from schedule import create_schedule


class Pair(Module):
    def __init__(self) -> None:
        super().__init__()
        self.left = Tensor.tensor(np.ones((2, 2), dtype=np.float32))
        self.right = Tensor.tensor(np.zeros((2,), dtype=np.float32))


def test_organized_and_top_level_imports_are_the_same_api() -> None:
    assert FamilyModule is Module
    assert FamilyModuleList is ModuleList
    assert FamilyLinear is Linear
    assert FamilyConv1D is Conv1D
    assert FamilyLayerNorm is LayerNorm
    assert FamilyEmbedding is Embedding
    assert not hasattr(__import__("nn"), "Conv1d")
    assert not Path("src/nn/module.py").exists()
    assert not Path("src/nn/layers.py").exists()


def test_registration_state_and_strict_reporting() -> None:
    module = Pair()
    child = Linear(2, 3)
    module.child = child
    assert list(dict(module.named_parameters())) == ["left", "right", "child.weight", "child.bias"]
    assert list(dict(module.named_modules())) == ["", "child"]
    state = module.state_dict()
    assert state["left"] is module.left
    replacement = Tensor.tensor(np.full((2, 2), 3, dtype=np.float32))
    result = module.load_state_dict({"left": replacement}, strict=False)
    assert result.missing_keys == ["right", "child.weight", "child.bias"]
    assert module.left is replacement
    with pytest.raises(RuntimeError, match="Unexpected key"):
        module.load_state_dict({**module.state_dict(), "extra": replacement})


def test_reassignment_removal_and_tied_parameter_identity() -> None:
    module = Pair()
    alias_name = "alias"
    setattr(module, alias_name, module.left)
    assert list(dict(module.named_parameters())) == ["left", "right"]
    assert module.state_dict()[alias_name] is module.__dict__[alias_name]
    loaded = Tensor.tensor(np.ones((2, 2), dtype=np.float32))
    module.load_state_dict({"left": loaded, "alias": Tensor.tensor(np.zeros((2, 2), dtype=np.float32)), "right": module.right})
    assert module.left is module.__dict__[alias_name]
    del module.right
    assert "right" not in dict(module.named_parameters())
    left_name = "left"
    setattr(module, left_name, "not a parameter")
    assert "left" not in dict(module.named_parameters())


def test_module_list_numeric_registration() -> None:
    layers = ModuleList([Linear(2, 2), Linear(2, 1)])
    assert len(layers) == 2
    assert layers[0] is layers._modules["0"]
    assert [name for name, _ in layers.named_modules()] == ["", "0", "1"]


def test_layer_shapes_dtypes_and_orientations() -> None:
    linear_layer = Linear(4, 3, dtype=np.float16)
    conv = Conv1D(4, 3, dtype=np.float32)
    assert linear_layer.weight.shape == (3, 4)
    assert conv.weight.shape == (4, 3)
    assert linear_layer.weight.dtype == np.dtype(np.float16)
    x = Tensor.input("x", (2, 4), dtype=np.float32)
    assert linear_layer(x).shape == (2, 3)
    assert conv(x).shape == (2, 3)


def test_layers_preserve_gpu_device_specs() -> None:
    linear_layer = Linear(4, 3, device="gpu")
    conv = Conv1D(4, 3, device="gpu")
    embedding = Embedding(10, 6, device="gpu")
    layer_norm = LayerNorm((4, 6), device="gpu")
    x = Tensor.input("gpu_x", (2, 4), device="gpu")
    ids = Tensor.input("gpu_ids", (2, 4), dtype=np.int64, device="gpu")

    assert linear_layer.bias is not None
    assert conv.bias is not None
    assert linear_layer.weight.device == linear_layer.bias.device == "gpu"
    assert conv.weight.device == conv.bias.device == "gpu"
    assert embedding.weight.device == "gpu"
    assert layer_norm.weight is not None
    assert layer_norm.bias is not None
    assert layer_norm.weight.device == layer_norm.bias.device == "gpu"
    assert linear_layer(x).device == conv(x).device == "gpu"
    assert layer_norm(embedding(ids)).device == "gpu"


@pytest.mark.parametrize(
    "factory",
    [
        lambda: Linear(2, 2, device=cast(Any, "tpu")),
        lambda: LayerNorm(2, device=cast(Any, "tpu")),
        lambda: Embedding(2, 2, device=cast(Any, "tpu")),
    ],
)
def test_layers_reject_devices_outside_cpu_and_gpu(factory: Callable[[], Any]) -> None:
    with pytest.raises(ValueError, match=r"one of \{'cpu', 'gpu'\}"):
        factory()


def test_embedding_and_layer_norm() -> None:
    table = Embedding(10, 6, dtype=np.float16)
    ids = Tensor.input("ids", (2, 4), dtype=np.int64)
    assert table(ids).shape == (2, 4, 6)
    normalized = LayerNorm((4, 6), dtype=np.float16)(table(ids))
    assert normalized.shape == (2, 4, 6)
    assert normalized.dtype == np.dtype(np.float16)


def test_normalization_variants_and_initialization_conventions() -> None:
    x = Tensor.input("norm_x", (2, 6), dtype=np.float16)
    gate = Tensor.input("norm_gate", (2, 6), dtype=np.float16)
    rms = RMSNorm(6, dtype=np.float16)
    gemma = GemmaRMSNorm(6, dtype=np.float16)
    gated = RMSNormGated(6, dtype=np.float16)
    assert rms.weight.node.attrs["value"].tolist() == [1.0] * 6
    assert gemma.weight.node.attrs["value"].tolist() == [0.0] * 6
    assert gated.weight.node.attrs["value"].tolist() == [1.0] * 6
    assert rms(x).shape == gemma(x).shape == gated(x, gate).shape == (2, 6)
    assert rms(x).dtype == gemma(x).dtype == gated(x, gate).dtype == np.dtype(np.float16)


def test_gemma_rmsnorm_builds_gpu_graph() -> None:
    x = Tensor.input("gpu_gemma_x", (2, 6), dtype=np.float32, device="gpu")
    output = GemmaRMSNorm(6, device="gpu")(x)
    assert output.device == "gpu"
    schedule = create_schedule(output, use_cache=False)
    schedule.validate()


def test_initializers_create_requested_constant_tensors() -> None:
    values = (
        uniform((2, 3), -1.0, 1.0, dtype=np.float16),
        normal((2, 3), mean=0.0, std=0.02, dtype=np.float16),
    )
    for value in values:
        assert value.shape == (2, 3)
        assert value.dtype == np.dtype(np.float16)
        assert value.device == "cpu"


def test_attention_shape_and_causal_graph() -> None:
    q = Tensor.input("q", (2, 2, 3, 4), dtype=np.float16)
    k = Tensor.input("k", (2, 2, 5, 4), dtype=np.float16)
    v = Tensor.input("v", (2, 2, 5, 4), dtype=np.float16)
    result = scaled_dot_product_attention(q, k, v, is_causal=True, past_length=2)
    assert result.shape == (2, 2, 3, 4)
    ops = {node.node.op for node in result.topo_sort()}
    assert {GraphOp.GE, GraphOp.WHERE, GraphOp.ARANGE} <= ops
