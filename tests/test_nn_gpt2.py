from __future__ import annotations

import numpy as np
import pytest

from core import Tensor
from graph.ops import GraphOp
from graph.traversal import topological_order_outputs
from nn.models import GPT, GPTConfig
from schedule import create_schedule
from schedule.fusion.rangeify import rangeify


def _tiny_model() -> GPT:
    return GPT(
        GPTConfig(
            vocab_size=32,
            context_length=8,
            num_layers=2,
            embd_size=8,
            num_heads=2,
        )
    )


def _step_inputs(model: GPT, batch: int = 2) -> tuple[Tensor, Tensor, tuple[Tensor, ...], tuple[Tensor, ...]]:
    config = model.config
    head_dim = config.embd_size // config.num_heads
    tokens = Tensor.input("tokens", (batch,), dtype=np.int64)
    position = Tensor.input("position", (), dtype=np.int64)
    keys = tuple(
        Tensor.input(f"key_{layer}", (batch, config.num_heads, config.context_length, head_dim))
        for layer in range(config.num_layers)
    )
    values = tuple(
        Tensor.input(f"value_{layer}", (batch, config.num_heads, config.context_length, head_dim))
        for layer in range(config.num_layers)
    )
    return tokens, position, keys, values


def test_config_validation_and_huggingface_mapping() -> None:
    config = GPTConfig(block_size=8, vocab_size=32, num_layers=2, embd_size=8, num_heads=2)
    assert config.context_length == config.block_size == 8
    mapped = GPTConfig.from_hf_config(
        {"n_ctx": 8, "vocab_size": 32, "n_layer": 2, "n_embd": 8, "n_head": 2}
    )
    assert mapped == config
    with pytest.raises(ValueError, match="divisible"):
        GPTConfig(embd_size=7, num_heads=2)
    with pytest.raises(ValueError, match="must agree"):
        GPTConfig(context_length=7, block_size=8)


def test_gpt2_state_tree_shapes_and_tied_head() -> None:
    model = _tiny_model()
    state = model.state_dict()
    assert model.transformer.wte.weight is model.lm_head.weight
    assert state["transformer.wte.weight"].shape == (32, 8)
    assert state["transformer.wpe.weight"].shape == (8, 8)
    assert state["transformer.h.0.attn.c_attn.weight"].shape == (24, 8)
    assert state["transformer.h.0.attn.c_proj.weight"].shape == (8, 8)
    assert state["transformer.h.0.mlp.c_fc.weight"].shape == (32, 8)
    assert state["transformer.h.0.mlp.c_proj.weight"].shape == (8, 32)
    assert state["transformer.ln_f.weight"].shape == (8,)
    assert state["lm_head.weight"].shape == (32, 8)

    replacement = Tensor.tensor(np.ones((32, 8), dtype=np.float32))
    model.load_state_dict(
        {**model.state_dict(), "transformer.wte.weight": replacement, "lm_head.weight": replacement}
    )
    assert model.transformer.wte.weight is model.lm_head.weight


def test_forward_step_shapes_layer_order_and_dynamic_graph() -> None:
    model = _tiny_model()
    tokens, position, keys, values = _step_inputs(model)
    logits, presents = model.forward_step(tokens, position, keys, values)
    assert logits.shape == (2, 32)
    assert len(presents) == 2
    assert [pair[0].shape for pair in presents] == [(2, 2, 1, 4)] * 2
    assert [pair[1].shape for pair in presents] == [(2, 2, 1, 4)] * 2
    ops = {node.node.op for node in logits.topo_sort()}
    assert {GraphOp.GATHER, GraphOp.WHERE, GraphOp.LE, GraphOp.EQ} <= ops


def test_forward_step_outputs_can_be_scheduled() -> None:
    model = _tiny_model()
    tokens, position, keys, values = _step_inputs(model)
    logits, presents = model.forward_step(tokens, position, keys, values)
    outputs = (logits,) + tuple(value for pair in presents for value in pair)
    rangeified = rangeify(tuple(output.node for output in outputs))
    graph_nodes = topological_order_outputs(rangeified.outputs)
    assert len(rangeified.demands) <= len(rangeified.kernel_groups) * len(graph_nodes)
    assert all(
        len({id(demand.node) for demand in group.demands}) == len(group.demands)
        for group in rangeified.kernel_groups
    )
    schedule = create_schedule(outputs, use_cache=False)
    schedule.validate()


@pytest.mark.parametrize(
    ("which", "message"),
    [
        ("layers", "must each contain 2 layers"),
        ("shape", "must have key/value shape"),
        ("dtype", "must use model dtype"),
    ],
)
def test_cache_validation_is_actionable(which: str, message: str) -> None:
    model = _tiny_model()
    tokens, position, keys, values = _step_inputs(model)
    if which == "layers":
        keys = keys[:1]
    elif which == "shape":
        keys = (Tensor.input("bad_key", (2, 2, 7, 4)), keys[1])
    else:
        keys = tuple(key.cast(np.float16) for key in keys)
    with pytest.raises(ValueError, match=message):
        model.forward_step(tokens, position, keys, values)
