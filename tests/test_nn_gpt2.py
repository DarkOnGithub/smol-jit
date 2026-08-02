from __future__ import annotations

import numpy as np
import pytest
from backends.backend import DeviceLike

from core import Tensor
from graph.ops import GraphOp
from graph.traversal import topological_order_outputs
from nn.models import GPT, GPTConfig, MLP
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


def _step_inputs(
    model: GPT, batch: int = 2, *, device: DeviceLike = "cpu"
) -> tuple[Tensor, Tensor, tuple[Tensor, ...], tuple[Tensor, ...]]:
    config = model.config
    head_dim = config.embd_size // config.num_heads
    tokens = Tensor.input("tokens", (batch,), dtype=np.int64, device=device)
    position = Tensor.input("position", (), dtype=np.int64, device=device)
    keys = tuple(
        Tensor.input(
            f"key_{layer}",
            (batch, config.num_heads, config.context_length, head_dim),
            device=device,
        )
        for layer in range(config.num_layers)
    )
    values = tuple(
        Tensor.input(
            f"value_{layer}",
            (batch, config.num_heads, config.context_length, head_dim),
            device=device,
        )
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


def test_gpu_gpt2_specs_and_schedule_preserve_device() -> None:
    model = GPT(
        GPTConfig(vocab_size=32, context_length=8, num_layers=2, embd_size=8, num_heads=2),
        device="gpu",
    )
    assert model.device == model.transformer.device == "gpu"
    assert all(parameter.device == "gpu" for parameter in model.state_dict().values())

    tokens, position, keys, values = _step_inputs(model, device="gpu")
    logits, presents = model.forward_step(tokens, position, keys, values)
    assert logits.device == "gpu"
    assert all(output.device == "gpu" for pair in presents for output in pair)
    assert all(input_tensor.device == "gpu" for input_tensor in (tokens, position, *keys, *values))
    outputs = (logits,) + tuple(output for pair in presents for output in pair)
    assert all(node.device == "gpu" for output in outputs for node in output.topo_sort())
    schedule = create_schedule(outputs, use_cache=False)
    schedule.validate()


def test_mlp_uses_shared_device_coherent_gelu_path() -> None:
    config = GPTConfig(vocab_size=32, context_length=8, num_layers=1, embd_size=8, num_heads=2)
    gpu_mlp = MLP(config, device="gpu")
    gpu_output = gpu_mlp(Tensor.input("gpu_mlp", (2, 8), device="gpu"))

    assert GraphOp.WHERE in {node.node.op for node in gpu_output.topo_sort()}
    assert all(node.device == "gpu" for node in gpu_output.topo_sort())

    cpu_mlp = MLP(config)
    cpu_output = cpu_mlp(Tensor.input("cpu_mlp", (2, 8)))
    assert [node.node.op for node in cpu_output.topo_sort()] == [
        node.node.op for node in gpu_output.topo_sort()
    ]


def test_gpu_gpt2_rejects_mixed_token_position_and_cache_devices() -> None:
    model = GPT(
        GPTConfig(vocab_size=32, context_length=8, num_layers=1, embd_size=8, num_heads=2),
        device="gpu",
    )
    tokens, position, keys, values = _step_inputs(model, device="gpu")

    with pytest.raises(ValueError, match="token_ids must be on device 'gpu'"):
        model.forward_step(
            Tensor.input("cpu_tokens", tokens.shape, dtype=np.int64), position, keys, values
        )
    with pytest.raises(ValueError, match="position and token_ids"):
        model.forward_step(
            tokens, Tensor.input("cpu_position", (), dtype=np.int64), keys, values
        )
    mixed_keys = (Tensor.input("cpu_key", keys[0].shape),)
    with pytest.raises(ValueError, match="cache layer 0 must be on device 'gpu'"):
        model.forward_step(tokens, position, mixed_keys, values)


def test_gpt2_rejects_devices_outside_cpu_and_gpu() -> None:
    with pytest.raises(ValueError, match=r"one of \{'cpu', 'gpu'\}"):
        GPT(_tiny_model().config, device="tpu")  # type: ignore[arg-type]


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
