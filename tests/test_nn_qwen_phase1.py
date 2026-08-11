from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

import nn.models as model_exports
import nn.models.qwen as qwen_module
from core import Tensor
from nn.models.qwen import (
    Qwen35,
    Qwen35Config,
    _Qwen35Block,
    _Qwen35SelfAttention,
)
from schedule import create_schedule

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _qwen_helpers import (
    CLANG,
    qwen_config,
    qwen_reference,
    run_c_graph,
    transfer_qwen_weights,
)

from references.models.qwen35.model import (
    InferenceCache,
    Qwen3_5,
)


def _config(num_layers: int = 1) -> Qwen35Config:
    return qwen_config(
        ["full_attention"] * num_layers, torch_dtype="float32"
    )


def _transfer_weights(
    engine: Qwen35, reference: Qwen3_5
) -> dict[str, np.ndarray]:
    return transfer_qwen_weights(
        engine,
        reference,
        seed=90210,
        standard_deviation=0.08,
        norm_standard_deviation=0.02,
    )


def test_phase1_parameter_names_shapes_and_no_reference_import() -> None:
    config = _config()
    model = Qwen35(config, cache_capacity=5)
    names = model.state_dict()

    assert "lm_head.weight" not in names
    assert names["embed_tokens.weight"].shape == (24, 12)
    assert names["layers.0.self_attn.q_proj.weight"].shape == (48, 12)
    assert names["layers.0.self_attn.k_proj.weight"].shape == (8, 12)
    assert names["layers.0.self_attn.v_proj.weight"].shape == (8, 12)
    assert names["layers.0.self_attn.o_proj.weight"].shape == (12, 24)
    assert names["layers.0.self_attn.q_norm.weight"].shape == (8,)
    assert names["layers.0.self_attn.k_norm.weight"].shape == (8,)
    assert names["layers.0.mlp.gate_proj.weight"].shape == (20, 12)
    assert names["layers.0.mlp.up_proj.weight"].shape == (20, 12)
    assert names["layers.0.mlp.down_proj.weight"].shape == (12, 20)
    assert names["layers.0.input_layernorm.weight"].shape == (12,)
    assert names["layers.0.post_attention_layernorm.weight"].shape == (12,)
    assert names["norm.weight"].shape == (12,)

    source = (ROOT / "src" / "nn" / "models" / "qwen.py").read_text(encoding="utf-8")
    assert "references.models" not in source
    assert "import torch" not in source


def test_phase1_public_api_and_shared_model_rope_boundary() -> None:
    assert set(qwen_module.__all__) == {"Qwen35", "Qwen35Config"}
    assert model_exports.Qwen35 is Qwen35
    assert model_exports.Qwen35Config is Qwen35Config
    for name in (
        "Qwen35Model",
        "Qwen35Block",
        "Qwen35SelfAttention",
        "Qwen35MLP",
        "QwenBlock",
        "QwenFullAttention",
        "QwenMLP",
    ):
        assert not hasattr(model_exports, name)

    model = Qwen35(_config(num_layers=2), cache_capacity=5)
    tokens = Tensor.input("shared_tokens", (1,), dtype=np.int64)
    position = Tensor.input("shared_position", (), dtype=np.int64)
    hidden, cos, sin = model.embed_rope(tokens, position)
    assert not tuple(model.rotary_emb.named_parameters())
    assert cos.node is not sin.node

    key = Tensor.input("shared_k", (1, 1, 5, 8))
    value = Tensor.input("shared_v", (1, 1, 5, 8))
    for index, child in enumerate(model.layers):
        block = cast(_Qwen35Block, child)
        hidden, _, _ = block.forward_step(
            hidden,
            cos,
            sin,
            key,
            value,
            cache_position=position,
        )
        nodes = hidden.topo_sort()
        assert sum(node.node is cos.node for node in nodes) == 1
        assert sum(node.node is sin.node for node in nodes) == 1
        key = Tensor.input(f"shared_k_{index}", (1, 1, 5, 8))
        value = Tensor.input(f"shared_v_{index}", (1, 1, 5, 8))


@pytest.mark.skipif(CLANG is None, reason="requires clang for native differential evidence")
def test_phase1_attention_block_and_logits_match_reference_at_positions_0_and_1() -> None:
    config = _config()
    model = Qwen35(config, cache_capacity=5)
    reference = qwen_reference(config)
    _transfer_weights(model, reference)

    token = Tensor.input("tokens", (1,), dtype=np.int64)
    position = Tensor.input("position", (), dtype=np.int64)
    key_cache = Tensor.input("k", (1, 1, 5, 8))
    value_cache = Tensor.input("v", (1, 1, 5, 8))
    logits, new_keys, new_values, new_states, new_histories = model.forward_step(
        token, position, (key_cache,), (value_cache,)
    )
    assert not new_states and not new_histories
    assert logits.shape == (1, 24)
    assert new_keys[0].shape == (1, 1, 1, 8)
    assert new_values[0].shape == (1, 1, 1, 8)

    engine_keys = np.zeros((1, 1, 5, 8), dtype=np.float32)
    engine_values = np.zeros_like(engine_keys)
    reference_cache = InferenceCache.alloc(reference.config, 1)
    max_logit_error = 0.0
    max_key_error = 0.0
    max_value_error = 0.0
    for index, token_id in enumerate((3, 7)):
        engine_output = run_c_graph(
            (logits, new_keys[0], new_values[0]),
            {
                "tokens": np.asarray([token_id], dtype=np.int64),
                "position": np.asarray(index, dtype=np.int64),
                "k": engine_keys,
                "v": engine_values,
            },
        )
        with torch.no_grad():
            reference_logits = reference(
                torch.tensor([[token_id]], dtype=torch.int64), cache=reference_cache
            )[:, -1, :].numpy()
        reference_item = reference_cache.kv_cache.cache[0]
        assert reference_item is not None
        reference_key, reference_value = cast(
            tuple[torch.Tensor, torch.Tensor], reference_item
        )
        max_logit_error = max(
            max_logit_error, float(np.max(np.abs(engine_output[0] - reference_logits)))
        )
        max_key_error = max(
            max_key_error,
            float(
                np.max(
                    np.abs(engine_output[1] - reference_key[:, :, -1:, :].detach().numpy())
                )
            ),
        )
        max_value_error = max(
            max_value_error,
            float(
                np.max(
                    np.abs(engine_output[2] - reference_value[:, :, -1:, :].detach().numpy())
                )
            ),
        )
        engine_keys[:, :, index : index + 1, :] = engine_output[1]
        engine_values[:, :, index : index + 1, :] = engine_output[2]

    assert max_logit_error < 3e-5
    assert max_key_error < 3e-5
    assert max_value_error < 3e-5


@pytest.mark.skipif(CLANG is None, reason="requires clang for native differential evidence")
def test_phase1_attention_and_block_outputs_match_reference() -> None:
    config = _config()
    model = Qwen35(config, cache_capacity=5)
    reference = qwen_reference(config)
    _transfer_weights(model, reference)
    hidden_values = np.linspace(-0.15, 0.15, 12, dtype=np.float32).reshape(1, 12)
    cache_k = np.zeros((1, 1, 5, 8), dtype=np.float32)
    cache_v = np.zeros_like(cache_k)
    position_value = np.asarray(0, dtype=np.int64)

    block = cast(_Qwen35Block, model.layers[0])
    attention = block.self_attn
    assert isinstance(attention, _Qwen35SelfAttention)
    graph_position = Tensor.input("position", (), dtype=np.int64)
    graph_cos, graph_sin = model.rotary_emb(graph_position)
    attention_output, attention_key, attention_value = run_c_graph(
        attention.forward_step(
            Tensor.input("hidden", (1, 12)),
            graph_cos,
            graph_sin,
            Tensor.input("k", (1, 1, 5, 8)),
            Tensor.input("v", (1, 1, 5, 8)),
            cache_position=graph_position,
        ),
        {"hidden": hidden_values, "position": position_value, "k": cache_k, "v": cache_v},
    )
    reference_cache = InferenceCache.alloc(reference.config, 1)
    hidden = torch.from_numpy(hidden_values).unsqueeze(1)
    with torch.no_grad():
        reference_language_model = cast(Any, reference.model.language_model)
        cos, sin = reference_language_model.rotary_emb(
            torch.zeros((1, 1), dtype=torch.int64), hidden.dtype
        )
        reference_attention = reference_language_model.layers[0].self_attn(
            hidden, cos, sin, reference_cache.kv_cache, 0
        )[:, 0, :].numpy()
    reference_item = reference_cache.kv_cache.cache[0]
    assert reference_item is not None
    reference_key, reference_value = cast(
        tuple[torch.Tensor, torch.Tensor], reference_item
    )
    np.testing.assert_allclose(attention_output, reference_attention, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(attention_key, reference_key.numpy(), rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(attention_value, reference_value.numpy(), rtol=2e-5, atol=2e-5)

    block_output, block_key, block_value = run_c_graph(
        block.forward_step(
            Tensor.input("hidden", (1, 12)),
            graph_cos,
            graph_sin,
            Tensor.input("k", (1, 1, 5, 8)),
            Tensor.input("v", (1, 1, 5, 8)),
            cache_position=graph_position,
        ),
        {"hidden": hidden_values, "position": position_value, "k": cache_k, "v": cache_v},
    )
    reference_block_cache = InferenceCache.alloc(reference.config, 1)
    with torch.no_grad():
        reference_block = reference_language_model.layers[0](
            hidden, cos, sin, reference_block_cache, 0
        )[:, 0, :].numpy()
    block_item = reference_block_cache.kv_cache.cache[0]
    assert block_item is not None
    block_reference_key, block_reference_value = cast(
        tuple[torch.Tensor, torch.Tensor], block_item
    )
    np.testing.assert_allclose(block_output, reference_block, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(block_key, block_reference_key.numpy(), rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(block_value, block_reference_value.numpy(), rtol=2e-5, atol=2e-5)


def test_phase1_gpu_graph_construction_and_schedule() -> None:
    config = _config()
    model = Qwen35(config, cache_capacity=5, device="gpu")
    token = Tensor.input("gpu_tokens", (1,), dtype=np.int64, device="gpu")
    position = Tensor.input("gpu_position", (), dtype=np.int64, device="gpu")
    key = Tensor.input("gpu_k", (1, 1, 5, 8), device="gpu")
    value = Tensor.input("gpu_v", (1, 1, 5, 8), device="gpu")
    logits, keys, values, states, histories = model.forward_step(
        token, position, (key,), (value,)
    )
    assert not states and not histories
    assert logits.device == "gpu"
    assert keys[0].device == values[0].device == "gpu"
    schedule = create_schedule((logits, keys[0], values[0]))
    schedule.validate()
