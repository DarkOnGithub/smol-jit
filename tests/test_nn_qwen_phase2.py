from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from core import Tensor
from nn.models.qwen import (
    Qwen35,
    Qwen35Config,
    _Qwen35LinearBlock,
    _stable_softplus,
)
from schedule import create_schedule

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _qwen_helpers import (
    CLANG,
    qwen_config,
    qwen_reference,
    run_c_graph_or_skip,
    transfer_qwen_weights,
)

from references.models.qwen35.model import InferenceCache, Qwen3_5


def _config() -> Qwen35Config:
    return qwen_config(
        ["linear_attention", "full_attention"]
    )


def _transfer_weights(engine: Qwen35, reference: Qwen3_5) -> None:
    transfer_qwen_weights(
        engine, reference, seed=7102, standard_deviation=0.07
    )


def test_stable_softplus_extremes_use_existing_tensor_composites() -> None:
    values = np.asarray([-1000.0, -100.0, -1.0, 0.0, 1.0, 1000.0], dtype=np.float32)
    output = run_c_graph_or_skip(
        (_stable_softplus(Tensor.input("softplus", values.shape)),),
        {"softplus": values},
    )[0]
    np.testing.assert_allclose(output, np.logaddexp(0.0, values), rtol=2e-6, atol=2e-6)


def test_phase2_parameter_names_shapes_and_engine_is_reference_free() -> None:
    model = Qwen35(_config(), cache_capacity=5)
    names = model.state_dict()
    expected = {
        "layers.0.linear_attn.in_proj_qkv.weight": (20, 12),
        "layers.0.linear_attn.in_proj_z.weight": (8, 12),
        "layers.0.linear_attn.in_proj_b.weight": (4, 12),
        "layers.0.linear_attn.in_proj_a.weight": (4, 12),
        "layers.0.linear_attn.out_proj.weight": (12, 8),
        "layers.0.linear_attn.conv1d.weight": (20, 1, 4),
        "layers.0.linear_attn.A_log": (4,),
        "layers.0.linear_attn.dt_bias": (4,),
        "layers.0.linear_attn.norm.weight": (2,),
    }
    for name, shape in expected.items():
        assert names[name].shape == shape
    assert "layers.1.self_attn.q_proj.weight" in names
    source = (ROOT / "src" / "nn" / "models" / "qwen.py").read_text()
    assert "references.models" not in source
    assert "import torch" not in source


def test_phase2_linear_block_matches_reference_state_and_history() -> None:
    config = _config()
    model = Qwen35(config, cache_capacity=5)
    reference = qwen_reference(config)
    _transfer_weights(model, reference)
    block = cast(_Qwen35LinearBlock, model.layers[0])
    hidden = np.linspace(-0.2, 0.2, 12, dtype=np.float32).reshape(1, 12)
    state = np.zeros((1, 4, 3, 2), dtype=np.float32)
    history = np.zeros((1, 20, 3), dtype=np.float32)
    block_output, block_state, block_history = run_c_graph_or_skip(
        block.forward_step(
            Tensor.input("hidden", (1, 12)),
            Tensor.input("state", (1, 4, 3, 2), dtype=np.float32),
            Tensor.input("history", (1, 20, 3)),
        ),
        {"hidden": hidden, "state": state, "history": history},
    )
    reference_cache = InferenceCache.alloc(reference.config, 1)
    with torch.no_grad():
        reference_language_model = cast(Any, reference.model.language_model)
        reference_output = reference_language_model.layers[0](
            torch.from_numpy(hidden).unsqueeze(1),
            torch.zeros((1, 1, 4), dtype=torch.float32),
            torch.zeros((1, 1, 4), dtype=torch.float32),
            reference_cache,
            0,
        )[:, 0, :].numpy()
    reference_state = reference_cache.delta_cache.cache[0]
    reference_history = reference_cache.delta_cache.conv_cache[0]
    assert reference_state is not None and reference_history is not None
    np.testing.assert_allclose(block_output, reference_output, rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(block_state, reference_state.numpy(), rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(block_history, reference_history.numpy(), rtol=3e-5, atol=3e-5)


@pytest.mark.skipif(CLANG is None, reason="requires clang for native differential evidence")
def test_phase2_mixed_logits_and_every_state_proposal_match_for_two_tokens() -> None:
    config = _config()
    model = Qwen35(config, cache_capacity=5)
    reference = qwen_reference(config)
    _transfer_weights(model, reference)
    engine_keys = np.zeros((1, 1, 5, 8), dtype=np.float32)
    engine_values = np.zeros_like(engine_keys)
    engine_states = np.zeros((1, 4, 3, 2), dtype=np.float32)
    engine_histories = np.zeros((1, 20, 3), dtype=np.float32)
    reference_cache = InferenceCache.alloc(reference.config, 1)
    max_errors = np.zeros(5, dtype=np.float64)

    token = Tensor.input("token", (1,), dtype=np.int64)
    position = Tensor.input("position", (), dtype=np.int64)
    full_key = Tensor.input("full_key", (1, 1, 5, 8))
    full_value = Tensor.input("full_value", (1, 1, 5, 8))
    linear_state = Tensor.input("linear_state", (1, 4, 3, 2), dtype=np.float32)
    linear_history = Tensor.input("linear_history", (1, 20, 3))
    graph_result = model.forward_step(
        token,
        position,
        (full_key,),
        (full_value,),
        (linear_state,),
        (linear_history,),
    )
    graph_outputs = (
        graph_result[0],
        graph_result[1][0],
        graph_result[2][0],
        graph_result[3][0],
        graph_result[4][0],
    )
    for index, token_id in enumerate((3, 7)):
        engine_output = run_c_graph_or_skip(
            graph_outputs,
            {
                "token": np.asarray([token_id], dtype=np.int64),
                "position": np.asarray(index, dtype=np.int64),
                "full_key": engine_keys,
                "full_value": engine_values,
                "linear_state": engine_states,
                "linear_history": engine_histories,
            },
        )
        with torch.no_grad():
            reference_logits = reference(
                torch.tensor([[token_id]], dtype=torch.int64), cache=reference_cache
            )[:, -1, :].numpy()
        full_item = cast(Any, reference_cache.kv_cache.cache[1])
        reference_state = cast(Any, reference_cache.delta_cache.cache[0])
        reference_history = cast(Any, reference_cache.delta_cache.conv_cache[0])
        assert full_item is not None and reference_state is not None and reference_history is not None
        reference_key, reference_value = full_item
        expected = (
            reference_logits,
            reference_key[:, :, -1:, :].numpy(),
            reference_value[:, :, -1:, :].numpy(),
            reference_state.numpy(),
            reference_history.numpy(),
        )
        for error_index, (actual, wanted) in enumerate(zip(engine_output, expected, strict=True)):
            max_errors[error_index] = max(
                max_errors[error_index], float(np.max(np.abs(actual - wanted)))
            )
        engine_keys[:, :, index : index + 1, :] = engine_output[1]
        engine_values[:, :, index : index + 1, :] = engine_output[2]
        engine_states = engine_output[3]
        engine_histories = engine_output[4]

    assert np.all(max_errors < 4e-5), max_errors.tolist()


def test_phase2_gpu_mixed_graph_construction_and_schedule() -> None:
    model = Qwen35(_config(), cache_capacity=5, device="gpu")
    outputs = model.forward_step(
        Tensor.input("gpu_token", (1,), dtype=np.int64, device="gpu"),
        Tensor.input("gpu_position", (), dtype=np.int64, device="gpu"),
        (Tensor.input("gpu_key", (1, 1, 5, 8), device="gpu"),),
        (Tensor.input("gpu_value", (1, 1, 5, 8), device="gpu"),),
        (Tensor.input("gpu_state", (1, 4, 3, 2), dtype=np.float32, device="gpu"),),
        (Tensor.input("gpu_history", (1, 20, 3), device="gpu"),),
    )
    schedule = create_schedule(
        (
            outputs[0],
            outputs[1][0],
            outputs[2][0],
            outputs[3][0],
            outputs[4][0],
        )
    )
    schedule.validate()
