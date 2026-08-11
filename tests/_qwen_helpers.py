from __future__ import annotations

import shutil
from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
import pytest
import torch

from backends.c import CBackend, CExecutionRuntime, COptions
from core import Tensor
from execution import build_execution_plan, compile_schedule, prepare
from nn.models.qwen import Qwen35, Qwen35Config
from nn.models.qwen_runner import Qwen35Runner, _cuda_tensor
from references.models.qwen35.model import InferenceCache, ModelConfig, Qwen3_5
from schedule import create_schedule, plan_memory
from schedule.memory import MemoryConstraints

CLANG = shutil.which("clang")


def qwen_config(
    layer_types: Sequence[str], *, torch_dtype: str | None = None
) -> Qwen35Config:
    values: dict[str, object] = {
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "hidden_size": 12,
        "num_attention_heads": 3,
        "num_key_value_heads": 1,
        "num_hidden_layers": len(layer_types),
        "intermediate_size": 20,
        "vocab_size": 24,
        "max_position_embeddings": 16,
        "head_dim": 8,
        "layer_types": list(layer_types),
        "tie_word_embeddings": True,
        "rope_theta": 1000.0,
        "partial_rotary_factor": 0.5,
        "rms_norm_eps": 1e-6,
    }
    if "linear_attention" in layer_types:
        values.update(
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=3,
            linear_value_head_dim=2,
            linear_conv_kernel_dim=4,
        )
    if torch_dtype is not None:
        values["torch_dtype"] = torch_dtype
    return Qwen35Config.from_dict(values)


def qwen_reference(config: Qwen35Config) -> Qwen3_5:
    kernel = config.linear_conv_kernel_dim
    return Qwen3_5(
        ModelConfig(
            n_embed=config.hidden_size,
            n_heads=config.num_attention_heads,
            n_kv_heads=config.num_key_value_heads,
            n_layer=config.num_hidden_layers,
            n_mlp=config.intermediate_size,
            n_vocab=config.vocab_size,
            tie_word_embeddings=config.tie_word_embeddings,
            rope_theta=config.rope_theta,
            rms_norm_eps=config.rms_norm_eps,
            d_head=config.head_dim,
            layer_types=list(config.layer_types),
            partial_rotary_factor=config.partial_rotary_factor,
            n_linear_k_heads=config.linear_num_key_heads,
            n_linear_v_heads=config.linear_num_value_heads,
            d_linear_k=config.linear_key_head_dim,
            d_linear_v=config.linear_value_head_dim,
            linear_conv_kernel=4 if kernel is None else kernel,
        )
    )


def transfer_qwen_weights(
    engine: Qwen35,
    reference: Qwen3_5,
    *,
    seed: int,
    standard_deviation: float,
    norm_standard_deviation: float | None = None,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    state: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            values = rng.normal(
                0.0, standard_deviation, parameter.numel()
            ).reshape(parameter.shape)
            if norm_standard_deviation is not None and name.endswith(
                (
                    "input_layernorm.weight",
                    "post_attention_layernorm.weight",
                    "norm.weight",
                    "q_norm.weight",
                    "k_norm.weight",
                )
            ):
                values = rng.normal(
                    0.0, norm_standard_deviation, parameter.numel()
                ).reshape(parameter.shape)
            values = values.astype(np.float32)
            parameter.copy_(torch.from_numpy(values))
            state[name.removeprefix("model.language_model.")] = values
    engine.load_state_dict(state)
    return state


def transfer_runner_weights(engine: Qwen35, reference: Qwen3_5) -> None:
    transfer_qwen_weights(
        engine, reference, seed=1201, standard_deviation=0.06
    )


def reference_step(
    reference: Qwen3_5, cache: InferenceCache, token: int
) -> np.ndarray:
    with torch.no_grad():
        return reference(torch.tensor([[token]], dtype=torch.int64), cache=cache)[
            :, -1
        ].numpy()


def run_c_graph(
    outputs: tuple[Tensor, ...], values: dict[str, np.ndarray]
) -> tuple[np.ndarray, ...]:
    schedule = create_schedule(outputs)
    memory_plan = plan_memory(schedule, constraints=MemoryConstraints(alignment=16))
    backend = CBackend(COptions(clang_path=CLANG, replay="off"))
    compiled = compile_schedule(schedule, backend=backend)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    constants = tuple(
        np.asarray(schedule.buffers[index].node.attrs["value"])
        for index in memory_plan.external_constant_buffer_ids
    )
    executable = prepare(
        plan,
        schedule=schedule,
        memory_plan=memory_plan,
        runtime=CExecutionRuntime(),
        compiled=compiled,
        backend=backend,
        constants=constants,
    )
    inputs = []
    for index in memory_plan.external_input_buffer_ids:
        name = schedule.buffers[index].node.name
        assert name in values
        inputs.append(values[name])
    try:
        return tuple(np.asarray(value) for value in executable.run(tuple(inputs)))
    finally:
        executable.clear()


def run_c_graph_or_skip(
    outputs: tuple[Tensor, ...], values: dict[str, np.ndarray]
) -> tuple[np.ndarray, ...]:
    if CLANG is None:
        pytest.skip("requires clang for native Qwen Phase 2 evidence")
    return run_c_graph(outputs, values)


def cuda_host(value: object) -> np.ndarray:
    tensor = _cuda_tensor(value, "test buffer")
    return np.asarray(tensor.detach().cpu().numpy())


def assert_qwen_state(
    runner: Qwen35Runner,
    reference_cache: InferenceCache,
    config: Qwen35Config,
    *,
    host: Callable[[object], np.ndarray] = np.asarray,
) -> None:
    full_index = 0
    linear_index = 0
    for physical, layer_type in enumerate(config.layer_types):
        if layer_type == "full_attention":
            item = cast(Any, reference_cache.kv_cache.cache[physical])
            assert item is not None
            key, value = item
            np.testing.assert_allclose(
                host(runner.key_cache[full_index])[:, :, : runner.position],
                key.numpy(),
                rtol=4e-5,
                atol=4e-5,
            )
            np.testing.assert_allclose(
                host(runner.value_cache[full_index])[:, :, : runner.position],
                value.numpy(),
                rtol=4e-5,
                atol=4e-5,
            )
            full_index += 1
        else:
            state = cast(Any, reference_cache.delta_cache.cache[physical])
            history = cast(Any, reference_cache.delta_cache.conv_cache[physical])
            assert state is not None and history is not None
            np.testing.assert_allclose(
                host(runner.recurrent_state[linear_index]),
                state.numpy(),
                rtol=4e-5,
                atol=4e-5,
            )
            np.testing.assert_allclose(
                host(runner.conv_history[linear_index]),
                history.numpy(),
                rtol=4e-5,
                atol=4e-5,
            )
            linear_index += 1
