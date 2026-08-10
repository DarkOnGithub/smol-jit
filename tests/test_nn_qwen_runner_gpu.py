from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from test_nn_qwen_runner import _config, _reference, _reference_step, _transfer

from nn.models import Qwen35, Qwen35Runner
from nn.models.qwen_runner import _cuda_tensor
from references.models.qwen35.model import InferenceCache


def _require_sm86() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        pytest.skip("Qwen GPU evidence requires CUDA cuda:0")
    if tuple(torch.cuda.get_device_capability(0)) != (8, 6):
        pytest.skip("Qwen GPU evidence requires SM86")


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 1
    or tuple(torch.cuda.get_device_capability(0)) != (8, 6),
    reason="Qwen GPU tests require cuda:0 SM86",
)


def _host(value: object) -> np.ndarray:
    tensor = _cuda_tensor(value, "test buffer")
    return np.asarray(tensor.detach().cpu().numpy())


def _assert_state(runner: Qwen35Runner, cache: InferenceCache, config: Any) -> None:
    full_index = 0
    linear_index = 0
    for physical, layer_type in enumerate(config.layer_types):
        if layer_type == "full_attention":
            item = cast(Any, cache.kv_cache.cache[physical])
            assert item is not None
            key, value = item
            np.testing.assert_allclose(
                _host(runner.key_cache[full_index])[:, :, : runner.position],
                key.numpy(),
                rtol=4e-5,
                atol=4e-5,
            )
            np.testing.assert_allclose(
                _host(runner.value_cache[full_index])[:, :, : runner.position],
                value.numpy(),
                rtol=4e-5,
                atol=4e-5,
            )
            full_index += 1
        else:
            state = cast(Any, cache.delta_cache.cache[physical])
            history = cast(Any, cache.delta_cache.conv_cache[physical])
            assert state is not None and history is not None
            np.testing.assert_allclose(
                _host(runner.recurrent_state[linear_index]), state.numpy(), rtol=4e-5, atol=4e-5
            )
            np.testing.assert_allclose(
                _host(runner.conv_history[linear_index]), history.numpy(), rtol=4e-5, atol=4e-5
            )
            linear_index += 1


def _assert_gpu_references_released(runner: Qwen35Runner) -> None:
    assert runner.embed_executable is None
    assert runner.head_executable is None
    assert runner.full_executables == ()
    assert runner.delta_executables == ()
    assert runner._full_program_set is None
    assert runner._delta_program_set is None
    assert runner._gpu_program_sets == {}
    assert runner._gpu_block_executables == {}
    assert runner._gpu_parameter_bindings == ()
    assert runner._gpu_block_templates == {}
    assert runner._gpu_block_stable_nodes == {}
    assert runner._full_layer_bindings == ()
    assert runner._delta_layer_bindings == ()
    assert runner._parameter_arrays == {}
    assert runner._full_layer_parameters == ()
    assert runner._delta_layer_parameters == ()
    assert runner._compiled_specs == []
    assert runner._program_set_records == []
    assert runner._parameter_buffers == {}
    assert runner._constant_buffers == []
    assert runner._cuda_tensors == []
    assert runner._token_buffer is None
    assert runner._position_buffer is None
    assert runner.key_cache == ()
    assert runner.value_cache == ()
    assert runner.recurrent_state == ()
    assert runner.conv_history == ()
    assert runner._transaction_full == ()
    assert runner._transaction_linear == ()
    assert runner.backend is None
    assert runner.runtime is None
    assert runner._torch is None


def test_gpu_off_required_profile_and_cpu_reference_parity() -> None:
    _require_sm86()
    config = _config(["linear_attention", "full_attention", "linear_attention", "full_attention"])
    reference = _reference(config)
    cpu_model = Qwen35(config, cache_capacity=5)
    _transfer(cpu_model, reference)
    gpu_off_model = Qwen35(config, cache_capacity=5, device="gpu")
    _transfer(gpu_off_model, reference)
    gpu_required_model = Qwen35(config, cache_capacity=5, device="gpu")
    _transfer(gpu_required_model, reference)
    cpu = Qwen35Runner(cpu_model, replay="off")
    gpu_off = Qwen35Runner(gpu_off_model, device="gpu", replay="off")
    gpu_required = Qwen35Runner(gpu_required_model, device="gpu", replay="required")
    caches = [InferenceCache.alloc(reference.config, 1) for _ in range(3)]
    try:
        off_diagnostics = gpu_off.diagnostics
        assert off_diagnostics["actual_replay_staging_bytes_per_step"] == 0
        assert off_diagnostics["replay_staging_bytes_per_step"] == 0

        diagnostics = gpu_required.diagnostics
        assert diagnostics["replay_enabled_for_step"] is True
        assert diagnostics["actual_replay_staging_bytes_per_step"] == 336
        assert diagnostics["replay_staging_bytes_per_step"] == 336
        assert diagnostics["planned_staged_bytes_per_step"] == 336
        assert diagnostics["planned_replay_staging_bytes_per_step"] == 336
        assert diagnostics["full_program_set_count"] == 1
        assert diagnostics["delta_program_set_count"] == 1
        assert diagnostics["full_program_set_shared"] is True
        assert diagnostics["delta_program_set_shared"] is True
        assert diagnostics["full_arenas"] == 2
        assert diagnostics["delta_arenas"] == 2
        assert diagnostics["full_executions_per_step"] == (1, 1)
        assert diagnostics["delta_executions_per_step"] == (1, 1)

        def assert_bindings(
            graph: dict[str, object],
            *,
            names: tuple[str, ...],
            modes: tuple[str, ...],
            input_bytes: tuple[int, ...],
            stable_bytes: int,
            staged_bytes: int,
        ) -> None:
            assert graph["input_names"] == names
            assert graph["input_binding_modes"] == modes
            assert graph["stable_input_names"] == tuple(
                name for name, mode in zip(names, modes, strict=True) if mode == "STABLE"
            )
            assert graph["staged_input_names"] == tuple(
                name for name, mode in zip(names, modes, strict=True) if mode == "STAGED"
            )
            assert graph["stable_input_bytes"] == stable_bytes
            assert graph["staged_input_bytes"] == staged_bytes
            assert graph["planned_stable_input_bytes"] == stable_bytes
            assert graph["planned_staged_input_bytes"] == staged_bytes
            binding = cast(dict[str, object], graph["binding_diagnostics"])
            inputs = cast(tuple[dict[str, object], ...], binding["inputs"])
            assert tuple(item["nbytes"] for item in inputs) == input_bytes
            assert tuple(item["mode"] for item in inputs) == modes
            assert tuple(item["staged"] for item in inputs) == tuple(
                mode == "STAGED" for mode in modes
            )
            assert tuple(item["index"] for item in inputs) == tuple(range(len(names)))
            assert binding["stable_input_count"] == modes.count("STABLE")
            assert binding["staged_input_count"] == modes.count("STAGED")
            assert binding["stable_input_bytes"] == stable_bytes
            assert binding["staged_input_bytes"] == staged_bytes
            assert binding["direct_input_count"] == modes.count("STABLE")
            assert binding["direct_input_bytes"] == stable_bytes
            assert binding["replay_staging_bytes"] == staged_bytes
            assert binding == {
                "inputs": inputs,
                "staged_input_count": modes.count("STAGED"),
                "staged_input_bytes": staged_bytes,
                "stable_input_count": modes.count("STABLE"),
                "stable_input_bytes": stable_bytes,
                "direct_input_count": modes.count("STABLE"),
                "direct_input_bytes": stable_bytes,
                "replay_staging_bytes": staged_bytes,
            }

        embed = cast(dict[str, object], cast(dict[str, object], diagnostics["graphs"])["embed_rope"])
        assert_bindings(
            embed,
            names=("embed_tokens.weight", "token", "position"),
            modes=("STABLE", "STAGED", "STAGED"),
            input_bytes=(1152, 8, 8),
            stable_bytes=1152,
            staged_bytes=16,
        )
        full_names = (
            "hidden",
            "position",
            "input_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.q_norm.weight",
            "cos",
            "sin",
            "key_cache",
            "self_attn.k_proj.weight",
            "self_attn.k_norm.weight",
            "value_cache",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "post_attention_layernorm.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        )
        full_modes = (
            "STAGED",
            "STAGED",
            "STABLE",
            "STABLE",
            "STABLE",
            "STAGED",
            "STAGED",
            "STABLE",
            "STABLE",
            "STABLE",
            "STABLE",
            "STABLE",
            "STABLE",
            "STABLE",
            "STABLE",
            "STABLE",
            "STABLE",
        )
        delta_names = (
            "hidden",
            "state",
            "linear_attn.A_log",
            "input_layernorm.weight",
            "linear_attn.in_proj_a.weight",
            "linear_attn.dt_bias",
            "history",
            "linear_attn.in_proj_qkv.weight",
            "linear_attn.conv1d.weight",
            "linear_attn.in_proj_b.weight",
            "linear_attn.norm.weight",
            "linear_attn.in_proj_z.weight",
            "linear_attn.out_proj.weight",
            "post_attention_layernorm.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        )
        delta_modes = ("STAGED",) + ("STABLE",) * 16
        graphs = cast(dict[str, object], diagnostics["graphs"])
        for graph in cast(tuple[dict[str, object], ...], graphs["full_block"]):
            assert_bindings(
                graph,
                names=full_names,
                modes=full_modes,
                input_bytes=(48, 8, 48, 2304, 32, 16, 16, 160, 384, 32, 160, 384, 1152, 48, 960, 960, 960),
                stable_bytes=7584,
                staged_bytes=88,
            )
        for graph in cast(tuple[dict[str, object], ...], graphs["delta_block"]):
            assert_bindings(
                graph,
                names=delta_names,
                modes=delta_modes,
                input_bytes=(48, 96, 16, 48, 192, 16, 240, 960, 320, 192, 8, 384, 384, 48, 960, 960, 960),
                stable_bytes=5784,
                staged_bytes=48,
            )
        head = cast(dict[str, object], graphs["head"])
        assert_bindings(
            head,
            names=("hidden", "norm.weight", "embed_tokens.weight"),
            modes=("STAGED", "STABLE", "STABLE"),
            input_bytes=(48, 48, 1152),
            stable_bytes=1200,
            staged_bytes=48,
        )

        expected = _reference_step(reference, caches[0], 3)
        required_profile = gpu_required.profile_step(3)
        cpu_first = cpu.step(3)
        off_first = gpu_off.step(3)
        np.testing.assert_allclose(cpu_first, expected, rtol=4e-5, atol=4e-5)
        np.testing.assert_allclose(off_first, expected, rtol=4e-5, atol=4e-5)
        np.testing.assert_allclose(required_profile.logits, expected, rtol=4e-5, atol=4e-5)
        np.testing.assert_allclose(off_first, required_profile.logits, rtol=4e-5, atol=4e-5)
        _reference_step(reference, caches[1], 3)
        _reference_step(reference, caches[2], 3)
        _assert_state(gpu_off, caches[1], config)
        _assert_state(gpu_required, caches[2], config)

        expected = _reference_step(reference, caches[0], 7)
        cpu_second = cpu.step(7)
        off_second = gpu_off.step(7)
        required_ordinary = gpu_required.step(7)
        np.testing.assert_allclose(cpu_second, expected, rtol=4e-5, atol=4e-5)
        np.testing.assert_allclose(off_second, expected, rtol=4e-5, atol=4e-5)
        np.testing.assert_allclose(required_ordinary, expected, rtol=4e-5, atol=4e-5)
        np.testing.assert_allclose(off_second, required_ordinary, rtol=4e-5, atol=4e-5)
        _reference_step(reference, caches[1], 7)
        _reference_step(reference, caches[2], 7)
        _assert_state(gpu_off, caches[1], config)
        _assert_state(gpu_required, caches[2], config)
        assert gpu_required.diagnostics["replay_enabled_for_step"] is True
        assert len(required_profile.graphs) == 6
        gpu_required.close()
        _assert_gpu_references_released(gpu_required)
    finally:
        cpu.close()
        gpu_off.close()
        gpu_required.close()
