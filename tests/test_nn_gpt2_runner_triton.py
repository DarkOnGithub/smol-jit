from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nn.models import GPT2Runner
from references.models.gpt2_gpu_evidence import (
    _model,
    _runner_cache,
    _state,
    _target_environment,
    run_evidence,
    validate_record,
)


def _require_target() -> None:
    try:
        _target_environment()
    except (ImportError, RuntimeError) as error:
        pytest.skip(str(error))


def test_evidence_schema_rejects_missing_required_run() -> None:
    with pytest.raises(ValueError, match="missing keys"):
        validate_record({"schema": "smol-infer-gpt2-gpu-evidence-v1"})


def test_evidence_schema_accepts_corrected_warmup_and_driver_metadata() -> None:
    graph = {
        "replay_staging_bytes": 0,
        "replay_enabled": True,
        "staged_input_bytes": 0,
        "stable_input_bytes": 1,
        "stable_input_count": 1,
    }
    block_entries = [
        {
            "replay_staging_bytes": 0,
            "executions_per_step": 1,
            "staged_input_bytes": 0,
            "stable_input_bytes": 1,
            "stable_input_count": 1,
        },
        {
            "replay_staging_bytes": 0,
            "executions_per_step": 1,
            "staged_input_bytes": 0,
            "stable_input_bytes": 1,
            "stable_input_count": 1,
        },
    ]
    diagnostics = {
        "graphs": {"embed": graph, "block": graph, "head": graph},
        "block_executables": block_entries,
        "replay_staging_bytes_per_step": 0,
        "replay_enabled_for_step": True,
    }
    run = {"warmup_count": 1, "host_step_seconds": [0.0]}
    record = {
        "schema": "smol-infer-gpt2-gpu-evidence-v1",
        "environment": {"driver": "unknown", "driver_source": "unavailable"},
        "config": {"vocab_size": 32, "context_length": 8, "num_layers": 2},
        "ordinary_first_step_jit_warmup_ms": 0.0,
        "comparisons": {},
        "runs": {
            "c": run,
            "triton_off": {**run, "ordinary_first_step_jit_warmup_ms": 0.0},
            "triton_auto": {**run, "staging_bytes": 0, "diagnostics": diagnostics},
            "triton_profiled": run,
        },
    }
    validate_record(record)
    assert isinstance(record["ordinary_first_step_jit_warmup_ms"], float)
    assert isinstance(record["environment"]["driver"], str)
    assert isinstance(record["environment"]["driver_source"], str)


def test_tiny_gpu_evidence_matches_all_paths_on_target() -> None:
    _require_target()
    record = run_evidence()
    validate_record(record)
    comparisons = record["comparisons"]
    assert isinstance(comparisons, dict)
    assert comparisons["greedy_tokens"]["c"] == comparisons["greedy_tokens"]["triton_off"]
    assert comparisons["greedy_tokens"]["c"] == comparisons["greedy_tokens"]["triton_auto"]
    assert comparisons["triton_off_vs_auto"]["logits"] < 2e-4
    assert comparisons["triton_auto_vs_profiled"]["logits"] < 2e-4
    runs = record["runs"]
    assert runs["triton_auto"]["replay_enabled"] is True
    assert runs["triton_auto"]["diagnostics"]["replay_enabled_for_step"] is True
    assert runs["triton_auto"]["staging_bytes"] > 0
    diagnostics = runs["triton_auto"]["diagnostics"]
    graphs = diagnostics["graphs"]
    block_bytes = diagnostics["block_executables"]
    expanded = (
        graphs["embed"]["replay_staging_bytes"]
        + sum(
            block_bytes[layer]["replay_staging_bytes"]
            for layer in range(record["config"]["num_layers"])
        )
        + graphs["head"]["replay_staging_bytes"]
    )
    assert diagnostics["replay_staging_bytes_per_step"] == expanded
    assert diagnostics["replay_staging_bytes_per_step"] == 128
    assert diagnostics["block_executions_per_step"] == (1, 1)
    assert diagnostics["block_executable_count"] == record["config"]["num_layers"]
    assert diagnostics["block_program_set_shared"] is True
    assert graphs["block"]["executions_per_step"] == record["config"]["num_layers"]
    assert graphs["block"]["replay_staging_bytes_per_step"] == 80
    assert [entry["replay_staging_bytes"] for entry in block_bytes] == [40, 40]
    assert graphs["embed"]["staged_input_count"] == 2
    assert graphs["embed"]["staged_input_bytes"] == 16
    assert graphs["embed"]["stable_input_count"] == 2
    assert graphs["embed"]["stable_input_bytes"] == 1280
    assert all(entry["staged_input_count"] == 2 for entry in block_bytes)
    assert all(entry["staged_input_bytes"] == 40 for entry in block_bytes)
    assert all(entry["stable_input_count"] == 14 for entry in block_bytes)
    assert all(entry["stable_input_bytes"] == 4000 for entry in block_bytes)
    assert graphs["head"]["staged_input_count"] == 1
    assert graphs["head"]["staged_input_bytes"] == 32
    assert graphs["head"]["stable_input_count"] == 3
    assert graphs["head"]["stable_input_bytes"] == 1088
    assert diagnostics["replay_staging_bytes_per_step"] > (
        graphs["embed"]["replay_staging_bytes"]
        + block_bytes[0]["replay_staging_bytes"]
        + graphs["head"]["replay_staging_bytes"]
    )
    assert runs["triton_auto"]["staging_bytes"] == diagnostics["replay_staging_bytes_per_step"]
    assert runs["triton_auto"]["replay_staging_bytes_per_step"] == 128
    assert runs["triton_off"]["ordinary_compile_seconds"] >= 0
    assert isinstance(runs["triton_off"]["ordinary_first_step_jit_warmup_ms"], (int, float))
    assert isinstance(record["ordinary_first_step_jit_warmup_ms"], (int, float))
    environment = record["environment"]
    assert isinstance(environment["driver"], str)
    assert environment["driver"]
    assert environment["driver_source"] == "nvidia-smi"
    assert record["compiler_observations"]["vector_reduction_kernel_count"] > 0


def test_profiled_replay_runner_preserves_replay_and_matches_ordinary() -> None:
    _require_target()
    state = _state(np.dtype(np.float32), seed=17)
    runner = GPT2Runner(_model(np.dtype(np.float32), "gpu", state), device="gpu", replay="auto")
    try:
        ordinary = runner.step(1)
        ordinary_cache = _runner_cache(runner)
        before = runner.diagnostics
        runner.reset()
        profiled = runner.profile_step(1)
        profiled_cache = _runner_cache(runner)
        after = runner.diagnostics
        np.testing.assert_allclose(ordinary, profiled.logits, rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(ordinary_cache[0][0], profiled_cache[0][0], rtol=2e-4, atol=2e-4)
        assert all(graph.result.mode == "per_kernel" for graph in profiled.graphs)
        assert before["graphs"]["embed"]["replay_enabled"] is True
        assert after["graphs"]["embed"]["replay_enabled"] is True
    finally:
        runner.close()
        runner.close()


def test_required_replay_captures_one_stable_parameter_set_per_gpu_layer() -> None:
    _require_target()
    state = _state(np.dtype(np.float32), seed=23)
    runner = GPT2Runner(_model(np.dtype(np.float32), "gpu", state), device="gpu", replay="required")
    typed_runner = cast(Any, runner)
    try:
        assert runner.block_executables is not None
        assert len(runner.block_executables) == 2
        assert len({id(executable.program_set) for executable in runner.block_executables}) == 1
        assert all(executable.executable.replay_enabled for executable in runner.block_executables)
        first_stable = runner.block_executables[0].executable._stable_inputs
        second_stable = runner.block_executables[1].executable._stable_inputs
        assert len(first_stable) == len(second_stable) == 14
        first_plan = runner.block_executables[0]
        staged_names = {
            name
            for name, mode in zip(
                first_plan.input_names,
                first_plan.plan.input_binding_modes,
                strict=True,
            )
            if mode.name == "STAGED"
        }
        assert staged_names == {"hidden", "position"}
        assert any(value is typed_runner.key_cache[0] for value in first_stable)
        assert any(value is typed_runner.value_cache[0] for value in first_stable)
        assert any(value is typed_runner.key_cache[1] for value in second_stable)
        assert any(value is typed_runner.value_cache[1] for value in second_stable)
        assert any(left is not right for left, right in zip(first_stable, second_stable, strict=True))
        assert runner.embed_executable is not None and runner.embed_executable.executable.replay_enabled
        assert runner.head_executable is not None and runner.head_executable.executable.replay_enabled
        logits = runner.step(1)
        assert logits.shape == (1, 32)
    finally:
        runner.close()


def test_required_replay_rejects_cross_layer_and_same_shape_cache_rebinding() -> None:
    _require_target()
    import torch

    state = _state(np.dtype(np.float32), seed=29)
    runner = GPT2Runner(_model(np.dtype(np.float32), "gpu", state), device="gpu", replay="required")
    typed_runner = cast(Any, runner)
    try:
        assert runner.block_executables is not None
        executable = runner.block_executables[0].executable
        stable_values = iter(executable._stable_inputs)
        bindings: list[object] = []
        key_input_index: int | None = None
        for ref, mode in zip(executable._plan.inputs, executable._plan.input_binding_modes, strict=True):
            if mode.name == "STABLE":
                value = next(stable_values)
                bindings.append(value)
                if value is typed_runner.key_cache[0]:
                    key_input_index = ref.input_index
            else:
                bindings.append(typed_runner._token_buffer)
        assert key_input_index is not None

        cross_layer = list(bindings)
        cross_layer[key_input_index] = typed_runner.key_cache[1]
        with pytest.raises(ValueError, match="STABLE binding is not the prepare-time adapter"):
            executable._validate_stable_run_bindings(tuple(cross_layer))

        replacement = runner._adapt_cuda_tensor(
            torch.empty_like(typed_runner.key_cache[0].tensor), writable=True
        )
        same_shape = list(bindings)
        same_shape[key_input_index] = replacement
        with pytest.raises(ValueError, match="STABLE binding is not the prepare-time adapter"):
            executable._validate_stable_run_bindings(tuple(same_shape))
    finally:
        runner.close()


def test_required_replay_reset_preserves_cache_storage_and_zeroes_contents() -> None:
    _require_target()
    state = _state(np.dtype(np.float32), seed=31)
    runner = GPT2Runner(_model(np.dtype(np.float32), "gpu", state), device="gpu", replay="required")
    typed_runner = cast(Any, runner)
    try:
        runner.step(1)
        cache_adapters = (*typed_runner.key_cache, *typed_runner.value_cache)
        signatures = tuple(typed_runner.runtime.physical_signature(cache) for cache in cache_adapters)
        runner.reset()
        synchronize = getattr(runner.runtime, "synchronize", None)
        if callable(synchronize):
            synchronize()
        assert cache_adapters == (*typed_runner.key_cache, *typed_runner.value_cache)
        assert signatures == tuple(typed_runner.runtime.physical_signature(cache) for cache in cache_adapters)
        keys, values = _runner_cache(runner)
        assert all(np.count_nonzero(cache) == 0 for cache in (*keys, *values))
        assert runner.position == 0
    finally:
        runner.close()
