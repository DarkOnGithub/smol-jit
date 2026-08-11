"""Deterministic CPU/CUDA evidence for the dense Qwen3.5 text runner.

The harness is intentionally tiny and fixed-shape.  It compares every runner
mode with the restored PyTorch reference, records both planned and actual
replay staging, and validates the JSON before printing it. The detected CUDA
identity is recorded so evidence remains attributable to its environment.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from numbers import Real
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from nn.models import Qwen35, Qwen35Config, Qwen35Runner
from references.models.qwen35.model import InferenceCache, ModelConfig, Qwen3_5

SCHEMA = "smol-infer-qwen35-gpu-evidence-v1"
SEED = 20260809
TOKENS = (3, 7)
TOLERANCE = {"float32": 5e-4, "float16": 5e-2}
LAYERS = (
    "linear_attention",
    "full_attention",
    "linear_attention",
    "full_attention",
)
CONFIG_VALUES: dict[str, object] = {
    "model_type": "qwen3_5_text",
    "architectures": ["Qwen3_5ForCausalLM"],
    "hidden_size": 12,
    "num_attention_heads": 3,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "num_hidden_layers": 4,
    "intermediate_size": 20,
    "vocab_size": 24,
    "max_position_embeddings": 32,
    "layer_types": list(LAYERS),
    "tie_word_embeddings": True,
    "rope_theta": 1000.0,
    "partial_rotary_factor": 0.5,
    "rope_parameters": {"rope_theta": 1000.0, "partial_rotary_factor": 0.5},
    "rms_norm_eps": 1e-6,
    "dtype": "float32",
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 3,
    "linear_value_head_dim": 2,
    "linear_conv_kernel_dim": 4,
}


def _seed_everything(seed: int) -> None:
    """Seed both random libraries used by construction and weight assignment."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _reference_config() -> ModelConfig:
    return ModelConfig(
        n_embed=12,
        n_heads=3,
        n_kv_heads=1,
        n_layer=4,
        n_mlp=20,
        n_vocab=24,
        d_head=8,
        layer_types=list(LAYERS),
        partial_rotary_factor=0.5,
        n_linear_k_heads=2,
        n_linear_v_heads=4,
        d_linear_k=3,
        d_linear_v=2,
        linear_conv_kernel=4,
        tie_word_embeddings=True,
        rope_theta=1000.0,
    )


def _assign_weights(reference: Qwen3_5, seed: int) -> dict[str, np.ndarray]:
    """Assign every reference parameter from one deterministic NumPy stream."""
    rng = np.random.default_rng(seed)
    state: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for name, parameter in cast(Any, reference).named_parameters():
            values = rng.normal(0.0, 0.06, parameter.numel()).reshape(parameter.shape)
            values = np.ascontiguousarray(values, dtype=np.float32)
            parameter.copy_(torch.from_numpy(values))
            state[name.removeprefix("model.language_model.")] = values
    return state


def _engine_model(
    *, dtype: np.dtype, device: str, state: dict[str, np.ndarray]
) -> Qwen35:
    model = Qwen35(
        Qwen35Config.from_dict({**CONFIG_VALUES, "dtype": dtype.name}),
        cache_capacity=5,
        dtype=dtype,
        device=cast(Any, device),
    )
    model.load_state_dict(state)
    return model


def _host(value: object) -> np.ndarray:
    tensor = getattr(value, "tensor", None)
    if tensor is None:
        return np.array(value, copy=True)
    detach = getattr(tensor, "detach", lambda: tensor)()
    return np.array(detach.cpu().numpy(), copy=True)


def _state_snapshot(runner: Qwen35Runner) -> tuple[tuple[np.ndarray, ...], ...]:
    return (
        tuple(_host(value) for value in runner.key_cache),
        tuple(_host(value) for value in runner.value_cache),
        tuple(_host(value) for value in runner.recurrent_state),
        tuple(_host(value) for value in runner.conv_history),
    )


def _state_difference(
    left: tuple[tuple[np.ndarray, ...], ...],
    right: tuple[tuple[np.ndarray, ...], ...],
) -> float:
    return max(
        (
            float(
                np.max(
                    np.abs(a.astype(np.float32) - b.astype(np.float32)),
                    initial=0.0,
                )
            )
            for left_group, right_group in zip(left, right, strict=True)
            for a, b in zip(left_group, right_group, strict=True)
        ),
        default=0.0,
    )


def _state_error(runner: Qwen35Runner, cache: InferenceCache) -> float:
    error = 0.0
    full_index = 0
    linear_index = 0
    for physical, layer_type in enumerate(LAYERS):
        if layer_type == "full_attention":
            reference_item = cast(Any, cache.kv_cache.cache[physical])
            assert reference_item is not None
            key, value = reference_item
            actual_key = _host(runner.key_cache[full_index])[:, :, : runner.position]
            actual_value = _host(runner.value_cache[full_index])[:, :, : runner.position]
            error = max(
                error,
                float(np.max(np.abs(actual_key.astype(np.float32) - key.numpy()), initial=0.0)),
                float(np.max(np.abs(actual_value.astype(np.float32) - value.numpy()), initial=0.0)),
            )
            full_index += 1
        else:
            state = cache.delta_cache.cache[physical]
            history = cache.delta_cache.conv_cache[physical]
            assert state is not None and history is not None
            error = max(
                error,
                float(
                    np.max(
                        np.abs(_host(runner.recurrent_state[linear_index]).astype(np.float32) - state.numpy()),
                        initial=0.0,
                    )
                ),
                float(
                    np.max(
                        np.abs(_host(runner.conv_history[linear_index]).astype(np.float32) - history.numpy()),
                        initial=0.0,
                    )
                ),
            )
            linear_index += 1
    return error


def _dtype_facts(runner: Qwen35Runner, logits: list[np.ndarray]) -> dict[str, object]:
    """Expose the exact output/proposal/state ABI dtypes without identities."""
    return {
        "logits": tuple(sorted({array.dtype.name for array in logits})),
        "key_cache": tuple(sorted({value.dtype.name for value in (_host(item) for item in runner.key_cache)})),
        "value_cache": tuple(sorted({value.dtype.name for value in (_host(item) for item in runner.value_cache)})),
        "recurrent_state": tuple(sorted({value.dtype.name for value in (_host(item) for item in runner.recurrent_state)})),
        "conv_history": tuple(sorted({value.dtype.name for value in (_host(item) for item in runner.conv_history)})),
        "transaction_full": tuple(
            sorted(
                {
                    value.dtype.name
                    for pair in runner._transaction_full
                    for value in (_host(pair[0]), _host(pair[1]))
                }
            )
        ),
        "transaction_linear": tuple(
            sorted(
                {
                    value.dtype.name
                    for pair in runner._transaction_linear
                    for value in (_host(pair[0]), _host(pair[1]))
                }
            )
        ),
    }


def _run(
    runner: Qwen35Runner,
    reference: Qwen3_5,
    reference_config: ModelConfig,
    *,
    profiled: bool,
) -> dict[str, object]:
    runner.reset()
    cache = InferenceCache.alloc(reference_config, 1)
    logits: list[np.ndarray] = []
    state_errors: list[float] = []
    output_errors: list[float] = []
    state_snapshots: list[tuple[tuple[np.ndarray, ...], ...]] = []
    profiles: list[dict[str, object]] = []
    for token in TOKENS:
        with torch.no_grad():
            expected = reference(
                torch.tensor([[token]], dtype=torch.int64), cache=cache
            )[:, -1].detach().numpy()
        if profiled:
            observation = runner.profile_step(token)
            actual = observation.logits
            profiles.extend(
                cast(
                    dict[str, object],
                    {
                        "graph": graph.graph,
                        "mode": graph.result.mode,
                        "completed": graph.result.completed,
                        "launch_count": graph.result.launch_count,
                    },
                )
                for graph in observation.graphs
            )
        else:
            actual = runner.step(token)
        logits.append(np.array(actual, copy=True))
        state_snapshots.append(_state_snapshot(runner))
        state_errors.append(_state_error(runner, cache))
        # Keep an explicit per-step output comparison in the record; this also
        # catches a successful final state with a bad intermediate result.
        output_errors.append(
            float(
                np.max(
                    np.abs(actual.astype(np.float32) - expected.astype(np.float32)),
                    initial=0.0,
                )
            )
        )
    return {
        "logits": logits,
        "state_snapshots": state_snapshots,
        "state_errors": state_errors,
        "logits_max_error": max(output_errors, default=0.0),
        "state_max_error": max(state_errors, default=0.0),
        "max_error": max((*state_errors, *output_errors), default=0.0),
        "profiles": profiles,
        "dtype_facts": _dtype_facts(runner, logits),
    }


def _target_environment() -> dict[str, object]:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("Qwen GPU evidence requires cuda:0")
    capability = tuple(int(item) for item in torch.cuda.get_device_capability(0))
    if len(capability) != 2:
        raise RuntimeError(f"Qwen GPU evidence received invalid capability {capability!r}")
    return {
        "device": "cuda:0",
        "device_name": str(torch.cuda.get_device_name(0)),
        "capability": capability,
        "device_count": int(torch.cuda.device_count()),
        "torch": str(torch.__version__),
        "cuda": getattr(getattr(torch, "version", None), "cuda", None),
    }


def _comparison(left: dict[str, object], right: dict[str, object]) -> dict[str, float]:
    left_logits = cast(list[np.ndarray], left["logits"])
    right_logits = cast(list[np.ndarray], right["logits"])
    return {
        "logits_max_error": max(
            (
                float(
                    np.max(
                        np.abs(a.astype(np.float32) - b.astype(np.float32)),
                        initial=0.0,
                    )
                )
                for a, b in zip(left_logits, right_logits, strict=True)
            ),
            default=0.0,
        ),
        "state_max_error": max(
            _state_difference(left_snapshot, right_snapshot)
            for left_snapshot, right_snapshot in zip(
                cast(
                    list[tuple[tuple[np.ndarray, ...], ...]],
                    left["state_snapshots"],
                ),
                cast(
                    list[tuple[tuple[np.ndarray, ...], ...]],
                    right["state_snapshots"],
                ),
                strict=True,
            )
        ),
    }


def _run_summary(
    runner: Qwen35Runner, result: dict[str, object], *, replay_mode: str, profiled: bool
) -> dict[str, object]:
    diagnostics = runner.diagnostics
    return {
        "replay_mode": replay_mode,
        "profiled": profiled,
        "replay_enabled": bool(diagnostics["replay_enabled_for_step"]),
        "actual_replay_staging_bytes_per_step": int(
            cast(Any, diagnostics["actual_replay_staging_bytes_per_step"])
        ),
        "planned_staged_bytes_per_step": int(
            cast(Any, diagnostics["planned_staged_bytes_per_step"])
        ),
        "state_errors_per_step": result["state_errors"],
        "logits_max_error": result["logits_max_error"],
        "state_max_error": result["state_max_error"],
        "max_error": result["max_error"],
        "dtype_facts": result["dtype_facts"],
        "profile_results": result["profiles"],
        "diagnostics": diagnostics,
    }


_RUN_CONTRACTS = {
    "cpu": ("off", False, False),
    "gpu_replay_off": ("off", False, False),
    "gpu_required": ("required", False, True),
    "gpu_profiled": ("required", True, True),
}
_PROGRAM_SET_FACTS = {
    "full_program_set_count": 1,
    "delta_program_set_count": 1,
    "full_program_set_shared": True,
    "delta_program_set_shared": True,
    "full_arenas": 2,
    "delta_arenas": 2,
    "full_executions_per_step": (1, 1),
    "delta_executions_per_step": (1, 1),
}
_BINDING_KEYS = {
    "inputs",
    "staged_input_count",
    "staged_input_bytes",
    "stable_input_count",
    "stable_input_bytes",
    "direct_input_count",
    "direct_input_bytes",
    "replay_staging_bytes",
}
_COMPARISON_FIELDS = {
    "cpu_vs_reference": {"max_error", "logits_max_error", "state_max_error"},
    "gpu_replay_off_vs_reference": {
        "max_error",
        "logits_max_error",
        "state_max_error",
    },
    "gpu_required_vs_reference": {
        "max_error",
        "logits_max_error",
        "state_max_error",
    },
    "gpu_profiled_vs_reference": {
        "max_error",
        "logits_max_error",
        "state_max_error",
    },
    "gpu_replay_off_vs_required": {"logits_max_error", "state_max_error"},
    "gpu_required_vs_profiled": {"logits_max_error", "state_max_error"},
}
_PROFILE_GRAPHS = (
    "embed_rope",
    "delta_block_0",
    "full_block_1",
    "delta_block_2",
    "full_block_3",
    "head",
)


def _mapping(
    value: object,
    *,
    path: str,
    keys: set[str] | None = None,
) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{path} is malformed")  # noqa: TRY004
    result = cast(dict[str, object], value)
    if keys is not None and set(result) != keys:
        raise ValueError(f"{path} is malformed")
    return result


def _sequence(value: object, *, path: str) -> tuple[object, ...]:
    if not isinstance(value, (tuple, list)):
        raise ValueError(f"{path} is malformed")  # noqa: TRY004
    return tuple(value)


def _reject_object_ids(value: object, path: str = "record") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} contains a non-string key")
            if key.endswith(("_ids", "_object_id")):
                raise ValueError(f"{path}.{key} exposes an object identity")
            _reject_object_ids(child, f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, child in enumerate(value):
            _reject_object_ids(child, f"{path}[{index}]")


def _error_value(value: object, *, path: str, tolerance: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{path} is not a numeric error")  # noqa: TRY004
    result = float(value)
    if not math.isfinite(result) or result < 0 or result > tolerance:
        raise ValueError(f"{path} exceeds evidence tolerance")
    return result


def _nonnegative_int(value: object, *, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{path} is not a non-negative integer")
    return value


def _validate_program_sets(diagnostics: dict[str, object], *, path: str) -> None:
    for name, expected in _PROGRAM_SET_FACTS.items():
        actual = diagnostics.get(name)
        if isinstance(expected, tuple):
            valid = (
                isinstance(actual, (tuple, list))
                and all(type(item) is int for item in actual)
                and tuple(actual) == expected
            )
        else:
            valid = type(actual) is type(expected) and actual == expected
        if not valid:
            raise ValueError(f"{path}.{name} is not deterministic")


def _validate_binding_graph(graph: dict[str, object], *, path: str) -> int:
    names = _sequence(graph.get("input_names"), path=f"{path}.input_names")
    modes = _sequence(
        graph.get("input_binding_modes"), path=f"{path}.input_binding_modes"
    )
    if (
        not names
        or len(names) != len(modes)
        or any(not isinstance(name, str) or not name for name in names)
        or len(set(names)) != len(names)
        or any(mode not in {"STABLE", "STAGED"} for mode in modes)
        or "STABLE" not in modes
        or "STAGED" not in modes
    ):
        raise ValueError(f"{path} input binding modes are malformed")

    stable_names = tuple(
        name for name, mode in zip(names, modes, strict=True) if mode == "STABLE"
    )
    staged_names = tuple(
        name for name, mode in zip(names, modes, strict=True) if mode == "STAGED"
    )
    if tuple(cast(Any, graph.get("stable_input_names", ()))) != stable_names:
        raise ValueError(f"{path}.stable_input_names is not ordered")
    if tuple(cast(Any, graph.get("staged_input_names", ()))) != staged_names:
        raise ValueError(f"{path}.staged_input_names is not ordered")

    binding_value = graph.get("binding_diagnostics")
    if not isinstance(binding_value, dict):
        raise ValueError(f"{path}.binding_diagnostics is missing")  # noqa: TRY004
    binding = _mapping(
        binding_value,
        path=f"{path}.binding_diagnostics",
        keys=_BINDING_KEYS,
    )
    inputs = _sequence(
        binding["inputs"], path=f"{path}.binding_diagnostics.inputs"
    )
    if len(inputs) != len(names):
        raise ValueError(f"{path}.binding_diagnostics.inputs is malformed")

    staged_bytes = 0
    stable_bytes = 0
    for index, value in enumerate(inputs):
        item = _mapping(
            value,
            path=f"{path}.binding_diagnostics.inputs[{index}]",
            keys={"index", "mode", "nbytes", "staged"},
        )
        nbytes = item["nbytes"]
        staged = item["staged"]
        if (
            item["index"] != index
            or item["mode"] != modes[index]
            or isinstance(nbytes, bool)
            or not isinstance(nbytes, int)
            or nbytes <= 0
            or type(staged) is not bool
            or staged is not (modes[index] == "STAGED")
        ):
            raise ValueError(f"{path}.binding_diagnostics input facts are invalid")
        if staged:
            staged_bytes += nbytes
        else:
            stable_bytes += nbytes

    expected = {
        "stable_input_count": len(stable_names),
        "staged_input_count": len(staged_names),
        "direct_input_count": len(stable_names),
        "stable_input_bytes": stable_bytes,
        "staged_input_bytes": staged_bytes,
        "direct_input_bytes": stable_bytes,
        "planned_stable_input_bytes": stable_bytes,
        "planned_staged_input_bytes": staged_bytes,
        "planned_staged_bytes": staged_bytes,
        "replay_staging_bytes": staged_bytes,
        "actual_replay_staging_bytes": staged_bytes,
    }
    for name, value in expected.items():
        if graph.get(name) != value:
            raise ValueError(f"{path}.{name} is inconsistent")
        if name in binding and binding[name] != value:
            raise ValueError(f"{path}.binding_diagnostics totals are inconsistent")
    if graph.get("replay_enabled") is not True:
        raise ValueError(f"{path} replay did not survive")
    return staged_bytes


def _validate_diagnostics(
    diagnostics: dict[str, object],
    *,
    path: str,
    replay_enabled: bool,
) -> None:
    _validate_program_sets(diagnostics, path=path)
    if diagnostics.get("replay_enabled_for_step") is not replay_enabled:
        raise ValueError(f"{path}.replay_enabled_for_step is invalid")

    actual_staging_fields = (
        "actual_replay_staging_bytes_per_step",
        "replay_staging_bytes_per_step",
    )
    planned_staging_fields = (
        "planned_staged_bytes_per_step",
        "planned_replay_staging_bytes_per_step",
    )
    if not replay_enabled:
        if any(diagnostics.get(name) != 0 for name in actual_staging_fields):
            raise ValueError(f"{path} replay-off evidence reports staging")
        return

    graphs = _mapping(
        diagnostics.get("graphs"),
        path=f"{path}.graphs",
        keys={"embed_rope", "full_block", "delta_block", "head"},
    )
    full = _sequence(graphs["full_block"], path=f"{path}.graphs.full_block")
    delta = _sequence(graphs["delta_block"], path=f"{path}.graphs.delta_block")
    if len(full) != 2 or len(delta) != 2:
        raise ValueError(f"{path} physical graph diagnostics are malformed")
    values = (graphs["embed_rope"], *full, *delta, graphs["head"])
    staged = sum(
        _validate_binding_graph(
            _mapping(graph, path=f"{path}.graphs[{index}]"),
            path=f"{path}.graphs[{index}]",
        )
        for index, graph in enumerate(values)
    )
    if any(
        diagnostics.get(name) != staged
        for name in (*actual_staging_fields, *planned_staging_fields)
    ):
        raise ValueError(f"{path} replay staging is not actual=planned")


def _expected_dtype_facts(dtype_name: str) -> dict[str, tuple[str, ...]]:
    state_dtype = "float16" if dtype_name == "float16" else "float32"
    return {
        "logits": (state_dtype,),
        "key_cache": (state_dtype,),
        "value_cache": (state_dtype,),
        "conv_history": (state_dtype,),
        "recurrent_state": ("float32",),
        "transaction_full": (state_dtype,),
        "transaction_linear": tuple(sorted({state_dtype, "float32"})),
    }


def _validate_profile_results(value: object) -> None:
    if not isinstance(value, list) or len(value) != len(TOKENS) * len(_PROFILE_GRAPHS):
        raise ValueError("profiled evidence does not contain every graph invocation")
    required = {"graph", "mode", "completed", "launch_count"}
    for index, raw in enumerate(value):
        item = _mapping(raw, path="profiled evidence", keys=required)
        launch_count = item["launch_count"]
        if (
            item["graph"] != _PROFILE_GRAPHS[index % len(_PROFILE_GRAPHS)]
            or not isinstance(item["mode"], str)
            or not item["mode"]
            or item["completed"] is not True
            or isinstance(launch_count, bool)
            or not isinstance(launch_count, int)
            or launch_count < 0
        ):
            raise ValueError("profiled evidence contains a malformed comparison")


def _validate_run(
    name: str,
    value: object,
    *,
    dtype_name: str,
    tolerance: float,
) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"invalid run {name}")
    run = cast(dict[str, object], value)
    replay_mode, profiled, replay_enabled = _RUN_CONTRACTS[name]
    if run.get("replay_mode") != replay_mode:
        raise ValueError(f"run {name} has the wrong replay mode")
    if run.get("profiled") is not profiled:
        raise ValueError(f"run {name} has the wrong profiling mode")
    if run.get("replay_enabled") is not replay_enabled:
        raise ValueError(f"run {name} has the wrong replay state")

    facts_value = run.get("dtype_facts")
    if not isinstance(facts_value, dict):
        raise TypeError(f"dtype facts are missing for {name}")
    facts = cast(dict[str, object], facts_value)
    for fact_name, expected in _expected_dtype_facts(dtype_name).items():
        if tuple(cast(Any, facts.get(fact_name, ()))) != expected:
            raise ValueError(f"dtype fact {fact_name} is invalid for {name}")

    diagnostics_value = run.get("diagnostics")
    if not isinstance(diagnostics_value, dict):
        raise TypeError(f"diagnostics are missing for {name}")
    diagnostics = cast(dict[str, object], diagnostics_value)
    _validate_diagnostics(
        diagnostics,
        path=f"runs.{name}.diagnostics",
        replay_enabled=replay_enabled,
    )

    actual = _nonnegative_int(
        run.get("actual_replay_staging_bytes_per_step"),
        path=f"runs.{name}.actual_replay_staging_bytes_per_step",
    )
    planned = _nonnegative_int(
        run.get("planned_staged_bytes_per_step"),
        path=f"runs.{name}.planned_staged_bytes_per_step",
    )
    staging_values = (
        diagnostics.get("actual_replay_staging_bytes_per_step"),
        diagnostics.get("replay_staging_bytes_per_step"),
        diagnostics.get("planned_staged_bytes_per_step"),
        diagnostics.get("planned_replay_staging_bytes_per_step"),
    )
    if any(value != expected for value, expected in zip(staging_values, (actual, actual, planned, planned), strict=True)):
        raise ValueError(f"run {name} staging summary disagrees with diagnostics")
    if replay_enabled:
        if actual <= 0 or actual != planned:
            raise ValueError(f"required {name} replay staging did not survive")
    elif actual != 0:
        raise ValueError(f"run {name} replay-off evidence reports staging")

    state_errors = _sequence(
        run.get("state_errors_per_step"),
        path=f"run {name} state error steps",
    )
    if len(state_errors) != len(TOKENS):
        raise ValueError(f"run {name} state error steps are incomplete")
    state_max = max(
        (
            _error_value(
                error,
                path=f"runs.{name}.state_errors_per_step[{index}]",
                tolerance=tolerance,
            )
            for index, error in enumerate(state_errors)
        ),
        default=0.0,
    )
    logits_max = _error_value(
        run.get("logits_max_error"),
        path=f"runs.{name}.logits_max_error",
        tolerance=tolerance,
    )
    reported_state = _error_value(
        run.get("state_max_error"),
        path=f"runs.{name}.state_max_error",
        tolerance=tolerance,
    )
    reported_max = _error_value(
        run.get("max_error"),
        path=f"runs.{name}.max_error",
        tolerance=tolerance,
    )
    if reported_state != state_max or reported_max != max(logits_max, state_max):
        raise ValueError(f"run {name} max errors are inconsistent")

    profile_results = run.get("profile_results")
    if profiled:
        _validate_profile_results(profile_results)
    elif profile_results != []:
        raise ValueError(f"run {name} unexpectedly contains profile results")
    return run


def _validate_comparisons(value: object, *, tolerance: float) -> None:
    comparisons = _mapping(
        value,
        path="evidence comparisons",
        keys=set(_COMPARISON_FIELDS),
    )
    for name, fields in _COMPARISON_FIELDS.items():
        comparison = _mapping(
            comparisons[name],
            path=f"comparison {name}",
            keys=fields,
        )
        logits = _error_value(
            comparison["logits_max_error"],
            path=f"comparisons.{name}.logits_max_error",
            tolerance=tolerance,
        )
        state = _error_value(
            comparison["state_max_error"],
            path=f"comparisons.{name}.state_max_error",
            tolerance=tolerance,
        )
        if "max_error" in fields:
            maximum = _error_value(
                comparison["max_error"],
                path=f"comparisons.{name}.max_error",
                tolerance=tolerance,
            )
            if maximum != max(logits, state):
                raise ValueError(f"comparison {name} max errors are inconsistent")


def _validate_top_level_aliases(
    record: dict[str, object],
    runs: dict[str, dict[str, object]],
    *,
    tolerance: float,
) -> None:
    aliases = {
        "gpu_state_max_error": ("gpu_required", "state_max_error"),
        "replay_enabled": ("gpu_required", "replay_enabled"),
        "replay_staging_bytes_per_step": (
            "gpu_required",
            "actual_replay_staging_bytes_per_step",
        ),
        "planned_staged_bytes_per_step": (
            "gpu_required",
            "planned_staged_bytes_per_step",
        ),
    }
    for alias, (run_name, field) in aliases.items():
        if alias not in record:
            continue
        if alias == "gpu_state_max_error":
            _error_value(record[alias], path=alias, tolerance=tolerance)
        if alias == "replay_enabled" and type(record[alias]) is not bool:
            raise ValueError("top-level replay_enabled is malformed")
        if record[alias] != runs[run_name][field]:
            raise ValueError(f"top-level {alias} disagrees with its run")

    max_errors = record.get("max_errors")
    if max_errors is None:
        return
    if not isinstance(max_errors, dict):
        raise TypeError("top-level max_errors is malformed")
    expected = {
        "cpu_logits": "cpu",
        "gpu_replay_off_logits": "gpu_replay_off",
        "gpu_required_logits": "gpu_required",
        "gpu_profiled_logits": "gpu_profiled",
    }
    values = _mapping(max_errors, path="top-level max_errors", keys=set(expected))
    for alias, run_name in expected.items():
        error = _error_value(
            values[alias], path=f"max_errors.{alias}", tolerance=tolerance
        )
        if error != runs[run_name]["max_error"]:
            raise ValueError(f"top-level max_errors.{alias} disagrees with its run")


def validate_record(record: dict[str, object]) -> None:
    """Validate the deterministic schema and replay-accounting facts."""
    if not isinstance(record, dict):
        raise TypeError("evidence record must be a dictionary")
    required = {"schema", "seed", "environment", "config", "comparisons", "runs"}
    missing = required - record.keys()
    if missing:
        raise ValueError(f"evidence record missing keys: {sorted(missing)}")
    if record["schema"] != SCHEMA:
        raise ValueError("unsupported evidence schema")
    _reject_object_ids(record)

    config = _mapping(record["config"], path="evidence config")
    if (
        config.get("layer_types") != list(LAYERS)
        or config.get("vocab_size") != 24
        or config.get("hidden_size") != 12
    ):
        raise ValueError("evidence config is not the fixed tiny Qwen config")
    dtype_name = config.get("dtype")
    if dtype_name not in TOLERANCE:
        raise ValueError("evidence config has an unsupported dtype")
    dtype_name = cast(str, dtype_name)
    tolerance = TOLERANCE[dtype_name]
    if record.get("tolerance") != tolerance:
        raise ValueError("evidence tolerance does not match the dtype")

    environment = _mapping(record["environment"], path="evidence environment")
    capability = _sequence(
        environment.get("capability"), path="evidence environment capability"
    )
    if len(capability) != 2 or any(not isinstance(item, int) for item in capability):
        raise ValueError("evidence environment has an invalid CUDA capability")

    runs_value = _mapping(
        record["runs"],
        path="evidence runs",
        keys=set(_RUN_CONTRACTS),
    )
    runs = {
        name: _validate_run(
            name,
            runs_value[name],
            dtype_name=dtype_name,
            tolerance=tolerance,
        )
        for name in _RUN_CONTRACTS
    }
    _validate_comparisons(record["comparisons"], tolerance=tolerance)
    _validate_top_level_aliases(record, runs, tolerance=tolerance)


def run_evidence(*, dtype: np.dtype | None = None, seed: int = SEED) -> dict[str, object]:
    if dtype is None:
        dtype = np.dtype(np.float32)
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float16)):
        raise ValueError("evidence dtype must be float16 or float32")
    _seed_everything(seed)
    environment = _target_environment()
    reference_config = _reference_config()
    reference = Qwen3_5(reference_config)
    state = _assign_weights(reference, seed)

    cpu = Qwen35Runner(_engine_model(dtype=dtype, device="cpu", state=state), replay="off")
    gpu_off = Qwen35Runner(
        _engine_model(dtype=dtype, device="gpu", state=state), device="gpu", replay="off"
    )
    gpu_required = Qwen35Runner(
        _engine_model(dtype=dtype, device="gpu", state=state),
        device="gpu",
        replay="required",
    )
    gpu_profiled = Qwen35Runner(
        _engine_model(dtype=dtype, device="gpu", state=state),
        device="gpu",
        replay="required",
    )
    runners = (cpu, gpu_off, gpu_required, gpu_profiled)
    try:
        results = {
            "cpu": _run(cpu, reference, reference_config, profiled=False),
            "gpu_replay_off": _run(gpu_off, reference, reference_config, profiled=False),
            "gpu_required": _run(gpu_required, reference, reference_config, profiled=False),
            "gpu_profiled": _run(gpu_profiled, reference, reference_config, profiled=True),
        }
        summaries = {
            "cpu": _run_summary(cpu, results["cpu"], replay_mode="off", profiled=False),
            "gpu_replay_off": _run_summary(
                gpu_off, results["gpu_replay_off"], replay_mode="off", profiled=False
            ),
            "gpu_required": _run_summary(
                gpu_required, results["gpu_required"], replay_mode="required", profiled=False
            ),
            "gpu_profiled": _run_summary(
                gpu_profiled, results["gpu_profiled"], replay_mode="required", profiled=True
            ),
        }
        comparisons = {
            "cpu_vs_reference": {
                "max_error": results["cpu"]["max_error"],
                "logits_max_error": results["cpu"]["logits_max_error"],
                "state_max_error": results["cpu"]["state_max_error"],
            },
            "gpu_replay_off_vs_reference": {
                "max_error": results["gpu_replay_off"]["max_error"],
                "logits_max_error": results["gpu_replay_off"]["logits_max_error"],
                "state_max_error": results["gpu_replay_off"]["state_max_error"],
            },
            "gpu_required_vs_reference": {
                "max_error": results["gpu_required"]["max_error"],
                "logits_max_error": results["gpu_required"]["logits_max_error"],
                "state_max_error": results["gpu_required"]["state_max_error"],
            },
            "gpu_profiled_vs_reference": {
                "max_error": results["gpu_profiled"]["max_error"],
                "logits_max_error": results["gpu_profiled"]["logits_max_error"],
                "state_max_error": results["gpu_profiled"]["state_max_error"],
            },
            "gpu_replay_off_vs_required": _comparison(
                results["gpu_replay_off"], results["gpu_required"]
            ),
            "gpu_required_vs_profiled": _comparison(
                results["gpu_required"], results["gpu_profiled"]
            ),
        }
        record: dict[str, object] = {
            "schema": SCHEMA,
            "seed": seed,
            "device": "cuda:0",
            "capability": [8, 6],
            "layers": list(LAYERS),
            "tokens": list(TOKENS),
            "environment": environment,
            "config": {
                "hidden_size": 12,
                "head_dim": 8,
                "rotary_dim": 4,
                "vocab_size": 24,
                "layer_types": list(LAYERS),
                "cache_capacity": 5,
                "dtype": dtype.name,
                "tokens": list(TOKENS),
            },
            "comparisons": comparisons,
            "runs": summaries,
            "tolerance": TOLERANCE[dtype.name],
            "max_errors": {
                "cpu_logits": results["cpu"]["max_error"],
                "gpu_replay_off_logits": results["gpu_replay_off"]["max_error"],
                "gpu_required_logits": results["gpu_required"]["max_error"],
                "gpu_profiled_logits": results["gpu_profiled"]["max_error"],
            },
            "gpu_state_max_error": results["gpu_required"]["state_max_error"],
            "replay_enabled": summaries["gpu_required"]["replay_enabled"],
            "replay_staging_bytes_per_step": summaries["gpu_required"][
                "actual_replay_staging_bytes_per_step"
            ],
            "planned_staged_bytes_per_step": summaries["gpu_required"][
                "planned_staged_bytes_per_step"
            ],
        }
        validate_record(record)
        return record
    finally:
        for runner in runners:
            runner.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float32")
    args = parser.parse_args(argv)
    try:
        record = run_evidence(dtype=np.dtype(args.dtype), seed=args.seed)
    except (ImportError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    payload = json.dumps(record, indent=2, sort_keys=True, default=list) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
