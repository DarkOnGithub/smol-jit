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


def _config() -> tuple[Qwen35, ModelConfig]:
    """Compatibility helper returning the fixed float32 engine/reference pair."""
    reference_config = _reference_config()
    return (
        Qwen35(
            Qwen35Config.from_dict(CONFIG_VALUES),
            cache_capacity=5,
            device="cpu",
        ),
        reference_config,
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


def _transfer(model: Qwen35, reference: Qwen3_5) -> None:
    """Copy reference parameters into an engine model with dtype conversion."""
    state = {
        name.removeprefix("model.language_model."): parameter.detach().cpu().numpy()
        for name, parameter in cast(Any, reference).named_parameters()
    }
    model.load_state_dict(state)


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


def _max_state_error(
    runner: Qwen35Runner, cache: InferenceCache, _config: object = None
) -> float:
    """Compatibility alias for the original evidence helper."""
    return _state_error(runner, cache)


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


def _validate_error_fields(
    value: dict[str, object], *, path: str, tolerance: float
) -> None:
    for name, item in value.items():
        if name == "max_error" or name.endswith("_max_error"):
            _error_value(item, path=f"{path}.{name}", tolerance=tolerance)
    per_step = value.get("state_errors_per_step")
    if per_step is not None:
        if not isinstance(per_step, (tuple, list)):
            raise ValueError(f"{path}.state_errors_per_step is malformed")
        for index, item in enumerate(per_step):
            _error_value(
                item,
                path=f"{path}.state_errors_per_step[{index}]",
                tolerance=tolerance,
            )


def _validate_program_set_diagnostics(
    diagnostics: dict[str, object], *, path: str
) -> None:
    expected = {
        "full_program_set_count": 1,
        "delta_program_set_count": 1,
        "full_program_set_shared": True,
        "delta_program_set_shared": True,
        "full_arenas": 2,
        "delta_arenas": 2,
        "full_executions_per_step": (1, 1),
        "delta_executions_per_step": (1, 1),
    }
    for name, expected_value in expected.items():
        if name not in diagnostics:
            raise ValueError(f"{path}.{name} is missing")
        actual = diagnostics[name]
        if isinstance(expected_value, tuple):
            if not isinstance(actual, (tuple, list)) or any(
                type(item) is not int for item in actual
            ) or tuple(actual) != expected_value:
                raise ValueError(f"{path}.{name} is not deterministic")
        elif isinstance(expected_value, bool):
            if type(actual) is not bool or actual is not expected_value:
                raise ValueError(f"{path}.{name} is not deterministic")
        elif type(actual) is not int or actual != expected_value:
            raise ValueError(f"{path}.{name} is not deterministic")


def _validate_binding_graph(graph: dict[str, object], *, path: str) -> int:
    names_value = graph.get("input_names")
    modes_value = graph.get("input_binding_modes")
    if not isinstance(names_value, (tuple, list)) or not isinstance(
        modes_value, (tuple, list)
    ):
        raise ValueError(f"{path} binding names or modes are missing")  # noqa: TRY004
    names = tuple(names_value)
    modes = tuple(modes_value)
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"{path} input names are malformed")
    if len(set(names)) != len(names) or any(
        mode not in {"STABLE", "STAGED"} for mode in modes
    ):
        raise ValueError(f"{path} input binding modes are malformed")
    if len(names) != len(modes) or "STABLE" not in modes or "STAGED" not in modes:
        raise ValueError(f"{path} does not expose both stable and staged inputs")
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
    if graph.get("input_binding_modes") not in (modes, list(modes)):
        raise ValueError(f"{path}.input_binding_modes is malformed")

    binding = graph.get("binding_diagnostics")
    if not isinstance(binding, dict):
        raise ValueError(f"{path}.binding_diagnostics is missing")  # noqa: TRY004
    binding = cast(dict[str, object], binding)
    required_binding_keys = {
        "inputs",
        "staged_input_count",
        "staged_input_bytes",
        "stable_input_count",
        "stable_input_bytes",
        "direct_input_count",
        "direct_input_bytes",
        "replay_staging_bytes",
    }
    if set(binding) != required_binding_keys:
        raise ValueError(f"{path}.binding_diagnostics is malformed")
    inputs = binding["inputs"]
    if not isinstance(inputs, (tuple, list)) or len(inputs) != len(names):
        raise ValueError(f"{path}.binding_diagnostics.inputs is malformed")
    staged_bytes = 0
    stable_bytes = 0
    for index, item in enumerate(inputs):
        if not isinstance(item, dict) or set(item) != {"index", "mode", "nbytes", "staged"}:
            raise ValueError(f"{path}.binding_diagnostics input is malformed")
        if item["index"] != index or item["mode"] != modes[index]:
            raise ValueError(f"{path}.binding_diagnostics input order is invalid")
        if not isinstance(item["nbytes"], int) or isinstance(item["nbytes"], bool):
            raise ValueError(  # noqa: TRY004
                f"{path}.binding_diagnostics nbytes is invalid"
            )
        if item["nbytes"] <= 0 or not isinstance(item["staged"], bool):
            raise ValueError(f"{path}.binding_diagnostics input facts are invalid")
        if item["staged"] is not (modes[index] == "STAGED"):
            raise ValueError(f"{path}.binding_diagnostics staged flag is invalid")
        if item["staged"]:
            staged_bytes += item["nbytes"]
        else:
            stable_bytes += item["nbytes"]

    if (
        binding["staged_input_count"] != len(staged_names)
        or binding["stable_input_count"] != len(stable_names)
        or binding["direct_input_count"] != len(stable_names)
        or binding["staged_input_bytes"] != staged_bytes
        or binding["stable_input_bytes"] != stable_bytes
        or binding["direct_input_bytes"] != stable_bytes
        or binding["replay_staging_bytes"] != staged_bytes
    ):
        raise ValueError(f"{path}.binding_diagnostics totals are inconsistent")

    for name, expected in (
        ("stable_input_count", len(stable_names)),
        ("staged_input_count", len(staged_names)),
        ("direct_input_count", len(stable_names)),
        ("stable_input_bytes", stable_bytes),
        ("staged_input_bytes", staged_bytes),
        ("direct_input_bytes", stable_bytes),
        ("planned_stable_input_bytes", stable_bytes),
        ("planned_staged_input_bytes", staged_bytes),
        ("planned_staged_bytes", staged_bytes),
        ("replay_staging_bytes", staged_bytes),
        ("actual_replay_staging_bytes", staged_bytes),
    ):
        if graph.get(name) != expected:
            raise ValueError(f"{path}.{name} is inconsistent")
    if graph.get("replay_enabled") is not True:
        raise ValueError(f"{path} replay did not survive")
    return staged_bytes


def _validate_gpu_diagnostics(
    diagnostics: dict[str, object], *, path: str, require_graphs: bool
) -> None:
    _validate_program_set_diagnostics(diagnostics, path=path)
    if require_graphs:
        if diagnostics.get("replay_enabled_for_step") is not True:
            raise ValueError(f"{path}.replay_enabled_for_step is false")
        graphs = diagnostics.get("graphs")
        if not isinstance(graphs, dict) or set(graphs) != {
            "embed_rope",
            "full_block",
            "delta_block",
            "head",
        }:
            raise ValueError(f"{path}.graphs are incomplete")
        graphs = cast(dict[str, object], graphs)
        embed = graphs["embed_rope"]
        head = graphs["head"]
        full = graphs["full_block"]
        delta = graphs["delta_block"]
        if not isinstance(embed, dict) or not isinstance(head, dict):
            raise ValueError(f"{path} boundary graph diagnostics are malformed")
        if not isinstance(full, (tuple, list)) or len(full) != 2:
            raise ValueError(f"{path}.full_block diagnostics are malformed")
        if not isinstance(delta, (tuple, list)) or len(delta) != 2:
            raise ValueError(f"{path}.delta_block diagnostics are malformed")
        graphs_to_check = (embed, *full, *delta, head)
        if any(not isinstance(graph, dict) for graph in graphs_to_check):
            raise ValueError(f"{path} physical graph diagnostics are malformed")
        staged = sum(
            _validate_binding_graph(cast(dict[str, object], graph), path=f"{path}.graphs[{index}]")
            for index, graph in enumerate(graphs_to_check)
        )
        actual = diagnostics.get("actual_replay_staging_bytes_per_step")
        planned = diagnostics.get("planned_staged_bytes_per_step")
        if actual != staged or planned != staged or actual != planned:
            raise ValueError(f"{path} replay staging is not actual=planned")
        if diagnostics.get("replay_staging_bytes_per_step") != staged:
            raise ValueError(f"{path}.replay_staging_bytes_per_step is inconsistent")
        if diagnostics.get("planned_replay_staging_bytes_per_step") != staged:
            raise ValueError(f"{path}.planned_replay_staging_bytes_per_step is inconsistent")
    else:
        if diagnostics.get("replay_enabled_for_step") is not False:
            raise ValueError(f"{path}.replay_enabled_for_step is invalid")
        if (
            diagnostics.get("actual_replay_staging_bytes_per_step") != 0
            or diagnostics.get("replay_staging_bytes_per_step") != 0
        ):
            raise ValueError(f"{path} replay-off evidence reports staging")


def _nonnegative_int(value: object, *, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{path} is not a non-negative integer")
    return value


def _validate_run_contract(
    name: str, run: dict[str, object], *, tolerance: float
) -> None:
    contracts = {
        "cpu": ("off", False, False),
        "gpu_replay_off": ("off", False, False),
        "gpu_required": ("required", False, True),
        "gpu_profiled": ("required", True, True),
    }
    replay_mode, profiled, replay_enabled = contracts[name]
    if run.get("replay_mode") != replay_mode:
        raise ValueError(f"run {name} has the wrong replay mode")
    if run.get("profiled") is not profiled:
        raise ValueError(f"run {name} has the wrong profiling mode")
    if run.get("replay_enabled") is not replay_enabled:
        raise ValueError(f"run {name} has the wrong replay state")

    diagnostics = run.get("diagnostics")
    if not isinstance(diagnostics, dict):
        raise TypeError(f"diagnostics are missing for {name}")
    diagnostics = cast(dict[str, object], diagnostics)
    if run.get("replay_enabled") is not diagnostics.get("replay_enabled_for_step"):
        raise ValueError(f"run {name} replay summary disagrees with diagnostics")

    actual = _nonnegative_int(
        run.get("actual_replay_staging_bytes_per_step"),
        path=f"runs.{name}.actual_replay_staging_bytes_per_step",
    )
    planned = _nonnegative_int(
        run.get("planned_staged_bytes_per_step"),
        path=f"runs.{name}.planned_staged_bytes_per_step",
    )
    diagnostic_actual = _nonnegative_int(
        diagnostics.get("actual_replay_staging_bytes_per_step"),
        path=f"runs.{name}.diagnostics.actual_replay_staging_bytes_per_step",
    )
    diagnostic_planned = _nonnegative_int(
        diagnostics.get("planned_staged_bytes_per_step"),
        path=f"runs.{name}.diagnostics.planned_staged_bytes_per_step",
    )
    diagnostic_planned_replay = _nonnegative_int(
        diagnostics.get("planned_replay_staging_bytes_per_step"),
        path=f"runs.{name}.diagnostics.planned_replay_staging_bytes_per_step",
    )
    if (
        actual != diagnostic_actual
        or planned != diagnostic_planned
        or planned != diagnostic_planned_replay
        or actual != diagnostics.get("replay_staging_bytes_per_step")
    ):
        raise ValueError(f"run {name} staging summary disagrees with diagnostics")
    if not replay_enabled and actual != 0:
        raise ValueError(f"run {name} replay-off evidence reports staging")

    state_errors = run.get("state_errors_per_step")
    if not isinstance(state_errors, (tuple, list)) or len(state_errors) != len(TOKENS):
        raise ValueError(f"run {name} state error steps are incomplete")
    state_max = max(
        (
            _error_value(
                item,
                path=f"runs.{name}.state_errors_per_step[{index}]",
                tolerance=tolerance,
            )
            for index, item in enumerate(state_errors)
        ),
        default=0.0,
    )
    logits_max = _error_value(
        run.get("logits_max_error"),
        path=f"runs.{name}.logits_max_error",
        tolerance=tolerance,
    )
    reported_state_max = _error_value(
        run.get("state_max_error"),
        path=f"runs.{name}.state_max_error",
        tolerance=tolerance,
    )
    reported_max = _error_value(
        run.get("max_error"),
        path=f"runs.{name}.max_error",
        tolerance=tolerance,
    )
    if reported_state_max != state_max or reported_max != max(logits_max, state_max):
        raise ValueError(f"run {name} max errors are inconsistent")

    profile_results = run.get("profile_results")
    if profiled:
        if not isinstance(profile_results, list) or len(profile_results) != len(TOKENS) * (
            len(LAYERS) + 2
        ):
            raise ValueError(f"run {name} profile results are incomplete")
    elif profile_results != []:
        raise ValueError(f"run {name} unexpectedly contains profile results")


def validate_record(record: dict[str, object]) -> None:
    """Validate the deterministic schema and the replay accounting facts."""
    if not isinstance(record, dict):
        raise TypeError("evidence record must be a dictionary")
    required = {"schema", "seed", "environment", "config", "comparisons", "runs"}
    missing = required - record.keys()
    if missing:
        raise ValueError(f"evidence record missing keys: {sorted(missing)}")
    if record["schema"] != SCHEMA:
        raise ValueError("unsupported evidence schema")
    _reject_object_ids(record)
    config_value = record["config"]
    if not isinstance(config_value, dict):
        raise ValueError(  # noqa: TRY004
            "evidence config has the wrong layer schedule"
        )
    config = cast(dict[str, object], config_value)
    if config.get("layer_types") != list(LAYERS):
        raise ValueError("evidence config has the wrong layer schedule")
    if config.get("vocab_size") != 24 or config.get("hidden_size") != 12:
        raise ValueError("evidence config is not the fixed tiny Qwen config")
    dtype_name = config.get("dtype")
    if dtype_name not in TOLERANCE:
        raise ValueError("evidence config has an unsupported dtype")
    dtype_name = cast(str, dtype_name)
    if record.get("tolerance") != TOLERANCE[dtype_name]:
        raise ValueError("evidence tolerance does not match the dtype")
    environment_value = record["environment"]
    environment = (
        cast(dict[str, object], environment_value)
        if isinstance(environment_value, dict)
        else None
    )
    capability = environment.get("capability") if environment is not None else None
    if (
        not isinstance(capability, (tuple, list))
        or len(capability) != 2
        or any(not isinstance(item, int) for item in capability)
    ):
        raise ValueError("evidence environment has an invalid CUDA capability")
    runs_value = record["runs"]
    expected_runs = {"cpu", "gpu_replay_off", "gpu_required", "gpu_profiled"}
    if not isinstance(runs_value, dict) or set(runs_value) != expected_runs:
        raise ValueError("evidence runs are incomplete")
    runs = cast(dict[str, object], runs_value)
    tolerance = TOLERANCE[dtype_name]
    for name, value in runs.items():
        if not isinstance(value, dict):
            raise TypeError(f"invalid run {name}")
        run_value = cast(dict[str, object], value)
        _validate_error_fields(run_value, path=f"runs.{name}", tolerance=tolerance)
        if run_value.get("replay_mode") not in {"off", "required"}:
            raise ValueError(f"invalid replay mode for {name}")
        if not isinstance(run_value.get("profiled"), bool):
            raise ValueError(f"invalid profiling flag for {name}")  # noqa: TRY004
        facts = run_value.get("dtype_facts")
        if not isinstance(facts, dict):
            raise TypeError(f"dtype facts are missing for {name}")
        facts = cast(dict[str, object], facts)
        expected_state_dtype = "float16" if dtype_name == "float16" else "float32"
        expected_facts = {
            "logits": (expected_state_dtype,),
            "key_cache": (expected_state_dtype,),
            "value_cache": (expected_state_dtype,),
            "conv_history": (expected_state_dtype,),
            "recurrent_state": ("float32",),
            "transaction_full": (expected_state_dtype,),
            "transaction_linear": tuple(
                sorted(
                    {expected_state_dtype, "float32"}
                )
            ),
        }
        for fact_name, expected in expected_facts.items():
            actual = tuple(cast(Any, facts.get(fact_name, ())))
            if actual != expected:
                raise ValueError(f"dtype fact {fact_name} is invalid for {name}")
        diagnostics = run_value.get("diagnostics")
        if not isinstance(diagnostics, dict):
            raise TypeError(f"diagnostics are missing for {name}")
        diagnostics = cast(dict[str, object], diagnostics)
        _validate_gpu_diagnostics(
            diagnostics,
            path=f"runs.{name}.diagnostics",
            require_graphs=name in {"gpu_required", "gpu_profiled"},
        )
        _validate_run_contract(name, run_value, tolerance=tolerance)

    comparisons_value = record["comparisons"]
    expected_comparisons = {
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
    if not isinstance(comparisons_value, dict) or set(comparisons_value) != set(
        expected_comparisons
    ):
        raise ValueError("evidence comparisons are incomplete")
    comparisons_value = cast(dict[str, object], comparisons_value)
    for name, fields in expected_comparisons.items():
        comparison = comparisons_value[name]
        if not isinstance(comparison, dict) or set(comparison) != fields:
            raise ValueError(f"comparison {name} is malformed")
        comparison = cast(dict[str, object], comparison)
        _validate_error_fields(
            comparison,
            path=f"comparisons.{name}",
            tolerance=tolerance,
        )
        logits_error = _error_value(
            comparison["logits_max_error"],
            path=f"comparisons.{name}.logits_max_error",
            tolerance=tolerance,
        )
        state_error = _error_value(
            comparison["state_max_error"],
            path=f"comparisons.{name}.state_max_error",
            tolerance=tolerance,
        )
        if "max_error" in comparison and _error_value(
            comparison["max_error"],
            path=f"comparisons.{name}.max_error",
            tolerance=tolerance,
        ) != max(logits_error, state_error):
            raise ValueError(f"comparison {name} max errors are inconsistent")

    off = cast(dict[str, object], runs["gpu_replay_off"])
    required_run = cast(dict[str, object], runs["gpu_required"])
    profiled = cast(dict[str, object], runs["gpu_profiled"])
    off_planned = off.get("planned_staged_bytes_per_step")
    if (
        off["replay_enabled"] is not False
        or off["actual_replay_staging_bytes_per_step"] != 0
        or isinstance(off_planned, bool)
        or not isinstance(off_planned, int)
        or off_planned < 0
        or off["actual_replay_staging_bytes_per_step"]
        != cast(dict[str, object], off["diagnostics"])[
            "actual_replay_staging_bytes_per_step"
        ]
    ):
        raise ValueError("GPU replay-off evidence reports replay staging")
    for name, run in (("gpu_required", required_run), ("gpu_profiled", profiled)):
        if run["replay_enabled"] is not True:
            raise ValueError(f"required {name} replay is not enabled")
        actual = run.get("actual_replay_staging_bytes_per_step")
        planned = run.get("planned_staged_bytes_per_step")
        if (
            isinstance(actual, bool)
            or not isinstance(actual, int)
            or actual <= 0
            or actual != planned
            or actual
            != cast(dict[str, object], run["diagnostics"])[
                "actual_replay_staging_bytes_per_step"
            ]
            or planned
            != cast(dict[str, object], run["diagnostics"])[
                "planned_staged_bytes_per_step"
            ]
        ):
            raise ValueError(f"required {name} replay staging did not survive")
    profile_results = profiled.get("profile_results")
    if not isinstance(profile_results, list) or len(profile_results) != len(TOKENS) * (len(LAYERS) + 2):
        raise ValueError("profiled evidence does not contain every graph invocation")
    expected_profile_graphs = (
        "embed_rope",
        "delta_block_0",
        "full_block_1",
        "delta_block_2",
        "full_block_3",
        "head",
    )
    for index, item in enumerate(profile_results):
        if not isinstance(item, dict) or set(item) != {
            "graph",
            "mode",
            "completed",
            "launch_count",
        }:
            raise ValueError("profiled evidence contains a malformed comparison")
        item = cast(dict[str, object], item)
        if item["graph"] != expected_profile_graphs[index % len(expected_profile_graphs)]:
            raise ValueError("profiled evidence graph order is not deterministic")
        if not isinstance(item["mode"], str) or not item["mode"]:
            raise ValueError("profiled evidence mode is malformed")
        if not isinstance(item["completed"], bool) or not item["completed"]:
            raise ValueError("profiled evidence graph did not complete")
        if (
            not isinstance(item["launch_count"], int)
            or isinstance(item["launch_count"], bool)
            or item["launch_count"] < 0
        ):
            raise ValueError("profiled evidence launch count is malformed")

    max_errors = record.get("max_errors")
    if max_errors is not None:
        if not isinstance(max_errors, dict):
            raise TypeError("top-level max_errors is malformed")
        max_errors = cast(dict[str, object], max_errors)
        expected_aliases = {
            "cpu_logits": "cpu",
            "gpu_replay_off_logits": "gpu_replay_off",
            "gpu_required_logits": "gpu_required",
            "gpu_profiled_logits": "gpu_profiled",
        }
        if set(max_errors) != set(expected_aliases):
            raise ValueError("top-level max_errors aliases are incomplete")
        for alias, run_name in expected_aliases.items():
            value = _error_value(
                max_errors[alias],
                path=f"max_errors.{alias}",
                tolerance=tolerance,
            )
            expected_run = cast(dict[str, object], runs[run_name])
            if value != expected_run["max_error"]:
                raise ValueError(f"top-level max_errors.{alias} disagrees with its run")

    top_level_aliases = {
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
    for alias, (run_name, field) in top_level_aliases.items():
        if alias not in record:
            continue
        expected_run = cast(dict[str, object], runs[run_name])
        expected = expected_run[field]
        if alias == "gpu_state_max_error":
            _error_value(record[alias], path=alias, tolerance=tolerance)
        if alias == "replay_enabled" and type(record[alias]) is not bool:
            raise ValueError("top-level replay_enabled is malformed")
        if record[alias] != expected:
            raise ValueError(f"top-level {alias} disagrees with its run")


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
