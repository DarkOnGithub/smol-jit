"""Fixed-shape GPT-2 CPU/C/Triton evidence harness.

This is intentionally a small evidence producer, not a performance framework.
It records host end-to-end timing separately from the common profiling API's
CUDA event timing and never interprets timing as a compiler-selection signal.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from nn.models import GPT, GPT2Runner, GPTConfig

CONFIG = GPTConfig(vocab_size=32, context_length=8, num_layers=2, embd_size=8, num_heads=2)
TOKENS = (1, 2)
SEED = 20260802
WARMUP_COUNT = 1
DEFAULT_DTYPE = np.dtype(np.float32)


def _state(dtype: np.dtype, seed: int = SEED) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    result: dict[str, np.ndarray] = {}
    tied: np.ndarray | None = None
    for name, parameter in GPT(CONFIG, dtype=dtype).state_dict().items():
        if name == "lm_head.weight":
            assert tied is not None
            result[name] = tied
        else:
            value = rng.normal(0.0, 0.05, parameter.shape).astype(dtype)
            result[name] = value
            if name == "transformer.wte.weight":
                tied = value
    return result


def _model(dtype: np.dtype, device: str, state: dict[str, np.ndarray]) -> GPT:
    model = GPT(CONFIG, dtype=dtype, device=device)  # type: ignore[arg-type]
    model.load_state_dict(state)
    return model


def _array(model: GPT, name: str) -> np.ndarray:
    value = model.state_dict()[name].node.attrs["value"]
    return np.asarray(value, dtype=np.float32)


def _reference_step(
    model: GPT, token: int, position: int, keys: list[np.ndarray], values: list[np.ndarray]
) -> np.ndarray:
    x = _array(model, "transformer.wte.weight")[token] + _array(model, "transformer.wpe.weight")[position]
    x = x[None, :]
    for layer in range(CONFIG.num_layers):
        prefix = f"transformer.h.{layer}."

        def parameter(name: str, layer_prefix: str = prefix) -> np.ndarray:
            return _array(model, layer_prefix + name)

        centered = x - x.mean(axis=-1, keepdims=True)
        x_norm = centered / np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + 1e-5)
        x_norm = x_norm * parameter("ln_1.weight") + parameter("ln_1.bias")
        qkv = x_norm @ parameter("attn.c_attn.weight").T + parameter("attn.c_attn.bias")
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(1, 2, 1, 4)
        k = k.reshape(1, 2, 1, 4)
        v = v.reshape(1, 2, 1, 4)
        keys[layer][:, :, position : position + 1, :] = k
        values[layer][:, :, position : position + 1, :] = v
        scores = q @ keys[layer].transpose(0, 1, 3, 2) / np.sqrt(4)
        scores[..., position + 1 :] = -np.inf
        probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        attended = (probabilities @ values[layer]).transpose(0, 2, 1, 3).reshape(1, 8)
        x = x + attended @ parameter("attn.c_proj.weight").T + parameter("attn.c_proj.bias")
        centered = x - x.mean(axis=-1, keepdims=True)
        x_norm = centered / np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + 1e-5)
        x_norm = x_norm * parameter("ln_2.weight") + parameter("ln_2.bias")
        fc = x_norm @ parameter("mlp.c_fc.weight").T + parameter("mlp.c_fc.bias")
        gelu = 0.5 * fc * (1 + np.tanh(np.sqrt(2 / np.pi) * (fc + 0.044715 * fc**3)))
        x = x + gelu @ parameter("mlp.c_proj.weight").T + parameter("mlp.c_proj.bias")
    centered = x - x.mean(axis=-1, keepdims=True)
    x = centered / np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + 1e-5)
    x = x * _array(model, "transformer.ln_f.weight") + _array(model, "transformer.ln_f.bias")
    return x @ _array(model, "lm_head.weight").T


def _runner_cache(runner: GPT2Runner) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    def host(value: object) -> np.ndarray:
        tensor = getattr(value, "tensor", None)
        if tensor is not None:
            detach = getattr(tensor, "detach", lambda: tensor)()
            return np.array(detach.cpu().numpy(), copy=True)
        return np.array(value, copy=True)

    return (
        tuple(host(value) for value in runner.key_cache),
        tuple(host(value) for value in runner.value_cache),
    )


def _max_difference(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.max(np.abs(left.astype(np.float32) - right.astype(np.float32))))


def _cache_difference(
    left: tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]],
    right: tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]],
) -> float:
    return max(
        (_max_difference(a, b) for group_a, group_b in zip(left, right) for a, b in zip(group_a, group_b)),
        default=0.0,
    )


def _target_environment() -> dict[str, object]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("requires CUDA on the target RTX 3070")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("requires exactly one CUDA device")
    name = str(torch.cuda.get_device_name(0))
    capability = tuple(int(value) for value in torch.cuda.get_device_capability(0))
    if name != "NVIDIA GeForce RTX 3070 Laptop GPU" or capability != (8, 6):
        raise RuntimeError(f"requires RTX 3070 Laptop GPU SM86 at cuda:0; found {name} SM{capability}")
    driver = "unknown"
    driver_source = "unavailable"
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=False, timeout=5,
        )
        lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
        if completed.returncode == 0 and lines:
            driver = lines[0]
            driver_source = "nvidia-smi"
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        import triton

        triton_version = getattr(triton, "__version__", None)
    except ImportError:
        triton_version = None
    return {
        "device": "cuda:0",
        "device_name": name,
        "compute_capability": capability,
        "device_count": 1,
        "driver": driver,
        "driver_source": driver_source,
        "cuda": getattr(getattr(torch, "version", None), "cuda", None),
        "torch": getattr(torch, "__version__", None),
        "triton": triton_version,
    }


def _construct(model: GPT, **kwargs: object) -> tuple[GPT2Runner, float]:
    started = time.perf_counter()
    runner = GPT2Runner(model, **kwargs)
    return runner, time.perf_counter() - started


def _synchronize(runner: GPT2Runner) -> None:
    synchronize = getattr(runner.runtime, "synchronize", None)
    if callable(synchronize):
        synchronize()


def _warm_and_measure(
    runner: GPT2Runner, *, profiled: bool = False
) -> tuple[
    list[np.ndarray],
    list[float],
    list[float],
    list[tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]],
    list[Any],
    list[float],
]:
    runner.reset()
    warmup_seconds: list[float] = []
    for token in TOKENS[:WARMUP_COUNT]:
        _synchronize(runner)
        started = time.perf_counter()
        runner.step(token)
        _synchronize(runner)
        warmup_seconds.append(time.perf_counter() - started)
    runner.reset()
    _synchronize(runner)
    logits: list[np.ndarray] = []
    host_seconds: list[float] = []
    caches: list[tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]] = []
    kernel_seconds: list[float] = []
    profiles: list[Any] = []
    for token in TOKENS:
        _synchronize(runner)
        started = time.perf_counter()
        if profiled:
            observation = runner.profile_step(token)
            profile_time = sum(
                timing.duration_ns for graph in observation.graphs for timing in graph.result.kernel_ns
            ) / 1_000_000_000
            profiles.append(observation)
            logits.append(observation.logits)
            kernel_seconds.append(profile_time)
        else:
            logits.append(runner.step(token))
        _synchronize(runner)
        host_seconds.append(time.perf_counter() - started)
        caches.append(_runner_cache(runner))
    return logits, host_seconds, kernel_seconds, caches, profiles, warmup_seconds


def validate_record(record: dict[str, object]) -> None:
    """Validate evidence structure and invariants without timing thresholds."""
    required = {"schema", "environment", "config", "comparisons", "runs"}
    missing = required - record.keys()
    if missing:
        raise ValueError(f"evidence record missing keys: {sorted(missing)}")
    if record["schema"] != "smol-infer-gpt2-gpu-evidence-v1":
        raise ValueError("unsupported evidence schema")
    config = record["config"]
    if not isinstance(config, dict) or config.get("vocab_size") != 32 or config.get("context_length") != 8:
        raise ValueError("evidence config is not the fixed tiny GPT-2 config")
    warmup_ms = record.get("ordinary_first_step_jit_warmup_ms")
    if not isinstance(warmup_ms, (int, float)) or warmup_ms < 0:
        raise ValueError("ordinary JIT warmup timing is missing or invalid")
    runs = record["runs"]
    if not isinstance(runs, dict) or {"c", "triton_off", "triton_auto", "triton_profiled"} - runs.keys():
        raise ValueError("evidence runs are incomplete")
    for name, value in runs.items():
        if not isinstance(value, dict) or value.get("warmup_count") != WARMUP_COUNT:
            raise ValueError(f"invalid warmup policy for {name}")
        if any(float(item) < 0 for item in value.get("host_step_seconds", ())):
            raise ValueError(f"negative timing for {name}")
        if float(value.get("ordinary_first_step_jit_warmup_ms", 0.0)) < 0:
            raise ValueError(f"negative ordinary warmup timing for {name}")

    environment = record["environment"]
    if (
        not isinstance(environment, dict)
        or not isinstance(environment.get("driver"), str)
        or not isinstance(environment.get("driver_source"), str)
        or environment.get("driver_source") not in {"nvidia-smi", "unavailable"}
    ):
        raise ValueError("evidence environment has no honest driver value")
    auto = runs["triton_auto"]
    if not isinstance(auto, dict):
        raise ValueError("invalid Triton auto run")  # noqa: TRY004
    diagnostics = auto.get("diagnostics")
    if not isinstance(diagnostics, dict):
        raise ValueError("Triton auto diagnostics are missing")  # noqa: TRY004
    graphs = diagnostics.get("graphs")
    block_executables = diagnostics.get("block_executables")
    if not isinstance(graphs, dict) or not isinstance(block_executables, (tuple, list)):
        raise ValueError(  # noqa: TRY004
            "Triton diagnostics lack per-executable replay metadata"
        )
    try:
        embed_bytes = int(graphs["embed"]["replay_staging_bytes"])
        head_bytes = int(graphs["head"]["replay_staging_bytes"])
        block_bytes = sum(
            int(entry["replay_staging_bytes"]) * int(entry["executions_per_step"])
            for entry in block_executables
        )
        block_count = len(block_executables)
        expected_counts = tuple(
            sum(
                layer % block_count == index
                for layer in range(int(cast(Any, config["num_layers"])))
            )
            for index in range(block_count)
        )
        actual_counts = tuple(int(entry["executions_per_step"]) for entry in block_executables)
        expected_staging = embed_bytes + block_bytes + head_bytes
        actual_staging = int(diagnostics["replay_staging_bytes_per_step"])
        staged_formula = (
            int(graphs["embed"]["staged_input_bytes"])
            + sum(
                int(entry["staged_input_bytes"]) * int(entry["executions_per_step"])
                for entry in block_executables
            )
            + int(graphs["head"]["staged_input_bytes"])
        )
        stable_bytes = (
            int(graphs["embed"]["stable_input_bytes"])
            + sum(
                int(entry["stable_input_bytes"]) * int(entry["executions_per_step"])
                for entry in block_executables
            )
            + int(graphs["head"]["stable_input_bytes"])
        )
        stable_counts = (
            int(graphs["embed"]["stable_input_count"])
            + sum(
                int(entry["stable_input_count"]) * int(entry["executions_per_step"])
                for entry in block_executables
            )
            + int(graphs["head"]["stable_input_count"])
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("invalid stable/staged replay accounting") from error
    if not block_executables or len(block_executables) != int(cast(Any, config["num_layers"])):
        raise ValueError("GPU block executable count must equal the layer count")
    if actual_counts != expected_counts:
        raise ValueError(
            f"block execution formula mismatch: {actual_counts} != {expected_counts}"
        )
    if actual_staging != expected_staging:
        raise ValueError(
            f"replay staging formula mismatch: {actual_staging} != {expected_staging}"
        )
    if actual_staging != staged_formula:
        raise ValueError(
            f"residual staging formula mismatch: {actual_staging} != {staged_formula}"
        )
    if stable_bytes <= 0 or stable_counts <= 0:
        raise ValueError("stable replay diagnostics are empty")
    if int(auto.get("staging_bytes", -1)) != actual_staging:
        raise ValueError("run staging_bytes must use replay_staging_bytes_per_step")
    if diagnostics.get("replay_enabled_for_step") is not True:
        raise ValueError("replay is not enabled for every graph invocation")
    ordinary = runs["triton_off"]
    if (
        not isinstance(ordinary, dict)
        or not isinstance(ordinary.get("ordinary_first_step_jit_warmup_ms"), (int, float))
        or ordinary["ordinary_first_step_jit_warmup_ms"] < 0
    ):
        raise ValueError("ordinary run JIT warmup timing is missing or invalid")


def run_evidence(*, dtype: np.dtype = DEFAULT_DTYPE, seed: int = SEED) -> dict[str, object]:
    if dtype != np.dtype(np.float32):
        raise ValueError("the mandatory evidence record uses float32")
    environment = _target_environment()
    state = _state(dtype, seed)
    reference_model = _model(dtype, "cpu", state)
    c_runner, c_compile = _construct(_model(dtype, "cpu", state), replay="off")
    off_runner, off_compile = _construct(_model(dtype, "gpu", state), device="gpu", replay="off")
    auto_runner, auto_compile = _construct(_model(dtype, "gpu", state), device="gpu", replay="auto")
    profile_runner, profile_compile = _construct(_model(dtype, "gpu", state), device="gpu", replay="auto")
    runners = (c_runner, off_runner, auto_runner, profile_runner)
    try:
        c_logits, c_host, _, c_caches, _, _c_warmup = _warm_and_measure(c_runner)
        off_logits, off_host, _, off_caches, _, off_warmup = _warm_and_measure(off_runner)
        auto_logits, auto_host, _, auto_caches, _, auto_warmup = _warm_and_measure(auto_runner)
        profile_logits, profile_host, profile_kernel, profile_caches, profiles, profile_warmup = _warm_and_measure(profile_runner, profiled=True)
        reference_keys = [np.zeros((1, 2, 8, 4), dtype=np.float32) for _ in range(CONFIG.num_layers)]
        reference_values = [np.zeros_like(value) for value in reference_keys]
        reference_logits: list[np.ndarray] = []
        reference_caches: list[tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]] = []
        for position, token in enumerate(TOKENS):
            reference_logits.append(_reference_step(reference_model, token, position, reference_keys, reference_values))
            reference_caches.append((tuple(np.array(value, copy=True) for value in reference_keys), tuple(np.array(value, copy=True) for value in reference_values)))

        def maxima(logits: list[np.ndarray], caches: list[tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]]) -> dict[str, float]:
            return {
                "logits": max((_max_difference(a, b) for a, b in zip(logits, reference_logits)), default=0.0),
                "caches": max((_cache_difference(a, b) for a, b in zip(caches, reference_caches)), default=0.0),
            }

        auto_diagnostics = auto_runner.diagnostics
        graphs = auto_diagnostics["graphs"]
        assert isinstance(graphs, dict)
        block_executables = auto_diagnostics["block_executables"]
        assert isinstance(block_executables, tuple)
        replay_enabled = all(
            bool(value["replay_enabled"])
            for value in (
                *(value for value in graphs.values() if isinstance(value, dict)),
                *(value for value in block_executables if isinstance(value, dict)),
            )
        )
        staging_bytes = int(cast(Any, auto_diagnostics["replay_staging_bytes_per_step"]))
        vector_count = sum(
            int(graphs[name]["vector_reduction_kernel_count"])
            for name in ("embed", "head")
        ) + sum(
            int(value["vector_reduction_kernel_count"])
            for value in block_executables
            if isinstance(value, dict)
        )
        run_common = {
            "warmup_count": WARMUP_COUNT,
        }
        record: dict[str, object] = {
            "schema": "smol-infer-gpt2-gpu-evidence-v1",
            "date": time.strftime("%Y-%m-%d", time.gmtime()),
            "seed": seed,
            "environment": environment,
            "config": {"vocab_size": 32, "context_length": 8, "num_layers": CONFIG.num_layers, "embd_size": 8, "num_heads": 2, "dtype": "float32", "static_shapes": True, "tokens": TOKENS},
            "ordinary_first_step_jit_warmup_ms": off_warmup[0] * 1000.0,
            "comparisons": {
                "numpy_vs_c": maxima(c_logits, c_caches),
                "numpy_vs_triton_off": maxima(off_logits, off_caches),
                "numpy_vs_triton_auto": maxima(auto_logits, auto_caches),
                "triton_off_vs_auto": {"logits": max((_max_difference(a, b) for a, b in zip(off_logits, auto_logits)), default=0.0), "caches": max((_cache_difference(a, b) for a, b in zip(off_caches, auto_caches)), default=0.0)},
                "triton_auto_vs_profiled": {"logits": max((_max_difference(a, b) for a, b in zip(auto_logits, profile_logits)), default=0.0), "caches": max((_cache_difference(a, b) for a, b in zip(auto_caches, profile_caches)), default=0.0)},
                "greedy_tokens": {"c": [int(np.argmax(value[0])) for value in c_logits], "triton_off": [int(np.argmax(value[0])) for value in off_logits], "triton_auto": [int(np.argmax(value[0])) for value in auto_logits]},
            },
            "runs": {
                "c": {**run_common, "ordinary_compile_seconds": c_compile, "constructor_compile_seconds": c_compile, "host_step_seconds": c_host, "profiled_cuda_event_seconds": [], "replay_mode": "off", "replay_enabled": False, "staging_bytes": 0, "staging_included": False, "diagnostics": c_runner.diagnostics},
                "triton_off": {**run_common, "ordinary_compile_seconds": off_compile, "constructor_compile_seconds": off_compile, "ordinary_first_step_jit_warmup_ms": off_warmup[0] * 1000.0, "host_step_seconds": off_host, "profiled_cuda_event_seconds": [], "replay_mode": "off", "replay_enabled": False, "staging_bytes": 0, "replay_staging_bytes_per_step": 0, "staging_included": False, "diagnostics": off_runner.diagnostics},
                "triton_auto": {**run_common, "replay_constructor_capture_seconds": auto_compile, "constructor_compile_seconds": auto_compile, "ordinary_step_warmup_seconds": auto_warmup[0], "host_step_seconds": auto_host, "profiled_cuda_event_seconds": [], "replay_mode": "auto", "replay_enabled": replay_enabled, "staging_bytes": staging_bytes, "replay_staging_bytes_per_step": staging_bytes, "staging_included": True, "diagnostics": auto_diagnostics},
                "triton_profiled": {**run_common, "replay_constructor_capture_seconds": profile_compile, "constructor_compile_seconds": profile_compile, "ordinary_step_warmup_seconds": profile_warmup[0], "host_step_seconds": profile_host, "profiled_cuda_event_seconds": profile_kernel, "profile_results": [{"graph": graph.graph, "mode": graph.result.mode, "completed": graph.result.completed, "launch_count": graph.result.launch_count} for observation in profiles for graph in observation.graphs], "replay_mode": "auto", "replay_enabled": replay_enabled, "staging_bytes": staging_bytes, "replay_staging_bytes_per_step": staging_bytes, "staging_included": True, "diagnostics": auto_diagnostics},
            },
            "compiler_observations": {"vector_reduction_kernel_count": vector_count, "dot_selected": tuple(bool(value) for graph in graphs.values() if isinstance(graph, dict) for value in graph["dot_selected"]), "dot_fallback_expected": True},
        }
        validate_record(record)
        return record
    finally:
        for runner in runners:
            runner.close()
            runner.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    try:
        record = run_evidence(seed=args.seed)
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
