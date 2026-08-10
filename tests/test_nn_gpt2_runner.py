from __future__ import annotations

import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from execution import InputRef
from nn.models import GPT, GPTConfig
from nn.models.gpt2 import Block
from nn.models.gpt2_runner import (
    GPT2Runner,
    GraphExecutable,
    _replace_parameter_inputs,
    sample_logits,
)


def _config() -> GPTConfig:
    return GPTConfig(vocab_size=32, context_length=8, num_layers=2, embd_size=8, num_heads=2)


def test_graph_executable_uses_plan_names_and_rejects_bad_bindings() -> None:
    class FakeExecutable:
        def __init__(self) -> None:
            self.inputs: tuple[object, ...] | None = None
            self.clears = 0

        def run(self, inputs: tuple[object, ...]) -> tuple[object, ...]:
            self.inputs = inputs
            return ("output",)

        def clear(self) -> None:
            self.clears += 1

    schedule = SimpleNamespace(
        buffers=(
            SimpleNamespace(node=SimpleNamespace(name="second")),
            SimpleNamespace(node=SimpleNamespace(name="first")),
        )
    )
    plan = SimpleNamespace(inputs=(InputRef(1, 0), InputRef(0, 1)), constants=())
    fake = FakeExecutable()
    executable = GraphExecutable(
        schedule=schedule,
        plan=plan,
        memory_plan=SimpleNamespace(),
        executable=fake,  # type: ignore[arg-type]
        constants=(),
    )
    assert executable.input_names == ("first", "second")
    assert executable.run([("second", 2), ("first", 1)]) == ("output",)
    assert fake.inputs == (1, 2)
    with pytest.raises(ValueError, match="missing first"):
        executable.run({"second": 2})
    with pytest.raises(ValueError, match="unexpected extra"):
        executable.run({"first": 1, "second": 2, "extra": 3})
    with pytest.raises(ValueError, match="duplicate"):
        executable.run([("first", 1), ("first", 2), ("second", 3)])
    executable.close()
    executable.close()
    assert fake.clears == 1
    with pytest.raises(RuntimeError, match="closed"):
        executable.run({"first": 1, "second": 2})


def test_block_template_parameter_names_are_stable_and_layer_free() -> None:
    block = Block(_config())
    names = _replace_parameter_inputs(block, np.dtype(np.float32))
    assert names == (
        "ln_1.weight",
        "ln_1.bias",
        "attn.c_attn.weight",
        "attn.c_attn.bias",
        "attn.c_proj.weight",
        "attn.c_proj.bias",
        "ln_2.weight",
        "ln_2.bias",
        "mlp.c_fc.weight",
        "mlp.c_fc.bias",
        "mlp.c_proj.weight",
        "mlp.c_proj.bias",
    )
    assert all(parameter.node.op.name == "INPUT" for _, parameter in block.named_parameters())


def test_gpu_block_template_keeps_all_parameter_inputs_on_gpu() -> None:
    block = Block(_config(), device="gpu")
    _replace_parameter_inputs(block, np.dtype(np.float32), device="gpu")
    assert all(parameter.device == "gpu" for _, parameter in block.named_parameters())


def test_runner_rejects_incompatible_gpu_backend_before_binding() -> None:
    class Backend:
        device = "cpu"

    class Runtime:
        selected_device = "gpu"

    model = GPT(_config(), device="gpu")
    with pytest.raises(ValueError, match="backend device"):
        GPT2Runner(model, device="gpu", backend=Backend(), runtime=Runtime())


class _FakeGpuRuntime:
    selected_device = "gpu"

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.clears = 0
        self._torch = None

    def clear(self) -> None:
        self.clears += 1


@pytest.mark.parametrize("error_checks", [False, True])
def test_created_gpu_runtime_aligns_backend_error_checks_and_is_owned(
    monkeypatch: pytest.MonkeyPatch, error_checks: bool
) -> None:
    import backends.triton.runtime as triton_runtime

    created: list[_FakeGpuRuntime] = []

    def create_runtime(**kwargs: object) -> _FakeGpuRuntime:
        runtime = _FakeGpuRuntime(**kwargs)
        created.append(runtime)
        return runtime

    class Backend:
        device = "gpu"
        options = SimpleNamespace(error_checks=error_checks)

    monkeypatch.setattr(triton_runtime, "TorchCudaExecutionRuntime", create_runtime)
    monkeypatch.setattr(GPT2Runner, "_initialize_gpu_storage", lambda self, _shape: None)
    monkeypatch.setattr(GPT2Runner, "_compile_graphs", lambda self, _built: None)
    runner = GPT2Runner(
        GPT(_config(), device="gpu"), device="gpu", backend=Backend()
    )
    assert runner._owns_runtime is True
    assert created[-1].kwargs == {"error_checks": error_checks}
    runner.close()
    assert created[-1].clears == 1
    runner.close()


@pytest.mark.parametrize("error_checks", [False, True])
def test_default_triton_backend_runtime_policy_is_aligned_without_cuda(
    monkeypatch: pytest.MonkeyPatch, error_checks: bool
) -> None:
    import backends.triton.runtime as triton_runtime
    from backends import triton

    class Backend:
        device = "gpu"

        def __init__(self, options: object) -> None:
            self.options = options

    created: list[_FakeGpuRuntime] = []

    def create_runtime(**kwargs: object) -> _FakeGpuRuntime:
        runtime = _FakeGpuRuntime(**kwargs)
        created.append(runtime)
        return runtime

    monkeypatch.setattr(triton, "TritonBackend", Backend)
    monkeypatch.setattr(triton_runtime, "TorchCudaExecutionRuntime", create_runtime)
    monkeypatch.setattr(GPT2Runner, "_initialize_gpu_storage", lambda self, _shape: None)
    monkeypatch.setattr(GPT2Runner, "_compile_graphs", lambda self, _built: None)
    options = triton.TritonOptions(error_checks=error_checks)
    runner = GPT2Runner(
        GPT(_config(), device="gpu"),
        device="gpu",
        triton_options=options,
    )
    assert runner.backend.options.error_checks is error_checks
    assert created[-1].kwargs == {"error_checks": error_checks}
    runner.close()


def test_injected_gpu_runtime_is_borrowed_on_close_and_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    injected = _FakeGpuRuntime()

    class Backend:
        device = "gpu"
        options = SimpleNamespace(error_checks=False)

    monkeypatch.setattr(GPT2Runner, "_initialize_gpu_storage", lambda self, _shape: None)
    monkeypatch.setattr(GPT2Runner, "_compile_graphs", lambda self, _built: None)
    runner = GPT2Runner(
        GPT(_config(), device="gpu"),
        device="gpu",
        backend=Backend(),
        runtime=injected,
    )
    assert runner._owns_runtime is False
    runner.close()
    assert injected.clears == 0

    def fail_compile(self: GPT2Runner, _built: list[GraphExecutable]) -> None:
        raise RuntimeError("synthetic compile failure")

    monkeypatch.setattr(GPT2Runner, "_compile_graphs", fail_compile)
    with pytest.raises(RuntimeError, match="synthetic compile"):
        GPT2Runner(
            GPT(_config(), device="gpu"),
            device="gpu",
            backend=Backend(),
            runtime=injected,
        )
    assert injected.clears == 0


def test_sampling_is_deterministic_and_validates_numerics() -> None:
    logits = np.asarray([0.0, 2.0, 1.0], dtype=np.float32)
    assert sample_logits(logits) == 1
    left = sample_logits(logits, temperature=0.8, top_k=2, rng=np.random.default_rng(7))
    right = sample_logits(logits, temperature=0.8, top_k=2, rng=np.random.default_rng(7))
    assert left == right
    with pytest.raises(ValueError, match="finite"):
        sample_logits(np.asarray([0.0, np.inf]))
    with pytest.raises(ValueError, match="temperature"):
        sample_logits(logits, temperature=-1)
    with pytest.raises(ValueError, match="top_k"):
        sample_logits(logits, top_k=0)


def test_cli_help_is_cheap_and_exposes_current_runner_options() -> None:
    root = __file__.rsplit("/tests/", 1)[0]
    result = subprocess.run(
        [sys.executable, f"{root}/run.py", "--help"],
        cwd=root,
        env={"PYTHONPATH": f"{root}/src"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--max-complexity" in result.stdout
    assert "--replay" in result.stdout


class _FakeGraph:
    def __init__(self, *, kind: str, layer: int = 0, fail: bool = False) -> None:
        self.kind = kind
        self.layer = layer
        self.fail = fail
        self.closed = False
        self.compiled = ()

    def run(self, _bindings: object) -> tuple[np.ndarray, ...]:
        if self.fail:
            raise RuntimeError("synthetic head failure")
        if self.kind == "embed":
            return (np.zeros((1, 8), dtype=np.float32),)
        if self.kind == "block":
            value = float(self.layer + 1)
            return (
                np.zeros((1, 8), dtype=np.float32),
                np.full((1, 2, 1, 4), value, dtype=np.float32),
                np.full((1, 2, 1, 4), -value, dtype=np.float32),
            )
        return (np.arange(32, dtype=np.float32).reshape(1, 32),)

    def close(self) -> None:
        self.closed = True


def _fake_runner() -> GPT2Runner:
    runner = cast(Any, GPT2Runner.__new__(GPT2Runner))
    runner.model = GPT(_config())
    runner.config = runner.model.config
    runner.dtype = np.dtype(np.float32)
    runner._closed = False
    runner._position = 0
    runner.key_cache = tuple(np.zeros((1, 2, 8, 4), dtype=np.float32) for _ in range(2))
    runner.value_cache = tuple(np.zeros_like(cache) for cache in runner.key_cache)
    runner.embed_executable = _FakeGraph(kind="embed")
    runner.block_executables = (_FakeGraph(kind="block", layer=0), _FakeGraph(kind="block", layer=1))
    runner.head_executable = _FakeGraph(kind="head")
    runner._layer_parameters = ({}, {})
    runner._parameter_arrays = {"wte": np.zeros((32, 8), np.float32), "wpe": np.zeros((8, 8), np.float32), "ln_f.weight": np.ones(8, np.float32), "ln_f.bias": np.zeros(8, np.float32), "lm_head": np.zeros((32, 8), np.float32)}
    return runner


def _runner_state(runner: GPT2Runner) -> tuple[int, tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    return (
        runner.position,
        tuple(cache.copy() for cache in runner.key_cache),
        tuple(cache.copy() for cache in runner.value_cache),
    )


def _assert_runner_state_unchanged(
    runner: GPT2Runner,
    before: tuple[int, tuple[np.ndarray, ...], tuple[np.ndarray, ...]],
) -> None:
    position, keys, values = before
    assert runner.position == position
    assert all(np.array_equal(left, right) for left, right in zip(keys, runner.key_cache, strict=True))
    assert all(np.array_equal(left, right) for left, right in zip(values, runner.value_cache, strict=True))


def test_step_commits_cache_atomically_and_reset_clears_state() -> None:
    runner = _fake_runner()
    logits = runner.step(3)
    assert logits.shape == (1, 32)
    assert runner.position == 1
    assert np.all(runner.key_cache[0][:, :, 0, :] == 1)
    assert np.all(runner.value_cache[1][:, :, 0, :] == -2)

    before_keys = tuple(cache.copy() for cache in runner.key_cache)
    before_values = tuple(cache.copy() for cache in runner.value_cache)
    cast(Any, runner.head_executable).fail = True
    with pytest.raises(RuntimeError, match="synthetic head"):
        runner.step(4)
    assert runner.position == 1
    assert all(np.array_equal(left, right) for left, right in zip(before_keys, runner.key_cache, strict=True))
    assert all(np.array_equal(left, right) for left, right in zip(before_values, runner.value_cache, strict=True))
    cast(Any, runner.head_executable).fail = False
    runner.reset()
    assert runner.position == 0
    assert all(np.count_nonzero(cache) == 0 for cache in (*runner.key_cache, *runner.value_cache))
    runner.close()


def test_prefill_preflights_all_tokens_and_capacity_without_mutation() -> None:
    runner = _fake_runner()
    runner.step(1)
    before_invalid = _runner_state(runner)
    with pytest.raises(ValueError, match="must be in"):
        runner.prefill(np.asarray([2, 99], dtype=np.int64))
    _assert_runner_state_unchanged(runner, before_invalid)

    for _ in range(6):
        runner.step(1)
    assert runner.position == 7
    before_capacity = _runner_state(runner)
    with pytest.raises(ValueError, match="exceeds GPT-2 context"):
        runner.prefill(np.asarray([2, 3], dtype=np.int64))
    _assert_runner_state_unchanged(runner, before_capacity)
    runner.close()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"temperature": np.inf}, "temperature"),
        ({"top_k": True}, "top_k"),
        ({"rng": object()}, "rng"),
    ],
)
def test_generate_validates_sampling_options_before_zero_token_prefill(
    kwargs: dict[str, object], message: str
) -> None:
    runner = _fake_runner()
    before = _runner_state(runner)
    with pytest.raises((TypeError, ValueError), match=message):
        runner.generate([1], max_new_tokens=0, **cast(Any, kwargs))
    _assert_runner_state_unchanged(runner, before)
    runner.close()


def test_generate_preflights_total_capacity_and_steps_final_sample() -> None:
    runner = _fake_runner()
    runner.step(1)
    before = _runner_state(runner)
    with pytest.raises(ValueError, match="exceeds GPT-2 context"):
        runner.generate([2], max_new_tokens=7)
    _assert_runner_state_unchanged(runner, before)
    runner.reset()

    generated = runner.generate([1], max_new_tokens=2)
    assert generated.tolist() == [1, 31, 31]
    assert runner.position == 3
    assert np.count_nonzero(runner.key_cache[0][:, :, 2, :]) > 0
    runner.step(2)
    assert runner.position == 4
    runner.close()


def test_generate_streams_each_sample_before_step_and_preserves_return() -> None:
    runner = _fake_runner()
    events: list[tuple[str, int, int]] = []
    generated = runner.generate(
        [1],
        max_new_tokens=2,
        on_token=lambda token: events.append(("callback", token, runner.position)),
    )
    assert generated.tolist() == [1, 31, 31]
    assert events == [("callback", 31, 1), ("callback", 31, 2)]
    assert runner.position == 3

    runner.reset()
    before = _runner_state(runner)
    with pytest.raises(TypeError, match="on_token"):
        runner.generate([1], max_new_tokens=1, on_token=cast(Any, object()))
    _assert_runner_state_unchanged(runner, before)

    callbacks: list[int] = []
    generated = runner.generate([1], max_new_tokens=0, on_token=callbacks.append)
    assert generated.tolist() == [1]
    assert callbacks == []
    runner.close()


def test_generate_callback_errors_propagate_before_generated_step() -> None:
    runner = _fake_runner()
    with pytest.raises(RuntimeError, match="stream failed"):
        runner.generate(
            [1],
            max_new_tokens=1,
            on_token=lambda _token: (_ for _ in ()).throw(RuntimeError("stream failed")),
        )
    assert runner.position == 1
    runner.close()


def _reference_step(model: GPT, token: int, position: int, keys: list[np.ndarray], values: list[np.ndarray]) -> np.ndarray:
    state = model.state_dict()

    def array(key: str) -> np.ndarray:
        return np.asarray(state[key].node.attrs["value"], dtype=np.float32)

    x = array("transformer.wte.weight")[token] + array("transformer.wpe.weight")[position]
    x = x[None, :]
    for layer in range(model.config.num_layers):
        prefix = f"transformer.h.{layer}."

        def parameter(name: str, layer_prefix: str = prefix) -> np.ndarray:
            return array(layer_prefix + name)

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
    x = x * array("transformer.ln_f.weight") + array("transformer.ln_f.bias")
    return x @ array("lm_head.weight").T


@pytest.mark.skipif(shutil.which("clang") is None, reason="requires clang")
def test_tiny_c_runner_reuses_block_program_and_matches_numpy() -> None:
    model = GPT(_config())
    rng = np.random.default_rng(5)
    state = {}
    tied: np.ndarray | None = None
    for key, parameter in model.state_dict().items():
        if key == "lm_head.weight":
            state[key] = tied
        else:
            value = rng.normal(0, 0.1, parameter.shape).astype(np.float32)
            state[key] = value
            if key == "transformer.wte.weight":
                tied = value
    model.load_state_dict(state)
    runner = cast(Any, GPT2Runner(model, replay="off"))
    try:
        assert runner.max_complexity == 100
        assert runner.backend.options.fast_math is True
        block_schedule = runner.block_executables[0].schedule
        assert len(runner.block_executables[0].compiled) == len(block_schedule.kernels)
        assert runner.block_executables[0].program_set is runner.block_executables[1].program_set
        assert runner.block_executables[0].compiled is runner.block_executables[1].compiled
        assert runner.block_executables[0].executable._arena is not runner.block_executables[1].executable._arena
        assert len({id(runner.embed_executable.schedule), id(runner.block_executables[0].schedule), id(runner.head_executable.schedule)}) == 3
        keys = [np.zeros_like(cache) for cache in runner.key_cache]
        values = [np.zeros_like(cache) for cache in runner.value_cache]
        for position, token in enumerate((2, 7)):
            expected = _reference_step(model, token, position, keys, values)
            actual = runner.step(token)
            np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)
            for left, right in zip(runner.key_cache, keys, strict=True):
                np.testing.assert_allclose(left, right, rtol=2e-4, atol=2e-4)
    finally:
        runner.close()


@pytest.mark.skipif(shutil.which("clang") is None, reason="requires clang")
def test_tiny_c_runner_fp16_smoke_matches_fp32_reference() -> None:
    model = GPT(_config(), dtype=np.float16)
    rng = np.random.default_rng(9)
    state: dict[str, np.ndarray] = {}
    tied: np.ndarray | None = None
    for key, parameter in model.state_dict().items():
        if key == "lm_head.weight":
            assert tied is not None
            state[key] = tied
        else:
            value = rng.normal(0, 0.05, parameter.shape).astype(np.float16)
            state[key] = value
            if key == "transformer.wte.weight":
                tied = value
    model.load_state_dict(state)
    runner = GPT2Runner(model, replay="off")
    try:
        keys = [np.zeros_like(cache, dtype=np.float32) for cache in runner.key_cache]
        values = [np.zeros_like(cache, dtype=np.float32) for cache in runner.value_cache]
        for position, token in enumerate((3, 4)):
            expected = _reference_step(model, token, position, keys, values)
            actual = runner.step(token)
            np.testing.assert_allclose(
                actual.astype(np.float32), expected, rtol=8e-2, atol=8e-2
            )
            for actual_key, expected_key in zip(runner.key_cache, keys, strict=True):
                np.testing.assert_allclose(
                    actual_key, expected_key, rtol=8e-2, atol=8e-2
                )
            for actual_value, expected_value in zip(runner.value_cache, values, strict=True):
                np.testing.assert_allclose(
                    actual_value, expected_value, rtol=8e-2, atol=8e-2
                )
    finally:
        runner.close()
