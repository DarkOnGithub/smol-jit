from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from nn.models import Qwen35Runner, qwen_runner
from nn.models.qwen import Qwen35, Qwen35Config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from references.models.qwen35.model import InferenceCache, ModelConfig, Qwen3_5


def _config(layer_types: list[str] | None = None) -> Qwen35Config:
    layers = ["linear_attention", "full_attention"] if layer_types is None else layer_types
    return Qwen35Config.from_dict(
        {
            "architectures": ["Qwen3_5ForCausalLM"],
            "model_type": "qwen3_5_text",
            "hidden_size": 12,
            "num_attention_heads": 3,
            "num_key_value_heads": 1,
            "num_hidden_layers": len(layers),
            "intermediate_size": 20,
            "vocab_size": 24,
            "max_position_embeddings": 16,
            "head_dim": 8,
            "layer_types": layers,
            "tie_word_embeddings": True,
            "rope_theta": 1000.0,
            "partial_rotary_factor": 0.5,
            "rms_norm_eps": 1e-6,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 3,
            "linear_value_head_dim": 2,
            "linear_conv_kernel_dim": 4,
        }
    )


def _reference(config: Qwen35Config) -> Qwen3_5:
    return Qwen3_5(
        ModelConfig(
            n_embed=config.hidden_size,
            n_heads=config.num_attention_heads,
            n_kv_heads=config.num_key_value_heads,
            n_layer=config.num_hidden_layers,
            n_mlp=config.intermediate_size,
            n_vocab=config.vocab_size,
            rope_theta=config.rope_theta,
            rms_norm_eps=config.rms_norm_eps,
            d_head=config.head_dim,
            layer_types=list(config.layer_types),
            partial_rotary_factor=config.partial_rotary_factor,
            n_linear_k_heads=config.linear_num_key_heads,
            n_linear_v_heads=config.linear_num_value_heads,
            d_linear_k=config.linear_key_head_dim,
            d_linear_v=config.linear_value_head_dim,
            linear_conv_kernel=cast(int, config.linear_conv_kernel_dim),
        )
    )


def _transfer(model: Qwen35, reference: Qwen3_5) -> None:
    rng = np.random.default_rng(1201)
    state: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            values = rng.normal(0.0, 0.06, parameter.numel()).reshape(parameter.shape)
            values = values.astype(np.float32)
            parameter.copy_(torch.from_numpy(values))
            state[name.removeprefix("model.language_model.")] = values
    model.load_state_dict(state)


def _snapshot(runner: Qwen35Runner) -> tuple[tuple[np.ndarray, ...], ...]:
    return (
        tuple(cache.copy() for cache in runner.key_cache),
        tuple(cache.copy() for cache in runner.value_cache),
        tuple(state.copy() for state in runner.recurrent_state),
        tuple(history.copy() for history in runner.conv_history),
    )


def _bare_runner_for_close(runtime: object, *, owns_runtime: bool) -> Qwen35Runner:
    runner = object.__new__(Qwen35Runner)
    runner._closed = False
    runner._owns_runtime = owns_runtime
    runner.runtime = runtime
    runner.device = "cpu"
    runner.embed_executable = None
    runner.full_executables = ()
    runner.delta_executables = ()
    runner.head_executable = None
    runner._full_program_set = None
    runner._delta_program_set = None
    return runner


def _bare_runner_for_preflight(
    config: Qwen35Config, *, cache_capacity: int
) -> Qwen35Runner:
    runner = object.__new__(Qwen35Runner)
    runner._closed = False
    runner._poisoned = False
    runner.config = config
    runner.cache_capacity = cache_capacity
    runner._position = 0
    return runner


def _reference_step(
    reference: Qwen3_5, cache: InferenceCache, token: int
) -> np.ndarray:
    with torch.no_grad():
        return reference(torch.tensor([[token]], dtype=torch.int64), cache=cache)[:, -1].numpy()


def _assert_reference_state(
    runner: Qwen35Runner, reference_cache: InferenceCache, config: Qwen35Config
) -> None:
    full_index = 0
    linear_index = 0
    for physical, layer_type in enumerate(config.layer_types):
        if layer_type == "full_attention":
            item = cast(Any, reference_cache.kv_cache.cache[physical])
            assert item is not None
            key, value = item
            np.testing.assert_allclose(
                runner.key_cache[full_index][:, :, : runner.position],
                key.numpy(),
                rtol=4e-5,
                atol=4e-5,
            )
            np.testing.assert_allclose(
                runner.value_cache[full_index][:, :, : runner.position],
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
                runner.recurrent_state[linear_index], state.numpy(), rtol=4e-5, atol=4e-5
            )
            np.testing.assert_allclose(
                runner.conv_history[linear_index], history.numpy(), rtol=4e-5, atol=4e-5
            )
            linear_index += 1


def test_runner_cpu_c_differential_and_transactional_state() -> None:
    config = _config(["linear_attention", "full_attention", "linear_attention", "full_attention"])
    model = Qwen35(config, cache_capacity=5)
    reference = _reference(config)
    _transfer(model, reference)
    runner = Qwen35Runner(model, replay="off")
    reference_cache = InferenceCache.alloc(reference.config, 1)
    try:
        for token in (3, 7):
            expected = _reference_step(reference, reference_cache, token)
            actual = runner.step(token)
            np.testing.assert_allclose(actual, expected, rtol=4e-5, atol=4e-5)
        assert runner.position == 2
        _assert_reference_state(runner, reference_cache, config)
    finally:
        runner.close()


def test_runner_replay_profile_and_shared_alternating_arenas() -> None:
    config = _config(["linear_attention", "linear_attention", "full_attention", "full_attention"])
    model = Qwen35(config, cache_capacity=5)
    reference = _reference(config)
    _transfer(model, reference)
    runner = Qwen35Runner(model, replay="required")
    reference_cache = InferenceCache.alloc(reference.config, 1)
    try:
        diagnostics = runner.diagnostics
        assert diagnostics["replay_enabled_for_step"]
        assert diagnostics["full_arenas"] == 2
        assert diagnostics["delta_arenas"] == 2
        assert diagnostics["full_program_set_shared"]
        assert diagnostics["delta_program_set_shared"]
        profiled = runner.profile_step(3)
        assert profiled.logits.shape == (1, 24)
        np.testing.assert_allclose(profiled.logits, _reference_step(reference, reference_cache, 3), rtol=4e-5, atol=4e-5)
        _assert_reference_state(runner, reference_cache, config)
        assert len(profiled.graphs) == 6
        assert runner.diagnostics["replay_enabled_for_step"]
        ordinary = runner.step(7)
        assert ordinary.shape == (1, 24)
        np.testing.assert_allclose(ordinary, _reference_step(reference, reference_cache, 7), rtol=4e-5, atol=4e-5)
        _assert_reference_state(runner, reference_cache, config)
        assert runner.diagnostics["position"] == 2
    finally:
        runner.close()


def test_runner_graph_failures_preserve_all_state() -> None:
    model = Qwen35(_config(), cache_capacity=5)
    runner = Qwen35Runner(model, replay="off")
    try:
        for role in ("embed", "linear", "full", "head"):
            before = _snapshot(runner)
            before_position = runner.position
            if role == "embed":
                target: Any = runner.embed_executable
            elif role == "linear":
                target = runner.delta_executables[0]
            elif role == "full":
                target = runner.full_executables[0]
            else:
                target = runner.head_executable
            assert target is not None
            target_any = cast(Any, target)
            original = target_any.run
            target_any.run = lambda _bindings, failure=role: (
                _ for _ in ()
            ).throw(RuntimeError(failure))
            try:
                with pytest.raises(RuntimeError, match=role):
                    runner.step(2)
            finally:
                target_any.run = original
            assert runner.position == before_position
            for before_group, after_group in zip(before, _snapshot(runner), strict=True):
                for before_value, after_value in zip(before_group, after_group, strict=True):
                    np.testing.assert_array_equal(before_value, after_value)
    finally:
        runner.close()


def test_runner_rejects_malformed_proposals_transactionally() -> None:
    runner = Qwen35Runner(Qwen35(_config(), cache_capacity=5), replay="off")
    before = _snapshot(runner)
    target = cast(Any, runner.delta_executables[0])
    original = target.run

    def malformed(bindings: object) -> tuple[object, ...]:
        outputs = list(original(bindings))
        outputs[1] = np.zeros((1, 4, 3, 1), dtype=np.float32)
        return tuple(outputs)

    target.run = malformed
    try:
        with pytest.raises(ValueError, match="recurrent state"):
            runner.step(2)
        assert runner.position == 0
        for before_group, after_group in zip(before, _snapshot(runner), strict=True):
            for before_value, after_value in zip(before_group, after_group, strict=True):
                np.testing.assert_array_equal(before_value, after_value)
    finally:
        runner.close()


def test_runner_commit_failure_poisoned_after_partial_persistent_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = Qwen35Runner(Qwen35(_config(), cache_capacity=5), replay="off")
    original_copyto = cast(Any, qwen_runner.np.copyto)
    persistent_copies = 0

    def flaky_copyto(destination: Any, source: Any, **kwargs: Any) -> None:
        nonlocal persistent_copies
        is_persistent = any(
            np.shares_memory(np.asarray(destination), cache)
            for cache in (*runner.key_cache, *runner.value_cache)
        )
        if is_persistent:
            persistent_copies += 1
            if persistent_copies == 2:
                raise RuntimeError("injected commit copy failure")
        original_copyto(destination, source, **kwargs)

    monkeypatch.setattr(qwen_runner.np, "copyto", flaky_copyto)
    monkeypatch.setattr(
        cast(Any, runner.runtime),
        "clear",
        lambda: (_ for _ in ()).throw(RuntimeError("owned runtime cleanup failure")),
        raising=False,
    )
    try:
        with pytest.raises(RuntimeError, match="commit failed") as raised:
            runner.step(2)
        assert isinstance(raised.value.__cause__, RuntimeError)
        assert isinstance(runner._cleanup_error, RuntimeError)
        assert "owned runtime cleanup failure" in str(runner._cleanup_error)
        assert persistent_copies >= 2
        assert runner.position == 0
        assert runner._poisoned
        with pytest.raises(RuntimeError, match="poisoned"):
            runner.step(2)
    finally:
        runner.close()


def test_borrowed_runtime_close_never_calls_runtime_clear() -> None:
    class FakeRuntime:
        clear_calls = 0

        def clear(self) -> None:
            self.clear_calls += 1

    runtime = FakeRuntime()
    runner = _bare_runner_for_close(runtime, owns_runtime=False)
    runner.close()
    assert runtime.clear_calls == 0


def test_owned_runtime_close_reports_clear_failure() -> None:
    class FakeRuntime:
        def clear(self) -> None:
            raise RuntimeError("owned close failure")

    runtime = FakeRuntime()
    runner = _bare_runner_for_close(runtime, owns_runtime=True)
    with pytest.raises(RuntimeError, match="owned close failure"):
        runner.close()
    assert runner._closed


def test_runner_rejects_non_integer_stop_tokens() -> None:
    runner = object.__new__(Qwen35Runner)
    for bad_stop in ([1.5], ["1"], [True]):
        with pytest.raises(TypeError, match="stop_tokens"):
            runner.generate([1], max_new_tokens=1, stop_tokens=cast(Any, bad_stop))


@pytest.mark.parametrize(
    "failure_role, owns_runtime",
    [
        (role, owned)
        for role in (
            "embed",
            "full_prepare",
            "delta_prepare",
            "head",
            "full_first",
            "full_second",
            "delta_first",
            "delta_second",
        )
        for owned in (True, False)
    ],
)
def test_constructor_cleanup_ownership_and_original_error(
    monkeypatch: pytest.MonkeyPatch, failure_role: str, owns_runtime: bool
) -> None:
    model = Qwen35(_config(), cache_capacity=5)
    clear_specs: list[str] = []
    released_specs: list[str] = []
    program_sets: list[Any] = []
    executables: list[Any] = []
    runtime = type(
        "Runtime",
        (),
        {"selected_device": "cpu", "clear": lambda self: setattr(self, "cleared", getattr(self, "cleared", 0) + 1)},
    )()
    backend = type("Backend", (), {"device": "cpu"})()
    build_index = 0

    class FakeSpec:
        def __init__(self, role: str) -> None:
            self.role = role
            self.schedule = self
            self.plan = object()
            self.memory_plan = object()
            self.compiled = (self,)

    class FakeProgramSet:
        def __init__(self, role: str) -> None:
            self.role = role
            self.close_count = 0
            program_sets.append(self)

        def close(self) -> None:
            self.close_count += 1

    class FakeExecutable:
        def __init__(self, role: str, program_set: Any = None) -> None:
            self.role = role
            self.program_set = program_set
            self.close_count = 0
            self.compiled = ()
            executables.append(self)

        @classmethod
        def from_prepared(cls, *, program_set: Any, **kwargs: Any) -> FakeExecutable:
            role = cast(FakeSpec, kwargs["schedule"]).role
            calls = sum(item.role == role for item in executables)
            if failure_role == f"{role}_first" and calls == 0:
                raise RuntimeError(f"constructor failure: {failure_role}")
            if failure_role == f"{role}_second" and calls == 1:
                raise RuntimeError(f"constructor failure: {failure_role}")
            return cls(role, program_set)

        def close(self) -> None:
            self.close_count += 1

    def fake_build(*args: Any, name: str, **kwargs: Any) -> FakeSpec:
        nonlocal build_index
        build_index += 1
        role = {
            "embed_rope": "embed",
            "full_block": "full",
            "delta_block": "delta",
            "head": "head",
        }[name]
        return FakeSpec(role)

    def release_spec(spec: FakeSpec) -> None:
        released_specs.append(spec.role)

    def fake_prepare(spec: FakeSpec, **kwargs: Any) -> FakeExecutable:
        if spec.role == failure_role:
            release_spec(spec)
            raise RuntimeError(f"constructor failure: {failure_role}")
        return FakeExecutable(spec.role)

    def fake_program_set(*args: Any, **kwargs: Any) -> FakeProgramSet:
        spec = cast(FakeSpec, kwargs["schedule"])
        if failure_role == f"{spec.role}_prepare":
            release_spec(spec)
            raise RuntimeError(f"constructor failure: {failure_role}")
        return FakeProgramSet(spec.role)

    monkeypatch.setattr(
        qwen_runner, "_cpu_backend", lambda *args: (backend, runtime, owns_runtime)
    )
    monkeypatch.setattr(qwen_runner, "_build_qwen_graph_spec", fake_build)
    monkeypatch.setattr(qwen_runner, "_constant_bindings", lambda *args: ())
    monkeypatch.setattr(qwen_runner, "_prepare_graph_with_backend", fake_prepare)
    monkeypatch.setattr(qwen_runner, "prepare_program_set", fake_program_set)
    monkeypatch.setattr(qwen_runner, "GraphExecutable", FakeExecutable)
    monkeypatch.setattr(
        qwen_runner,
        "_clear_unprepared",
        lambda _backend, compiled: clear_specs.append(cast(FakeSpec, compiled[0]).role),
    )
    with pytest.raises(RuntimeError, match=f"constructor failure: {failure_role}"):
        Qwen35Runner(model, replay="off")
    assert build_index == 4
    assert getattr(runtime, "cleared", 0) == (1 if owns_runtime else 0)
    assert all(item.close_count == 1 for item in executables)
    assert all(item.close_count == 1 for item in program_sets)
    expected_clear = {
        "embed": 3,
        "full_prepare": 2,
        "delta_prepare": 1,
        "head": 0,
        "full_first": 2,
        "full_second": 2,
        "delta_first": 1,
        "delta_second": 1,
    }[failure_role]
    assert len(clear_specs) == expected_clear
    assert len(released_specs) == int(failure_role in {"embed", "full_prepare", "delta_prepare", "head"})


def test_runner_reset_capacity_stop_token_and_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Qwen35(_config(), cache_capacity=3)
    runner = Qwen35Runner(model, replay="off")
    try:
        first = runner.step(1)
        runner.reset()
        second = runner.step(1)
        np.testing.assert_array_equal(first, second)
        runner.reset()
        samples = iter((5, 6))
        monkeypatch.setattr(
            qwen_runner,
            "_sample_validated_logits",
            lambda *args, **kwargs: next(samples),
        )
        callbacks: list[tuple[int, int]] = []
        generated = runner.generate(
            [1],
            max_new_tokens=2,
            stop_tokens=[6],
            on_token=lambda token: callbacks.append((token, runner.position)),
        )
        assert generated.tolist() == [1, 5, 6]
        assert callbacks == [(5, 1), (6, 2)]
        assert runner.position == 2
        with pytest.raises(ValueError, match="capacity"):
            runner.prefill([1, 2, 3])
        runner.reset()
        before = runner.position
        with pytest.raises(TypeError, match="on_token"):
            runner.generate([1], max_new_tokens=1, on_token=cast(Any, object()))
        assert runner.position == before
        with pytest.raises(ValueError, match=r"\[0, 24\)"):
            runner.step(24)
    finally:
        runner.close()
    with pytest.raises(RuntimeError, match="closed"):
        runner.step(1)


def test_runner_from_pretrained_delegates_strict_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Qwen35(_config(), cache_capacity=5)
    loader_called: dict[str, object] = {}
    constructor_called: dict[str, object] = {}

    def fake_loader(checkpoint: str, **kwargs: object) -> Qwen35:
        loader_called["checkpoint"] = checkpoint
        loader_called.update(kwargs)
        return model

    def fake_init(self: Qwen35Runner, loaded_model: Qwen35, **kwargs: object) -> None:
        constructor_called["model"] = loaded_model
        constructor_called.update(kwargs)

    monkeypatch.setattr(qwen_runner, "load_qwen_pretrained", fake_loader)
    monkeypatch.setattr(Qwen35Runner, "__init__", fake_init)
    runner = Qwen35Runner.from_pretrained("tiny-id", cache_capacity=5, replay="off")
    assert isinstance(runner, Qwen35Runner)
    assert loader_called == {
        "checkpoint": "tiny-id",
        "cache_capacity": 5,
        "dtype": np.float32,
        "device": "cpu",
    }
    assert constructor_called == {
        "model": model,
        "max_complexity": 100,
        "replay": "off",
        "device": "cpu",
        "backend": None,
        "runtime": None,
        "triton_options": None,
    }


def test_runner_rejects_non_cpu_and_bad_inputs() -> None:
    model = Qwen35(_config(), cache_capacity=3)
    with pytest.raises(ValueError, match="device"):
        Qwen35Runner(model, device="gpu")
    runner = _bare_runner_for_preflight(model.config, cache_capacity=3)
    with pytest.raises(ValueError, match="integer"):
        runner.step(cast(Any, 1.5))
    with pytest.raises(ValueError, match="capacity"):
        runner.prefill([1, 2, 3, 4])
