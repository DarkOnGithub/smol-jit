from __future__ import annotations

import types
from contextlib import contextmanager

import numpy as np
import pytest

from backends.triton import TritonBackend, TritonOptions
from backends.triton.replay import (
    TritonReplayBuildError,
    TritonReplayResource,
)
from execution.ir import ExecutionPlan, InputBindingMode, Synchronize
from execution.replay import ReplayUnavailable


class _Runtime:
    def __init__(self) -> None:
        self.synchronizations = 0

    def synchronize(self) -> None:
        self.synchronizations += 1


def _fake_modules() -> tuple[types.ModuleType, types.ModuleType]:
    torch = types.ModuleType("torch")
    torch.__version__ = "2.11.0"
    torch.version = types.SimpleNamespace(cuda="13.0")  # type: ignore[attr-defined]
    torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda index: "NVIDIA GeForce RTX 3070 Laptop GPU",
        get_device_capability=lambda index: (8, 6),
    )
    triton = types.ModuleType("triton")
    triton.__version__ = "3.6.0"
    triton.Config = lambda *args, **kwargs: object()  # type: ignore[attr-defined]
    triton.jit = lambda function: function  # type: ignore[attr-defined]
    return torch, triton


def test_replay_clear_is_idempotent_and_does_not_clear_borrowed_resources() -> None:
    runtime = _Runtime()
    borrowed = types.SimpleNamespace(launch_kwargs={})
    replay = TritonReplayResource(
        runtime=runtime,
        graph=object(),
        input_staging=(),
        replay_error=object(),
        input_specs=(),
        constants=(),
        arena_views={},
        resources=(borrowed,),  # type: ignore[arg-type]
        launches=(),
        plan_identity="plan",
        manifest_identity="manifest",
        options=TritonOptions(replay="auto"),
        error_capability=False,
    )
    replay.clear()
    replay.clear()
    assert replay.closed
    assert runtime.synchronizations == 1
    assert borrowed is not None


def test_shared_preflight_rejects_non_kernel_steps_without_capture() -> None:
    torch, triton = _fake_modules()
    backend = TritonBackend(torch_module=torch, triton_module=triton)
    plan = ExecutionPlan((), (), (), (), (Synchronize(),))
    result = backend.build_replay(plan, ())
    assert result.resource is None
    assert "KernelCall-only" in (result.reason or "")

    required = TritonBackend(
        TritonOptions(replay="required"), torch_module=torch, triton_module=triton
    )
    with pytest.raises(ReplayUnavailable, match="KernelCall-only"):
        required.build_replay(plan, ())


def test_bound_capture_failure_has_auto_and_required_semantics(monkeypatch) -> None:
    torch, triton = _fake_modules()
    import backends.triton.backend as backend_module

    def fail(*args, **kwargs):
        raise TritonReplayBuildError("capture failed")

    monkeypatch.setattr(backend_module, "build_triton_replay", fail)
    plan = ExecutionPlan((), (), (), (), ())
    auto = TritonBackend(torch_module=torch, triton_module=triton)
    result = auto.build_bound_replay(plan, (), object(), object(), {}, ())
    assert result.resource is None
    assert "capture failed" in (result.reason or "")

    required = TritonBackend(
        TritonOptions(replay="required"), torch_module=torch, triton_module=triton
    )
    with pytest.raises(ReplayUnavailable, match="capture failed"):
        required.build_bound_replay(plan, (), object(), object(), {}, ())


def test_mixed_replay_binds_stable_directly_and_stages_only_staged_inputs() -> None:
    class Error:
        def zero_(self):
            return self

    class Graph:
        def __init__(self):
            self.replays = 0

        def replay(self):
            self.replays += 1

    class Runtime:
        def __init__(self):
            self.graph = Graph()
            self.error = Error()
            self.copies = []

        @contextmanager
        def _owned_stream_with_handoff(self, buffers=()):
            yield

        def validate_external_buffer(self, buffer, *, dtype, nbytes):
            assert buffer.dtype == dtype
            assert buffer.nbytes == nbytes

        def physical_signature(self, buffer):
            return buffer.signature

        def copy_bytes_on_owned(self, source, destination, *, nbytes):
            self.copies.append((source, destination, nbytes))

    stable = types.SimpleNamespace(dtype=np.dtype("float32"), nbytes=4, signature=("stable",))
    staged = types.SimpleNamespace(dtype=np.dtype("float32"), nbytes=4, signature=("staged",))
    staging = object()
    runtime = Runtime()
    replay = TritonReplayResource(
        runtime=runtime,
        graph=runtime.graph,
        input_staging=(staging,),
        replay_error=runtime.error,
        input_specs=((0, np.dtype("float32"), 4), (1, np.dtype("float32"), 4)),
        constants=(),
        arena_views={},
        resources=(),
        launches=(),
        plan_identity="plan",
        manifest_identity="manifest",
        options=TritonOptions(replay="auto"),
        error_capability=False,
        input_modes=(InputBindingMode.STABLE, InputBindingMode.STAGED),
        stable_inputs=(stable,),
        stable_signatures=(("stable",),),
    )

    replay.replay((stable, staged, object()))
    assert runtime.copies == [(staged, staging, 4)]
    assert runtime.graph.replays == 1
    assert replay.binding_diagnostics["staged_input_count"] == 1
    assert replay.binding_diagnostics["stable_input_count"] == 1
    with pytest.raises(ValueError, match="prepare-time adapter"):
        replay.replay((types.SimpleNamespace(dtype=stable.dtype, nbytes=4, signature=("stable",)), staged, object()))
    assert runtime.copies == [(staged, staging, 4)]
    stable.signature = ("rebound",)
    with pytest.raises(ValueError, match="physical binding changed"):
        replay.replay((stable, staged, object()))
    assert runtime.copies == [(staged, staging, 4)]


def test_captured_binding_identity_includes_stable_and_constant_signatures() -> None:
    class Runtime:
        def physical_signature(self, buffer):
            return buffer.signature

    stable = types.SimpleNamespace(signature=("stable",))
    constant = types.SimpleNamespace(signature=("constant",))

    def make(stable_signature, constant_signature):
        return TritonReplayResource(
            runtime=Runtime(),
            graph=object(),
            input_staging=(),
            replay_error=object(),
            input_specs=((0, np.dtype("float32"), 4),),
            constants=(constant,),
            arena_views={},
            resources=(),
            launches=(),
            plan_identity="plan",
            manifest_identity="manifest",
            options=TritonOptions(replay="auto"),
            error_capability=False,
            input_modes=(InputBindingMode.STABLE,),
            stable_inputs=(stable,),
            stable_signatures=(stable_signature,),
            constant_signatures=(constant_signature,),
        )

    first = make(("stable",), ("constant",))
    stable_changed = make(("stable-rebound",), ("constant",))
    constant_changed = make(("stable",), ("constant-rebound",))
    assert first.captured_bindings_identity != stable_changed.captured_bindings_identity
    assert first.captured_bindings_identity != constant_changed.captured_bindings_identity
