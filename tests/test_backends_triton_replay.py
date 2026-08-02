from __future__ import annotations

import types

import pytest

from backends.triton import TritonBackend, TritonOptions
from backends.triton.replay import (
    TritonReplayBuildError,
    TritonReplayResource,
)
from execution.ir import ExecutionPlan, Synchronize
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
