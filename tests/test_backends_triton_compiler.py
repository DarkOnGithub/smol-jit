from __future__ import annotations

import os
import subprocess
import sys
import types
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest

from backends.triton import TritonBackend, TritonOptions, compiler
from execution.ir import CompiledProgramManifest, ExecutionPlan


def _fake_modules() -> tuple[types.ModuleType, types.ModuleType]:
    class Config:
        calls: ClassVar[list[tuple[dict[str, object], dict[str, object]]]] = []

        def __init__(self, kwargs, **options):
            self.calls.append((dict(kwargs), dict(options)))

    triton = types.ModuleType("triton")
    triton.__version__ = "3.6.0"
    triton.Config = Config  # type: ignore[attr-defined]
    triton.jit = lambda function: function  # type: ignore[attr-defined]
    torch = types.ModuleType("torch")
    torch.__version__ = "2.11.0+cu130"
    torch.version = types.SimpleNamespace(cuda="13.0")  # type: ignore[attr-defined]
    torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda index: "Test CUDA GPU",
        get_device_capability=lambda index: (8, 6),
    )
    return torch, triton


@dataclass(frozen=True)
class _Kernel:
    input_buffer_ids: tuple[int, ...] = (0,)
    output_buffer_ids: tuple[int, ...] = (1,)
    program_rank: int = 0
    program_extents: tuple[int, ...] = ()

    def validate(self) -> None:
        return

    def render(self) -> str:
        return "stable-kernel"


def _rendered(*, source: str = "def kernel():\n    return None\n") -> object:
    return types.SimpleNamespace(
        source=source,
        symbol="kernel",
        input_buffers=(types.SimpleNamespace(buffer_id=0, dtype=np.dtype("float32")),),
        output_buffers=(types.SimpleNamespace(buffer_id=1, dtype=np.dtype("float32")),),
        program_rank=0,
        program_extents=(),
        dot_selected=False,
        dot_reason="unrecognized-flat-index",
    )


def test_options_are_frozen_and_validated() -> None:
    options = TritonOptions(replay="required", precision="strict", enable_dot=False)
    assert options.error_checks is True
    with pytest.raises(ValueError):
        TritonOptions(replay="sometimes")
    with pytest.raises(ValueError):
        TritonOptions(precision="accurate")
    with pytest.raises(TypeError):
        TritonOptions(enable_dot=1)  # type: ignore[arg-type]
    with pytest.raises(AttributeError):
        options.replay = "off"  # type: ignore[misc]


def test_package_import_does_not_load_optional_modules() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import backends.triton; "
                "assert 'triton' not in sys.modules; assert 'torch' not in sys.modules"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_detected_device_identity_is_not_model_specific() -> None:
    torch, triton = _fake_modules()
    torch.cuda.get_device_name = lambda index: "NVIDIA GeForce RTX 4090"  # type: ignore[attr-defined]
    torch.cuda.get_device_capability = lambda index: (8, 9)  # type: ignore[attr-defined]
    identity = compiler.validate_triton_availability(
        torch_module=torch, triton_module=triton
    )
    assert identity.device_name == "NVIDIA GeForce RTX 4090"
    assert identity.compute_capability == (8, 9)


@pytest.mark.parametrize(
    ("device_name", "capability"),
    [("", (8, 6)), ("Test CUDA GPU", ()), ("Test CUDA GPU", (0, 0))],
)
def test_invalid_device_identity_has_typed_diagnostic(
    device_name: str, capability: tuple[int, ...]
) -> None:
    torch, triton = _fake_modules()
    torch.cuda.get_device_name = lambda index: device_name  # type: ignore[attr-defined]
    torch.cuda.get_device_capability = lambda index: capability  # type: ignore[attr-defined]
    with pytest.raises(compiler.TritonDeviceError, match="cuda:0"):
        compiler.validate_triton_availability(torch_module=torch, triton_module=triton)


def test_real_file_identity_and_cleanup(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    torch, triton = _fake_modules()
    monkeypatch.setattr(compiler, "_render", lambda kernel, options: _rendered())
    first = compiler.TritonCompiler(torch_module=torch, triton_module=triton).compile(_Kernel())
    second = compiler.TritonCompiler(torch_module=torch, triton_module=triton).compile(_Kernel())
    assert first.artifact_identity == second.artifact_identity
    assert first.input_buffers[0].shape is None
    assert first.input_buffers[0].storage_extent is None
    assert first.input_buffers[0].nbytes is None
    assert first.artifact_path is not None and os.path.isfile(first.artifact_path)
    assert first.source_identity == second.source_identity
    path = first.artifact_path
    first.clear()
    first.clear()
    assert not os.path.exists(path)
    second.clear()


def test_config_is_canonical_and_lazy(monkeypatch: pytest.MonkeyPatch) -> None:
    torch, triton = _fake_modules()
    monkeypatch.setattr(compiler, "_render", lambda kernel, options: _rendered())
    resource = compiler.TritonCompiler(torch_module=torch, triton_module=triton).compile(_Kernel())
    assert (resource.num_warps, resource.num_stages, resource.num_ctas) == (2, 1, 1)
    assert triton.Config.calls == []  # type: ignore[attr-defined]
    assert resource.config is not None
    assert triton.Config.calls == [({}, {"num_warps": 2, "num_stages": 1, "num_ctas": 1})]  # type: ignore[attr-defined]
    resource.clear()


def test_dot_config_scales_from_static_work_instead_of_always_maxing_out() -> None:
    dtypes = (np.dtype("float32"), np.dtype("float32"))
    assert compiler.select_triton_config((1,), 128, dtypes, dot_selected=True).num_warps == 2
    assert compiler.select_triton_config((2, 2), 128, dtypes, dot_selected=True).num_warps == 4
    assert compiler.select_triton_config((32,), 128, dtypes, dot_selected=True).num_warps == 8


def test_renderer_flat_extent_is_not_fabricated_into_a_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch, triton = _fake_modules()
    def render_with_extent(kernel, options):
        rendered = _rendered()
        rendered.input_buffers = (
            types.SimpleNamespace(buffer_id=0, dtype=np.dtype("float32"), extent=24),
        )
        rendered.output_buffers = (
            types.SimpleNamespace(buffer_id=1, dtype=np.dtype("float32"), extent=24),
        )
        return rendered

    monkeypatch.setattr(compiler, "_render", render_with_extent)
    resource = compiler.TritonCompiler(torch_module=torch, triton_module=triton).compile(_Kernel())
    assert resource.input_buffers[0].shape is None
    assert resource.input_buffers[0].storage_extent == 24
    assert resource.input_buffers[0].nbytes == 96
    resource.clear()


def test_resource_manifest_and_phase2_replay_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    torch, triton = _fake_modules()
    monkeypatch.setattr(compiler, "_render", lambda kernel, options: _rendered())
    backend = TritonBackend(torch_module=torch, triton_module=triton)
    resource = backend.compile(_Kernel())
    backend.validate_compiled_program(
        CompiledProgramManifest(0, (0,), (1,)), resource, "gpu"
    )
    plan = ExecutionPlan((), (), (), (), ())
    result = backend.build_replay(plan, ())
    assert result.resource is None and "deferred" in (result.reason or "")
    resource.clear()
