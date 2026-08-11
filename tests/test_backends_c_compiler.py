from __future__ import annotations

import ctypes
import os
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import backends.c.render as c_render
from backends.c import (
    CBufferMetadata,
    CCompilationError,
    COptions,
    RenderedCKernel,
    compile_c_kernel,
    compiler,
)
from schedule.kernel.linear import LinearKernelIR


class _Kernel:
    input_buffer_ids = (0,)
    output_buffer_ids = (1,)

    def validate(self) -> None:
        return


_SOURCE_IDENTITY = "a" * 64
_VALID_SOURCE = (
    f"#include <stdint.h>\n/* source_identity={_SOURCE_IDENTITY} */\n"
    "int32_t kernel_test(void *const buffers[]) { (void)buffers; return 0; }\n"
)


def _render_record(source: str = _VALID_SOURCE) -> RenderedCKernel:
    return RenderedCKernel(
        source,
        "kernel_test",
        input_buffers=(CBufferMetadata(0, np.dtype("float32"), extent=1),),
        output_buffers=(CBufferMetadata(1, np.dtype("float32"), extent=1),),
        source_identity=_SOURCE_IDENTITY,
    )


def test_compiler_uses_the_canonical_render_records_without_copying() -> None:
    rendered = _render_record()
    assert compiler.CBufferMetadata is c_render.CBufferMetadata is CBufferMetadata
    assert compiler._rendered(rendered, _Kernel()) is rendered


def test_canonical_render_boundary_rejects_inconsistent_metadata() -> None:
    rendered = _render_record()
    malformed = (
        replace(rendered, source_identity="b" * 64),
        replace(rendered, abi_version="wrong"),
        replace(
            rendered,
            input_buffers=(CBufferMetadata(9, np.dtype("float32"), extent=1),),
        ),
        replace(rendered, input_buffers=(CBufferMetadata(0),)),
        replace(rendered, parallelized=True),
    )
    for item in malformed:
        with pytest.raises(compiler.CCapabilityError):
            compiler._rendered(item, _Kernel())
    with pytest.raises(ValueError, match="nbytes disagrees"):
        CBufferMetadata(0, np.dtype("float32"), nbytes=4, extent=2)
    with pytest.raises(ValueError, match="shape"):
        CBufferMetadata(0, np.dtype("float32"), shape=(0,))


def test_compile_delegates_sole_validation_to_the_renderer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[LinearKernelIR] = []
    validate = c_render.validate_linear_kernel

    def count(candidate: LinearKernelIR) -> None:
        calls.append(candidate)
        validate(candidate)

    monkeypatch.setattr(c_render, "validate_linear_kernel", count)
    monkeypatch.setattr(
        compiler,
        "probe_clang",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("probe reached")),
    )
    with pytest.raises(RuntimeError, match="probe reached"):
        compile_c_kernel(LinearKernelIR((), (), 0, ()))
    assert len(calls) == 1

    with pytest.raises(ValueError, match="program_extents"):
        compile_c_kernel(LinearKernelIR((), (), 0, (), (1,)))
    assert len(calls) == 2


def test_options_are_immutable_and_fast_math_is_a_bool() -> None:
    options = COptions(
        fast_math=False,
        optimization_flags=("-fvectorize",),
        diagnostic_flags=("-Wall",),
    )
    assert options.fast_math is False
    argv = compiler.build_clang_argv(options, compiler.ClangProbe("clang", "test", "native"), Path("kernel.c"), Path("kernel.so"), parallelized=True)
    assert argv.count("-std=c23") == 1 and not any(item.startswith("-std=") and item != "-std=c23" for item in argv)
    assert "-fwrapv" in argv
    assert "-fopenmp" in argv
    assert "-lm" in argv
    assert "-fno-fast-math" in argv and "-ffp-contract=off" in argv
    assert "-ffast-math" not in argv
    with pytest.raises(TypeError):
        COptions(fast_math=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        COptions(parallel="serial")  # type: ignore[call-arg]
    with pytest.raises(AttributeError):
        options.fast_math = True  # type: ignore[misc]


def test_fast_math_true_and_linux_shared_library_argv() -> None:
    argv = compiler.build_clang_argv(COptions(), compiler.ClangProbe("clang", "test", "native"), Path("kernel.c"), Path("kernel.so"))
    assert COptions().optimization == "O3"
    assert "-O3" in argv
    assert "-ffast-math" in argv
    assert "-fno-fast-math" not in argv
    assert argv[-1] == "-lm"
    assert "kernel.so" in argv
    assert not any(value.endswith(".dll") for value in argv)
    assert "-fopenmp" not in argv


def test_optimization_override_is_preserved_in_argv() -> None:
    options = COptions(optimization="O2")
    argv = compiler.build_clang_argv(
        options, compiler.ClangProbe("clang", "test", "native"), Path("kernel.c"), Path("kernel.so")
    )
    assert options.optimization == "O2"
    assert "-O2" in argv and "-O3" not in argv


def test_serial_argv_omits_openmp_linking() -> None:
    argv = compiler.build_clang_argv(
        COptions(), compiler.ClangProbe("clang", "test", "native"), Path("kernel.c"), Path("kernel.so")
    )
    assert "-fopenmp" not in argv


@pytest.mark.skipif(shutil.which("clang") is None, reason="requires clang")
def test_real_clang_compile_has_pointer_abi_and_idempotent_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    rendered = _render_record()
    monkeypatch.setattr(compiler, "_render", lambda _kernel, **_: rendered)
    resource = compile_c_kernel(_Kernel(), COptions(clang_path=shutil.which("clang")))
    artifact = resource.artifact_path
    assert artifact is not None and os.path.exists(artifact)
    resource.validate()
    pointers = (ctypes.c_void_p * 2)()
    assert resource.callable(pointers) == 0  # type: ignore[operator]
    resource.clear()
    resource.clear()
    assert not os.path.exists(artifact)


@pytest.mark.skipif(shutil.which("clang") is None, reason="requires clang")
def test_compile_diagnostics_are_reported_and_private_artifact_is_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    rendered = _render_record("#error deliberate_backend_failure\n")
    monkeypatch.setattr(compiler, "_render", lambda _kernel, **_: rendered)
    with pytest.raises(CCompilationError) as caught:
        compile_c_kernel(_Kernel(), COptions(clang_path=shutil.which("clang")))
    assert "deliberate_backend_failure" in str(caught.value)
    source_arg = next(arg for arg in caught.value.argv if arg.endswith("kernel.c"))
    assert not Path(source_arg).parent.exists()


def test_probe_clang_only_runs_identity_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, ...]] = []

    class Result:
        returncode = 0
        stderr = ""
        stdout = "clang version test\n" if calls == [] else "x86_64-linux-gnu\n"

    monkeypatch.setattr(compiler, "discover_clang", lambda _=None: "/usr/bin/clang")

    def run(argv, **kwargs):
        calls.append(tuple(argv))
        result = Result()
        result.stdout = "clang version test\n" if len(calls) == 1 else "x86_64-linux-gnu\n"
        return result

    monkeypatch.setattr(compiler, "_run", run)
    probe = compiler.probe_clang("clang")
    assert probe.target == "x86_64-linux-gnu"
    assert [call[1] for call in calls] == ["--version", "-dumpmachine"]
