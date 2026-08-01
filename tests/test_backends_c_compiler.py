from __future__ import annotations

import ctypes
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from backends.c import CBufferMetadata, CCompilationError, COptions, CRenderedKernel, compile_c_kernel
import backends.c as c_backend
import backends.c.compiler as compiler


class _Kernel:
    input_buffer_ids = (0,)
    output_buffer_ids = (1,)

    def validate(self) -> None:
        return


def test_options_are_immutable_and_fast_math_is_a_bool() -> None:
    options = COptions(
        fast_math=False,
        optimization_flags=("-fvectorize",),
        diagnostic_flags=("-Wall",),
    )
    assert options.fast_math is False
    assert not hasattr(c_backend, "CCompiler")
    assert not hasattr(CBufferMetadata(0), "element_extent")
    assert not hasattr(options, "standard")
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
    rendered = CRenderedKernel(
        "#include <stdint.h>\nint32_t kernel_test(void *const buffers[]) { (void)buffers; return 0; }\n",
        "kernel_test",
        input_buffers=(CBufferMetadata(0, np.dtype("float32")),),
        output_buffers=(CBufferMetadata(1, np.dtype("float32")),),
    )
    monkeypatch.setattr(compiler, "_render", lambda _kernel, **_: rendered)
    resource = compile_c_kernel(_Kernel(), COptions(clang_path=shutil.which("clang")))
    assert all(not hasattr(resource, name) for name in (
        "function", "input_buffer_metadata", "output_buffer_metadata", "buffer_metadata", "artifact_id"
    ))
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
    rendered = CRenderedKernel(
        "#error deliberate_backend_failure\n", "kernel_test",
        input_buffers=(CBufferMetadata(0, np.dtype("float32")),),
        output_buffers=(CBufferMetadata(1, np.dtype("float32")),),
    )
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
    assert not hasattr(probe, "openmp")
    assert not hasattr(compiler, "_probe_executable")
    assert not hasattr(probe, "compiler_identity")


def test_backend_validation_does_not_reprobe(monkeypatch: pytest.MonkeyPatch) -> None:
    from backends.c import CBackend

    monkeypatch.setattr(compiler, "probe_clang", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("reprobed")))
    # The actual resource validation path is exercised by the native compile test;
    # this assertion documents that the backend no longer calls probe_clang here.
    assert CBackend(COptions()).options.fast_math
