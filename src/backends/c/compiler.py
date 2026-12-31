"""Small Linux/Clang compiler boundary for the C backend."""

from __future__ import annotations

import ctypes
import math
import os
import shutil
import stat
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from backends._shared import IDENTITY as _IDENTITY
from backends._shared import SYMBOL as _SYMBOL
from backends._shared import TARGET as _TARGET
from backends._shared import json_identity
from schedule.kernel.linear import LinearKernelIR

from .render import ABI_VERSION as C_ABI_VERSION
from .render import CBufferMetadata, RenderedCKernel, render_c_kernel
from .render import CCapabilityError as RenderCapabilityError

_OPTIMIZATIONS = frozenset({"O0", "O1", "O2", "O3", "Os", "Oz"})
_OPT_FLAGS = frozenset({"-fvectorize", "-fno-vectorize", "-fslp-vectorize", "-fno-slp-vectorize", "-fno-unroll-loops"})
_DIAGNOSTIC_FLAGS = frozenset({"-Wall", "-Wextra", "-Wpedantic", "-Wconversion", "-Wshadow", "-Werror", "-Rpass=loop-vectorize", "-Rpass=slp-vectorize", "-Rpass-missed=loop-vectorize"})


class CBackendError(RuntimeError):
    """Base class for C backend errors."""


class CCapabilityError(CBackendError):
    """The IR cannot be lowered by this backend."""


class CToolchainError(CBackendError):
    """Clang could not be found or identified."""


class CCompilationError(CBackendError):
    """A bounded clang invocation failed."""

    def __init__(
        self,
        message: str,
        *,
        argv: tuple[str, ...] = (),
        stdout: str = "",
        stderr: str = "",
        returncode: int | None = None,
        timed_out: bool = False,
    ) -> None:
        details = message + (f"\n{stderr.strip()}" if stderr.strip() else "")
        super().__init__(details)
        self.argv, self.stdout, self.stderr = argv, stdout, stderr
        self.returncode, self.timed_out = returncode, timed_out


class CResourceError(CBackendError):
    """A loaded C resource does not satisfy the fixed ABI."""


@dataclass(frozen=True, slots=True)
class COptions:
    clang_path: str | None = None
    target: str | None = None
    fast_math: bool = True
    optimization: str = "O3"
    optimization_flags: tuple[str, ...] = ()
    diagnostic_flags: tuple[str, ...] = ()
    timeout: float = 30.0
    replay: str = "auto"

    def __post_init__(self) -> None:
        if self.clang_path is not None and (
            type(self.clang_path) is not str or not self.clang_path.strip()
        ):
            raise ValueError("clang_path must be a non-empty path or None")
        if self.target is not None and (
            type(self.target) is not str or not _TARGET.fullmatch(self.target)
        ):
            raise ValueError("target must be a sanitized clang target triple")
        if type(self.fast_math) is not bool:
            raise TypeError("fast_math must be a bool")
        if self.optimization not in _OPTIMIZATIONS:
            raise ValueError(f"optimization must be one of {sorted(_OPTIMIZATIONS)}")
        optimization_flags = tuple(self.optimization_flags)
        diagnostics = tuple(self.diagnostic_flags)
        if any(flag not in _OPT_FLAGS for flag in optimization_flags):
            raise ValueError("optimization_flags contains an unsupported compiler flag")
        if any(flag not in _DIAGNOSTIC_FLAGS for flag in diagnostics):
            raise ValueError("diagnostic_flags contains an unsupported compiler flag")
        if (
            type(self.timeout) not in {int, float}
            or not math.isfinite(float(self.timeout))
            or not 0 < float(self.timeout) <= 3600
        ):
            raise ValueError("timeout must be in (0, 3600] seconds")
        if self.replay not in {"auto", "off", "required"}:
            raise ValueError("replay must be 'auto', 'off', or 'required'")
        object.__setattr__(self, "optimization_flags", optimization_flags)
        object.__setattr__(self, "diagnostic_flags", tuple(dict.fromkeys(diagnostics)))
        object.__setattr__(self, "timeout", float(self.timeout))

@dataclass(frozen=True, slots=True)
class ClangProbe:
    clang_path: str
    version: str
    target: str

    @property
    def identity(self) -> str:
        return f"{self.clang_path}|{self.version}|{self.target}"


def discover_clang(path: str | None = None) -> str:
    candidate = path or shutil.which("clang")
    if not candidate:
        raise CToolchainError("clang was not found; set COptions.clang_path")
    resolved = shutil.which(candidate) if os.path.basename(candidate) == candidate else candidate
    if not resolved or not os.path.isfile(resolved) or not os.access(resolved, os.X_OK):
        raise CToolchainError(f"clang executable is not executable: {candidate!r}")
    return os.path.realpath(resolved)


def _run(
    argv: list[str],
    *,
    timeout: float,
    input_text: str | None = None,
    cwd: str | None = None,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            argv,
            shell=False,
            check=False,
            cwd=cwd,
            input=input_text,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as error:
        raise CCompilationError("clang command timed out", argv=tuple(argv), timed_out=True) from error
    except OSError as error:
        raise CToolchainError(f"unable to invoke clang: {error}") from error


def probe_clang(
    clang_path: str | None = None,
    *,
    target: str | None = None,
    timeout: float = 30.0,
) -> ClangProbe:
    """Discover compiler identity only; capability probes are intentionally absent."""
    clang = discover_clang(clang_path)
    version_result = _run([clang, "--version"], timeout=timeout)
    if version_result.returncode:
        raise CToolchainError(version_result.stderr.strip() or "clang --version failed")
    machine_result = _run([clang, "-dumpmachine"], timeout=timeout)
    if machine_result.returncode:
        raise CToolchainError(machine_result.stderr.strip() or "clang -dumpmachine failed")
    machine = (
        machine_result.stdout.strip().splitlines()[0]
        if machine_result.stdout.strip()
        else "unknown"
    )
    return ClangProbe(clang, version_result.stdout.splitlines()[0].strip(), target or machine)


def _rendered(result: object, kernel: LinearKernelIR) -> RenderedCKernel:
    if type(result) is not RenderedCKernel:
        raise CCapabilityError("C renderer returned a non-canonical rendered kernel")
    source = result.source
    symbol = result.symbol
    abi = result.abi_version
    if not source or not _SYMBOL.fullmatch(symbol):
        raise CCapabilityError("C renderer returned invalid source or symbol")
    if "smol_" in source or "SMOL_" in source:
        raise CCapabilityError("C renderer returned a reserved backend-prefixed token")
    if abi != C_ABI_VERSION:
        raise CCapabilityError(f"unsupported C ABI version: {abi!r}")
    if (
        not _IDENTITY.fullmatch(result.source_identity)
        or f"source_identity={result.source_identity}" not in source
    ):
        raise CCapabilityError("C renderer returned an invalid source identity")
    input_ids = tuple(kernel.input_buffer_ids)
    output_ids = tuple(kernel.output_buffer_ids)
    if type(result.input_buffers) is not tuple or len(result.input_buffers) != len(input_ids):
        raise CCapabilityError("C renderer input metadata count does not match the kernel")
    if type(result.output_buffers) is not tuple or len(result.output_buffers) != len(output_ids):
        raise CCapabilityError("C renderer output metadata count does not match the kernel")
    if any(
        type(item) is not CBufferMetadata or item.dtype is None
        for item in (*result.input_buffers, *result.output_buffers)
    ):
        raise CCapabilityError("C renderer returned incomplete buffer metadata")
    if (
        tuple(item.buffer_id for item in result.input_buffers) != input_ids
        or tuple(item.buffer_id for item in result.output_buffers) != output_ids
    ):
        raise CCapabilityError("C renderer buffer metadata is not in kernel order")
    if {item.buffer_id for item in result.input_buffers} & {
        item.buffer_id for item in result.output_buffers
    }:
        raise CCapabilityError("C renderer reuses a buffer ID across input/output groups")
    parallelized = result.parallelized
    if type(parallelized) is not bool or ("#pragma omp parallel for" in source) != parallelized:
        raise CCapabilityError("C renderer parallelized metadata disagrees with its source")
    return result


def _render(kernel: LinearKernelIR) -> RenderedCKernel:
    try:
        return _rendered(render_c_kernel(kernel), kernel)
    except RenderCapabilityError as error:
        raise CCapabilityError(str(error)) from error


def _argv(
    options: COptions,
    probe: ClangProbe,
    source: Path,
    output: Path,
    *,
    parallelized: bool = False,
) -> list[str]:
    args = [probe.clang_path]
    if options.target is not None:
        args += ["-target", options.target]
    args += [
        "-std=c23",
        "-fwrapv",
        "-fPIC",
        "-shared",
        f"-{options.optimization}",
    ]
    if parallelized:
        args.append("-fopenmp")
    if options.fast_math:
        args.append("-ffast-math")
    else:
        args.extend(("-fno-fast-math", "-ffp-contract=off"))
    if "-Werror" in options.diagnostic_flags:
        args += ["-Wno-nan-infinity-disabled"]
    args += list(options.optimization_flags) + list(options.diagnostic_flags)
    args += [str(source), "-o", str(output), "-lm"]
    return args


def _identity(rendered: RenderedCKernel, options: COptions, probe: ClangProbe) -> str:
    source_payload = rendered.source.replace(rendered.symbol, "<symbol>")
    payload = (
        source_payload,
        rendered.abi_version,
        rendered.input_buffers,
        rendered.output_buffers,
        rendered.parallelized,
        options.fast_math,
        options.optimization,
        options.optimization_flags,
        options.diagnostic_flags,
        options.replay,
        probe.identity,
    )
    return json_identity(payload)


def _config_identity(options: COptions) -> str:
    payload = (
        options.clang_path,
        options.target,
        options.fast_math,
        options.optimization,
        options.optimization_flags,
        options.diagnostic_flags,
        options.replay,
    )
    return json_identity(payload)


def _configure_callable(library: ctypes.CDLL, symbol: str) -> Any:
    try:
        function = getattr(library, symbol)
    except AttributeError as error:
        raise CResourceError(f"compiled library does not export {symbol}") from error
    function.restype = ctypes.c_int32
    function.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    return function


@dataclass(frozen=True, slots=True)
class CKernelResource:
    device: str = "cpu"
    symbol: str = ""
    abi_version: str = C_ABI_VERSION
    input_buffers: tuple[CBufferMetadata, ...] = ()
    output_buffers: tuple[CBufferMetadata, ...] = ()
    compiler_identity: str = ""
    target: str = ""
    fast_math: bool = True
    config_identity: str = ""
    artifact_identity: str = ""
    artifact_path: str | None = None
    artifact_dir: str | None = None
    library: object | None = field(default=None, repr=False, compare=False)
    callable: object | None = field(default=None, repr=False, compare=False)
    source: str = field(default="", repr=False, compare=False)
    parallelized: bool = False
    _closed: bool = field(default=False, repr=False, compare=False)
    _cleanup_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @property
    def closed(self) -> bool:
        return self._closed

    def validate(self) -> None:
        if (
            type(self) is not CKernelResource
            or self.device != "cpu"
            or self.abi_version != C_ABI_VERSION
        ):
            raise CResourceError("invalid C resource ABI or device")
        if (
            not _SYMBOL.fullmatch(self.symbol)
            or self.closed
            or not callable(self.callable)
        ):
            raise CResourceError("C resource callable has been released or symbol is invalid")
        if (
            getattr(self.callable, "restype", None) is not ctypes.c_int32
            or tuple(getattr(self.callable, "argtypes", ()) or ())
            != (ctypes.POINTER(ctypes.c_void_p),)
        ):
            raise CResourceError("C resource callable has the wrong signature")
        if not _IDENTITY.fullmatch(self.artifact_identity) or not _IDENTITY.fullmatch(
            self.config_identity
        ):
            raise CResourceError("C resource identity is invalid")
        if (
            not self.compiler_identity
            or not self.target
            or not _TARGET.fullmatch(self.target)
            or type(self.fast_math) is not bool
            or type(self.parallelized) is not bool
        ):
            raise CResourceError("C resource compiler metadata is invalid")
        if ("#pragma omp parallel for" in self.source) != self.parallelized:
            raise CResourceError("C resource parallelized metadata disagrees with its source")
        for group in (self.input_buffers, self.output_buffers):
            if type(group) is not tuple or any(
                type(item) is not CBufferMetadata or item.dtype is None
                for item in group
            ):
                raise CResourceError("C resource buffer metadata is incomplete")
        if (
            len({item.buffer_id for item in self.input_buffers}) != len(self.input_buffers)
            or len({item.buffer_id for item in self.output_buffers})
            != len(self.output_buffers)
        ):
            raise CResourceError("duplicate C resource buffer metadata")
        if {item.buffer_id for item in self.input_buffers} & {item.buffer_id for item in self.output_buffers}:
            raise CResourceError("buffer IDs may not cross input/output groups")

    def clear(self) -> None:
        with self._cleanup_lock:
            if self._closed:
                return
            object.__setattr__(self, "_closed", True)
            object.__setattr__(self, "callable", None)
            object.__setattr__(self, "library", None)
            if self.artifact_dir:
                shutil.rmtree(self.artifact_dir, ignore_errors=True)


def compile_c_kernel(kernel: object, options: COptions | None = None) -> CKernelResource:
    selected = COptions() if options is None else options
    if type(selected) is not COptions:
        raise TypeError("options must be a COptions instance")
    validate = getattr(kernel, "validate", None)
    if not callable(validate):
        raise TypeError("kernel must provide LinearKernelIR.validate()")
    rendered = _render(cast(LinearKernelIR, kernel))
    probe = probe_clang(
        selected.clang_path,
        target=selected.target,
        timeout=selected.timeout,
    )
    directory = tempfile.mkdtemp(prefix="smol-jit-c-")
    resource: CKernelResource | None = None
    try:
        os.chmod(directory, stat.S_IRWXU)
        root = Path(directory)
        source_path = root / "kernel.c"
        library_path = root / "kernel.so"
        source_path.write_text(rendered.source, encoding="utf-8")
        argv = _argv(selected, probe, source_path, library_path, parallelized=rendered.parallelized)
        result = _run(argv, timeout=selected.timeout, cwd=directory)
        if result.returncode:
            raise CCompilationError(
                "clang failed while compiling C23 kernel "
                f"(target={probe.target}, compiler={probe.version})",
                argv=tuple(argv),
                stdout=result.stdout,
                stderr=result.stderr,
                returncode=result.returncode,
            )
        try:
            library = ctypes.CDLL(str(library_path))
            function = _configure_callable(library, rendered.symbol)
        except (OSError, CResourceError) as error:
            raise CCompilationError(f"compiled C kernel could not be loaded: {error}", argv=tuple(argv)) from error
        resource = CKernelResource(
            symbol=rendered.symbol,
            abi_version=rendered.abi_version,
            input_buffers=rendered.input_buffers,
            output_buffers=rendered.output_buffers,
            compiler_identity=probe.identity,
            target=probe.target,
            fast_math=selected.fast_math,
            parallelized=rendered.parallelized,
            config_identity=_config_identity(selected),
            artifact_identity=_identity(rendered, selected, probe),
            artifact_path=str(library_path),
            artifact_dir=str(root),
            library=library,
            callable=function,
            source=rendered.source,
        )
        resource.validate()
        return resource
    except Exception:
        if resource is not None:
            resource.clear()
        else:
            shutil.rmtree(directory, ignore_errors=True)
        raise


def build_clang_argv(
    options: COptions,
    probe: ClangProbe,
    source: Path,
    output: Path,
    *,
    parallelized: bool = False,
) -> tuple[str, ...]:
    if type(options) is not COptions or type(probe) is not ClangProbe:
        raise TypeError("build_clang_argv expects COptions and ClangProbe")
    return tuple(_argv(options, probe, source, output, parallelized=parallelized))


__all__ = [
    "C_ABI_VERSION",
    "CBackendError",
    "CBufferMetadata",
    "CCapabilityError",
    "CCompilationError",
    "CKernelResource",
    "COptions",
    "CResourceError",
    "CToolchainError",
    "ClangProbe",
    "RenderedCKernel",
    "build_clang_argv",
    "compile_c_kernel",
    "discover_clang",
    "probe_clang",
]
