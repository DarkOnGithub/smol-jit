"""The host/compiler boundary for the Triton backend.

This module deliberately does not import either torch or triton at module
import time.  Apart from making the base package usable on CPU-only machines,
that is useful for callers which select a backend before loading a model.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import re
import shutil
import sys
import tempfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, TypeGuard, cast

import numpy as np

from backends._shared import IDENTITY as _IDENTITY
from backends._shared import SYMBOL as _SYMBOL
from backends._shared import json_identity as _json_identity

from .render import RenderedTritonKernel, TritonLoweringDiagnostic
from .render import TritonBufferMetadata as RenderBufferMetadata
from .render import TritonCapabilityError as RenderTritonCapabilityError
from .render import render_triton_kernel as _render_triton_kernel

TRITON_ABI_VERSION = "smol-jit-triton-v1"
TRITON_MIN_VERSION = (3, 6)
TRITON_MAX_VERSION = (3, 8)
TORCH_MIN_VERSION = (2, 11)
TARGET_DEVICE = "cuda:0"
_STATUS_ABI = "smol-jit-triton-error-v1"


class TritonBackendError(RuntimeError):
    """Base class for errors raised at the Triton backend boundary."""


class TritonCapabilityError(TritonBackendError):
    """The host or a validated Linear IR feature is not supported."""


class TritonDependencyError(TritonCapabilityError):
    """Triton or PyTorch could not be imported."""


class TritonMissingDependencyError(TritonDependencyError):
    """A required optional dependency is missing."""


class TritonCUDAError(TritonCapabilityError):
    """PyTorch does not expose the required CUDA runtime."""


class TritonDeviceError(TritonCapabilityError):
    """The selected CUDA device has an invalid or unavailable identity."""


class TritonVersionError(TritonCapabilityError):
    """An installed dependency is outside the tested API range."""


class TritonAPIError(TritonCapabilityError):
    """An installed dependency lacks an API required by this backend."""


class TritonCompilationError(TritonBackendError):
    """A generated module could not be emitted or imported."""


class TritonResourceError(TritonBackendError):
    """A Triton resource is closed, malformed, or has the wrong ABI."""


@dataclass(frozen=True, slots=True)
class TritonOptions:
    """Small, immutable policy surface for the initial Triton backend."""

    replay: str = "auto"
    precision: str = "fast"
    enable_dot: bool = True
    error_checks: bool = True

    def __post_init__(self) -> None:
        if self.replay not in {"auto", "off", "required"}:
            raise ValueError("replay must be 'auto', 'off', or 'required'")
        if self.precision not in {"fast", "strict"}:
            raise ValueError("precision must be 'fast' or 'strict'")
        if type(self.enable_dot) is not bool:
            raise TypeError("enable_dot must be a bool")
        if type(self.error_checks) is not bool:
            raise TypeError("error_checks must be a bool")


@dataclass(frozen=True, slots=True)
class TritonRuntimeIdentity:
    """Actual dependency and device identity captured during validation."""

    triton_version: str
    torch_version: str
    cuda_version: str
    device_name: str
    compute_capability: tuple[int, int]
    device: str = TARGET_DEVICE
    driver_version: str | None = None

    @property
    def identity(self) -> str:
        return _json_identity(self)


@dataclass(frozen=True, slots=True)
class TritonConfigSpec:
    """One of the deliberately bounded, immutable launch configurations."""

    kwargs: tuple[tuple[str, object], ...] = ()
    num_warps: int = 2
    num_stages: int = 1
    num_ctas: int = 1

    def __post_init__(self) -> None:
        raw = self.kwargs.items() if isinstance(self.kwargs, Mapping) else self.kwargs
        pairs = tuple((str(key), value) for key, value in raw)
        object.__setattr__(self, "kwargs", pairs)
        if tuple(sorted(key for key, _ in pairs)) != tuple(key for key, _ in pairs):
            raise ValueError("Triton config kwargs must be in sorted order")
        if len({key for key, _ in pairs}) != len(pairs):
            raise ValueError("Triton config kwargs contain duplicate keys")
        if self.num_warps not in {2, 4, 8}:
            raise ValueError("Triton num_warps must be one of 2, 4, or 8")
        if self.num_stages not in {1, 2, 3}:
            raise ValueError("Triton num_stages must be one of 1, 2, or 3")
        if self.num_ctas != 1:
            raise ValueError("Triton configs must use num_ctas=1")

    @property
    def kwargs_dict(self) -> dict[str, object]:
        return dict(self.kwargs)


_CONFIGS = (
    TritonConfigSpec((), 2, 1, 1),
    TritonConfigSpec((), 4, 2, 1),
    TritonConfigSpec((), 8, 3, 1),
)


@dataclass(frozen=True, slots=True)
class TritonBufferMetadata:
    """Ordered dtype and flat-storage facts supplied by the renderer adapter.

    ``shape`` is optional because the renderer reports a flat storage extent,
    not the logical tensor shape used by the execution plan.
    """

    buffer_id: int
    dtype: np.dtype | None = None
    shape: tuple[int, ...] | None = None
    nbytes: int | None = None
    storage_dtype: np.dtype | None = None
    storage_extent: int | None = None

    def __post_init__(self) -> None:
        if type(self.buffer_id) is not int or self.buffer_id < 0:
            raise TypeError("Triton buffer ID must be a non-negative integer")
        shape = None if self.shape is None else tuple(self.shape)
        if shape is not None and any(type(dim) is not int or dim <= 0 for dim in shape):
            raise ValueError("Triton buffer shape dimensions must be positive")
        object.__setattr__(self, "shape", shape)
        if self.storage_extent is not None and (
            type(self.storage_extent) is not int or self.storage_extent < 0
        ):
            raise ValueError("Triton storage extent must be a non-negative integer")
        if self.dtype is not None:
            object.__setattr__(self, "dtype", np.dtype(self.dtype))
        if self.storage_dtype is None and self.dtype is not None:
            object.__setattr__(self, "storage_dtype", self.dtype)
        elif self.storage_dtype is not None:
            object.__setattr__(self, "storage_dtype", np.dtype(self.storage_dtype))
        if self.nbytes is not None and (type(self.nbytes) is not int or self.nbytes < 0):
            raise ValueError("Triton buffer nbytes must be non-negative")
        if self.dtype is not None:
            if self.storage_extent is not None:
                expected = self.dtype.itemsize * self.storage_extent
            elif shape is not None:
                expected = self.dtype.itemsize * (int(np.prod(shape)) if shape else 1)
            else:
                expected = None
            if expected is not None and self.nbytes is not None and self.nbytes != expected:
                raise ValueError("Triton buffer nbytes disagrees with dtype and shape")
            if expected is not None:
                object.__setattr__(self, "nbytes", expected)

    @property
    def extent(self) -> int | None:
        """Compatibility spelling for the renderer's flat storage extent."""
        return self.storage_extent


def _version_pair(value: object, name: str) -> tuple[int, int]:
    match = re.match(r"\s*(\d+)\.(\d+)", str(value))
    if match is None:
        raise TritonVersionError(f"cannot determine {name} version from {value!s}")
    return int(match.group(1)), int(match.group(2))


def _module_version(module: ModuleType, name: str) -> str:
    version = getattr(module, "__version__", None)
    if not isinstance(version, str) or not version:
        raise TritonAPIError(f"{name} does not expose a string __version__")
    return version


def _import_dependency(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except (ImportError, ModuleNotFoundError) as error:
        raise TritonMissingDependencyError(
            f"Triton backend requires optional dependency {name!r}: {error}"
        ) from error


def _valid_compute_capability(value: object) -> TypeGuard[tuple[int, int]]:
    if type(value) is not tuple or len(value) != 2:
        return False
    major, minor = value
    return (
        type(major) is int
        and type(minor) is int
        and major >= 1
        and minor >= 0
    )


def validate_triton_availability(
    *, torch_module: ModuleType | object | None = None,
    triton_module: ModuleType | object | None = None,
) -> TritonRuntimeIdentity:
    """Validate the host/device contract and return the detected identity.

    Module arguments are an intentional test seam and are also useful to
    embedders that load an isolated torch installation.  They do not alter
    the package's lazy import behaviour.
    """
    torch = _import_dependency("torch") if torch_module is None else torch_module
    triton = _import_dependency("triton") if triton_module is None else triton_module
    torch_version = _module_version(cast(ModuleType, torch), "PyTorch")
    triton_version = _module_version(cast(ModuleType, triton), "Triton")
    triton_pair = _version_pair(triton_version, "Triton")
    if triton_pair < TRITON_MIN_VERSION or triton_pair >= TRITON_MAX_VERSION:
        raise TritonVersionError(
            f"Triton {triton_version} is unsupported; Triton >= 3.6 and < 3.8 is required"
        )
    if _version_pair(torch_version, "PyTorch") < TORCH_MIN_VERSION:
        raise TritonVersionError(
            f"PyTorch {torch_version} is unsupported; PyTorch >= 2.11 is required"
        )

    cuda = getattr(torch, "cuda", None)
    required_cuda_api = ("is_available", "device_count", "get_device_name", "get_device_capability")
    if cuda is None or any(not callable(getattr(cuda, name, None)) for name in required_cuda_api):
        raise TritonAPIError("PyTorch CUDA API is incomplete for the Triton backend")
    try:
        available = cuda.is_available()
    except Exception as error:
        raise TritonAPIError(f"PyTorch CUDA availability query failed: {error}") from error
    if type(available) is not bool:
        raise TritonAPIError("PyTorch CUDA is_available() did not return a bool")
    if not available:
        raise TritonCUDAError("PyTorch reports CUDA unavailable; Triton requires CUDA")
    try:
        count = int(cuda.device_count())
        if count < 1:
            raise TritonDeviceError(
                "Triton requires at least one CUDA device so cuda:0 is available"
            )
        device_name = str(cuda.get_device_name(0))
        capability = tuple(int(item) for item in cuda.get_device_capability(0))
    except TritonBackendError:
        raise
    except Exception as error:
        raise TritonAPIError(f"PyTorch CUDA device identity query failed: {error}") from error
    if not device_name.strip():
        raise TritonDeviceError("PyTorch returned an empty CUDA device name for cuda:0")
    if not _valid_compute_capability(capability):
        raise TritonDeviceError(
            f"invalid CUDA compute capability at cuda:0: {capability!r}"
        )
    cuda_version = getattr(getattr(torch, "version", None), "cuda", None)
    if not isinstance(cuda_version, str) or not cuda_version:
        raise TritonCUDAError("PyTorch does not expose a CUDA version")
    config = getattr(triton, "Config", None)
    jit = getattr(triton, "jit", None)
    if not callable(config) or not callable(jit):
        raise TritonAPIError("Triton must expose callable Config and jit APIs")
    try:
        signature = inspect.signature(config)
        if "num_ctas" not in signature.parameters and not any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        ):
            raise TritonAPIError("installed Triton.Config lacks the required num_ctas API")
    except TritonBackendError:
        raise
    except (TypeError, ValueError) as error:
        raise TritonAPIError(f"cannot inspect installed Triton.Config API: {error}") from error
    driver = None
    driver_query = getattr(getattr(torch, "_C", None), "_cuda_getDriverVersion", None)
    if callable(driver_query):
        try:
            driver = str(driver_query())
        except (OSError, RuntimeError, TypeError, ValueError):
            driver = None
    return TritonRuntimeIdentity(
        triton_version=triton_version,
        torch_version=torch_version,
        cuda_version=cuda_version,
        device=TARGET_DEVICE,
        device_name=device_name,
        compute_capability=capability,
        driver_version=driver,
    )


def select_triton_config(
    program_extents: tuple[int, ...],
    lane_block: int,
    dtypes: Sequence[np.dtype],
    *,
    dot_selected: bool = False,
) -> TritonConfigSpec:
    """Choose one fixed config without searching or autotuning."""
    work = max(1, int(np.prod(program_extents)) if program_extents else 1) * lane_block
    if dot_selected:
        # A direct M=N=1 vector dot is a tiny specialization even when dot
        # lowering was selected.  Scale only from the static work/K/lane
        # extent; never use dot as a reason to jump straight to the largest
        # bounded launch configuration.
        if work <= 256:
            return _CONFIGS[0]
        if work < 4096:
            return _CONFIGS[1]
        return _CONFIGS[2]
    if work <= 256 or all(np.dtype(dtype).itemsize <= 2 for dtype in dtypes):
        return _CONFIGS[0]
    if work >= 4096:
        return _CONFIGS[2]
    return _CONFIGS[1]


def _render(kernel: object, options: TritonOptions) -> object:
    """Compiler seam around the in-repository renderer."""
    try:
        return _render_triton_kernel(cast(Any, kernel), options=options)
    except RenderTritonCapabilityError as error:
        raise TritonCapabilityError(str(error)) from error


def render_triton_kernel(kernel: object, options: TritonOptions | None = None) -> object:
    """Render through the in-repository Triton renderer."""
    return _render(kernel, TritonOptions() if options is None else options)


def _metadata(value: RenderBufferMetadata) -> TritonBufferMetadata:
    return TritonBufferMetadata(
        value.buffer_id,
        value.dtype,
        storage_extent=value.extent,
    )


def _source_identity(source: str, symbol: str) -> str:
    return _json_identity({"source": source.replace(symbol, "<symbol>"), "symbol": "<symbol>"})


@dataclass(frozen=True, slots=True)
class TritonKernelResource:
    """Immutable resource metadata with private, lock-protected live handles."""

    device: str = "gpu"
    target_device: str = TARGET_DEVICE
    abi_version: str = TRITON_ABI_VERSION
    triton_version: str = ""
    torch_version: str = ""
    cuda_version: str = ""
    device_name: str = ""
    compute_capability: tuple[int, int] = (0, 0)
    input_buffers: tuple[TritonBufferMetadata, ...] = ()
    output_buffers: tuple[TritonBufferMetadata, ...] = ()
    program_extents: tuple[int, ...] = ()
    program_rank: int = 0
    lane_block: int = 128
    grid: tuple[int, ...] = (1,)
    symbol: str = ""
    source: str = field(default="", repr=False, compare=False)
    source_identity: str = ""
    artifact_identity: str = ""
    config_kwargs: tuple[tuple[str, object], ...] = ()
    num_warps: int = 2
    num_stages: int = 1
    num_ctas: int = 1
    precision: str = "fast"
    enable_dot: bool = True
    error_checks: bool = True
    dot_selected: bool = False
    dot_reason: str = "fallback"
    diagnostics: str = ""
    error_abi_version: str = _STATUS_ABI
    error_capability: bool = True
    recognized_matmul: str | None = None
    artifact_path: str | None = field(default=None, compare=False)
    artifact_dir: str | None = field(default=None, compare=False)
    _module: object | None = field(default=None, repr=False, compare=False)
    _function: object | None = field(default=None, repr=False, compare=False)
    _tempdir: Path | None = field(default=None, repr=False, compare=False)
    _triton_module: object | None = field(default=None, repr=False, compare=False)
    _config: object | None = field(default=None, repr=False, compare=False)
    _closed: bool = field(default=False, repr=False, compare=False)
    _cleanup_lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def module(self) -> object:
        if self._closed or self._module is None:
            raise TritonResourceError("Triton resource module has been released")
        return self._module

    @property
    def function(self) -> object:
        if self._closed or self._function is None:
            raise TritonResourceError("Triton resource function has been released")
        return self._function

    @property
    def input_buffer_ids(self) -> tuple[int, ...]:
        return tuple(item.buffer_id for item in self.input_buffers)

    @property
    def output_buffer_ids(self) -> tuple[int, ...]:
        return tuple(item.buffer_id for item in self.output_buffers)

    @property
    def storage_dtypes(self) -> tuple[np.dtype | None, ...]:
        return tuple(item.storage_dtype for item in (*self.input_buffers, *self.output_buffers))

    @property
    def storage_extents(self) -> tuple[int | None, ...]:
        return tuple(item.storage_extent for item in (*self.input_buffers, *self.output_buffers))

    @property
    def config_spec(self) -> TritonConfigSpec:
        return TritonConfigSpec(self.config_kwargs, self.num_warps, self.num_stages, self.num_ctas)

    @property
    def launch_kwargs(self) -> dict[str, object]:
        """Direct JIT launch fields accepted by Triton 3.6.

        The actual ``triton.Config`` object remains available through
        :attr:`config` for diagnostics and API probing, but is never passed to
        ``warmup`` or ``function[grid]``.
        """
        values = self.config_spec.kwargs_dict
        values.update(
            num_warps=self.num_warps,
            num_stages=self.num_stages,
            num_ctas=self.num_ctas,
        )
        return values

    @property
    def config(self) -> object:
        """Create the actual Triton.Config only when a launch needs it."""
        with self._cleanup_lock:
            if self._closed:
                raise TritonResourceError("cannot create config for a cleared Triton resource")
            if self._config is None:
                try:
                    triton = self._triton_module
                    if triton is None:
                        triton = importlib.import_module("triton")
                    object.__setattr__(self, "_config", cast(Any, triton).Config(
                        self.config_spec.kwargs_dict,
                        num_warps=self.num_warps,
                        num_stages=self.num_stages,
                        num_ctas=self.num_ctas,
                    ))
                except TritonBackendError:
                    raise
                except Exception as error:
                    raise TritonCompilationError(f"could not create Triton.Config: {error}") from error
            return self._config

    def validate(self) -> None:
        if type(self) is not TritonKernelResource:
            raise TritonResourceError("resource must be an exact TritonKernelResource")
        if self.device != "gpu" or self.target_device != TARGET_DEVICE or self.abi_version != TRITON_ABI_VERSION:
            raise TritonResourceError("invalid Triton resource ABI or device")
        if type(self.device_name) is not str or not self.device_name.strip():
            raise TritonResourceError("Triton resource device name is invalid")
        if not _valid_compute_capability(self.compute_capability):
            raise TritonResourceError("Triton resource compute capability is invalid")
        if self._closed or not callable(self._function) or self._module is None:
            raise TritonResourceError("Triton resource callable has been released")
        if not _SYMBOL.fullmatch(self.symbol):
            raise TritonResourceError("Triton resource symbol is invalid")
        if not self.artifact_identity or not _IDENTITY.fullmatch(self.artifact_identity):
            raise TritonResourceError("Triton artifact identity is invalid")
        if not self.source_identity or not _IDENTITY.fullmatch(self.source_identity):
            raise TritonResourceError("Triton source identity is invalid")
        if self.program_rank != len(self.program_extents) or any(item <= 0 for item in self.program_extents):
            raise TritonResourceError("Triton program extents are invalid")
        expected_grid = self.program_extents if self.program_extents else (1,)
        if self.grid != expected_grid or self.lane_block <= 0:
            raise TritonResourceError("Triton grid or lane block is invalid")
        if self.num_ctas != 1 or self.num_warps not in {2, 4, 8}:
            raise TritonResourceError("Triton resource launch config is invalid")
        if (
            self.precision not in {"fast", "strict"}
            or type(self.error_checks) is not bool
            or type(self.error_capability) is not bool
        ):
            raise TritonResourceError("Triton resource policy metadata is invalid")
        groups = (self.input_buffers, self.output_buffers)
        for group in groups:
            if type(group) is not tuple or any(type(item) is not TritonBufferMetadata or item.dtype is None for item in group):
                raise TritonResourceError("Triton resource buffer metadata is incomplete")
            if len({item.buffer_id for item in group}) != len(group):
                raise TritonResourceError("duplicate Triton resource buffer ID")
        if {item.buffer_id for item in self.input_buffers} & {item.buffer_id for item in self.output_buffers}:
            raise TritonResourceError("Triton buffer IDs may not cross input/output groups")

    def _invoke(self, args: tuple[object, ...], *, warmup: bool) -> object:
        self.validate()
        function = self.function
        try:
            if warmup:
                method = cast(Any, function).warmup
                return method(*args, grid=self.grid, **self.launch_kwargs)
            launcher = function[self.grid]  # type: ignore[index]
            return launcher(*args, **self.launch_kwargs)
        except TritonBackendError:
            raise
        except Exception as error:
            action = "warm up" if warmup else "launch"
            raise TritonCompilationError(f"could not {action} Triton kernel {self.symbol}: {error}") from error

    def warmup(self, args: Sequence[object] = ()) -> object:
        """Warm the one selected specialization on the caller-owned stream."""
        return self._invoke(tuple(args), warmup=True)

    def launch(self, args: Sequence[object] = ()) -> object:
        """Launch through the current Torch stream; runtime owns stream scope."""
        return self._invoke(tuple(args), warmup=False)

    def clear(self) -> None:
        with self._cleanup_lock:
            if self._closed:
                return
            object.__setattr__(self, "_closed", True)
            module = self._module
            object.__setattr__(self, "_function", None)
            object.__setattr__(self, "_module", None)
            object.__setattr__(self, "_triton_module", None)
            object.__setattr__(self, "_config", None)
            if module is not None:
                module_name = getattr(module, "__name__", "")
                if sys.modules.get(module_name) is module:
                    sys.modules.pop(module_name, None)
            if self._tempdir is not None:
                shutil.rmtree(self._tempdir, ignore_errors=True)
            object.__setattr__(self, "_tempdir", None)


def _normalise_rendered(
    kernel: object, rendered: object, options: TritonOptions
) -> tuple[
    RenderedTritonKernel,
    tuple[TritonBufferMetadata, ...],
    tuple[TritonBufferMetadata, ...],
    TritonConfigSpec,
    bool,
    str,
]:
    if type(rendered) is not RenderedTritonKernel:
        raise TritonCapabilityError(
            "Triton renderer returned a non-canonical rendered kernel"
        )
    checked = cast(RenderedTritonKernel, rendered)
    extents = checked.program_extents
    rank = getattr(kernel, "program_rank", None)
    diagnostic = checked.diagnostic
    typed_fields = (
        (checked.source, str),
        (checked.symbol, str),
        (checked.input_buffers, tuple),
        (checked.output_buffers, tuple),
        (extents, tuple),
        (checked.grid, tuple),
        (checked.lane_block, int),
        (checked.error_capable, bool),
        (checked.dot_selected, bool),
        (checked.dot_reason, str),
        (diagnostic, TritonLoweringDiagnostic),
        (checked.precision, str),
    )
    if (
        any(type(value) is not expected for value, expected in typed_fields)
        or not checked.source.strip()
        or not _SYMBOL.fullmatch(checked.symbol)
        or type(rank) is not int
        or extents != getattr(kernel, "program_extents", None)
        or len(extents) != rank
        or any(type(extent) is not int or extent <= 0 for extent in extents)
        or checked.grid != (extents or (1,))
        or checked.lane_block <= 0
        or type(diagnostic.dot_selected) is not bool
        or type(diagnostic.dot_reason) is not str
        or type(diagnostic.lowering) is not str
        or diagnostic.dot_selected != checked.dot_selected
        or diagnostic.dot_reason != checked.dot_reason
        or checked.precision != options.precision
        or (
            checked.recognized_matmul is not None
            and not isinstance(checked.recognized_matmul, str)
        )
    ):
        raise TritonCapabilityError("Triton renderer returned invalid closed metadata")
    if any(
        type(item) is not RenderBufferMetadata
        for item in (*checked.input_buffers, *checked.output_buffers)
    ):
        raise TritonCapabilityError(
            "Triton renderer returned non-canonical buffer metadata"
        )
    if any(
        type(item.buffer_id) is not int
        or item.buffer_id < 0
        or not isinstance(item.dtype, np.dtype)
        or type(item.extent) is not int
        or item.extent < 0
        for item in (*checked.input_buffers, *checked.output_buffers)
    ):
        raise TritonCapabilityError("Triton renderer returned invalid buffer metadata")

    try:
        inputs = tuple(_metadata(item) for item in checked.input_buffers)
        outputs = tuple(_metadata(item) for item in checked.output_buffers)
    except (TypeError, ValueError) as error:
        raise TritonCapabilityError(
            "Triton renderer returned invalid buffer metadata"
        ) from error
    if (
        tuple(item.buffer_id for item in inputs)
        != tuple(getattr(kernel, "input_buffer_ids", ()))
        or tuple(item.buffer_id for item in outputs)
        != tuple(getattr(kernel, "output_buffer_ids", ()))
    ):
        raise TritonCapabilityError(
            "Triton renderer buffer metadata is not in kernel order"
        )

    dot_selected = checked.dot_selected and options.enable_dot
    config = select_triton_config(
        extents,
        checked.lane_block,
        tuple(
            item.dtype
            for item in (*inputs, *outputs)
            if item.dtype is not None
        ),
        dot_selected=dot_selected,
    )
    return (
        checked,
        inputs,
        outputs,
        config,
        dot_selected,
        checked.dot_reason if options.enable_dot else "dot-disabled-by-options",
    )


class TritonCompiler:
    """Availability-checked compiler which emits/imports one real Python file."""

    def __init__(
        self,
        options: TritonOptions | None = None,
        *,
        torch_module: ModuleType | object | None = None,
        triton_module: ModuleType | object | None = None,
    ) -> None:
        self.options = TritonOptions() if options is None else options
        if type(self.options) is not TritonOptions:
            raise TypeError("options must be a TritonOptions instance")
        self._triton_module = triton_module
        self._torch_module = torch_module
        self.identity = validate_triton_availability(
            torch_module=torch_module, triton_module=triton_module
        )

    def compile(self, kernel: object) -> TritonKernelResource:
        validate = getattr(kernel, "validate", None)
        if not callable(validate):
            raise TypeError("kernel must provide LinearKernelIR.validate()")
        rendered, inputs, outputs, config, dot_selected, dot_reason = (
            _normalise_rendered(kernel, _render(kernel, self.options), self.options)
        )
        identity_payload = {
            "abi": TRITON_ABI_VERSION,
            "kernel": cast(Any, kernel).render() if callable(getattr(kernel, "render", None)) else kernel,
            "program_extents": rendered.program_extents,
            "inputs": inputs,
            "outputs": outputs,
            "source": _source_identity(rendered.source, rendered.symbol),
            "identity": self.identity,
            "options": self.options,
            "config": config,
        }
        artifact_identity = _json_identity(identity_payload)
        tempdir = Path(tempfile.mkdtemp(prefix="smol-jit-triton-"))
        source_path = tempdir / "kernel.py"
        module_name = f"smol_jit_triton_{artifact_identity[:24]}"
        module: ModuleType | None = None
        resource: TritonKernelResource | None = None
        try:
            source_path.write_text(rendered.source, encoding="utf-8", newline="\n")
            spec = importlib.util.spec_from_file_location(module_name, source_path)
            if spec is None or spec.loader is None:
                raise TritonCompilationError("could not create an import spec for generated Triton module")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            missing = object()
            injected: dict[str, object] = {}
            for name, dependency in (
                ("triton", self._triton_module),
                ("torch", self._torch_module),
            ):
                if dependency is not None:
                    injected[name] = sys.modules.get(name, missing)
                    sys.modules[name] = cast(ModuleType, dependency)
            try:
                spec.loader.exec_module(module)
            finally:
                for name, previous in injected.items():
                    if previous is missing:
                        sys.modules.pop(name, None)
                    else:
                        sys.modules[name] = cast(ModuleType, previous)
            function = getattr(module, rendered.symbol, None)
            if not callable(function):
                raise TritonCompilationError(
                    f"generated Triton module does not export {rendered.symbol}"
                )
            resource = TritonKernelResource(
                triton_version=self.identity.triton_version,
                torch_version=self.identity.torch_version,
                cuda_version=self.identity.cuda_version,
                device_name=self.identity.device_name,
                compute_capability=self.identity.compute_capability,
                input_buffers=inputs,
                output_buffers=outputs,
                program_extents=rendered.program_extents,
                program_rank=len(rendered.program_extents),
                lane_block=rendered.lane_block,
                grid=rendered.grid,
                symbol=rendered.symbol,
                source=rendered.source,
                source_identity=_source_identity(rendered.source, rendered.symbol),
                artifact_identity=artifact_identity,
                config_kwargs=config.kwargs,
                num_warps=config.num_warps,
                num_stages=config.num_stages,
                num_ctas=config.num_ctas,
                precision=self.options.precision,
                enable_dot=self.options.enable_dot,
                error_checks=self.options.error_checks,
                dot_selected=dot_selected,
                dot_reason=dot_reason,
                diagnostics=rendered.diagnostics,
                error_capability=rendered.error_capable,
                recognized_matmul=rendered.recognized_matmul,
                artifact_path=str(source_path),
                artifact_dir=str(tempdir),
                _module=module,
                _function=function,
                _tempdir=tempdir,
                _triton_module=self._triton_module,
            )
            resource.validate()
            return resource
        except TritonBackendError:
            if resource is not None:
                resource.clear()
            else:
                if module is not None:
                    sys.modules.pop(module_name, None)
                shutil.rmtree(tempdir, ignore_errors=True)
            raise
        except Exception as error:
            if resource is not None:
                resource.clear()
            else:
                sys.modules.pop(module_name, None)
                shutil.rmtree(tempdir, ignore_errors=True)
            raise TritonCompilationError(f"failed to import generated Triton module: {error}") from error


def compile_triton_kernel(
    kernel: object,
    options: TritonOptions | None = None,
    *,
    compiler: TritonCompiler | None = None,
) -> TritonKernelResource:
    """Compile a LinearKernelIR through a lazily imported Triton module."""
    selected = compiler if compiler is not None else TritonCompiler(options)
    if options is not None and selected.options != options:
        raise ValueError("compiler options do not agree with requested Triton options")
    return selected.compile(kernel)


__all__ = [
    "TARGET_DEVICE",
    "TRITON_ABI_VERSION",
    "TRITON_MAX_VERSION",
    "TritonAPIError",
    "TritonBackendError",
    "TritonBufferMetadata",
    "TritonCUDAError",
    "TritonCapabilityError",
    "TritonCompilationError",
    "TritonCompiler",
    "TritonConfigSpec",
    "TritonDependencyError",
    "TritonDeviceError",
    "TritonKernelResource",
    "TritonMissingDependencyError",
    "TritonOptions",
    "TritonResourceError",
    "TritonRuntimeIdentity",
    "TritonVersionError",
    "compile_triton_kernel",
    "render_triton_kernel",
    "select_triton_config",
    "validate_triton_availability",
]
