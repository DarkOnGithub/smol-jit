"""The host/compiler boundary for the Triton backend.

This module deliberately does not import either torch or triton at module
import time.  Apart from making the base package usable on CPU-only machines,
that is useful for callers which select a backend before loading a model.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import json
import re
import shutil
import sys
import tempfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np

TRITON_ABI_VERSION = "smol-triton-v1"
TRITON_MIN_VERSION = (3, 6)
TRITON_MAX_VERSION = (3, 8)
TORCH_MIN_VERSION = (2, 11)
TARGET_DEVICE = "cuda:0"
TARGET_NAME = "NVIDIA GeForce RTX 3070 Laptop GPU"
TARGET_COMPUTE_CAPABILITY = (8, 6)
_SYMBOL = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_STATUS_ABI = "smol-triton-error-v1"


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
    """The available CUDA device is not the fixed initial target."""


class TritonVersionError(TritonCapabilityError):
    """An installed dependency is outside the tested API range."""


class TritonAPIError(TritonCapabilityError):
    """An installed dependency lacks an API required by this backend."""


class TritonCompilationError(TritonBackendError):
    """A generated module could not be emitted or imported."""


class TritonResourceError(TritonBackendError):
    """A Triton resource is closed, malformed, or has the wrong ABI."""


# These names are useful to clients which use the same terminology as the C
# backend.  They remain aliases, rather than a second exception hierarchy.
TritonCompilerError = TritonCompilationError
TritonVersionCapabilityError = TritonVersionError
TritonAvailabilityError = TritonCapabilityError
TritonResourceValidationError = TritonResourceError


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
    device: str = TARGET_DEVICE
    device_name: str = TARGET_NAME
    compute_capability: tuple[int, int] = TARGET_COMPUTE_CAPABILITY
    driver_version: str | None = None

    @property
    def identity(self) -> str:
        return _json_identity(self)


# Shorter spelling retained as part of the public compiler API.
TritonIdentity = TritonRuntimeIdentity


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
            raise ValueError("SM86 Triton configs must use num_ctas=1")

    @property
    def kwargs_dict(self) -> dict[str, object]:
        return dict(self.kwargs)


_CONFIGS = (
    TritonConfigSpec((), 2, 1, 1),
    TritonConfigSpec((), 4, 2, 1),
    TritonConfigSpec((), 8, 3, 1),
)
TRITON_CONFIG_CHOICES = _CONFIGS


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


def _canonical(value: object) -> object:
    """Convert metadata to JSON without reprs or object addresses."""
    if isinstance(value, np.dtype):
        return {"dtype": value.str}
    if isinstance(value, Enum):
        return {"enum": f"{type(value).__name__}.{value.name}"}
    if isinstance(value, (str, bool, int)) or value is None:
        return value
    if isinstance(value, float):
        return {"float": value.hex()}
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _canonical(value[key]) for key in sorted(value, key=str)}
    if is_dataclass(value):
        return {item.name: _canonical(getattr(value, item.name)) for item in fields(value)}
    # Kernel fixtures and renderer records sometimes expose a simple named
    # object rather than a dataclass.  Never serialize its repr.
    attrs = getattr(value, "__dict__", None)
    if isinstance(attrs, dict):
        return {str(key): _canonical(item) for key, item in sorted(attrs.items())}
    return {"type": f"{type(value).__module__}.{type(value).__qualname__}"}


def _json_identity(value: object) -> str:
    payload = json.dumps(_canonical(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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


def validate_triton_availability(
    *, torch_module: ModuleType | object | None = None,
    triton_module: ModuleType | object | None = None,
) -> TritonRuntimeIdentity:
    """Validate the fixed host/device contract and return actual identities.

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
        if count != 1:
            raise TritonDeviceError(
                f"Triton targets exactly one CUDA device at cuda:0; found {count} devices"
            )
        device_name = str(cuda.get_device_name(0))
        capability = tuple(int(item) for item in cuda.get_device_capability(0))
    except TritonBackendError:
        raise
    except Exception as error:
        raise TritonAPIError(f"PyTorch CUDA device identity query failed: {error}") from error
    if device_name != TARGET_NAME:
        raise TritonDeviceError(
            f"unsupported Triton device at cuda:0: {device_name!r}; expected {TARGET_NAME!r}"
        )
    if capability != TARGET_COMPUTE_CAPABILITY:
        raise TritonDeviceError(
            f"unsupported compute capability at cuda:0: SM{capability[0]}{capability[1]}; "
            "expected SM86"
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
        compute_capability=cast(tuple[int, int], capability),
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


def _field(record: object, name: str, default: object = None) -> object:
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


def _render_kernel(kernel: object, options: TritonOptions) -> object:
    try:
        renderer = importlib.import_module("backends.triton.render")
    except (ImportError, ModuleNotFoundError) as error:
        raise TritonCapabilityError(
            "Triton renderer is not installed yet; complete the renderer boundary before compiling"
        ) from error
    function = getattr(renderer, "render_triton_kernel", None)
    if not callable(function):
        raise TritonAPIError("Triton renderer must expose render_triton_kernel")
    try:
        return function(kernel, options=options)
    except TypeError as error:
        # The Phase 2 renderer adapter intentionally permits the renderer to
        # expose the smaller render(kernel) form while integration settles.
        if "options" not in str(error):
            raise TritonCapabilityError(f"Triton renderer rejected the kernel: {error}") from error
        try:
            return function(kernel)
        except Exception as fallback_error:
            if type(fallback_error).__name__ == "TritonCapabilityError":
                raise TritonCapabilityError(str(fallback_error)) from fallback_error
            raise
    except Exception as error:
        if type(error).__name__ == "TritonCapabilityError":
            raise TritonCapabilityError(str(error)) from error
        raise


def render_triton_kernel(kernel: object, options: TritonOptions | None = None) -> object:
    """Small renderer adapter kept here until the renderer lane lands."""
    return _render_kernel(kernel, TritonOptions() if options is None else options)


def _render(kernel: object, options: TritonOptions) -> object:
    """Patchable compiler seam, mirroring the C compiler boundary."""
    return render_triton_kernel(kernel, options)


def _metadata(value: object, fallback_id: int) -> TritonBufferMetadata:
    if isinstance(value, TritonBufferMetadata):
        return value
    buffer_id = _field(value, "buffer_id", fallback_id)
    dtype = _field(value, "dtype", None)
    shape_value = _field(value, "shape", None)
    shape = None if shape_value is None else cast(tuple[int, ...], shape_value)
    extent = _field(value, "extent", None)
    nbytes = _field(value, "nbytes", None)
    storage_dtype = _field(value, "storage_dtype", _field(value, "storage", None))
    return TritonBufferMetadata(
        cast(int, buffer_id),
        cast(np.dtype | None, dtype),
        shape,
        cast(int | None, nbytes),
        cast(np.dtype | None, storage_dtype),
        cast(int | None, extent),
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
    device_name: str = TARGET_NAME
    compute_capability: tuple[int, int] = TARGET_COMPUTE_CAPABILITY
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
        if self.device_name != TARGET_NAME or self.compute_capability != TARGET_COMPUTE_CAPABILITY:
            raise TritonResourceError("Triton resource device identity is not the fixed SM86 target")
        if self._closed or not callable(self._function) or self._module is None:
            raise TritonResourceError("Triton resource callable has been released")
        if not _SYMBOL.fullmatch(self.symbol):
            raise TritonResourceError("Triton resource symbol is invalid")
        if not self.artifact_identity or not re.fullmatch(r"[0-9a-f]{64}", self.artifact_identity):
            raise TritonResourceError("Triton artifact identity is invalid")
        if not self.source_identity or not re.fullmatch(r"[0-9a-f]{64}", self.source_identity):
            raise TritonResourceError("Triton source identity is invalid")
        if self.program_rank != len(self.program_extents) or any(item <= 0 for item in self.program_extents):
            raise TritonResourceError("Triton program extents are invalid")
        expected_grid = self.program_extents if self.program_extents else (1,)
        if self.grid != expected_grid or self.lane_block <= 0:
            raise TritonResourceError("Triton grid or lane block is invalid")
        if self.num_ctas != 1 or self.num_warps not in {2, 4, 8}:
            raise TritonResourceError("Triton resource config is not SM86-safe")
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


def _normalise_rendered(kernel: object, rendered: object, options: TritonOptions) -> dict[str, object]:
    source = _field(rendered, "source", None)
    symbol = _field(rendered, "symbol", None)
    if not isinstance(source, str) or not source.strip() or not isinstance(symbol, str) or not _SYMBOL.fullmatch(symbol):
        raise TritonCapabilityError("Triton renderer returned invalid source or symbol")
    input_ids = tuple(getattr(kernel, "input_buffer_ids", ()))
    output_ids = tuple(getattr(kernel, "output_buffer_ids", ()))
    raw_inputs = tuple(cast(Sequence[object], _field(rendered, "input_buffers", ())))
    raw_outputs = tuple(cast(Sequence[object], _field(rendered, "output_buffers", ())))
    if len(raw_inputs) != len(input_ids) or len(raw_outputs) != len(output_ids):
        raise TritonCapabilityError("Triton renderer buffer metadata count does not match the kernel")
    inputs = tuple(_metadata(item, buffer_id) for item, buffer_id in zip(raw_inputs, input_ids))
    outputs = tuple(_metadata(item, buffer_id) for item, buffer_id in zip(raw_outputs, output_ids))
    if tuple(item.buffer_id for item in inputs) != input_ids or tuple(item.buffer_id for item in outputs) != output_ids:
        raise TritonCapabilityError("Triton renderer buffer metadata is not in kernel order")
    extents = tuple(cast(Sequence[int], _field(rendered, "program_extents", getattr(kernel, "program_extents", ()))))
    rank = int(cast(int, _field(rendered, "program_rank", getattr(kernel, "program_rank", len(extents)))))
    if len(extents) != rank or any(type(item) is not int or item <= 0 for item in extents):
        raise TritonCapabilityError("Triton renderer returned invalid program extents")
    lane_block = int(cast(int, _field(rendered, "lane_block", _field(rendered, "block_size", 128))))
    grid = tuple(cast(Sequence[int], _field(rendered, "grid", extents if extents else (1,))))
    if grid != (extents if extents else (1,)):
        raise TritonCapabilityError("Triton renderer grid does not match program extents")
    dot_selected = _field(rendered, "dot_selected", False)
    if type(dot_selected) is not bool:
        raise TritonCapabilityError("Triton renderer dot_selected must be a bool")
    raw_reason = _field(rendered, "dot_reason", "fallback")
    raw_diagnostic = _field(rendered, "diagnostics", _field(rendered, "diagnostic", ""))
    if not isinstance(raw_reason, str):
        raise TritonCapabilityError("Triton renderer dot diagnostics must be a stable string")
    if not isinstance(raw_diagnostic, str):
        diagnostic_reason = _field(raw_diagnostic, "dot_reason", raw_reason)
        lowering = _field(raw_diagnostic, "lowering", "ordinary")
        if not isinstance(diagnostic_reason, str) or not isinstance(lowering, str):
            raise TritonCapabilityError("Triton renderer diagnostics must be stable strings")
        raw_diagnostic = f"lowering={lowering}; dot={diagnostic_reason}"
    if not isinstance(raw_diagnostic, str):
        raise TritonCapabilityError("Triton renderer diagnostics must be stable strings")
    dot_reason = raw_reason
    diagnostic = raw_diagnostic
    error_capable = _field(rendered, "error_capable", True)
    if type(error_capable) is not bool:
        raise TritonCapabilityError("Triton renderer error_capable must be a bool")
    recognized = _field(rendered, "recognized_matmul", None)
    if recognized is not None and not isinstance(recognized, str):
        raise TritonCapabilityError("Triton renderer matmul metadata must be a stable string")
    config = select_triton_config(extents, lane_block, tuple(item.dtype for item in (*inputs, *outputs) if item.dtype is not None), dot_selected=dot_selected and options.enable_dot)
    return {
        "source": source,
        "symbol": symbol,
        "inputs": inputs,
        "outputs": outputs,
        "program_extents": extents,
        "program_rank": rank,
        "lane_block": lane_block,
        "grid": grid,
        "dot_selected": bool(dot_selected and options.enable_dot),
        "dot_reason": dot_reason if options.enable_dot else "dot-disabled-by-options",
        "diagnostics": diagnostic,
        "error_capability": error_capable,
        "recognized_matmul": cast(str | None, recognized),
        "config": config,
    }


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
        validate()
        rendered = _normalise_rendered(kernel, _render(kernel, self.options), self.options)
        config = cast(TritonConfigSpec, rendered["config"])
        identity_payload = {
            "abi": TRITON_ABI_VERSION,
            "kernel": _canonical(cast(Any, kernel).render() if callable(getattr(kernel, "render", None)) else kernel),
            "program_extents": rendered["program_extents"],
            "inputs": rendered["inputs"],
            "outputs": rendered["outputs"],
            "source": _source_identity(cast(str, rendered["source"]), cast(str, rendered["symbol"])),
            "identity": self.identity,
            "options": self.options,
            "config": config,
        }
        artifact_identity = _json_identity(identity_payload)
        tempdir = Path(tempfile.mkdtemp(prefix="smol-triton-"))
        source_path = tempdir / "kernel.py"
        module_name = f"smol_triton_{artifact_identity[:24]}"
        module: ModuleType | None = None
        resource: TritonKernelResource | None = None
        try:
            source_path.write_text(cast(str, rendered["source"]), encoding="utf-8", newline="\n")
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
            function = getattr(module, cast(str, rendered["symbol"]), None)
            if not callable(function):
                raise TritonCompilationError(
                    f"generated Triton module does not export {rendered['symbol']}"
                )
            resource = TritonKernelResource(
                triton_version=self.identity.triton_version,
                torch_version=self.identity.torch_version,
                cuda_version=self.identity.cuda_version,
                device_name=self.identity.device_name,
                compute_capability=self.identity.compute_capability,
                input_buffers=cast(tuple[TritonBufferMetadata, ...], rendered["inputs"]),
                output_buffers=cast(tuple[TritonBufferMetadata, ...], rendered["outputs"]),
                program_extents=cast(tuple[int, ...], rendered["program_extents"]),
                program_rank=cast(int, rendered["program_rank"]),
                lane_block=cast(int, rendered["lane_block"]),
                grid=cast(tuple[int, ...], rendered["grid"]),
                symbol=cast(str, rendered["symbol"]),
                source=cast(str, rendered["source"]),
                source_identity=_source_identity(cast(str, rendered["source"]), cast(str, rendered["symbol"])),
                artifact_identity=artifact_identity,
                config_kwargs=config.kwargs,
                num_warps=config.num_warps,
                num_stages=config.num_stages,
                num_ctas=config.num_ctas,
                precision=self.options.precision,
                enable_dot=self.options.enable_dot,
                error_checks=self.options.error_checks,
                dot_selected=cast(bool, rendered["dot_selected"]),
                dot_reason=cast(str, rendered["dot_reason"]),
                diagnostics=cast(str, rendered["diagnostics"]),
                error_capability=cast(bool, rendered["error_capability"]),
                recognized_matmul=cast(str | None, rendered["recognized_matmul"]),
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
    "TARGET_COMPUTE_CAPABILITY",
    "TARGET_DEVICE",
    "TARGET_NAME",
    "TRITON_ABI_VERSION",
    "TRITON_CONFIG_CHOICES",
    "TRITON_MAX_VERSION",
    "TritonAPIError",
    "TritonAvailabilityError",
    "TritonBackendError",
    "TritonBufferMetadata",
    "TritonCUDAError",
    "TritonCapabilityError",
    "TritonCompilationError",
    "TritonCompiler",
    "TritonCompilerError",
    "TritonConfigSpec",
    "TritonDependencyError",
    "TritonDeviceError",
    "TritonIdentity",
    "TritonKernelResource",
    "TritonMissingDependencyError",
    "TritonOptions",
    "TritonResourceError",
    "TritonResourceValidationError",
    "TritonRuntimeIdentity",
    "TritonVersionCapabilityError",
    "TritonVersionError",
    "compile_triton_kernel",
    "render_triton_kernel",
    "select_triton_config",
    "validate_triton_availability",
]
