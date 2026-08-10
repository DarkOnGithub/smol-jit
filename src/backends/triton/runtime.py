"""Torch/CUDA execution adapter for the ordinary Triton backend.

This module deliberately does not import Torch or Triton at module import time.
The compiler owns the concrete ``TritonKernelResource`` class; the runtime only
consumes its small, stable launch/metadata surface and keeps that adaptation in
this file.
"""

from __future__ import annotations

import importlib
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, cast

import numpy as np

from execution.errors import LaunchError
from execution.profiling import NativeTiming, ProfilingUnavailable
from schedule.memory import MemoryArena

CUDA_DEVICE = "cuda:0"
GPU_DEVICE = "gpu"

_ERROR_CATEGORIES = {
    1: "assertion",
    2: "divide/modulo by zero",
    3: "checked cast",
    4: "bounds",
}

class TritonRuntimeError(RuntimeError):
    """Base error for unavailable or invalid Torch/Triton runtime state."""


class TritonRuntimeUnavailable(TritonRuntimeError):
    """Torch, Triton, or the required CUDA device is unavailable."""


def _torch_module(torch_module: object | None = None) -> Any:
    if torch_module is not None:
        return torch_module
    try:
        return importlib.import_module("torch")
    except Exception as error:
        raise TritonRuntimeUnavailable("Torch is required for the Triton runtime") from error


def _triton_module(triton_module: object | None = None) -> object:
    if triton_module is not None:
        return triton_module
    try:
        return importlib.import_module("triton")
    except Exception as error:
        raise TritonRuntimeUnavailable("Triton is required for the Triton runtime") from error


def _ml_bfloat16() -> np.dtype:
    try:
        ml_dtypes = importlib.import_module("ml_dtypes")
        return np.dtype(ml_dtypes.bfloat16)
    except Exception as error:
        raise TritonRuntimeError("ml_dtypes.bfloat16 is required for Torch bfloat16") from error


def _torch_dtype_map(torch_module: object | None = None) -> dict[object, np.dtype]:
    """Return the complete explicitly supported Torch-to-engine dtype map."""
    torch = _torch_module(torch_module)
    result: dict[object, np.dtype] = {
        torch.bool: np.dtype("bool"),
        torch.int8: np.dtype("int8"),
        torch.int16: np.dtype("int16"),
        torch.int32: np.dtype("int32"),
        torch.int64: np.dtype("int64"),
        torch.uint8: np.dtype("uint8"),
        torch.float16: np.dtype("float16"),
        torch.float32: np.dtype("float32"),
        torch.float64: np.dtype("float64"),
    }
    bfloat16 = getattr(torch, "bfloat16", None)
    if bfloat16 is not None:
        result[bfloat16] = _ml_bfloat16()
    for torch_name, numpy_name in (
        ("uint16", "uint16"),
        ("uint32", "uint32"),
        ("uint64", "uint64"),
    ):
        dtype = getattr(torch, torch_name, None)
        if dtype is not None:
            result[dtype] = np.dtype(numpy_name)
    return result


def torch_dtype_to_engine(
    dtype: object, *, torch_module: object | None = None
) -> np.dtype:
    """Map one supported Torch dtype to the engine's canonical NumPy dtype."""
    mapping = _torch_dtype_map(torch_module)
    try:
        return mapping[dtype]
    except (KeyError, TypeError) as error:
        raise TypeError(f"unsupported Torch dtype: {dtype!r}") from error


def torch_buffer_metadata(
    tensor: object, *, torch_module: object | None = None
) -> tuple[tuple[int, ...], np.dtype, str, int]:
    """Extract common metadata without converting a CUDA tensor through NumPy."""
    torch = _torch_module(torch_module)
    _check_cuda0_tensor(tensor, name="Torch buffer", torch_module=torch)
    value = cast(Any, tensor)
    return (
        tuple(int(extent) for extent in value.shape),
        torch_dtype_to_engine(value.dtype, torch_module=torch),
        GPU_DEVICE,
        int(value.nbytes),
    )


def _engine_dtype_to_torch(dtype: object, torch_module: object) -> object:
    expected = np.dtype(cast(Any, dtype))
    for torch_dtype, engine_dtype in _torch_dtype_map(torch_module).items():
        if engine_dtype == expected:
            return torch_dtype
    raise TypeError(f"unsupported engine dtype for Torch view: {expected}")


def _device_index(device: object) -> tuple[object, object]:
    return getattr(device, "type", None), getattr(device, "index", None)


def _current_cuda_stream(torch: object) -> object | None:
    """Capture the caller's current stream without requiring a fake to expose it."""
    current_stream = getattr(cast(Any, torch).cuda, "current_stream", None)
    if not callable(current_stream):
        return None
    try:
        return current_stream(device=0)
    except TypeError:
        return current_stream(0)


def _check_cuda0_tensor(tensor: object, *, name: str, torch_module: object) -> None:
    device_type, device_index = _device_index(getattr(tensor, "device", None))
    if device_type != "cuda" or device_index != 0:
        raise ValueError(f"{name} must be a tensor on cuda:0")
    if not bool(getattr(tensor, "is_contiguous", lambda: False)()):
        raise ValueError(f"{name} must be C-contiguous")
    if bool(getattr(tensor, "is_sparse", False)):
        raise ValueError(f"{name} must be a dense tensor")
    if getattr(tensor, "dtype", None) not in _torch_dtype_map(torch_module):
        torch_dtype_to_engine(getattr(tensor, "dtype", None), torch_module=torch_module)


class TorchCudaArena:
    """One long-lived byte allocation on the runtime's owned CUDA device."""

    __slots__ = (
        "_freed",
        "_runtime",
        "_tensor",
        "_zero",
        "alignment",
        "device",
        "size_bytes",
    )

    def __init__(
        self,
        size_bytes: int,
        alignment: int = 1,
        *,
        torch_module: object | None = None,
        stream: object | None = None,
        runtime: TorchCudaExecutionRuntime | None = None,
        zero: bool = False,
    ) -> None:
        if type(size_bytes) is not int or size_bytes < 0:
            raise ValueError("arena size_bytes must be a nonnegative integer")
        if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("arena alignment must be a positive power of two")
        torch = _torch_module(torch_module)
        self.device = GPU_DEVICE
        self.size_bytes = size_bytes
        self.alignment = alignment
        self._runtime = runtime
        self._zero = bool(zero)
        self._freed = False
        with _stream_scope(torch, stream):
            self._tensor = torch.empty((size_bytes,), dtype=torch.uint8, device=CUDA_DEVICE)

    @property
    def tensor(self) -> object:
        if self._freed:
            raise RuntimeError("CUDA arena has been freed")
        return self._tensor

    @property
    def freed(self) -> bool:
        return self._freed

    @property
    def zero(self) -> bool:
        return self._zero

    def clear(self) -> None:
        if self._zero or self._freed:
            return
        self._freed = True
        self._tensor = None
        self._runtime = None


class TorchCudaBuffer:
    """External-buffer adapter retaining a Torch tensor and its arena owner."""

    __slots__ = (
        "_arena",
        "_offset",
        "_producer_stream",
        "_runtime",
        "_size_bytes",
        "_tensor",
        "_torch_module",
        "_writable",
    )

    def __init__(
        self,
        tensor: object,
        *,
        torch_module: object | None = None,
        arena: TorchCudaArena | None = None,
        offset: int = 0,
        size_bytes: int | None = None,
        runtime: TorchCudaExecutionRuntime | None = None,
        writable: bool = True,
        producer_stream: object | None = None,
    ) -> None:
        torch = _torch_module(torch_module)
        if producer_stream is None:
            producer_stream = _current_cuda_stream(torch)
        _check_cuda0_tensor(tensor, name="Torch buffer", torch_module=torch)
        value = cast(Any, tensor)
        if type(offset) is not int or offset < 0:
            raise ValueError("Torch buffer offset must be a nonnegative integer")
        actual_nbytes = int(value.nbytes)
        if size_bytes is None:
            size_bytes = actual_nbytes
        if type(size_bytes) is not int or size_bytes < 0 or size_bytes != actual_nbytes:
            raise ValueError("Torch buffer byte size is not exact")
        if bool(getattr(tensor, "is_readonly", False)) and writable:
            raise ValueError("Torch output buffer is read-only")
        self._tensor = value
        self._arena = arena
        self._offset = offset
        self._producer_stream = producer_stream
        self._size_bytes = size_bytes
        self._runtime = runtime
        self._writable = writable
        self._torch_module = torch

    @property
    def tensor(self) -> object:
        return self._tensor

    @property
    def arena(self) -> TorchCudaArena | None:
        return self._arena

    @property
    def offset(self) -> int:
        return self._offset

    @property
    def shape(self) -> tuple[int, ...]:
        tensor = cast(Any, self._tensor)
        return tuple(int(extent) for extent in tensor.shape)

    @property
    def dtype(self) -> np.dtype:
        tensor = cast(Any, self._tensor)
        return torch_dtype_to_engine(tensor.dtype, torch_module=self._torch)

    @property
    def device(self) -> str:
        return GPU_DEVICE

    @property
    def memory_space(self) -> str:
        return GPU_DEVICE

    @property
    def nbytes(self) -> int:
        return self._size_bytes

    @property
    def writable(self) -> bool:
        return self._writable

    @property
    def _torch(self) -> object:
        return self._torch_module

    @property
    def producer_stream(self) -> object | None:
        """CUDA stream on which an external tensor was last handed to us."""
        return self._producer_stream


@contextmanager
def _stream_scope(torch: object, stream: object | None) -> Iterator[None]:
    if stream is None:
        yield
        return
    stream_context = getattr(cast(Any, torch).cuda, "stream", None)
    if not callable(stream_context):
        yield
        return
    with stream_context(stream):
        yield


def _same_cuda_stream(left: object | None, right: object | None) -> bool:
    if left is None or right is None:
        return left is right
    if left is right:
        return True
    try:
        return bool(left == right)
    except Exception:  # noqa: BLE001 - third-party stream equality is opaque
        return False


def _buffer_tensor(buffer: object, *, name: str, torch_module: object) -> object:
    tensor = buffer.tensor if isinstance(buffer, TorchCudaBuffer) else buffer
    _check_cuda0_tensor(tensor, name=name, torch_module=torch_module)
    return tensor


def _metadata_value(metadata: object, name: str, default: object = None) -> object:
    return getattr(metadata, name, default)


def _resource_group(resource: object, name: str) -> tuple[object, ...]:
    group = getattr(resource, name, None)
    if group is None or isinstance(group, (str, bytes)):
        raise TypeError(f"Triton resource must expose ordered {name}")
    try:
        return tuple(group)
    except TypeError as error:
        raise TypeError(f"Triton resource {name} must be iterable") from error


def _resource_metadata(metadata: object, *, name: str) -> tuple[tuple[int, ...] | None, np.dtype, int | None]:
    dtype = _metadata_value(metadata, "dtype")
    if dtype is None:
        raise ValueError(f"{name} metadata must include dtype")
    try:
        engine_dtype = np.dtype(dtype)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} metadata has an invalid dtype") from error
    shape_value = _metadata_value(metadata, "shape")
    shape = None if shape_value is None else tuple(int(value) for value in shape_value)
    nbytes_value = next(
        (
            _metadata_value(metadata, field)
            for field in ("nbytes", "size_bytes", "byte_size")
            if _metadata_value(metadata, field) is not None
        ),
        None,
    )
    nbytes = None if nbytes_value is None else int(nbytes_value)
    extent_value = next(
        (
            _metadata_value(metadata, field)
            for field in ("storage_extent", "extent")
            if _metadata_value(metadata, field) is not None
        ),
        None,
    )
    if extent_value is not None:
        extent = int(extent_value)
        if extent < 0:
            raise ValueError(f"{name} storage extent must be non-negative")
        expected_storage_bytes = extent * engine_dtype.itemsize
        if nbytes is not None and nbytes != expected_storage_bytes:
            raise ValueError(f"{name} storage extent and byte size disagree")
        nbytes = expected_storage_bytes
    if shape is not None:
        elements = 1
        for extent in shape:
            elements *= extent
        expected = elements * engine_dtype.itemsize
        if nbytes is not None and nbytes != expected:
            raise ValueError(f"{name} shape and byte size disagree")
        nbytes = expected
    return shape, engine_dtype, nbytes


class TorchCudaExecutionRuntime:
    """Owned-stream CUDA runtime for ordinary Triton kernel launches."""

    def __init__(
        self,
        *,
        torch_module: object | None = None,
        triton_module: object | None = None,
        resource_type: type[object] | None = None,
        error_checks: bool = True,
    ) -> None:
        if type(error_checks) is not bool:
            raise TypeError("error_checks must be a bool")
        self._torch = _torch_module(torch_module)
        self._triton = _triton_module(triton_module)
        self.device_name, self.compute_capability = self._device_identity()
        stream_type = getattr(self._torch.cuda, "Stream", None)
        if not callable(stream_type):
            raise TritonRuntimeUnavailable("Torch CUDA Stream is unavailable")
        self.stream = stream_type(device=0)
        self._resource_type = resource_type
        self.error_checks = error_checks
        self._error_lock = threading.Lock()
        self._arena_lock = threading.Lock()
        self._arenas: list[TorchCudaArena] = []
        self._closed = False
        with _stream_scope(self._torch, self.stream):
            self._error_tensor = self._torch.zeros(
                (1,), dtype=self._torch.int32, device=CUDA_DEVICE
            )
            self._zero_arena = TorchCudaArena(
                0,
                1,
                torch_module=self._torch,
                stream=self.stream,
                runtime=self,
                zero=True,
            )

    @property
    def selected_device(self) -> str:
        return GPU_DEVICE

    @property
    def zero_arena(self) -> TorchCudaArena:
        return self._zero_arena

    @property
    def error_tensor(self) -> object:
        return self._error_tensor

    def _device_identity(self) -> tuple[str, tuple[int, int]]:
        cuda = getattr(self._torch, "cuda", None)
        if cuda is None or not bool(cuda.is_available()):
            raise TritonRuntimeUnavailable("CUDA is unavailable")
        count = int(cuda.device_count())
        if count < 1:
            raise TritonRuntimeUnavailable(
                "Triton runtime requires at least one CUDA device so cuda:0 is available"
            )
        name = str(cuda.get_device_name(0))
        capability = tuple(int(item) for item in cuda.get_device_capability(0))
        if not name.strip():
            raise TritonRuntimeUnavailable("CUDA device cuda:0 has an empty name")
        if len(capability) != 2 or capability[0] < 1 or capability[1] < 0:
            raise TritonRuntimeUnavailable(
                f"CUDA device cuda:0 has invalid compute capability {capability!r}"
            )
        return name, capability

    @contextmanager
    def _owned_stream(self) -> Iterator[None]:
        if self._closed:
            raise RuntimeError("Triton CUDA runtime has been cleared")
        with _stream_scope(self._torch, self.stream):
            yield

    @contextmanager
    def _owned_stream_with_handoff(self, buffers: tuple[object, ...] = ()) -> Iterator[None]:
        """Enter the owned stream after importing work from caller streams.

        A wrapper records the stream on which an external tensor was handed to
        us.  Capturing the current stream here as well covers raw tensors and
        the common ``create -> immediately launch/copy`` path.  ``wait_stream``
        is stream-local and avoids a device-wide synchronization.
        """
        dependencies: list[object] = []
        caller_stream = _current_cuda_stream(self._torch)
        if caller_stream is not None:
            dependencies.append(caller_stream)
        for buffer in buffers:
            producer = getattr(buffer, "producer_stream", None)
            if producer is not None:
                dependencies.append(producer)
        with self._owned_stream():
            wait_stream = getattr(self.stream, "wait_stream", None)
            if callable(wait_stream):
                for dependency in dependencies:
                    if not _same_cuda_stream(dependency, self.stream):
                        wait_stream(dependency)
            yield

    def validate_arena(self, arena: object, device: str) -> None:
        if device != GPU_DEVICE:
            raise ValueError("Torch CUDA arena device must be gpu")
        if type(arena) is not TorchCudaArena or arena._runtime is not self:
            raise TypeError("Torch CUDA runtime requires its own TorchCudaArena")
        if arena.freed:
            raise ValueError("Torch CUDA arena has been freed")

    def allocate_arena(self, arena: MemoryArena) -> TorchCudaArena:
        if type(arena) is not MemoryArena:
            raise TypeError("arena must be an exact MemoryArena")
        if arena.device != GPU_DEVICE:
            raise ValueError("memory arena device must be gpu")
        with self._owned_stream():
            result = TorchCudaArena(
                arena.size_bytes,
                arena.alignment,
                torch_module=self._torch,
                stream=self.stream,
                runtime=self,
            )
        with self._arena_lock:
            self._arenas.append(result)
        return result

    def view(
        self,
        arena: object,
        *,
        offset: int,
        size_bytes: int,
        dtype: object | None = None,
        shape: tuple[int, ...] | None = None,
        writable: bool = True,
    ) -> TorchCudaBuffer:
        if type(arena) is not TorchCudaArena:
            raise TypeError("arena must be an exact TorchCudaArena")
        self.validate_arena(arena, GPU_DEVICE)
        if type(offset) is not int or offset < 0:
            raise ValueError("view offset must be a nonnegative integer")
        if type(size_bytes) is not int or size_bytes < 0:
            raise ValueError("view size_bytes must be a nonnegative integer")
        if offset + size_bytes > arena.size_bytes:
            raise ValueError("view range exceeds CUDA arena")
        if dtype is None or shape is None:
            raise TypeError("typed CUDA views require dtype and shape")
        engine_dtype = np.dtype(dtype)
        torch_dtype = _engine_dtype_to_torch(engine_dtype, self._torch)
        exact_shape = tuple(shape)
        if any(type(extent) is not int or extent < 0 for extent in exact_shape):
            raise ValueError("view shape must contain nonnegative integer extents")
        elements = 1
        for extent in exact_shape:
            elements *= extent
        if elements * engine_dtype.itemsize != size_bytes:
            raise ValueError("view shape, dtype, and byte size disagree")
        if offset % engine_dtype.itemsize:
            raise ValueError("view offset is not aligned for dtype")
        with self._owned_stream():
            byte_view = arena.tensor.narrow(0, offset, size_bytes)
            typed = byte_view.view(torch_dtype).reshape(exact_shape)
        if not bool(typed.is_contiguous()) or int(typed.nbytes) != size_bytes:
            raise ValueError("CUDA typed view is not contiguous or exact")
        return TorchCudaBuffer(
            typed,
            torch_module=self._torch,
            arena=arena,
            offset=offset,
            size_bytes=size_bytes,
            runtime=self,
            writable=writable,
            producer_stream=self.stream,
        )

    def free_arena(self, arena: object) -> None:
        if type(arena) is not TorchCudaArena:
            raise TypeError("arena must be an exact TorchCudaArena")
        if arena.zero or arena.freed:
            return
        if arena._runtime is not self:
            raise ValueError("arena belongs to another Torch CUDA runtime")
        with self._owned_stream():
            try:
                self.stream.synchronize()
            finally:
                arena.clear()
        with self._arena_lock:
            if arena in self._arenas:
                self._arenas.remove(arena)

    def bind_constant(self, buffer: object) -> TorchCudaBuffer:
        if isinstance(buffer, TorchCudaBuffer):
            if buffer._runtime is not None and buffer._runtime is not self:
                raise ValueError("constant buffer belongs to another Torch CUDA runtime")
            _buffer_tensor(buffer, name="constant", torch_module=self._torch)
            return buffer
        return TorchCudaBuffer(buffer, torch_module=self._torch, runtime=self, writable=False)

    def adapt_buffer(self, tensor: object, *, writable: bool = True) -> TorchCudaBuffer:
        return TorchCudaBuffer(
            tensor, torch_module=self._torch, runtime=self, writable=writable
        )

    def _validate_resource(self, resource: object) -> tuple[tuple[object, ...], tuple[object, ...]]:
        expected_type = self._resource_type
        if expected_type is None:
            try:
                compiler = importlib.import_module("backends.triton.compiler")
                candidate = getattr(compiler, "TritonKernelResource", None)
                expected_type = candidate if isinstance(candidate, type) else None
            except (ImportError, ModuleNotFoundError):
                expected_type = None
        if expected_type is not None and type(resource) is not expected_type:
            raise TypeError("Triton CUDA runtime requires an exact TritonKernelResource")
        if getattr(resource, "device", GPU_DEVICE) != GPU_DEVICE:
            raise ValueError("Triton resource device must be gpu")
        validate = getattr(resource, "validate", None)
        if callable(validate):
            validate()
        resource_error_checks = getattr(resource, "error_checks", self.error_checks)
        if type(resource_error_checks) is not bool:
            raise TritonRuntimeError("Triton resource error_checks must be a bool")
        if resource_error_checks != self.error_checks:
            raise TritonRuntimeError(
                "Triton runtime/resource error_checks options do not match"
            )
        return _resource_group(resource, "input_buffers"), _resource_group(resource, "output_buffers")

    def _validate_args(
        self, resource: object, args: tuple[object, ...]
    ) -> tuple[object, ...]:
        if type(args) is not tuple:
            raise TypeError("Triton launch args must be an exact tuple")
        inputs, outputs = self._validate_resource(resource)
        metadata = (*inputs, *outputs)
        if len(args) != len(metadata):
            raise ValueError("Triton launch argument count does not match resource ABI")
        tensors: list[object] = []
        for index, (arg, expected) in enumerate(zip(args, metadata)):
            tensor = _buffer_tensor(
                arg,
                name=f"Triton buffers[{index}]",
                torch_module=self._torch,
            )
            shape, dtype, nbytes = _resource_metadata(expected, name=f"buffer[{index}]")
            actual_dtype = torch_dtype_to_engine(
                tensor.dtype, torch_module=self._torch
            )
            if actual_dtype != dtype:
                raise ValueError(f"Triton buffer[{index}] dtype does not match resource ABI")
            actual_shape = tuple(int(value) for value in tensor.shape)
            if shape is not None and actual_shape != shape:
                raise ValueError(f"Triton buffer[{index}] shape does not match resource ABI")
            if nbytes is not None and int(tensor.nbytes) != nbytes:
                raise ValueError(f"Triton buffer[{index}] byte size does not match resource ABI")
            if index >= len(inputs) and bool(getattr(arg, "writable", True)) is False:
                raise ValueError(f"Triton output buffer[{index - len(inputs)}] is read-only")
            tensors.append(tensor)
        return tuple(tensors)

    def _resource_function(self, resource: object) -> Callable[..., object]:
        for name in (
            "jit_function",
            "function",
            "kernel",
            "callable",
            "_function",
            "_kernel",
        ):
            candidate = getattr(resource, name, None)
            if candidate is not None:
                return cast(Callable[..., object], candidate)
        raise TypeError("Triton resource does not expose a JIT function")

    def _resource_grid(self, resource: object) -> tuple[int, ...]:
        extents = getattr(resource, "program_extents", None)
        if extents is None:
            extents = getattr(resource, "grid", None)
        if callable(extents):
            extents = extents()
        if extents is None:
            raise ValueError("Triton resource does not expose a static launch grid")
        grid = tuple(int(value) for value in extents)
        if any(value <= 0 for value in grid):
            raise ValueError("Triton launch grid extents must be positive")
        return grid or (1,)

    def _resource_config(self, resource: object) -> dict[str, object]:
        value = getattr(resource, "launch_kwargs", None)
        if value is not None:
            if not isinstance(value, Mapping):
                raise TypeError("Triton resource launch_kwargs must be a mapping")
            return dict(value)
        config: dict[str, object] = {}
        value = getattr(resource, "config_kwargs", ())
        try:
            config.update(dict(value))
        except (TypeError, ValueError) as error:
            raise TypeError("Triton resource config_kwargs must be a mapping") from error
        for name in ("num_warps", "num_stages", "num_ctas"):
            field = getattr(resource, name, None)
            if field is not None:
                config[name] = field
        return config

    def allocate_replay_staging(self, dtype: object, nbytes: int) -> object:
        """Allocate a zeroed flat input staging tensor outside capture.

        Replay construction warms every kernel before the first real input is
        copied into these buffers.  Zero is a valid deterministic placeholder
        for that warmup; uninitialized integer staging values can otherwise be
        interpreted as token, position, or cache indices and fault the GPU.
        """
        engine_dtype = np.dtype(dtype)
        if type(nbytes) is not int or nbytes < 0 or nbytes % engine_dtype.itemsize:
            raise ValueError("replay staging byte size is not aligned to its dtype")
        torch_dtype = _engine_dtype_to_torch(engine_dtype, self._torch)
        with self._owned_stream():
            return self._torch.zeros(
                (nbytes // engine_dtype.itemsize,),
                dtype=torch_dtype,
                device=CUDA_DEVICE,
            )

    def allocate_replay_error(self) -> object:
        """Allocate the executable-local replay status tensor outside capture."""
        with self._owned_stream():
            return self._torch.zeros((1,), dtype=self._torch.int32, device=CUDA_DEVICE)

    def validate_external_buffer(
        self, buffer: object, *, dtype: object, nbytes: int
    ) -> object:
        """Validate a caller input for replay staging without shape inference."""
        tensor = _buffer_tensor(buffer, name="replay input", torch_module=self._torch)
        actual_dtype = torch_dtype_to_engine(tensor.dtype, torch_module=self._torch)
        if actual_dtype != np.dtype(dtype):
            raise ValueError("replay input dtype does not match the captured ABI")
        if int(tensor.nbytes) != nbytes:
            raise ValueError("replay input byte size does not match the captured ABI")
        return tensor

    def physical_signature(self, buffer: object) -> tuple[object, ...]:
        """Return the CUDA storage signature used by stable replay bindings."""
        tensor = _buffer_tensor(buffer, name="replay physical binding", torch_module=self._torch)
        device = getattr(tensor, "device", None)
        return (
            int(cast(Any, tensor).data_ptr()),
            tuple(int(value) for value in tensor.shape),
            tuple(int(value) for value in tensor.stride()),
            bool(tensor.is_contiguous()),
            torch_dtype_to_engine(tensor.dtype, torch_module=self._torch).str,
            (getattr(device, "type", None), getattr(device, "index", None)),
            int(tensor.nbytes),
        )

    def copy_bytes_on_owned(
        self, source: object, destination: object, *, nbytes: int
    ) -> None:
        """Copy bytes while the caller already holds the owned stream scope."""
        source_tensor = _buffer_tensor(source, name="replay source", torch_module=self._torch)
        destination_tensor = _buffer_tensor(
            destination, name="replay staging", torch_module=self._torch
        )
        if nbytes < 0 or nbytes > int(source_tensor.nbytes) or nbytes > int(destination_tensor.nbytes):
            raise ValueError("replay staging copy exceeds a bound buffer")
        if nbytes:
            destination_tensor.view(self._torch.uint8).reshape(-1).narrow(0, 0, nbytes).copy_(
                source_tensor.view(self._torch.uint8).reshape(-1).narrow(0, 0, nbytes),
                non_blocking=True,
            )

    def prepare_fixed_launch(
        self, resource: object, args: tuple[object, ...], error_tensor: object
    ) -> tuple[Callable[..., object], tuple[object, ...], dict[str, object]]:
        """Resolve all launch lookups before CUDA Graph capture begins."""
        with self._owned_stream_with_handoff(args):
            tensors = self._validate_args(resource, args)
            function = self._resource_function(resource)
            grid = self._resource_grid(resource)
            launcher = function[grid]  # type: ignore[index]
            kwargs = self._resource_config(resource)
            kwargs["error_ptr"] = error_tensor
            return cast(Callable[..., object], launcher), tensors, kwargs

    def warmup_fixed(
        self, resource: object, args: tuple[object, ...], error_tensor: object
    ) -> None:
        """Warm one exact specialization without reset/readback side effects."""
        with self._owned_stream_with_handoff(args):
            tensors = self._validate_args(resource, args)
            function = self._resource_function(resource)
            grid = self._resource_grid(resource)
            kwargs = self._resource_config(resource)
            kwargs["error_ptr"] = error_tensor
            method = cast(Any, function).warmup
            method(*tensors, grid=grid, **kwargs)
            self.stream.synchronize()

    def _dispatch(self, resource: object, tensors: tuple[object, ...]) -> None:
        function = self._resource_function(resource)
        grid = self._resource_grid(resource)
        kwargs = self._resource_config(resource)
        # The generated renderer ABI always has error_ptr, even for kernels
        # whose proof says no status can be raised.  Capability only controls
        # reset/readback synchronization, never the argument list.
        kwargs["error_ptr"] = self._error_tensor
        try:
            launcher = function[grid]  # type: ignore[index]
            launcher(*tensors, **kwargs)
        except LaunchError:
            raise
        except Exception as error:
            raise LaunchError("Triton kernel launch failed", operation="launch", cause=error) from error

    def _error_enabled(self, resource: object) -> bool:
        return (
            bool(getattr(resource, "error_capability", True))
            and self.error_checks
            and bool(getattr(resource, "error_checks", True))
        )

    def _read_error(self, resource: object) -> None:
        if not self._error_enabled(resource):
            return
        status = int(self._error_tensor.item())
        if status:
            category = _ERROR_CATEGORIES.get(status, f"unknown status {status}")
            raise LaunchError(
                f"Triton kernel reported {category} error",
                status=status,
                operation="launch",
            )

    def launch(self, resource: object, args: tuple[object, ...]) -> None:
        """Launch after importing caller work onto the owned stream.

        Error-capable resources synchronize before returning to inspect their
        status.  Otherwise outputs become visible to other streams only after
        the caller invokes :meth:`synchronize` (or explicitly waits on the
        owned stream).
        """
        if getattr(resource, "is_triton_replay_resource", False):
            replay = getattr(resource, "replay", None)
            if not callable(replay):
                raise TritonRuntimeError("Triton replay resource does not expose replay()")
            replay(args)
            return
        with self._error_lock, self._owned_stream_with_handoff(args):
            tensors = self._validate_args(resource, args)
            if self._error_enabled(resource):
                self._error_tensor.zero_()
            self._dispatch(resource, tensors)
            if self._error_enabled(resource):
                self.stream.synchronize()
                self._read_error(resource)

    def launch_timed(self, resource: object, args: tuple[object, ...]) -> NativeTiming:
        if getattr(resource, "is_triton_replay_resource", False):
            raise ProfilingUnavailable("profiling deliberately bypasses Triton replay")
        event_type = getattr(self._torch.cuda, "Event", None)
        if not callable(event_type):
            raise ProfilingUnavailable("Torch CUDA events are unavailable for profiling")
        with self._error_lock, self._owned_stream_with_handoff(args):
            tensors = self._validate_args(resource, args)
            try:
                start = event_type(enable_timing=True)
                end = event_type(enable_timing=True)
            except Exception as error:
                raise ProfilingUnavailable(
                    "Torch CUDA events could not be created for profiling"
                ) from error
            if self._error_enabled(resource):
                self._error_tensor.zero_()
            observation: NativeTiming | None = None
            try:
                start.record(self.stream)
                self._dispatch(resource, tensors)
                end.record(self.stream)
                end.synchronize()
                milliseconds = float(start.elapsed_time(end))
                duration_ns = max(0, int(milliseconds * 1_000_000))
                observation = NativeTiming((duration_ns,), 1)
                self._read_error(resource)
                return observation
            except LaunchError as error:
                if observation is not None:
                    error.native_observation = observation
                raise
            except Exception as error:
                raise LaunchError(
                    "Triton timed kernel launch failed",
                    operation="launch",
                    cause=error,
                ) from error

    def copy(
        self,
        source: object,
        destination: object,
        *,
        source_offset: int,
        destination_offset: int,
        nbytes: int,
    ) -> None:
        """Queue a byte copy after waiting on all known producer streams.

        The copy is ordered on the owned stream; :meth:`synchronize` is the
        ordinary visibility barrier for the destination.
        """
        if any(type(value) is not int for value in (source_offset, destination_offset, nbytes)):
            raise TypeError("copy offsets and nbytes must be integers")
        if source_offset < 0 or destination_offset < 0 or nbytes < 0:
            raise ValueError("copy offsets and nbytes must be nonnegative")
        with self._owned_stream_with_handoff((source, destination)):
            source_tensor = _buffer_tensor(source, name="copy source", torch_module=self._torch)
            destination_tensor = _buffer_tensor(
                destination, name="copy destination", torch_module=self._torch
            )
            if source_offset + nbytes > int(source_tensor.nbytes):
                raise ValueError("copy source range exceeds buffer")
            if destination_offset + nbytes > int(destination_tensor.nbytes):
                raise ValueError("copy destination range exceeds buffer")
            if nbytes == 0:
                return
            source_bytes = source_tensor.view(self._torch.uint8).reshape(-1).narrow(
                0, source_offset, nbytes
            )
            destination_bytes = destination_tensor.view(self._torch.uint8).reshape(-1).narrow(
                0, destination_offset, nbytes
            )
            destination_bytes.copy_(source_bytes, non_blocking=True)

    def synchronize(self) -> None:
        with self._owned_stream():
            self.stream.synchronize()

    def clear(self) -> None:
        with self._arena_lock:
            if self._closed:
                return
            self._closed = True
            arenas = tuple(self._arenas)
            self._arenas.clear()
        first_error: Exception | None = None
        try:
            with _stream_scope(self._torch, self.stream):
                self.stream.synchronize()
        except (OSError, RuntimeError) as error:
            first_error = error
        finally:
            for arena in arenas:
                arena.clear()
            # The zero arena is a permanent sentinel used by common prepare;
            # do not mark it freed while releasing ordinary owned storage.
            self._error_tensor = None
        if first_error is not None:
            raise TritonRuntimeError("CUDA stream synchronization failed during cleanup") from first_error


__all__ = [
    "CUDA_DEVICE",
    "GPU_DEVICE",
    "TorchCudaArena",
    "TorchCudaBuffer",
    "TorchCudaExecutionRuntime",
    "TritonRuntimeError",
    "TritonRuntimeUnavailable",
    "torch_buffer_metadata",
    "torch_dtype_to_engine",
]
