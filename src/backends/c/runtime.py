"""Synchronous host-CPU execution adapter for compiled C kernels."""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from execution.errors import LaunchError
from schedule.memory import MemoryArena

from .compiler import CKernelResource, CBufferMetadata
from .replay import CReplayResource


_MAX_ALIGN = max(
    16,
    ctypes.alignment(ctypes.c_longdouble),
    ctypes.alignment(ctypes.c_void_p),
    ctypes.alignment(ctypes.c_size_t),
)


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & -alignment


@dataclass(slots=True)
class CHostArena:
    device: str
    size_bytes: int
    alignment: int
    _owner: object | None
    _base_offset: int
    _base_address: int
    _owner_token: object
    zero: bool = False
    freed: bool = False

    @property
    def base_address(self) -> int:
        return self._base_address


class CHostBuffer:
    """Typed, zero-copy view into a runtime-owned host arena."""

    __slots__ = ("_array", "arena", "offset", "size_bytes", "_runtime")

    def __init__(
        self,
        array: np.ndarray,
        *,
        arena: CHostArena,
        offset: int,
        size_bytes: int,
        runtime: "CExecutionRuntime",
    ) -> None:
        self._array = array
        self.arena = arena
        self.offset = offset
        self.size_bytes = size_bytes
        self._runtime = runtime

    @property
    def array(self) -> np.ndarray:
        return self._array

    @property
    def shape(self) -> tuple[int, ...]:
        return self._array.shape

    @property
    def dtype(self) -> np.dtype:
        return self._array.dtype

    @property
    def nbytes(self) -> int:
        return self.size_bytes

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def memory_space(self) -> str:
        return "cpu"

    @property
    def flags(self) -> Any:
        return self._array.flags

    @property
    def ctypes(self) -> Any:
        return self._array.ctypes

    @property
    def __array_interface__(self) -> dict[str, Any]:
        return self._array.__array_interface__

    def __array__(self, dtype: object | None = None) -> np.ndarray:
        return np.asarray(self._array, dtype=dtype)

    def __getitem__(self, key: object) -> object:
        return self._array[key]

    def __setitem__(self, key: object, value: object) -> None:
        self._array[key] = value

    def __len__(self) -> int:
        return len(self._array)

    def tobytes(self) -> bytes:
        return self._array.tobytes()


@dataclass(slots=True)
class _PointerBinding:
    pointer: ctypes.c_void_p
    guards: tuple[object, ...]
    nbytes: int


def _binding_span(binding: _PointerBinding) -> tuple[int, int] | None:
    if binding.nbytes <= 0 or binding.pointer.value is None:
        return None
    start = int(binding.pointer.value)
    return start, start + binding.nbytes


def _spans_overlap(left: _PointerBinding, right: _PointerBinding) -> bool:
    left_span = _binding_span(left)
    right_span = _binding_span(right)
    return (
        left_span is not None
        and right_span is not None
        and left_span[0] < right_span[1]
        and right_span[0] < left_span[1]
    )


def _metadata_shape(metadata: CBufferMetadata) -> tuple[int, ...] | None:
    if metadata.shape:
        return metadata.shape
    return None


def _metadata_facts(metadata: CBufferMetadata) -> tuple[np.dtype, int, int]:
    if metadata.dtype is None:
        raise ValueError("C resource metadata must include dtype")
    dtype = np.dtype(metadata.dtype)
    if not dtype.isnative:
        raise ValueError("C resource metadata must use native-endian dtype")
    nbytes = metadata.nbytes
    if nbytes is None and metadata.extent is not None:
        nbytes = metadata.extent * dtype.itemsize
    if nbytes is None or nbytes < 0 or nbytes % dtype.itemsize:
        raise ValueError("C resource metadata must include an exact byte size")
    elements = nbytes // dtype.itemsize
    if metadata.extent is not None and elements != metadata.extent:
        raise ValueError("C resource extent and byte size disagree")
    shape = _metadata_shape(metadata)
    if shape is not None and math.prod(shape) * dtype.itemsize != nbytes:
        raise ValueError("C resource shape and byte size disagree")
    return dtype, elements, nbytes


def _object_metadata(buffer: object) -> tuple[tuple[int, ...], np.dtype, str, int, object | None]:
    if isinstance(buffer, np.ndarray):
        return tuple(buffer.shape), buffer.dtype, "cpu", int(buffer.nbytes), getattr(buffer, "memory_space", None)
    if isinstance(buffer, CHostBuffer):
        return buffer.shape, buffer.dtype, buffer.device, buffer.nbytes, buffer.memory_space
    spec = getattr(buffer, "spec", None)
    shape_value = getattr(buffer, "shape", getattr(spec, "shape", None))
    dtype_value = getattr(buffer, "dtype", getattr(spec, "dtype", None))
    device = getattr(buffer, "device", getattr(spec, "device", None))
    nbytes = getattr(buffer, "nbytes", None)
    if (
        shape_value is None
        or dtype_value is None
        or device is None
        or not isinstance(nbytes, int)
        or isinstance(nbytes, bool)
        or nbytes < 0
    ):
        raise TypeError("buffer must expose shape, dtype, device, and nbytes metadata")
    try:
        return tuple(shape_value), np.dtype(dtype_value), str(device), nbytes, getattr(
            buffer, "memory_space", None
        )
    except (TypeError, ValueError) as error:
        raise TypeError("buffer has invalid shape or dtype metadata") from error


def _native_dtype(dtype: np.dtype) -> None:
    if not dtype.isnative:
        raise ValueError("host buffer dtype must be native-endian")


class CExecutionRuntime:
    """Synchronous CPU runtime with process-local arena and pointer ownership."""

    def __init__(self) -> None:
        self._zero_owner_token = object()
        self._zero_arena = CHostArena("cpu", 0, _MAX_ALIGN, None, 0, 1, self._zero_owner_token, True)
        self._arenas: dict[object, CHostArena] = {self._zero_owner_token: self._zero_arena}
        self._zero_pointer = ctypes.c_void_p(1)

    @property
    def selected_device(self) -> str:
        return "cpu"

    @property
    def zero_arena(self) -> CHostArena:
        return self._zero_arena

    def validate_arena(self, arena: object, device: str) -> None:
        if type(arena) is not CHostArena or device != "cpu":
            raise ValueError("arena does not match the host CPU runtime")
        known = self._arenas.get(arena._owner_token)
        if known is not arena:
            raise ValueError("arena is foreign to this runtime")
        if arena.freed and not arena.zero:
            raise ValueError("arena has already been freed")

    def allocate_arena(self, arena: MemoryArena) -> CHostArena:
        if type(arena) is not MemoryArena or arena.device != "cpu":
            raise ValueError("host runtime can allocate only CPU memory arenas")
        if arena.size_bytes == 0:
            return self._zero_arena
        alignment = max(arena.alignment, _MAX_ALIGN)
        raw = ctypes.create_string_buffer(arena.size_bytes + alignment)
        raw_address = ctypes.addressof(raw)
        base = _align_up(raw_address, alignment)
        result = CHostArena(
            "cpu",
            arena.size_bytes,
            alignment,
            raw,
            base - raw_address,
            base,
            object(),
        )
        self._arenas[result._owner_token] = result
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
    ) -> CHostBuffer:
        self.validate_arena(arena, "cpu")
        checked = arena
        if type(offset) is not int or type(size_bytes) is not int or offset < 0 or size_bytes < 0:
            raise ValueError("arena view range must be non-negative integers")
        if checked.zero and (size_bytes != 0 or offset != 0):
            raise ValueError("nonzero view cannot be made from the zero arena")
        if offset + size_bytes > checked.size_bytes:
            raise ValueError("arena view exceeds allocation bounds")
        if not writable:
            raise ValueError("host arena views are writable")
        if dtype is None:
            checked_dtype = np.dtype(np.uint8)
            checked_shape = (size_bytes,)
        else:
            checked_dtype = np.dtype(dtype)
            _native_dtype(checked_dtype)
            checked_shape = tuple(shape) if shape is not None else (size_bytes // checked_dtype.itemsize,)
            if any(type(item) is not int or item < 0 for item in checked_shape):
                raise ValueError("typed view shape must contain non-negative integers")
            if math.prod(checked_shape) * checked_dtype.itemsize != size_bytes:
                raise ValueError("typed view shape does not match byte size")
        if checked.zero:
            if size_bytes != 0 or offset != 0:
                raise ValueError("nonzero view cannot be made from the zero arena")
            array = np.empty(checked_shape, dtype=checked_dtype)
        else:
            address = checked.base_address + offset
            if size_bytes and address % checked_dtype.alignment:
                raise ValueError("typed view is not naturally aligned")
            array = np.ndarray(
                checked_shape,
                dtype=checked_dtype,
                buffer=checked._owner,
                offset=checked._base_offset + offset,
            )
        return CHostBuffer(array, arena=checked, offset=offset, size_bytes=size_bytes, runtime=self)

    def free_arena(self, arena: object) -> None:
        if type(arena) is not CHostArena or arena.device != "cpu":
            raise ValueError("arena does not match the host CPU runtime")
        checked = arena
        if self._arenas.get(checked._owner_token) is not checked:
            raise ValueError("arena is foreign to this runtime")
        if checked.zero:
            raise ValueError("the permanent zero arena cannot be freed")
        if checked.freed:
            return
        checked.freed = True
        checked._owner = None

    def _validate_binding(self, buffer: object, metadata: CBufferMetadata, *, writable: bool, name: str) -> _PointerBinding:
        dtype, elements, expected_nbytes = _metadata_facts(metadata)
        shape, actual_dtype, device, actual_nbytes, memory_space = _object_metadata(buffer)
        _native_dtype(actual_dtype)
        expected_shape = _metadata_shape(metadata)
        if expected_shape is not None and shape != expected_shape:
            raise ValueError(f"{name} shape does not match C resource metadata")
        if expected_shape is None and math.prod(shape) != elements:
            raise ValueError(f"{name} element extent does not match C resource metadata")
        if actual_dtype != dtype:
            raise ValueError(f"{name} dtype does not match C resource metadata")
        if actual_nbytes != expected_nbytes:
            raise ValueError(f"{name} nbytes does not match C resource metadata")
        if device != "cpu":
            raise ValueError(f"{name} device does not match host CPU runtime")
        if memory_space is not None and memory_space not in {"cpu", "host"}:
            raise ValueError(f"{name} memory space is not host CPU memory")
        if isinstance(buffer, CHostBuffer):
            if buffer._runtime is not self or buffer.arena.freed:
                raise ValueError(f"{name} is not an active host runtime buffer")
            array = buffer.array
            guards: list[object] = [buffer, array]
            if int(array.nbytes) != actual_nbytes:
                raise ValueError(f"{name} buffer span does not match its metadata")
            if writable and not array.flags.writeable:
                raise ValueError(f"{name} output must be writable")
            if expected_nbytes == 0:
                return _PointerBinding(self._zero_pointer, tuple(guards), 0)
            address = int(array.ctypes.data)
        elif isinstance(buffer, np.ndarray):
            array = buffer
            guards = [buffer, array, array.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))]
            if writable and not array.flags.writeable:
                raise ValueError(f"{name} output must be writable")
            if expected_nbytes == 0:
                return _PointerBinding(self._zero_pointer, tuple(guards), 0)
            address = int(array.ctypes.data)
            if not array.flags.c_contiguous:
                raise ValueError(f"{name} must be C-contiguous")
        else:
            exporter = buffer
            try:
                view = memoryview(exporter)
            except TypeError as error:
                exporter = getattr(buffer, "buffer", getattr(buffer, "data", None))
                if exporter is None:
                    raise TypeError(f"{name} does not export a single-segment buffer") from error
                try:
                    view = memoryview(exporter)
                except TypeError as nested_error:
                    raise TypeError(f"{name} does not export a single-segment buffer") from nested_error
            if not view.c_contiguous or view.ndim == 0:
                raise ValueError(f"{name} buffer must be C-contiguous")
            if int(view.nbytes) != actual_nbytes or int(view.nbytes) != expected_nbytes:
                raise ValueError(f"{name} exporter span does not match C resource metadata")
            if writable and view.readonly:
                raise ValueError(f"{name} output buffer is read-only")
            if expected_nbytes == 0:
                # A zero-sized exporter may be valid even when it cannot be
                # passed to ctypes.from_buffer.  Keep the exporter/view alive,
                # but never ask it for an address or alignment.
                array = np.empty(shape, dtype=dtype)
                if tuple(array.shape) != tuple(shape) or int(array.nbytes) != 0:
                    raise ValueError(f"{name} zero-sized exporter shape is not exact")
                return _PointerBinding(self._zero_pointer, (buffer, exporter, view, array), 0)
            if writable:
                try:
                    address_holder = ctypes.c_ubyte.from_buffer(view)
                    array = np.ndarray(shape, dtype=dtype, buffer=view)
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{name} writable buffer cannot be viewed without copying") from error
                address = ctypes.addressof(address_holder)
                guards = [buffer, exporter, view, address_holder, array]
            else:
                try:
                    array = np.asarray(view)
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{name} read-only buffer cannot be viewed without copying") from error
                if array.flags.owndata or array.base is None:
                    raise ValueError(f"{name} read-only buffer would require a copy")
                if (
                    array.dtype != dtype
                    or tuple(array.shape) != tuple(shape)
                    or int(array.nbytes) != int(view.nbytes)
                    or not array.flags.c_contiguous
                ):
                    raise ValueError(f"{name} read-only buffer format is not an exact zero-copy view")
                address = int(array.ctypes.data)
                guards = [buffer, exporter, view, array]
        if expected_nbytes and address % dtype.alignment:
            raise ValueError(f"{name} address is not aligned for {dtype}")
        if expected_nbytes == 0:
            return _PointerBinding(self._zero_pointer, tuple(guards), 0)
        return _PointerBinding(ctypes.c_void_p(address), tuple(guards), expected_nbytes)

    @staticmethod
    def _reject_parallel_aliases(
        program: CKernelResource,
        inputs: tuple[_PointerBinding, ...],
        outputs: tuple[_PointerBinding, ...],
    ) -> None:
        if not program.parallelized:
            return
        if any(_spans_overlap(source, destination) for source in inputs for destination in outputs):
            raise ValueError("parallelized C kernel input/output buffers may not overlap")
        if any(
            _spans_overlap(left, right)
            for index, left in enumerate(outputs)
            for right in outputs[index + 1 :]
        ):
            raise ValueError("parallelized C kernel output buffers may not overlap")

    @staticmethod
    def _reject_parallel_replay_alias(
        program: object,
        inputs: tuple[_PointerBinding, ...],
        constants: tuple[_PointerBinding, ...],
        arena: _PointerBinding,
    ) -> None:
        if not getattr(program, "parallelized", False):
            return
        if any(_spans_overlap(binding, arena) for binding in (*inputs, *constants)):
            raise ValueError("parallelized replay external buffers may not overlap the arena")

    def launch(self, program: object, args: tuple[object, ...]) -> None:
        if type(program) is CReplayResource:
            self._launch_replay(program, args)
            return
        if type(program) is not CKernelResource:
            raise TypeError("C runtime launch requires an exact CKernelResource")
        program.validate()
        if type(args) is not tuple:
            raise TypeError("C runtime launch args must be an exact tuple")
        metadata = (*program.input_buffers, *program.output_buffers)
        if len(args) != len(metadata):
            raise ValueError("C runtime launch argument count does not match resource ABI")
        bindings = tuple(
            self._validate_binding(item, meta, writable=index >= len(program.input_buffers), name=f"buffers[{index}]")
            for index, (item, meta) in enumerate(zip(args, metadata))
        )
        input_bindings = bindings[: len(program.input_buffers)]
        self._reject_parallel_aliases(program, input_bindings, bindings[len(program.input_buffers) :])
        pointers = (ctypes.c_void_p * len(bindings))(*(binding.pointer.value for binding in bindings))
        try:
            status = int(program.callable(pointers))
        except Exception as error:  # noqa: BLE001 - native ctypes failures are translated
            raise LaunchError(
                "C kernel call failed", operation="launch", cause=error
            ) from error
        if status != 0:
            raise LaunchError("C kernel returned a nonzero status", status=status, operation="launch")
        # Keep every exporter and view alive through the complete synchronous call.
        _ = bindings, pointers

    def _replay_arena_binding(self, arena: object, size_bytes: int) -> _PointerBinding:
        if isinstance(arena, CHostBuffer):
            if arena._runtime is not self or arena.arena.freed:
                raise ValueError("replay arena base is not an active host buffer")
            if arena.offset != 0 or arena.size_bytes != size_bytes:
                raise ValueError("replay arena base span does not match the memory plan")
            if size_bytes == 0:
                return _PointerBinding(self._zero_pointer, (arena, arena.array), 0)
            address = int(arena.array.ctypes.data)
            if address != arena.arena.base_address:
                raise ValueError("replay arena base is not the allocation base")
            return _PointerBinding(
                ctypes.c_void_p(address), (arena, arena.array), size_bytes
            )
        if isinstance(arena, CHostArena):
            self.validate_arena(arena, "cpu")
            if arena.size_bytes != size_bytes:
                raise ValueError("replay arena span does not match the memory plan")
            if size_bytes == 0:
                return _PointerBinding(self._zero_pointer, (arena,), 0)
            return _PointerBinding(ctypes.c_void_p(arena.base_address), (arena,), size_bytes)
        metadata = CBufferMetadata(0, np.dtype("uint8"), shape=() if not size_bytes else (size_bytes,), nbytes=size_bytes)
        return self._validate_binding(arena, metadata, writable=False, name="replay arena")

    def _launch_replay(self, program: object, args: tuple[object, ...]) -> None:
        """Dispatch one replay call; its scalar ABI cannot identify a step."""
        checked = cast(CReplayResource, program)
        checked.validate()
        if type(args) is not tuple or len(args) != checked.input_count + checked.constant_count + 1:
            raise ValueError("replay launch binding count does not match the replay ABI")
        input_args = args[: checked.input_count]
        constant_args = args[checked.input_count : checked.input_count + checked.constant_count]
        arena_arg = args[-1]
        inputs = tuple(
            self._validate_binding(item, metadata, writable=False, name=f"replay inputs[{index}]")
            for index, (item, metadata) in enumerate(zip(input_args, checked.input_buffers))
        )
        constants = tuple(
            self._validate_binding(item, metadata, writable=False, name=f"replay constants[{index}]")
            for index, (item, metadata) in enumerate(zip(constant_args, checked.constant_buffers))
        )
        arena = self._replay_arena_binding(arena_arg, checked.arena_size_bytes)
        self._reject_parallel_replay_alias(checked, inputs, constants, arena)
        input_ptrs = (ctypes.c_void_p * max(1, checked.input_count))(
            *(binding.pointer.value for binding in inputs),
            *([None] * (max(1, checked.input_count) - checked.input_count)),
        )
        constant_ptrs = (ctypes.c_void_p * max(1, checked.constant_count))(
            *(binding.pointer.value for binding in constants),
            *([None] * (max(1, checked.constant_count) - checked.constant_count)),
        )
        table = (ctypes.c_void_p * max(1, checked.function_table_length))(
            *checked.function_table,
            *([None] * (max(1, checked.function_table_length) - checked.function_table_length)),
        )
        try:
            status = int(checked.callable(input_ptrs, constant_ptrs, arena.pointer.value, table))
        except Exception as error:  # noqa: BLE001 - replay ctypes failures are translated
            raise LaunchError("C replay call failed", operation="replay", cause=error) from error
        if status != 0:
            raise LaunchError("C replay returned a nonzero status", status=status, operation="replay")
        _ = inputs, constants, arena, input_ptrs, constant_ptrs, table

    def bind_constant(self, buffer: object) -> object:
        self._untyped_binding(buffer, writable=False, name="constant")
        return buffer

    def _untyped_binding(self, buffer: object, *, writable: bool, name: str) -> _PointerBinding:
        shape, dtype, device, nbytes, memory_space = _object_metadata(buffer)
        _native_dtype(dtype)
        if device != "cpu" or (memory_space is not None and memory_space not in {"cpu", "host"}):
            raise ValueError(f"{name} is not host CPU memory")
        if not isinstance(buffer, (np.ndarray, CHostBuffer)):
            exporter = buffer
            try:
                view = memoryview(exporter)
            except TypeError as error:
                exporter = getattr(buffer, "buffer", getattr(buffer, "data", None))
                if exporter is None:
                    raise TypeError(f"{name} does not export a single-segment buffer") from error
                view = memoryview(exporter)
            if int(view.nbytes) != nbytes:
                raise ValueError(f"{name} exporter span does not match its metadata")
        fake_metadata = CBufferMetadata(0, dtype, shape=shape if nbytes else (), nbytes=nbytes)
        return self._validate_binding(buffer, fake_metadata, writable=writable, name=name)

    def copy(
        self,
        source: object,
        destination: object,
        *,
        source_offset: int,
        destination_offset: int,
        nbytes: int,
    ) -> None:
        if any(type(value) is not int or value < 0 for value in (source_offset, destination_offset, nbytes)):
            raise ValueError("copy offsets and nbytes must be non-negative integers")
        source_binding = self._untyped_binding(source, writable=False, name="copy source")
        destination_binding = self._untyped_binding(destination, writable=True, name="copy destination")
        if source_offset + nbytes > source_binding.nbytes:
            raise ValueError("copy source range exceeds source buffer")
        if destination_offset + nbytes > destination_binding.nbytes:
            raise ValueError("copy destination range exceeds destination buffer")
        if nbytes:
            ctypes.memmove(
                destination_binding.pointer.value + destination_offset,
                source_binding.pointer.value + source_offset,
                nbytes,
            )

    def synchronize(self) -> None:
        return


__all__ = ["CHostArena", "CHostBuffer", "CExecutionRuntime"]
