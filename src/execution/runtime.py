"""Prepared execution lifecycle for the backend-neutral execution plan."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

import numpy as np

from backends.backend import DeviceLike
from observability import progress, stage
from schedule.ir import Schedule
from schedule.memory import MemoryArena, MemoryPlan

from .builder import _build_execution_plan_nonowning
from .errors import LaunchError
from .ir import (
    ArenaBufferRef,
    BufferCopy,
    BufferRef,
    CompiledProgram,
    ConstantRef,
    ExecutionPlan,
    InputBindingMode,
    InputRef,
    KernelCall,
    Synchronize,
    validate_execution_plan,
)
from .profiling import KernelTiming, NativeTiming, ProfileResult
from .replay import ReplayBuild, ReplayUnavailable

if TYPE_CHECKING:
    from core.tensor.tensor import TensorSpec

PhysicalArena = object
PhysicalBuffer = object
CompiledProgramResource = object


@runtime_checkable
class ExternalBuffer(Protocol):
    """Structural metadata required for a caller-owned external buffer."""

    @property
    def shape(self) -> tuple[int, ...]:
        ...

    @property
    def dtype(self) -> object:
        ...

    @property
    def device(self) -> str:
        ...

    @property
    def nbytes(self) -> int:
        ...


class ExecutionRuntime(Protocol):
    """Backend-neutral physical allocation and dispatch operations."""

    @property
    def selected_device(self) -> str:
        ...

    @property
    def zero_arena(self) -> PhysicalArena:
        ...

    def validate_arena(self, arena: PhysicalArena, device: DeviceLike) -> None:
        ...

    def allocate_arena(self, arena: MemoryArena) -> PhysicalArena:
        ...

    def view(
        self,
        arena: PhysicalArena,
        *,
        offset: int,
        size_bytes: int,
    ) -> PhysicalBuffer:
        """Return a view; runtimes may additionally accept typed-view kwargs."""
        ...

    def free_arena(self, arena: PhysicalArena) -> None:
        ...

    def launch(
        self,
        program: CompiledProgramResource,
        args: tuple[PhysicalBuffer, ...],
    ) -> None:
        ...

    def copy(
        self,
        source: PhysicalBuffer,
        destination: PhysicalBuffer,
        *,
        source_offset: int,
        destination_offset: int,
        nbytes: int,
    ) -> None:
        ...

    def synchronize(self) -> None:
        ...


def _required_callable(runtime: object, name: str) -> Callable[..., object]:
    method = getattr(runtime, name, None)
    if not callable(method):
        raise TypeError(f"runtime must provide callable {name}(...)")
    return cast(Callable[..., object], method)


def _contextual_launch_error(
    error: LaunchError, *, step: int | None, program: int | None, operation: str
) -> LaunchError:
    return error.with_context(step=step, program=program, operation=operation)


def _typed_view(
    runtime: object,
    arena: object,
    *,
    offset: int,
    size_bytes: int,
    dtype: object,
    shape: tuple[int, ...],
) -> object:
    """Use typed views when supported, retaining compatibility with old fakes."""
    view = _required_callable(runtime, "view")
    try:
        return view(
            arena,
            offset=offset,
            size_bytes=size_bytes,
            dtype=dtype,
            shape=shape,
            writable=True,
        )
    except TypeError as error:
        if "unexpected keyword" not in str(error) and "keyword argument" not in str(error):
            raise
        return view(arena, offset=offset, size_bytes=size_bytes)


def _expected_nbytes(spec: TensorSpec) -> int:
    shape = tuple(spec.shape)
    dtype = np.dtype(spec.dtype)
    elements = 1
    for extent in shape:
        elements *= extent
    return elements * dtype.itemsize


def _buffer_metadata(buffer: object, name: str) -> tuple[tuple[int, ...], np.dtype, object, int]:
    if isinstance(buffer, np.ndarray):
        return tuple(buffer.shape), buffer.dtype, "cpu", int(buffer.nbytes)
    spec = getattr(buffer, "spec", None)
    shape_value = getattr(buffer, "shape", getattr(spec, "shape", None))
    dtype_value = getattr(buffer, "dtype", getattr(spec, "dtype", None))
    device = getattr(buffer, "device", getattr(spec, "device", None))
    if shape_value is None or dtype_value is None or device is None:
        raise TypeError(f"{name} must expose shape, dtype, and device metadata")
    try:
        shape = tuple(shape_value)
        dtype = np.dtype(dtype_value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} has invalid shape or dtype metadata") from error
    size_value = next(
        (
            getattr(buffer, field, None)
            for field in ("nbytes", "size_bytes", "byte_size")
            if getattr(buffer, field, None) is not None
        ),
    )
    if not isinstance(size_value, int) or isinstance(size_value, bool) or size_value < 0:
        raise TypeError(f"{name} must expose a non-negative integer nbytes")
    return shape, dtype, device, size_value


def _physical_binding_signature(buffer: object, *, name: str = "buffer") -> tuple[object, ...]:
    """Describe physical storage without using object identity in diagnostics.

    Backends with richer device adapters may provide ``physical_signature`` on
    their runtime.  This conservative fallback covers NumPy buffers and the
    adapter shape used by the CPU runtime, while retaining pointer/storage
    changes for mutable wrappers.
    """
    value = getattr(buffer, "tensor", getattr(buffer, "array", buffer))
    shape_value = getattr(value, "shape", getattr(buffer, "shape", None))
    if shape_value is None:
        raise TypeError(f"{name} must expose physical shape metadata")
    shape = tuple(int(item) for item in shape_value)

    stride_value = getattr(value, "stride", None)
    if callable(stride_value):
        strides = tuple(int(item) for item in cast(Any, stride_value)())
    else:
        raw_strides = getattr(value, "strides", getattr(buffer, "strides", None))
        strides = None if raw_strides is None else tuple(int(item) for item in raw_strides)
    if strides is None:
        raise TypeError(f"{name} must expose physical strides")

    contiguous_value = getattr(value, "is_contiguous", None)
    if callable(contiguous_value):
        contiguous = bool(contiguous_value())
    elif contiguous_value is not None:
        contiguous = bool(contiguous_value)
    else:
        flags = getattr(value, "flags", getattr(buffer, "flags", None))
        contiguous_value = None if flags is None else getattr(flags, "c_contiguous", None)
        if contiguous_value is None:
            raise TypeError(f"{name} must expose physical contiguity")
        contiguous = bool(contiguous_value)
    if type(contiguous) is not bool:
        raise TypeError(f"{name} must expose physical contiguity")

    dtype_value = getattr(value, "dtype", getattr(buffer, "dtype", None))
    try:
        dtype = np.dtype(dtype_value).str
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} has invalid physical dtype metadata") from error

    device_value = getattr(value, "device", getattr(buffer, "device", None))
    if device_value is None and isinstance(value, np.ndarray):
        device_value = "cpu"
    if isinstance(device_value, str):
        device_text = str(device_value)
        device_type = None
        device_index = None
        if ":" in device_text:
            device_type, index_text = device_text.split(":", 1)
            try:
                device_index = int(index_text)
            except ValueError:
                device_index = None
        else:
            device_type = device_text
    else:
        device_type = getattr(device_value, "type", None)
        device_index = getattr(device_value, "index", None)
    if not isinstance(device_type, str) or not device_type:
        raise TypeError(f"{name} must expose physical device metadata")
    if device_type in {"cuda", "gpu"} and (
        not isinstance(device_index, int) or isinstance(device_index, bool)
    ):
        raise TypeError(f"{name} must expose a CUDA device index")
    device = (device_type, None if device_index is None else int(device_index))

    nbytes_value = getattr(value, "nbytes", getattr(buffer, "nbytes", None))
    if (
        not isinstance(nbytes_value, int)
        or isinstance(nbytes_value, bool)
        or nbytes_value < 0
    ):
        raise TypeError(f"{name} must expose a nonnegative physical integer nbytes")

    pointer_value = getattr(value, "data_ptr", None)
    if callable(pointer_value):
        pointer = int(cast(Any, pointer_value)())
    else:
        ctypes_value = getattr(value, "ctypes", getattr(buffer, "ctypes", None))
        pointer = getattr(ctypes_value, "data", None)
        if pointer is not None:
            pointer = int(pointer)
    if nbytes_value and (not isinstance(pointer, int) or pointer <= 0):
        raise TypeError(f"{name} must expose a physical data pointer for non-empty storage")
    return (pointer, shape, strides, contiguous, dtype, device, int(nbytes_value))


def _canonical_physical_signature(
    signature: object, *, name: str = "buffer"
) -> tuple[object, ...]:
    """Validate the fixed physical-signature evidence supplied by a runtime."""
    if type(signature) is not tuple or len(signature) != 7:
        raise TypeError(f"{name} physical signature lacks required evidence")
    pointer, shape, strides, contiguous, dtype, device, nbytes = signature
    if type(shape) is not tuple or any(
        type(item) is not int or isinstance(item, bool) or item < 0 for item in shape
    ):
        raise TypeError(f"{name} physical shape evidence is invalid")
    if type(strides) is not tuple or any(
        type(item) is not int or isinstance(item, bool) for item in strides
    ):
        raise TypeError(f"{name} physical stride evidence is invalid")
    if type(contiguous) is not bool:
        raise TypeError(f"{name} physical contiguity evidence is invalid")
    try:
        dtype_text = np.dtype(dtype).str
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} physical dtype evidence is invalid") from error
    if type(device) is not tuple or len(device) != 2:
        raise TypeError(f"{name} physical device evidence is invalid")
    device_type, device_index = device
    if not isinstance(device_type, str) or not device_type:
        raise TypeError(f"{name} physical device evidence is invalid")
    if device_type in {"cuda", "gpu"} and (
        type(device_index) is not int or isinstance(device_index, bool)
    ):
        raise TypeError(f"{name} physical device index evidence is invalid")
    if device_index is not None and (
        type(device_index) is not int or isinstance(device_index, bool)
    ):
        raise TypeError(f"{name} physical device index evidence is invalid")
    if type(nbytes) is not int or nbytes < 0:
        raise TypeError(f"{name} physical byte-size evidence is invalid")
    if nbytes and (type(pointer) is not int or pointer <= 0):
        raise TypeError(f"{name} physical pointer evidence is invalid")
    return (
        pointer,
        shape,
        strides,
        contiguous,
        dtype_text,
        (device_type, device_index),
        nbytes,
    )


def _runtime_physical_binding_signature(
    runtime: object, buffer: object, *, name: str = "buffer"
) -> tuple[object, ...]:
    method = getattr(runtime, "physical_signature", None)
    if callable(method):
        return _canonical_physical_signature(method(buffer), name=name)
    return _physical_binding_signature(buffer, name=name)


def _stable_input_refs(plan: ExecutionPlan) -> tuple[InputRef, ...]:
    return tuple(
        ref
        for ref, mode in zip(plan.inputs, plan.input_binding_modes)
        if mode is InputBindingMode.STABLE
    )


def _validate_stable_inputs(
    stable_inputs: tuple[object, ...],
    plan: ExecutionPlan,
    schedule: Schedule,
    selected_device: DeviceLike,
    runtime: object,
    *,
    name: str = "stable_inputs",
) -> tuple[tuple[object, ...], tuple[tuple[object, ...], ...]]:
    if type(stable_inputs) is not tuple:
        raise TypeError(f"{name} must be an exact tuple of external buffers")
    refs = _stable_input_refs(plan)
    if len(stable_inputs) != len(refs):
        raise ValueError(f"{name} count must match the STABLE input subset")
    sizes: list[object] = []
    signatures: list[tuple[object, ...]] = []
    for index, (binding, ref) in enumerate(zip(stable_inputs, refs)):
        sizes.append(
            _validate_external_buffer(
                binding,
                _schedule_spec(schedule, ref.logical_buffer_id),
                selected_device,
                f"{name}[{index}]",
            )
        )
        signatures.append(
            _runtime_physical_binding_signature(runtime, binding, name=f"{name}[{index}]")
        )
    return tuple(sizes), tuple(signatures)


def _validate_external_buffer(
    buffer: object,
    spec: TensorSpec,
    selected_device: DeviceLike,
    name: str,
) -> int:
    shape, dtype, device, nbytes = _buffer_metadata(buffer, name)
    expected_shape = tuple(spec.shape)
    expected_dtype = np.dtype(spec.dtype)
    if shape != expected_shape:
        raise ValueError(f"{name} shape does not match schedule metadata")
    if dtype != expected_dtype:
        raise ValueError(f"{name} dtype does not match schedule metadata")
    if device != selected_device:
        raise ValueError(f"{name} device does not match selected device")
    if nbytes != _expected_nbytes(spec):
        raise ValueError(f"{name} byte size does not match schedule metadata")

    actual_space = getattr(buffer, "memory_space", None)
    permitted_space = getattr(spec, "memory_space", None)
    if permitted_space is not None and actual_space != permitted_space:
        raise ValueError(f"{name} memory space is not permitted")
    if permitted_space is None and actual_space is not None:
        allowed = {"cpu", "host"} if selected_device == "cpu" else {"gpu", "device"}
        if actual_space not in allowed:
            raise ValueError(f"{name} memory space is not permitted")
    return nbytes


def _schedule_spec(schedule: Schedule, logical_id: int) -> TensorSpec:
    return schedule.buffers[logical_id].node.spec


def _validate_bindings(
    bindings: tuple[object, ...],
    refs: tuple[InputRef, ...] | tuple[ConstantRef, ...],
    schedule: Schedule,
    selected_device: DeviceLike,
    kind: str,
) -> tuple[int, ...]:
    if len(bindings) != len(refs):
        raise ValueError(f"runtime {kind} count does not match the execution plan")
    sizes: list[int] = []
    for index, (binding, ref) in enumerate(zip(bindings, refs)):
        logical_id = ref.logical_buffer_id
        sizes.append(
            _validate_external_buffer(
                binding,
                _schedule_spec(schedule, logical_id),
                selected_device,
                f"{kind}[{index}]",
            )
        )
    return tuple(sizes)


def _release_resources(backend: object, compiled: tuple[CompiledProgram, ...]) -> None:
    clearer = getattr(backend, "clear", None)
    if not callable(clearer):
        return
    first_error: BaseException | None = None
    for bundle in compiled:
        try:
            clearer(bundle.resource)
        except Exception as error:  # noqa: BLE001 - backend cleanup errors are opaque
            if first_error is None:
                first_error = error
    if first_error is not None:
        raise first_error


def _clear_replay(backend: object, resource: object) -> None:
    clearer = getattr(backend, "clear_replay", None)
    if callable(clearer):
        clearer(resource)
    else:
        _required_callable(resource, "clear")()


def _signature_value(value: object) -> object:
    """Return a stable, value-only description for compatibility checks."""
    if isinstance(value, np.dtype):
        return ("dtype", value.str)
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, tuple):
        return tuple(_signature_value(item) for item in value)
    if isinstance(value, list):
        return ("list", tuple(_signature_value(item) for item in value))
    if isinstance(value, dict):
        return (
            "dict",
            tuple(sorted((str(key), _signature_value(item)) for key, item in value.items())),
        )
    dataclass_fields = getattr(type(value), "__dataclass_fields__", None)
    if dataclass_fields is not None:
        return (
            type(value).__module__,
            type(value).__qualname__,
            tuple(
                (name, _signature_value(getattr(value, name)))
                for name in dataclass_fields
            ),
        )
    return (type(value).__module__, type(value).__qualname__, repr(value))


def _backend_signature(backend: object) -> object:
    custom = getattr(backend, "compatibility_signature", None)
    if callable(custom):
        return (type(backend), _signature_value(custom()))
    options = getattr(backend, "options", None)
    policy = getattr(backend, "schedule_policy", None)
    return (
        type(backend),
        _signature_value(getattr(backend, "device", None)),
        _signature_value(getattr(backend, "backend_name", None)),
        _signature_value(getattr(backend, "capabilities", None)),
        _signature_value(getattr(policy, "name", None)),
        _signature_value(getattr(backend, "supports_parallel_compile", None)),
        _signature_value(options) if options is not None else None,
        _signature_value(getattr(backend, "configuration", None)),
    )


def _memory_signature(memory_plan: MemoryPlan) -> object:
    return (
        memory_plan.kernel_count,
        memory_plan.buffer_count,
        memory_plan.device,
        memory_plan.external_input_buffer_ids,
        memory_plan.external_constant_buffer_ids,
        memory_plan.requested_output_buffer_ids,
        tuple(
            (
                item.buffer_id,
                item.owner,
                item.first_use,
                item.last_use,
                item.shape,
                np.dtype(item.dtype).str,
                item.device,
                item.alignment,
                item.size_bytes,
            )
            for item in memory_plan.lifetimes
        ),
        tuple((item.buffer_id, item.offset, item.size_bytes) for item in memory_plan.placements),
        (
            memory_plan.arena.device,
            memory_plan.arena.alignment,
            memory_plan.arena.size_bytes,
        ),
        memory_plan.logical_bytes,
        memory_plan.peak_live_bytes,
    )


def _plan_signature(plan: ExecutionPlan) -> object:
    return (
        tuple((ref.logical_buffer_id, ref.input_index) for ref in plan.inputs),
        tuple(mode.value for mode in plan.input_binding_modes),
        tuple((ref.logical_buffer_id, ref.constant_index) for ref in plan.constants),
        tuple((ref.logical_buffer_id, ref.offset) for ref in plan.outputs),
        tuple(
            (item.program_id, item.input_buffer_ids, item.output_buffer_ids)
            for item in plan.compiled_programs
        ),
        tuple(
            (type(step).__name__, repr(step))
            for step in plan.steps
        ),
    )


def _schedule_signature(schedule: Schedule) -> object:
    buffers = []
    for buffer in schedule.buffers:
        spec = buffer.node.spec
        buffers.append(
            (
                tuple(spec.shape),
                np.dtype(spec.dtype).str,
                spec.device,
                getattr(spec, "memory_space", None),
                buffer.owner,
                buffer.read_only,
            )
        )
    return (
        tuple(schedule.dependencies),
        tuple(buffers),
        tuple(
            (boundary.reason.value, boundary.details)
            for boundary in schedule.boundaries
        ),
    )


class PreparedProgramSet:
    """Shared, reference-counted ownership of compiled kernels and replay.

    The creator owns one reference initially and must call :meth:`close` after
    handing the set to all executables.  Executable references may outlive that
    creator reference.  Ordinary kernel launches are not serialized here;
    only replay dispatch is serialized because current replay ABIs are shared
    native callables.
    """

    def __init__(
        self,
        compiled: tuple[CompiledProgram, ...],
        backend: object,
        replay_resource: object | None,
        replay_reason: str | None,
        compatibility_signature: object,
    ) -> None:
        self._compiled = compiled
        self._backend = backend
        self._replay_resource = replay_resource
        self._replay_reason = replay_reason
        self._compatibility_signature = compatibility_signature
        self._condition = threading.Condition()
        self._references = 1
        self._creator_open = True
        self._active_uses = 0
        self._closing = False
        self._released = False
        self._replay_lock = threading.Lock()

    @property
    def compiled(self) -> tuple[CompiledProgram, ...]:
        return self._compiled

    @property
    def backend(self) -> object:
        return self._backend

    @property
    def replay_resource(self) -> object | None:
        return self._replay_resource

    @property
    def replay_reason(self) -> str | None:
        return self._replay_reason

    @property
    def replay_enabled(self) -> bool:
        return self._replay_resource is not None

    @property
    def compatibility_signature(self) -> object:
        return self._compatibility_signature

    @property
    def reference_count(self) -> int:
        with self._condition:
            return self._references

    @property
    def creator_open(self) -> bool:
        with self._condition:
            return self._creator_open

    def validate_compatibility(
        self,
        plan: ExecutionPlan,
        schedule: Schedule,
        memory_plan: MemoryPlan,
    ) -> None:
        signature = _program_set_signature(plan, schedule, memory_plan, self._backend)
        if signature != self._compatibility_signature:
            raise ValueError("execution inputs are incompatible with the prepared program set")

    def acquire(self) -> None:
        with self._condition:
            if not self._creator_open:
                raise RuntimeError("prepared program set creator reference is closed")
            if self._closing or self._released:
                raise RuntimeError("prepared program set has been released")
            self._references += 1

    @contextmanager
    def active_use(self):
        with self._condition:
            if self._released:
                raise RuntimeError("prepared program set has been released")
            self._active_uses += 1
        try:
            yield
        finally:
            with self._condition:
                self._active_uses -= 1
                self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            if not self._creator_open:
                return
            self._creator_open = False
        self._release_reference()

    release = close

    def _release_reference(self) -> None:
        with self._condition:
            if self._references <= 0:
                return
            self._references -= 1
            if self._references:
                return
            self._closing = True
            while self._active_uses:
                self._condition.wait()
            if self._released:
                return
            self._released = True
            compiled = self._compiled
            backend = self._backend
            replay = self._replay_resource
            self._compiled = ()
            self._replay_resource = None
            self._backend = None

        first_error: Exception | None = None
        if replay is not None:
            try:
                _clear_replay(backend, replay)
            except Exception as error:  # noqa: BLE001 - preserve cleanup order
                first_error = error
        try:
            _release_resources(backend, compiled)
        except Exception as error:  # noqa: BLE001 - backend cleanup is opaque
            if first_error is None:
                first_error = error
        if first_error is not None:
            raise first_error

    @contextmanager
    def replay_dispatch(self):
        with self._replay_lock:
            yield


def _program_set_signature(
    plan: ExecutionPlan,
    schedule: Schedule,
    memory_plan: MemoryPlan,
    backend: object,
) -> object:
    return (
        _plan_signature(plan),
        _schedule_signature(schedule),
        _memory_signature(memory_plan),
        _backend_signature(backend),
        _signature_value(getattr(getattr(backend, "options", None), "replay", None)),
    )


class Executable:
    """Prepared owner of one arena and one reference to a program set."""

    def __init__(
        self,
        plan: ExecutionPlan,
        schedule: Schedule,
        memory_plan: MemoryPlan,
        runtime: ExecutionRuntime,
        program_set: PreparedProgramSet,
        arena: object,
        arena_allocated: bool,
        views: dict[int, object],
        constants: tuple[object, ...],
        constant_sizes: tuple[int, ...],
        stable_inputs: tuple[object, ...] = (),
        stable_signatures: tuple[tuple[object, ...], ...] = (),
        replay_arena_base: object | None = None,
        local_replay_resource: object | None = None,
        local_replay_reason: str | None = None,
    ) -> None:
        self._plan = plan
        self._schedule = schedule
        self._memory_plan = memory_plan
        self._runtime = runtime
        self._program_set = program_set
        # These aliases retain the old inspection surface; cleanup ownership
        # remains exclusively in PreparedProgramSet.
        self._backend = program_set.backend
        self._compiled = program_set.compiled
        self._arena = arena
        self._arena_allocated = arena_allocated
        self._views = views
        self._constants = constants
        self._constant_sizes = constant_sizes
        self._stable_inputs = stable_inputs
        self._stable_signatures = stable_signatures
        self._replay_arena_base = replay_arena_base
        self._local_replay_resource = local_replay_resource
        self._local_replay_reason = local_replay_reason
        self._replay_resource = (
            local_replay_resource
            if local_replay_resource is not None
            else program_set.replay_resource
        )
        self._replay_reason = (
            None
            if local_replay_resource is not None
            else local_replay_reason
            if local_replay_reason is not None
            else program_set.replay_reason
        )
        self._condition = threading.Condition()
        self._replay_lock = threading.Lock()
        self._active_runs = 0
        self._placement_sizes = {
            placement.buffer_id: placement.size_bytes
            for placement in memory_plan.placements
        }
        self._cleared = False
        self._programs = {
            bundle.manifest.program_id: bundle for bundle in program_set.compiled
        }

    @property
    def replay_reason(self) -> str | None:
        return self._replay_reason

    @property
    def replay_enabled(self) -> bool:
        return self._replay_resource is not None

    @contextmanager
    def _run_lease(self):
        with self._condition:
            if self._cleared:
                raise RuntimeError("executable has been cleared")
            self._active_runs += 1
        try:
            with self._program_set.active_use():
                yield
        finally:
            with self._condition:
                self._active_runs -= 1
                self._condition.notify_all()

    def run(self, inputs: tuple[ExternalBuffer, ...]) -> tuple[PhysicalBuffer, ...]:
        with self._run_lease():
            return self._run_impl(inputs)

    def _validate_stable_run_bindings(self, inputs: tuple[object, ...]) -> None:
        refs = _stable_input_refs(self._plan)
        if len(self._stable_inputs) != len(refs) or len(self._stable_signatures) != len(refs):
            raise RuntimeError("prepared STABLE input bindings are inconsistent")
        for index, (ref, expected, signature) in enumerate(
            zip(refs, self._stable_inputs, self._stable_signatures)
        ):
            actual = inputs[ref.input_index]
            if actual is not expected:
                raise ValueError(
                    f"inputs[{ref.input_index}] STABLE binding is not the prepare-time adapter"
                )
            current = _runtime_physical_binding_signature(
                self._runtime, actual, name=f"inputs[{ref.input_index}]"
            )
            if current != signature:
                raise ValueError(
                    f"inputs[{ref.input_index}] STABLE physical binding changed"
                )

    def _run_impl(self, inputs: tuple[ExternalBuffer, ...]) -> tuple[PhysicalBuffer, ...]:
        if type(inputs) is not tuple:
            raise TypeError("inputs must be an exact tuple of external buffers")
        input_size_values = _validate_bindings(
            inputs,
            self._plan.inputs,
            self._schedule,
            self._memory_plan.device,
            "inputs",
        )
        self._validate_stable_run_bindings(inputs)

        if self._local_replay_resource is not None:
            with self._replay_lock:
                try:
                    _required_callable(self._runtime, "launch")(
                        self._local_replay_resource,
                        tuple(inputs) + self._constants + (self._replay_arena_base,),
                    )
                except LaunchError as error:
                    raise _contextual_launch_error(
                        error, step=None, program=None, operation="replay"
                    ) from error
            return tuple(self._views[ref.logical_buffer_id] for ref in self._plan.outputs)

        if self._program_set.replay_resource is not None:
            with self._program_set.replay_dispatch():
                try:
                    _required_callable(self._runtime, "launch")(
                        self._program_set.replay_resource,
                        tuple(inputs) + self._constants + (self._replay_arena_base,),
                    )
                except LaunchError as error:
                    raise _contextual_launch_error(
                        error, step=None, program=None, operation="replay"
                    ) from error
            return tuple(self._views[ref.logical_buffer_id] for ref in self._plan.outputs)

        def resolve(ref: BufferRef) -> object:
            if type(ref) is InputRef:
                return inputs[ref.input_index]
            if type(ref) is ConstantRef:
                return self._constants[ref.constant_index]
            if type(ref) is ArenaBufferRef:
                return self._views[ref.logical_buffer_id]
            raise TypeError("execution plan contains an unknown BufferRef")

        input_sizes = {
            ref.logical_buffer_id: size
            for ref, size in zip(
                self._plan.inputs,
                input_size_values,
            )
        }
        constant_sizes = {
            ref.logical_buffer_id: self._constant_sizes[ref.constant_index]
            for ref in self._plan.constants
        }
        for step_index, step in enumerate(self._plan.steps):
            try:
                if type(step) is KernelCall:
                    bundle = self._programs[step.program_id]
                    _required_callable(self._runtime, "launch")(
                        bundle.resource,
                        tuple(resolve(ref) for ref in step.args),
                    )
                elif type(step) is BufferCopy:
                    source = resolve(step.source)
                    destination = resolve(step.destination)
                    source_ref = cast(InputRef | ConstantRef | ArenaBufferRef, step.source)
                    if type(step.source) is InputRef:
                        source_size = input_sizes[source_ref.logical_buffer_id]
                    elif type(step.source) is ConstantRef:
                        source_size = constant_sizes[source_ref.logical_buffer_id]
                    else:
                        source_size = self._placement_sizes[source_ref.logical_buffer_id]
                    if step.source_offset + step.nbytes > source_size:
                        raise ValueError("copy source range exceeds source binding")
                    _required_callable(self._runtime, "copy")(
                        source,
                        destination,
                        source_offset=step.source_offset,
                        destination_offset=step.destination_offset,
                        nbytes=step.nbytes,
                    )
                elif type(step) is Synchronize:
                    _required_callable(self._runtime, "synchronize")()
                else:  # pragma: no cover - local plan validation rejects this first.
                    raise TypeError("execution plan contains an unknown step")
            except LaunchError as error:
                raise _contextual_launch_error(
                    error,
                    step=step_index,
                    program=step.program_id if type(step) is KernelCall else None,
                    operation="launch" if type(step) is KernelCall else "copy" if type(step) is BufferCopy else "synchronize",
                ) from error
        return tuple(self._views[ref.logical_buffer_id] for ref in self._plan.outputs)

    def _profile_ordinary(
        self, inputs: tuple[object, ...], input_size_values: tuple[int, ...]
    ) -> tuple[tuple[PhysicalBuffer, ...], tuple[KernelTiming, ...], int, int]:
        def resolve(ref: BufferRef) -> object:
            if type(ref) is InputRef:
                return inputs[ref.input_index]
            if type(ref) is ConstantRef:
                return self._constants[ref.constant_index]
            if type(ref) is ArenaBufferRef:
                return self._views[ref.logical_buffer_id]
            raise TypeError("execution plan contains an unknown BufferRef")

        input_sizes = {
            ref.logical_buffer_id: size
            for ref, size in zip(self._plan.inputs, input_size_values)
        }
        constant_sizes = {
            ref.logical_buffer_id: self._constant_sizes[ref.constant_index]
            for ref in self._plan.constants
        }
        timings: list[KernelTiming] = []
        dispatch_ns = 0
        launch_count = 0
        for step_index, step in enumerate(self._plan.steps):
            dispatch_started = time.perf_counter_ns()
            kernel_started: int | None = None
            try:
                if type(step) is KernelCall:
                    args = tuple(resolve(ref) for ref in step.args)
                    launch_count += 1
                    kernel_started = time.perf_counter_ns()
                    program = self._programs[step.program_id].resource
                    native_launcher = getattr(self._runtime, "launch_timed", None)
                    if callable(native_launcher):
                        observation = native_launcher(program, args)
                        if type(observation) is not NativeTiming:
                            raise TypeError(
                                "runtime launch_timed(...) must return NativeTiming"
                            )
                        if (
                            observation.completed_count != 1
                            or len(observation.durations_ns) != 1
                        ):
                            raise ValueError(
                                "runtime launch_timed(...) must report one completed kernel"
                            )
                        duration_ns = observation.durations_ns[0]
                    else:
                        _required_callable(self._runtime, "launch")(program, args)
                        duration_ns = time.perf_counter_ns() - kernel_started
                    timings.append(KernelTiming(step_index, step.program_id, duration_ns))
                elif type(step) is BufferCopy:
                    source = resolve(step.source)
                    destination = resolve(step.destination)
                    source_ref = cast(InputRef | ConstantRef | ArenaBufferRef, step.source)
                    if type(step.source) is InputRef:
                        source_size = input_sizes[source_ref.logical_buffer_id]
                    elif type(step.source) is ConstantRef:
                        source_size = constant_sizes[source_ref.logical_buffer_id]
                    else:
                        source_size = self._placement_sizes[source_ref.logical_buffer_id]
                    if step.source_offset + step.nbytes > source_size:
                        raise ValueError("copy source range exceeds source binding")
                    _required_callable(self._runtime, "copy")(
                        source,
                        destination,
                        source_offset=step.source_offset,
                        destination_offset=step.destination_offset,
                        nbytes=step.nbytes,
                    )
                elif type(step) is Synchronize:
                    _required_callable(self._runtime, "synchronize")()
                else:
                    raise TypeError("execution plan contains an unknown step")
            except LaunchError as error:
                if type(step) is KernelCall and kernel_started is not None:
                    duration = time.perf_counter_ns() - kernel_started
                    if not getattr(error, "native_observation", None):
                        error.native_observation = NativeTiming((duration,), 1)
                error.profile_dispatch_ns = dispatch_ns + time.perf_counter_ns() - dispatch_started
                error.profile_launch_count = launch_count
                error.profile_kernel_timings = tuple(timings)
                raise _contextual_launch_error(
                    error,
                    step=step_index,
                    program=getattr(step, "program_id", None) if type(step) is KernelCall else None,
                    operation="launch" if type(step) is KernelCall else "copy" if type(step) is BufferCopy else "synchronize",
                ) from error
            dispatch_ns += time.perf_counter_ns() - dispatch_started
        return (
            tuple(self._views[ref.logical_buffer_id] for ref in self._plan.outputs),
            tuple(timings),
            dispatch_ns,
            launch_count,
        )

    def run_profiled(
        self, inputs: tuple[ExternalBuffer, ...]
    ) -> tuple[tuple[PhysicalBuffer, ...], ProfileResult]:
        with self._run_lease():
            return self._run_profiled_impl(inputs)

    def _run_profiled_impl(
        self, inputs: tuple[ExternalBuffer, ...]
    ) -> tuple[tuple[PhysicalBuffer, ...], ProfileResult]:
        started = time.perf_counter_ns()
        if type(inputs) is not tuple:
            raise TypeError("inputs must be an exact tuple of external buffers")
        input_size_values = _validate_bindings(
            inputs, self._plan.inputs, self._schedule, self._memory_plan.device, "inputs"
        )
        self._validate_stable_run_bindings(inputs)
        # Profiling deliberately bypasses replay: timings describe each normal
        # kernel launch, rather than one opaque replay dispatch.
        mode = "per_kernel"
        dispatch_ns = 0
        launch_count = 0
        timings: tuple[KernelTiming, ...] = ()
        try:
            outputs, timings, dispatch_ns, launch_count = self._profile_ordinary(
                inputs, input_size_values
            )
            result = ProfileResult(
                mode=mode,
                total_ns=max(0, time.perf_counter_ns() - started),
                dispatch_ns=max(0, dispatch_ns),
                kernel_ns=timings,
                launch_count=launch_count,
                completed=True,
            )
            return outputs, result
        except LaunchError as error:
            if getattr(error, "profile_kernel_timings", ()):
                timings = tuple(cast(tuple[KernelTiming, ...], error.profile_kernel_timings))
            observation = getattr(error, "native_observation", None)
            if (
                isinstance(observation, NativeTiming)
                and error.step is not None
                and observation.completed_count
            ):
                timings = timings + (
                    KernelTiming(error.step, error.program or 0, observation.durations_ns[0]),
                )
            profile = ProfileResult(
                mode=mode,
                total_ns=max(0, time.perf_counter_ns() - started),
                dispatch_ns=max(0, int(getattr(error, "profile_dispatch_ns", dispatch_ns))),
                kernel_ns=timings,
                launch_count=max(launch_count, int(getattr(error, "profile_launch_count", 0))),
                completed=False,
                error_status=error.status,
                error_step=error.step,
                error_program=error.program,
            )
            error.with_profile(profile)
            raise

    def run_profiled_repeated(
        self, inputs: tuple[ExternalBuffer, ...], *, warmup: int = 0, repetitions: int = 1
    ) -> tuple[ProfileResult, ...]:
        if type(warmup) is not int or warmup < 0:
            raise ValueError("warmup must be a nonnegative integer")
        if type(repetitions) is not int or repetitions <= 0:
            raise ValueError("repetitions must be a positive integer")
        for _ in range(warmup):
            self.run(inputs)
        return tuple(self.run_profiled(inputs)[1] for _ in range(repetitions))

    profile_repeated = run_profiled_repeated

    def clear(self) -> None:
        with self._condition:
            if self._cleared:
                return
            self._cleared = True
            while self._active_runs:
                self._condition.wait()
        first_error: Exception | None = None
        # Bound replay is executable-owned.  It must be gone before any
        # storage it captured is released; the shared program-set replay is
        # deliberately left to PreparedProgramSet.
        with self._replay_lock:
            local_replay = self._local_replay_resource
            self._local_replay_resource = None
            if (
                local_replay is not None
                and local_replay is not self._program_set.replay_resource
            ):
                try:
                    _clear_replay(self._backend, local_replay)
                except Exception as error:  # noqa: BLE001 - replay cleanup is opaque
                    first_error = error
        if self._arena_allocated:
            try:
                _required_callable(self._runtime, "free_arena")(self._arena)
            except Exception as error:  # noqa: BLE001 - runtime cleanup errors are opaque
                if first_error is None:
                    first_error = error
        self._views.clear()
        self._constants = ()
        self._constant_sizes = ()
        self._stable_inputs = ()
        self._stable_signatures = ()
        try:
            self._program_set._release_reference()
        except Exception as error:  # noqa: BLE001 - backend cleanup errors are opaque
            if first_error is None:
                first_error = error
        finally:
            # Release executable-owned references only after native resources
            # and arena storage have had their chance to clean up.  The plan
            # itself remains immutable and inspectable after clear.
            self._compiled = ()
            self._programs.clear()
            self._placement_sizes.clear()
            self._arena = None
            self._backend = None
            self._replay_resource = None
            self._local_replay_reason = None
            self._replay_arena_base = None
        if first_error is not None:
            raise first_error


def _validate_prepare_inputs(
    plan: ExecutionPlan,
    schedule: Schedule,
    runtime: ExecutionRuntime,
    memory_plan: MemoryPlan,
) -> object:
    if type(plan) is not ExecutionPlan:
        raise TypeError("plan must be an exact ExecutionPlan")
    if type(schedule) is not Schedule:
        raise TypeError("schedule must be an exact Schedule")
    if type(memory_plan) is not MemoryPlan:
        raise TypeError("memory_plan must be an exact MemoryPlan")
    validate_execution_plan(plan, memory_plan)
    schedule.validate()
    selected_device = memory_plan.device
    if getattr(runtime, "selected_device", None) != selected_device:
        raise ValueError("runtime selected device does not agree with memory plan")
    missing = object()
    zero_arena = getattr(runtime, "zero_arena", missing)
    if zero_arena is missing:
        raise TypeError("runtime must provide zero_arena")
    _required_callable(runtime, "validate_arena")(zero_arena, selected_device)
    return zero_arena


def _prepare_program_set(
    plan: ExecutionPlan,
    *,
    schedule: Schedule,
    memory_plan: MemoryPlan,
    compiled: tuple[CompiledProgram, ...],
    backend: object,
) -> PreparedProgramSet:
    """Create the sole owner of a compiled tuple and its optional replay."""
    if type(compiled) is not tuple:
        raise TypeError("compiled must be an exact tuple")
    replay_resource: object | None = None
    replay_reason: str | None = None
    try:
        if type(plan) is not ExecutionPlan:
            raise TypeError("plan must be an exact ExecutionPlan")
        if type(schedule) is not Schedule:
            raise TypeError("schedule must be an exact Schedule")
        if type(memory_plan) is not MemoryPlan:
            raise TypeError("memory_plan must be an exact MemoryPlan")
        validate_execution_plan(plan, memory_plan)
        schedule.validate()
        default_plan = _build_execution_plan_nonowning(
            schedule, memory_plan, compiled, backend=backend
        )
        if (
            plan.inputs != default_plan.inputs
            or plan.constants != default_plan.constants
            or plan.outputs != default_plan.outputs
            or plan.compiled_programs != default_plan.compiled_programs
        ):
            raise ValueError("execution plan does not agree with schedule or compiled bundles")
        replay_builder = getattr(backend, "build_replay", None)
        if callable(replay_builder):
            result = replay_builder(
                plan, compiled, schedule=schedule, memory_plan=memory_plan
            )
            if isinstance(result, ReplayBuild):
                replay_resource, replay_reason = result.resource, result.reason
            else:
                replay_resource = result
        return PreparedProgramSet(
            compiled,
            backend,
            replay_resource,
            replay_reason,
            _program_set_signature(plan, schedule, memory_plan, backend),
        )
    except Exception:
        if replay_resource is not None:
            with suppress(Exception):
                _clear_replay(backend, replay_resource)
        with suppress(Exception):
            _release_resources(backend, compiled)
        raise


def _prepare(
    plan: ExecutionPlan,
    *,
    schedule: Schedule,
    runtime: ExecutionRuntime,
    memory_plan: MemoryPlan,
    compiled: tuple[CompiledProgram, ...] | None = None,
    backend: object | None = None,
    constants: tuple[ExternalBuffer, ...],
    stable_inputs: tuple[ExternalBuffer, ...],
    program_set: PreparedProgramSet | None = None,
) -> Executable:
    """Prepare one independent arena, borrowing a shared program set if given."""
    if type(constants) is not tuple:
        raise TypeError("constants must be an exact tuple")
    if type(stable_inputs) is not tuple:
        raise TypeError("stable_inputs must be an exact tuple")
    if program_set is not None:
        if type(program_set) is not PreparedProgramSet:
            raise TypeError("program_set must be an exact PreparedProgramSet")
        if compiled is not None or backend is not None:
            raise ValueError("program_set cannot be combined with compiled or backend")
        owned_set = False
    else:
        if compiled is None or backend is None:
            raise TypeError("compiled and backend are required without program_set")
        program_set = prepare_program_set(
            plan, schedule=schedule, memory_plan=memory_plan,
            compiled=compiled, backend=backend,
        )
        owned_set = True

    assert program_set is not None
    if not program_set.creator_open:
        raise RuntimeError("prepared program set creator reference is closed")
    try:
        zero_arena = _validate_prepare_inputs(plan, schedule, runtime, memory_plan)
        program_set.validate_compatibility(plan, schedule, memory_plan)
        program_set.acquire()
    except Exception:
        if owned_set:
            with suppress(Exception):
                program_set.close()
        raise
    arena_allocated = False
    physical_arena: object = zero_arena
    views: dict[int, object] = {}
    local_replay_resource: object | None = None
    local_replay_reason: str | None = None
    try:
        selected_device = memory_plan.device
        _, stable_signatures = _validate_stable_inputs(
            stable_inputs,
            plan,
            schedule,
            selected_device,
            runtime,
        )
        constant_sizes = _validate_bindings(
            constants, plan.constants, schedule, selected_device, "constants"
        )
        if memory_plan.arena.size_bytes:
            allocate = getattr(runtime, "allocate_arena", None)
            if not callable(allocate):
                raise TypeError("runtime must provide callable allocate_arena(arena)")
            physical_arena = allocate(memory_plan.arena)
            arena_allocated = True
            _required_callable(runtime, "validate_arena")(physical_arena, selected_device)
        lifetimes = {item.buffer_id: item for item in memory_plan.lifetimes}
        for placement in memory_plan.placements:
            lifetime = lifetimes[placement.buffer_id]
            zero = placement.size_bytes == 0
            views[placement.buffer_id] = _typed_view(
                runtime, zero_arena if zero else physical_arena,
                offset=0 if zero else placement.offset,
                size_bytes=placement.size_bytes,
                dtype=lifetime.dtype, shape=lifetime.shape,
            )
        binder = getattr(runtime, "bind_constant", None)
        if binder is not None and not callable(binder):
            raise TypeError("runtime bind_constant must be callable")
        prepared_constants = tuple(
            binder(constant) if callable(binder) else constant for constant in constants
        )
        backend_object = program_set.backend
        replay_options = getattr(backend_object, "options", None)
        replay_mode = getattr(replay_options, "replay", None)
        bound_builder = getattr(backend_object, "build_bound_replay", None)
        bound_replay_enabled = callable(bound_builder) and replay_mode != "off"
        if bound_replay_enabled:
            try:
                bound_args = (
                    plan,
                    program_set.compiled,
                    runtime,
                    physical_arena,
                    views,
                    prepared_constants,
                )
                if _stable_input_refs(plan):
                    bound_result = cast(Callable[..., object], bound_builder)(
                        *bound_args, stable_inputs=stable_inputs
                    )
                else:
                    bound_result = cast(Callable[..., object], bound_builder)(*bound_args)
                if isinstance(bound_result, ReplayBuild):
                    local_replay_resource = bound_result.resource
                    local_replay_reason = bound_result.reason
                else:
                    local_replay_resource = bound_result
            except Exception as error:
                if getattr(error, "replay_binding_violation", False):
                    raise
                if replay_mode == "auto":
                    local_replay_reason = f"bound replay unavailable: {error}"
                else:
                    raise
        if (
            replay_mode == "required"
            and program_set.replay_resource is None
            and local_replay_resource is None
        ):
            reason = local_replay_reason or (
                "required replay unavailable after executable-bound preparation"
            )
            raise ReplayUnavailable(reason)
        replay_arena_base = None
        if program_set.replay_resource is not None or local_replay_resource is not None:
            replay_arena_base = _typed_view(
                runtime,
                zero_arena if not memory_plan.arena.size_bytes else physical_arena,
                offset=0, size_bytes=memory_plan.arena.size_bytes,
                dtype=np.dtype("uint8"), shape=(memory_plan.arena.size_bytes,),
            )
        executable = Executable(
            plan, schedule, memory_plan, runtime, program_set,
            physical_arena, arena_allocated, views, prepared_constants,
            constant_sizes, stable_inputs, stable_signatures, replay_arena_base,
            local_replay_resource, local_replay_reason,
        )
    except Exception:
        if local_replay_resource is not None and local_replay_resource is not program_set.replay_resource:
            with suppress(Exception):
                _clear_replay(program_set.backend, local_replay_resource)
        if arena_allocated:
            with suppress(Exception):
                _required_callable(runtime, "free_arena")(physical_arena)
        views.clear()
        with suppress(Exception):
            program_set._release_reference()
        if owned_set:
            with suppress(Exception):
                program_set.close()
        raise
    if owned_set:
        program_set.close()
    return executable


def prepare_program_set(
    plan: ExecutionPlan,
    *,
    schedule: Schedule,
    memory_plan: MemoryPlan,
    compiled: tuple[CompiledProgram, ...],
    backend: object,
) -> PreparedProgramSet:
    with stage("runtime.program_preparation"):
        result = _prepare_program_set(
            plan,
            schedule=schedule,
            memory_plan=memory_plan,
            compiled=compiled,
            backend=backend,
        )
        progress("runtime.program_preparation", 1, 1)
    return result


def prepare(
    plan: ExecutionPlan,
    *,
    schedule: Schedule,
    runtime: ExecutionRuntime,
    memory_plan: MemoryPlan,
    compiled: tuple[CompiledProgram, ...] | None = None,
    backend: object | None = None,
    constants: tuple[ExternalBuffer, ...],
    stable_inputs: tuple[ExternalBuffer, ...] = (),
    program_set: PreparedProgramSet | None = None,
) -> Executable:
    with stage("runtime.prepare"):
        result = _prepare(
            plan,
            schedule=schedule,
            runtime=runtime,
            memory_plan=memory_plan,
            compiled=compiled,
            backend=backend,
            constants=constants,
            stable_inputs=stable_inputs,
            program_set=program_set,
        )
        progress("runtime.prepare", 1, 1)
    return result


__all__ = [
    "CompiledProgramResource", "Executable", "ExecutionRuntime", "ExternalBuffer",
    "PhysicalArena", "PhysicalBuffer", "PreparedProgramSet", "prepare",
    "prepare_program_set",
]
