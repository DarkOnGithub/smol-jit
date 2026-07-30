"""Prepared execution lifecycle for the backend-neutral execution plan."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

import numpy as np

from backends.backend import DeviceLike
from schedule.ir import Schedule
from schedule.memory import MemoryArena, MemoryPlan

from .builder import build_execution_plan
from .ir import (
    ArenaBufferRef,
    BufferCopy,
    BufferRef,
    CompiledProgram,
    ConstantRef,
    ExecutionPlan,
    InputRef,
    KernelCall,
    Synchronize,
    validate_execution_plan,
)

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


class Executable:
    """Prepared owner of one arena, constants, and compiled resources."""

    def __init__(
        self,
        plan: ExecutionPlan,
        schedule: Schedule,
        memory_plan: MemoryPlan,
        runtime: ExecutionRuntime,
        backend: object,
        compiled: tuple[CompiledProgram, ...],
        arena: object,
        arena_allocated: bool,
        views: dict[int, object],
        constants: tuple[object, ...],
        constant_sizes: tuple[int, ...],
    ) -> None:
        self._plan = plan
        self._schedule = schedule
        self._memory_plan = memory_plan
        self._runtime = runtime
        self._backend = backend
        self._compiled = compiled
        self._arena = arena
        self._arena_allocated = arena_allocated
        self._views = views
        self._constants = constants
        self._constant_sizes = constant_sizes
        self._placement_sizes = {
            placement.buffer_id: placement.size_bytes
            for placement in memory_plan.placements
        }
        self._cleared = False
        self._programs = {bundle.manifest.program_id: bundle for bundle in compiled}

    def run(self, inputs: tuple[ExternalBuffer, ...]) -> tuple[PhysicalBuffer, ...]:
        if self._cleared:
            raise RuntimeError("executable has been cleared")
        if type(inputs) is not tuple:
            raise TypeError("inputs must be an exact tuple of external buffers")
        input_size_values = _validate_bindings(
            inputs,
            self._plan.inputs,
            self._schedule,
            self._memory_plan.device,
            "inputs",
        )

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
        for step in self._plan.steps:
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
        return tuple(self._views[ref.logical_buffer_id] for ref in self._plan.outputs)

    def clear(self) -> None:
        if self._cleared:
            return
        self._cleared = True
        first_error: Exception | None = None
        if self._arena_allocated:
            try:
                _required_callable(self._runtime, "free_arena")(self._arena)
            except Exception as error:  # noqa: BLE001 - runtime cleanup errors are opaque
                first_error = error
        try:
            _release_resources(self._backend, self._compiled)
        except Exception as error:  # noqa: BLE001 - backend cleanup errors are opaque
            if first_error is None:
                first_error = error
        if first_error is not None:
            raise first_error


def prepare(
    plan: ExecutionPlan,
    *,
    schedule: Schedule,
    runtime: ExecutionRuntime,
    memory_plan: MemoryPlan,
    compiled: tuple[CompiledProgram, ...],
    backend: object,
    constants: tuple[ExternalBuffer, ...],
) -> Executable:
    """Validate and acquire all physical state needed for repeated runs."""
    if type(plan) is not ExecutionPlan:
        raise TypeError("plan must be an exact ExecutionPlan")
    if type(schedule) is not Schedule:
        raise TypeError("schedule must be an exact Schedule")
    if type(memory_plan) is not MemoryPlan:
        raise TypeError("memory_plan must be an exact MemoryPlan")
    if type(compiled) is not tuple or type(constants) is not tuple:
        raise TypeError("compiled and constants must be exact tuples")
    validate_execution_plan(plan, memory_plan)
    schedule.validate()

    selected_device = memory_plan.device
    runtime_device = getattr(runtime, "selected_device", None)
    if runtime_device != selected_device:
        raise ValueError("runtime selected device does not agree with memory plan")
    missing = object()
    zero_arena = getattr(runtime, "zero_arena", missing)
    if zero_arena is missing:
        raise TypeError("runtime must provide zero_arena")
    _required_callable(runtime, "validate_arena")(zero_arena, selected_device)

    # This source-aware pass also validates each compiled resource and checks
    # that the supplied bundles agree with the immutable plan manifests.  The
    # default builder's step list is used only as a validation oracle: explicit
    # copy and barrier records remain legal here.
    default_plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    if (
        plan.inputs != default_plan.inputs
        or plan.constants != default_plan.constants
        or plan.outputs != default_plan.outputs
        or plan.compiled_programs != default_plan.compiled_programs
    ):
        raise ValueError("execution plan does not agree with schedule or compiled bundles")

    if len(constants) != len(plan.constants):
        raise ValueError("constant binding count does not match the execution plan")
    constant_sizes = _validate_bindings(
        constants,
        plan.constants,
        schedule,
        selected_device,
        "constants",
    )
    constant_size_by_id = {
        ref.logical_buffer_id: size
        for ref, size in zip(plan.constants, constant_sizes)
    }
    for step in plan.steps:
        if (
            type(step) is BufferCopy
            and type(step.source) is ConstantRef
            and step.source_offset + step.nbytes
            > constant_size_by_id[step.source.logical_buffer_id]
        ):
            raise ValueError("copy source range exceeds constant binding")

    validate_arena = _required_callable(runtime, "validate_arena")
    allocate = getattr(runtime, "allocate_arena", None)
    view = _required_callable(runtime, "view")
    arena_allocated = False
    physical_arena: object = zero_arena
    views: dict[int, object] = {}
    resources_owned = False
    try:
        if memory_plan.arena.size_bytes:
            if not callable(allocate):
                raise TypeError("runtime must provide callable allocate_arena(arena)")
            physical_arena = allocate(memory_plan.arena)
            arena_allocated = True
            validate_arena(physical_arena, selected_device)
        for placement in memory_plan.placements:
            if placement.size_bytes == 0:
                views[placement.buffer_id] = view(
                    zero_arena,
                    offset=0,
                    size_bytes=0,
                )
            else:
                views[placement.buffer_id] = view(
                    physical_arena,
                    offset=placement.offset,
                    size_bytes=placement.size_bytes,
                )

        resources_owned = True
        binder = getattr(runtime, "bind_constant", None)
        if binder is not None and not callable(binder):
            raise TypeError("runtime bind_constant must be callable")
        prepared_constants = tuple(
            binder(constant) if callable(binder) else constant for constant in constants
        )
        return Executable(
            plan,
            schedule,
            memory_plan,
            runtime,
            backend,
            compiled,
            physical_arena,
            arena_allocated,
            views,
            prepared_constants,
            constant_sizes,
        )
    except Exception:
        if arena_allocated:
            with suppress(Exception):
                _required_callable(runtime, "free_arena")(physical_arena)
        if resources_owned:
            with suppress(Exception):
                _release_resources(backend, compiled)
        raise


__all__ = [
    "CompiledProgramResource",
    "Executable",
    "ExecutionRuntime",
    "ExternalBuffer",
    "PhysicalArena",
    "PhysicalBuffer",
    "prepare",
]
