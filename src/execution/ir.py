"""Immutable records for the ordered execution plan.

This module deliberately knows about the memory-plan namespace, but not about
the graph, schedule, or backend implementation objects.  Source-aware checks
which require those objects live in :mod:`execution.builder`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, cast

from core.validation import require_integer

if TYPE_CHECKING:
    from schedule.memory import MemoryPlan


def _integer(value: object, name: str) -> int:
    """Validate an execution-plan integer as non-negative."""
    return require_integer(value, name, nonnegative=True)


class BufferRef:
    """Closed marker base for logical runtime buffer references."""

    __slots__ = ()


@dataclass(frozen=True, slots=True)
class InputRef(BufferRef):
    logical_buffer_id: int
    input_index: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "logical_buffer_id", _integer(self.logical_buffer_id, "logical_buffer_id")
        )
        object.__setattr__(self, "input_index", _integer(self.input_index, "input_index"))


class InputBindingMode(str, Enum):
    """Replay binding policy for one execution-plan input.

    ``STAGED`` is intentionally the zero-configuration behavior.  ``STABLE``
    is an explicit promise that preparation and every subsequent run will use
    the same adapter and physical storage for that input; it does not promise
    that the bytes themselves are immutable.
    """

    STAGED = "staged"
    STABLE = "stable"


@dataclass(frozen=True, slots=True)
class ConstantRef(BufferRef):
    logical_buffer_id: int
    constant_index: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "logical_buffer_id", _integer(self.logical_buffer_id, "logical_buffer_id")
        )
        object.__setattr__(
            self, "constant_index", _integer(self.constant_index, "constant_index")
        )


@dataclass(frozen=True, slots=True)
class ArenaBufferRef(BufferRef):
    logical_buffer_id: int
    offset: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "logical_buffer_id", _integer(self.logical_buffer_id, "logical_buffer_id")
        )
        object.__setattr__(self, "offset", _integer(self.offset, "offset"))


class ExecutionStep:
    """Closed marker base for ordered execution operations."""

    __slots__ = ()


@dataclass(frozen=True, slots=True)
class KernelCall(ExecutionStep):
    program_id: int
    args: tuple[BufferRef, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "program_id", _integer(self.program_id, "program_id"))
        object.__setattr__(self, "args", tuple(self.args))


@dataclass(frozen=True, slots=True)
class BufferCopy(ExecutionStep):
    source: BufferRef
    destination: ArenaBufferRef
    source_offset: int
    destination_offset: int
    nbytes: int

    def __post_init__(self) -> None:
        if type(self.source) not in {InputRef, ConstantRef, ArenaBufferRef}:
            raise TypeError("source must be an exact BufferRef variant")
        if type(self.destination) is not ArenaBufferRef:
            raise TypeError("destination must be an exact ArenaBufferRef")
        object.__setattr__(self, "source_offset", _integer(self.source_offset, "source_offset"))
        object.__setattr__(
            self,
            "destination_offset",
            _integer(self.destination_offset, "destination_offset"),
        )
        object.__setattr__(self, "nbytes", _integer(self.nbytes, "nbytes"))


@dataclass(frozen=True, slots=True)
class Synchronize(ExecutionStep):
    pass


@dataclass(frozen=True, slots=True)
class CompiledProgramManifest:
    """The backend-independent ABI portion of one compiled kernel."""

    program_id: int
    input_buffer_ids: tuple[int, ...]
    output_buffer_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "program_id", _integer(self.program_id, "program_id"))
        for name in ("input_buffer_ids", "output_buffer_ids"):
            values = tuple(getattr(self, name))
            for value in values:
                _integer(value, f"{name} buffer ID")
            object.__setattr__(self, name, values)


@dataclass(frozen=True, slots=True)
class CompiledProgram:
    """Opaque backend resource bundled with its coordinator-owned manifest."""

    manifest: CompiledProgramManifest
    resource: object

    def __post_init__(self) -> None:
        if type(self.manifest) is not CompiledProgramManifest:
            raise TypeError("manifest must be an exact CompiledProgramManifest")


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    """A closed, immutable ordered execution description."""

    inputs: tuple[InputRef, ...]
    constants: tuple[ConstantRef, ...]
    outputs: tuple[ArenaBufferRef, ...]
    compiled_programs: tuple[CompiledProgramManifest, ...]
    steps: tuple[ExecutionStep, ...]
    input_binding_modes: tuple[InputBindingMode, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "inputs",
            "constants",
            "outputs",
            "compiled_programs",
            "steps",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        modes = tuple(self.input_binding_modes)
        if not modes:
            modes = (InputBindingMode.STAGED,) * len(self.inputs)
        elif len(modes) != len(self.inputs):
            raise ValueError("input_binding_modes count must match plan inputs")
        if any(type(mode) is not InputBindingMode for mode in modes):
            raise TypeError("input_binding_modes must contain exact InputBindingMode values")
        object.__setattr__(self, "input_binding_modes", modes)

    def render(self) -> str:
        return render_execution_plan(self)

    def __str__(self) -> str:
        return self.render()


def _ref_text(ref: BufferRef) -> str:
    if type(ref) is InputRef:
        return f"input[{ref.input_index}]=>b{ref.logical_buffer_id}"
    if type(ref) is ConstantRef:
        return f"constant[{ref.constant_index}]=>b{ref.logical_buffer_id}"
    if type(ref) is ArenaBufferRef:
        return f"arena[b{ref.logical_buffer_id}+{ref.offset}]"
    return f"<invalid-ref:{type(ref).__name__}>"


def render_execution_plan(plan: ExecutionPlan) -> str:
    """Render stable diagnostic text without resources or object addresses."""
    if type(plan) is not ExecutionPlan:
        raise TypeError("plan must be an ExecutionPlan")
    inputs = ", ".join(
        f"{_ref_text(ref)}(mode={mode.name})"
        for ref, mode in zip(plan.inputs, plan.input_binding_modes)
    )
    constants = ", ".join(_ref_text(ref) for ref in plan.constants)
    outputs = ", ".join(_ref_text(ref) for ref in plan.outputs)
    programs = ", ".join(f"p{manifest.program_id}" for manifest in plan.compiled_programs)
    lines = [
        f"execution plan inputs=[{inputs}] constants=[{constants}] outputs=[{outputs}]",
        f"  programs=[{programs}]",
    ]
    for index, step in enumerate(plan.steps):
        if type(step) is KernelCall:
            args = ", ".join(_ref_text(ref) for ref in step.args)
            lines.append(f"  {index}: kernel program={step.program_id} args=[{args}]")
        elif type(step) is BufferCopy:
            lines.append(
                f"  {index}: copy source={_ref_text(step.source)}+{step.source_offset} "
                f"destination={_ref_text(step.destination)}+{step.destination_offset} "
                f"nbytes={step.nbytes}"
            )
        elif type(step) is Synchronize:
            lines.append(f"  {index}: synchronize")
        else:
            lines.append(f"  {index}: <invalid-step:{type(step).__name__}>")
    return "\n".join(lines)


def _require_ref(ref: object, memory_plan: MemoryPlan) -> None:
    """Validate one reference against the memory-plan namespace."""
    if type(ref) not in {InputRef, ConstantRef, ArenaBufferRef}:
        raise TypeError("buffer references must use an exact closed BufferRef variant")
    checked_ref = cast(InputRef | ConstantRef | ArenaBufferRef, ref)
    logical_id = checked_ref.logical_buffer_id
    _integer(logical_id, "logical buffer ID")
    if logical_id >= memory_plan.buffer_count:
        raise ValueError(f"logical buffer ID {logical_id} is out of range")
    inputs = memory_plan.external_input_buffer_ids
    constants = memory_plan.external_constant_buffer_ids
    placements = {item.buffer_id: item for item in memory_plan.placements}
    if type(ref) is InputRef:
        _integer(ref.input_index, "input index")
        if logical_id not in inputs or ref.input_index != inputs.index(logical_id):
            raise ValueError("InputRef does not match the memory-plan input binding")
    elif type(ref) is ConstantRef:
        _integer(ref.constant_index, "constant index")
        if logical_id not in constants or ref.constant_index != constants.index(logical_id):
            raise ValueError("ConstantRef does not match the memory-plan constant binding")
    else:
        _integer(cast(ArenaBufferRef, checked_ref).offset, "arena offset")
        placement = placements.get(logical_id)
        if logical_id in inputs or logical_id in constants or placement is None:
            raise ValueError("ArenaBufferRef must reference an owned placement")
        arena_ref = cast(ArenaBufferRef, checked_ref)
        if arena_ref.offset != placement.offset:
            raise ValueError("ArenaBufferRef offset does not match its placement")
        if placement.offset + placement.size_bytes > memory_plan.arena.size_bytes:
            raise ValueError("ArenaBufferRef placement exceeds arena bounds")


def validate_execution_plan(plan: ExecutionPlan, memory_plan: MemoryPlan) -> None:
    """Validate all invariants expressible without schedule or backend objects."""
    from schedule.memory import MemoryPlan as MemoryPlanType
    from schedule.memory import validate_memory_plan

    if type(plan) is not ExecutionPlan:
        raise TypeError("plan must be an exact ExecutionPlan")
    if type(memory_plan) is not MemoryPlanType:
        raise TypeError("memory_plan must be an exact MemoryPlan")
    validate_memory_plan(memory_plan)

    if type(plan.inputs) is not tuple or type(plan.constants) is not tuple:
        raise TypeError("plan binding collections must be tuples")
    if type(plan.outputs) is not tuple or type(plan.compiled_programs) is not tuple:
        raise TypeError("plan record collections must be tuples")
    if type(plan.steps) is not tuple:
        raise TypeError("plan steps must be a tuple")
    if type(plan.input_binding_modes) is not tuple:
        raise TypeError("plan input_binding_modes must be a tuple")
    if len(plan.input_binding_modes) != len(plan.inputs):
        raise ValueError("plan input_binding_modes count must match plan inputs")
    if any(type(mode) is not InputBindingMode for mode in plan.input_binding_modes):
        raise TypeError("plan input_binding_modes must contain exact InputBindingMode values")

    if any(type(ref) is not InputRef for ref in plan.inputs):
        raise TypeError("plan inputs must contain exact InputRef records")
    if any(type(ref) is not ConstantRef for ref in plan.constants):
        raise TypeError("plan constants must contain exact ConstantRef records")
    if any(type(ref) is not ArenaBufferRef for ref in plan.outputs):
        raise TypeError("plan outputs must contain exact ArenaBufferRef records")
    if any(type(item) is not CompiledProgramManifest for item in plan.compiled_programs):
        raise TypeError("compiled_programs must contain exact manifest records")

    expected_inputs = memory_plan.external_input_buffer_ids
    expected_constants = memory_plan.external_constant_buffer_ids
    if len(plan.inputs) != len(expected_inputs) or any(
        ref.logical_buffer_id != logical_id or ref.input_index != index
        for index, (ref, logical_id) in enumerate(zip(plan.inputs, expected_inputs))
    ):
        raise ValueError("plan inputs must cover memory-plan external inputs in order")
    if len(plan.constants) != len(expected_constants) or any(
        ref.logical_buffer_id != logical_id or ref.constant_index != index
        for index, (ref, logical_id) in enumerate(zip(plan.constants, expected_constants))
    ):
        raise ValueError("plan constants must cover memory-plan external constants in order")
    for ref in (*plan.inputs, *plan.constants, *plan.outputs):
        _require_ref(ref, memory_plan)

    if len(plan.outputs) != len(memory_plan.requested_output_buffer_ids):
        raise ValueError("plan outputs must match requested output count")
    for ref, logical_id in zip(plan.outputs, memory_plan.requested_output_buffer_ids):
        if ref.logical_buffer_id != logical_id:
            raise ValueError("plan outputs must preserve requested output order")

    manifests = plan.compiled_programs
    for index, manifest in enumerate(manifests):
        if type(manifest.input_buffer_ids) is not tuple or type(
            manifest.output_buffer_ids
        ) is not tuple:
            raise TypeError("manifest buffer ID collections must be tuples")
        if manifest.program_id != index:
            raise ValueError("compiled program IDs must equal their tuple indices")
        _integer(manifest.program_id, "program ID")
        for logical_id in (*manifest.input_buffer_ids, *manifest.output_buffer_ids):
            _integer(logical_id, "manifest buffer ID")
            if logical_id >= memory_plan.buffer_count:
                raise ValueError("manifest buffer ID is out of range")

    calls: dict[int, KernelCall] = {}
    input_refs = {
        ref.logical_buffer_id: ref for ref in plan.inputs
    }
    constant_refs = {
        ref.logical_buffer_id: ref for ref in plan.constants
    }
    placements = {item.buffer_id: item for item in memory_plan.placements}

    def resolve(logical_id: int) -> BufferRef:
        if logical_id in input_refs:
            return input_refs[logical_id]
        if logical_id in constant_refs:
            return constant_refs[logical_id]
        placement = placements.get(logical_id)
        if placement is None:
            raise ValueError(f"manifest references an unowned buffer {logical_id}")
        return ArenaBufferRef(logical_id, placement.offset)

    for step in plan.steps:
        if type(step) is KernelCall:
            _integer(step.program_id, "program ID")
            if step.program_id in calls:
                raise ValueError("each program manifest must have exactly one KernelCall")
            if step.program_id < 0 or step.program_id >= len(manifests):
                raise ValueError("KernelCall program ID is not present in manifests")
            manifest = manifests[step.program_id]
            expected_args = tuple(
                resolve(logical_id)
                for logical_id in (*manifest.input_buffer_ids, *manifest.output_buffer_ids)
            )
            if type(step.args) is not tuple or any(
                type(ref) not in {InputRef, ConstantRef, ArenaBufferRef} for ref in step.args
            ):
                raise TypeError("KernelCall args must contain exact BufferRef variants")
            for ref in step.args:
                _require_ref(ref, memory_plan)
            if step.args != expected_args:
                raise ValueError("KernelCall args do not match manifest ABI order")
            calls[step.program_id] = step
        elif type(step) is BufferCopy:
            _require_ref(step.source, memory_plan)
            if type(step.destination) is not ArenaBufferRef:
                raise TypeError("BufferCopy destination must be an exact ArenaBufferRef")
            _require_ref(step.destination, memory_plan)
            _integer(step.source_offset, "source offset")
            _integer(step.destination_offset, "destination offset")
            _integer(step.nbytes, "copy nbytes")
            source_ref = cast(InputRef | ConstantRef | ArenaBufferRef, step.source)
            destination_ref = step.destination
            source_placement = placements.get(source_ref.logical_buffer_id)
            if (
                source_placement is not None
                and type(step.source) is ArenaBufferRef
                and step.source_offset + step.nbytes > source_placement.size_bytes
            ):
                raise ValueError("copy source range exceeds arena placement")
            destination_placement = placements[destination_ref.logical_buffer_id]
            if step.destination_offset + step.nbytes > destination_placement.size_bytes:
                raise ValueError("copy destination range exceeds arena placement")
        elif type(step) is Synchronize:
            continue
        else:
            raise TypeError("steps must contain only KernelCall, BufferCopy, or Synchronize")

    if set(calls) != set(range(len(manifests))):
        raise ValueError("every compiled manifest must have exactly one KernelCall")


__all__ = [
    "ArenaBufferRef",
    "BufferCopy",
    "BufferRef",
    "CompiledProgram",
    "CompiledProgramManifest",
    "ConstantRef",
    "ExecutionPlan",
    "ExecutionStep",
    "InputBindingMode",
    "InputRef",
    "KernelCall",
    "Synchronize",
    "render_execution_plan",
    "validate_execution_plan",
]
