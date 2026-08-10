"""Backend-independent static memory planning for a validated schedule."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import lcm
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np

from core.tensor.dtypes import normalize_dtype
from core.tensor.shape import numel
from core.validation import require_integer
from graph.ops import GraphOp
from observability import progress, stage

from .ir import (
    MaterializationReason,
    Schedule,
    is_external_source_node,
)

if TYPE_CHECKING:
    from backends.backend import DeviceLike
    from core.tensor.tensor import TensorSpec


BufferId = int


def _integer(value: object, name: str, *, nonnegative: bool = True) -> int:
    """Validate a memory-plan integer, non-negative by default."""
    return require_integer(value, name, nonnegative=nonnegative)


def _device(value: object, name: str = "device") -> str:
    if value not in ("cpu", "gpu"):
        raise ValueError(f"{name} must be the concrete device 'cpu' or 'gpu'")
    return cast(str, value)


def _alignment(value: object, name: str = "alignment") -> int:
    result = _integer(value, name, nonnegative=False)
    if result <= 0 or result & (result - 1):
        raise ValueError(f"{name} must be a positive power-of-two integer")
    return result


def _shape(value: object) -> tuple[int, ...]:
    try:
        items = tuple(cast(Iterable[object], value))
    except TypeError as error:
        raise TypeError("shape must be an iterable of extents") from error
    return tuple(_integer(extent, "shape extents") for extent in items)


def _value_size(shape: tuple[int, ...], dtype: np.dtype) -> int:
    return numel(shape) * dtype.itemsize


def _effective_alignment(alignment: int, dtype: np.dtype) -> int:
    """Combine configured alignment with the dtype's byte-view alignment."""
    return lcm(alignment, dtype.itemsize)


def _align_up(value: int, alignment: int) -> int:
    if value == 0:
        return 0
    return ((value + alignment - 1) // alignment) * alignment


def _overlap(left: BufferLifetime, right: BufferLifetime) -> bool:
    return left.first_use <= right.last_use and right.first_use <= left.last_use


def _ranges_overlap(left: BufferPlacement, right: BufferPlacement) -> bool:
    return (
        left.offset < right.offset + right.size_bytes
        and right.offset < left.offset + left.size_bytes
    )


@dataclass(frozen=True, slots=True)
class MemoryConstraints:
    """Per-value requirements supplied to the static planner.

    Configured alignments are intentionally restricted to positive powers of
    two.  Owned lifetimes still combine that requirement with their dtype
    itemsize using an explicit LCM, rather than relying on that restriction
    when deriving the effective byte-view alignment.
    """

    alignment: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "alignment", _alignment(self.alignment))


class MemoryPlanningPolicy(Protocol):
    """Policy for deterministic constraints for a concrete tensor spec.

    ``constraints_for`` must return the same exact ``MemoryConstraints`` record
    for repeated calls with an equivalent spec.  ``plan_memory`` calls this
    method twice per owned buffer and rejects a non-deterministic result.
    """

    def constraints_for(self, spec: TensorSpec) -> MemoryConstraints:
        """Return the deterministic, exact constraints for ``spec``."""
        ...


@dataclass(frozen=True, slots=True)
class BufferLifetime:
    buffer_id: BufferId
    owner: int
    first_use: int
    last_use: int
    shape: tuple[int, ...]
    dtype: np.dtype
    device: DeviceLike
    alignment: int
    size_bytes: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "buffer_id", _integer(self.buffer_id, "buffer_id"))
        object.__setattr__(self, "owner", _integer(self.owner, "owner"))
        object.__setattr__(
            self, "first_use", _integer(self.first_use, "first_use")
        )
        object.__setattr__(self, "last_use", _integer(self.last_use, "last_use"))
        if self.first_use != self.owner:
            raise ValueError("first_use must equal owner")
        if self.last_use < self.first_use:
            raise ValueError("last_use must not precede first_use")
        normalized_shape = _shape(self.shape)
        object.__setattr__(self, "shape", normalized_shape)
        try:
            normalized_dtype = normalize_dtype(self.dtype)
        except (TypeError, ValueError) as error:
            raise ValueError("dtype must be a valid numeric dtype") from error
        object.__setattr__(self, "dtype", normalized_dtype)
        object.__setattr__(self, "device", _device(self.device))
        configured_alignment = _alignment(self.alignment)
        object.__setattr__(
            self,
            "alignment",
            _effective_alignment(configured_alignment, normalized_dtype),
        )
        size = _integer(self.size_bytes, "size_bytes")
        expected = _value_size(normalized_shape, normalized_dtype)
        if size != expected:
            raise ValueError(
                f"size_bytes {size} does not match shape/dtype size {expected}"
            )
        object.__setattr__(self, "size_bytes", size)


@dataclass(frozen=True, slots=True)
class BufferPlacement:
    buffer_id: BufferId
    offset: int
    size_bytes: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "buffer_id", _integer(self.buffer_id, "buffer_id"))
        object.__setattr__(self, "offset", _integer(self.offset, "offset"))
        object.__setattr__(
            self, "size_bytes", _integer(self.size_bytes, "size_bytes")
        )


@dataclass(frozen=True, slots=True)
class MemoryArena:
    device: DeviceLike
    alignment: int
    size_bytes: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "device", _device(self.device))
        alignment = _alignment(self.alignment)
        size_bytes = _integer(self.size_bytes, "size_bytes")
        if size_bytes % alignment:
            raise ValueError("arena size_bytes must be aligned to arena alignment")
        object.__setattr__(self, "alignment", alignment)
        object.__setattr__(self, "size_bytes", size_bytes)


@dataclass(frozen=True, slots=True)
class MemoryPlan:
    kernel_count: int
    buffer_count: int
    device: DeviceLike
    external_input_buffer_ids: tuple[BufferId, ...]
    external_constant_buffer_ids: tuple[BufferId, ...]
    requested_output_buffer_ids: tuple[BufferId, ...]
    lifetimes: tuple[BufferLifetime, ...]
    placements: tuple[BufferPlacement, ...]
    arena: MemoryArena
    logical_bytes: int
    peak_live_bytes: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "kernel_count", _integer(self.kernel_count, "kernel_count"))
        object.__setattr__(self, "buffer_count", _integer(self.buffer_count, "buffer_count"))
        object.__setattr__(self, "device", _device(self.device))
        for name in (
            "external_input_buffer_ids",
            "external_constant_buffer_ids",
            "requested_output_buffer_ids",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "lifetimes", tuple(self.lifetimes))
        object.__setattr__(self, "placements", tuple(self.placements))
        if not isinstance(self.arena, MemoryArena):
            raise TypeError("arena must be a MemoryArena")
        object.__setattr__(self, "logical_bytes", _integer(self.logical_bytes, "logical_bytes"))
        object.__setattr__(
            self, "peak_live_bytes", _integer(self.peak_live_bytes, "peak_live_bytes")
        )
        validate_memory_plan(self)

    def render(self) -> str:
        return render_memory_plan(self)

    def __str__(self) -> str:
        return self.render()


def validate_memory_plan(plan: MemoryPlan) -> None:
    """Validate all cross-record invariants of a memory plan."""
    if not isinstance(plan, MemoryPlan):
        raise TypeError("plan must be a MemoryPlan")
    kernel_count = _integer(plan.kernel_count, "kernel_count")
    buffer_count = _integer(plan.buffer_count, "buffer_count")
    device = _device(plan.device)
    if not isinstance(plan.arena, MemoryArena):
        raise TypeError("arena must be a MemoryArena")
    if plan.arena.device != device:
        raise ValueError("plan device must equal arena device")

    def ids(values: object, name: str) -> tuple[int, ...]:
        try:
            items = tuple(cast(Iterable[object], values))
        except TypeError as error:
            raise TypeError(f"{name} must be a tuple of buffer IDs") from error
        result = tuple(_integer(value, f"{name} buffer IDs") for value in items)
        for value in result:
            if value >= buffer_count:
                raise ValueError(f"{name} contains buffer ID {value} out of range")
        if len(set(result)) != len(result):
            raise ValueError(f"{name} must contain unique buffer IDs")
        return result

    external_inputs = ids(plan.external_input_buffer_ids, "external inputs")
    external_constants = ids(plan.external_constant_buffer_ids, "external constants")
    requested = ids(plan.requested_output_buffer_ids, "requested outputs")
    if set(external_inputs) & set(external_constants):
        raise ValueError("external input and constant IDs must be disjoint")

    if any(not isinstance(item, BufferLifetime) for item in plan.lifetimes):
        raise TypeError("lifetimes must contain BufferLifetime records")
    if any(not isinstance(item, BufferPlacement) for item in plan.placements):
        raise TypeError("placements must contain BufferPlacement records")
    lifetimes = tuple(plan.lifetimes)
    placements = tuple(plan.placements)
    for lifetime in lifetimes:
        _integer(lifetime.buffer_id, "lifetime buffer_id")
        _integer(lifetime.owner, "lifetime owner")
        _integer(lifetime.first_use, "lifetime first_use")
        _integer(lifetime.last_use, "lifetime last_use")
        if lifetime.first_use != lifetime.owner:
            raise ValueError("lifetime first_use must equal owner")
        if lifetime.last_use < lifetime.first_use:
            raise ValueError("lifetime last_use must not precede first_use")
        if lifetime.owner >= kernel_count:
            raise ValueError("lifetime owner must reference a kernel")
        _alignment(lifetime.alignment, "lifetime alignment")
        _integer(lifetime.size_bytes, "lifetime size_bytes")
        if lifetime.size_bytes != _value_size(lifetime.shape, lifetime.dtype):
            raise ValueError("lifetime size_bytes does not match shape and dtype")
    for placement in placements:
        _integer(placement.buffer_id, "placement buffer_id")
        _integer(placement.offset, "placement offset")
        _integer(placement.size_bytes, "placement size_bytes")
    lifetime_ids = tuple(item.buffer_id for item in lifetimes)
    placement_ids = tuple(item.buffer_id for item in placements)
    if lifetime_ids != tuple(sorted(lifetime_ids)) or len(set(lifetime_ids)) != len(lifetime_ids):
        raise ValueError("lifetimes must be unique and sorted by buffer ID")
    if placement_ids != tuple(sorted(placement_ids)) or len(set(placement_ids)) != len(placement_ids):
        raise ValueError("placements must be unique and sorted by buffer ID")
    if any(item.last_use > kernel_count for item in lifetimes):
        raise ValueError("lifetime last_use must not exceed kernel_count")
    if any(item.device != device for item in lifetimes):
        raise ValueError("lifetime device must equal plan device")

    external = set(external_inputs) | set(external_constants)
    owned = set(lifetime_ids)
    if external & owned:
        raise ValueError("external buffers must not have lifetimes")
    if external | owned != set(range(buffer_count)):
        raise ValueError("external IDs and lifetimes must cover every buffer ID")
    if set(requested) & external:
        raise ValueError("requested outputs must be owned buffers")
    if any(value not in owned for value in requested):
        raise ValueError("requested outputs must reference declared lifetimes")
    if any(lifetimes[lifetime_ids.index(value)].last_use != kernel_count for value in requested):
        raise ValueError("requested output lifetimes must end at kernel_count")

    placements_by_id = {item.buffer_id: item for item in placements}
    if set(placements_by_id) != owned:
        raise ValueError("every lifetime must have exactly one placement")
    for lifetime in lifetimes:
        placement = placements_by_id[lifetime.buffer_id]
        if placement.size_bytes != lifetime.size_bytes:
            raise ValueError("placement size must match lifetime size")
        if placement.size_bytes == 0:
            if placement.offset != 0:
                raise ValueError("zero-size placements must have offset zero")
        elif placement.offset % lifetime.alignment:
            raise ValueError("placement offset is not aligned to lifetime alignment")
        if placement.offset + placement.size_bytes > plan.arena.size_bytes:
            raise ValueError("placement range exceeds arena bounds")

    for index, left in enumerate(lifetimes):
        for right in lifetimes[index + 1 :]:
            if _overlap(left, right) and _ranges_overlap(
                placements_by_id[left.buffer_id], placements_by_id[right.buffer_id]
            ):
                raise ValueError("overlapping lifetimes have overlapping placements")

    max_alignment = max((item.alignment for item in lifetimes), default=1)
    if plan.arena.alignment != max_alignment:
        raise ValueError("arena alignment must be the maximum lifetime alignment")
    max_end = max(
        (placement.offset + placement.size_bytes for placement in placements),
        default=0,
    )
    if plan.arena.size_bytes != _align_up(max_end, max_alignment):
        raise ValueError("arena size is not the aligned maximum placement end")

    logical_bytes = sum(item.size_bytes for item in lifetimes)
    if plan.logical_bytes != logical_bytes:
        raise ValueError("logical_bytes does not match lifetimes")
    peak_live = max(
        (
            sum(
                item.size_bytes
                for item in lifetimes
                if item.first_use <= event <= item.last_use
            )
            for event in range(kernel_count + 1)
        ),
        default=0,
    )
    if plan.peak_live_bytes != peak_live:
        raise ValueError("peak_live_bytes does not match lifetimes")


def _constraints_for(
    constraints: MemoryConstraints | MemoryPlanningPolicy,
    spec: TensorSpec,
) -> MemoryConstraints:
    if type(constraints) is MemoryConstraints:
        return constraints
    method = getattr(constraints, "constraints_for", None)
    if not callable(method):
        raise TypeError("constraints must be MemoryConstraints or a planning policy")
    result = method(spec)
    if type(result) is not MemoryConstraints:
        raise TypeError("planning policy must return an exact MemoryConstraints record")
    # A policy is required to be stable for a concrete spec.  Call it twice so
    # a stateful policy cannot silently produce a non-deterministic layout.
    repeat = method(spec)
    if type(repeat) is not MemoryConstraints or repeat != result:
        raise ValueError("planning policy returned non-deterministic constraints")
    return result


def _plan_memory(
    schedule: Schedule,
    *,
    constraints: MemoryConstraints | MemoryPlanningPolicy = MemoryConstraints(),  # noqa: B008
) -> MemoryPlan:
    """Derive lifetimes and deterministic arena offsets from ``schedule``."""
    if not isinstance(schedule, Schedule):
        raise TypeError("schedule must be a Schedule")
    schedule.validate()

    if type(constraints) is MemoryConstraints:
        # Construction normally performs this check; retain it at the public
        # boundary for records made through unusual object construction.
        _alignment(constraints.alignment)
    elif not callable(getattr(constraints, "constraints_for", None)):
        raise TypeError("constraints must be MemoryConstraints or a planning policy")

    for index, kernel in enumerate(schedule.kernels):
        if not kernel.outputs:
            raise ValueError(f"kernel {index} has zero outputs and no execution device")
        output_device = kernel.outputs[0].spec.device
        if any(output.spec.device != output_device for output in kernel.outputs):
            raise ValueError(f"kernel {index} outputs span multiple devices")
        if any(item.spec.device != output_device for item in kernel.inputs):
            raise ValueError(f"kernel {index} input device differs from output device")

    if not schedule.buffers:
        raise ValueError("cannot plan an empty schedule without a common device")
    common_device = schedule.buffers[0].node.spec.device
    _device(common_device)
    for index, buffer in enumerate(schedule.buffers):
        if buffer.node.spec.device != common_device:
            raise ValueError(
                f"schedule buffer {index} device differs from common device"
            )
    for index, kernel in enumerate(schedule.kernels):
        if kernel.outputs[0].spec.device != common_device:
            raise ValueError(f"kernel {index} device differs from common device")

    requested_nodes = tuple(
        boundary.node
        for boundary in schedule.boundaries
        if boundary.reason is MaterializationReason.REQUESTED_OUTPUT
    )
    requested_ids: list[int] = []
    for node in requested_nodes:
        buffer_id = next(
            (index for index, buffer in enumerate(schedule.buffers) if buffer.node is node),
            None,
        )
        if buffer_id is None:
            raise ValueError(
                "requested output boundary node is not represented by schedule buffers"
            )
        requested_ids.append(buffer_id)

    external_inputs: list[int] = []
    external_constants: list[int] = []
    lifetimes: list[BufferLifetime] = []
    for buffer_id, buffer in enumerate(schedule.buffers):
        if buffer.owner is None:
            op = getattr(buffer.node.op, "name", None)
            if op == GraphOp.INPUT.name:
                external_inputs.append(buffer_id)
            elif is_external_source_node(buffer.node):
                external_constants.append(buffer_id)
            else:
                raise ValueError("unowned buffer is not an external input or constant")
            continue

        spec = buffer.node.spec
        required = _constraints_for(constraints, spec)
        last_use = buffer.owner
        for kernel_index, kernel in enumerate(schedule.kernels):
            if any(input_node is buffer.node for input_node in kernel.inputs):
                last_use = max(last_use, kernel_index)
        if buffer_id in requested_ids:
            last_use = len(schedule.kernels)
        lifetimes.append(
            BufferLifetime(
                buffer_id,
                buffer.owner,
                buffer.owner,
                last_use,
                spec.shape,
                spec.dtype,
                spec.device,
                required.alignment,
                _value_size(tuple(spec.shape), normalize_dtype(spec.dtype)),
            )
        )

    placements: dict[int, BufferPlacement] = {}
    maximum_end = 0
    for lifetime in sorted(
        lifetimes, key=lambda item: (-item.size_bytes, item.first_use, item.buffer_id)
    ):
        if lifetime.size_bytes == 0:
            placements[lifetime.buffer_id] = BufferPlacement(lifetime.buffer_id, 0, 0)
            continue
        conflicts = [
            placed_lifetime
            for placed_lifetime in lifetimes
            if placed_lifetime.buffer_id in placements
            and _overlap(lifetime, placed_lifetime)
        ]
        candidates = {0}
        candidates.update(
            _align_up(
                placements[item.buffer_id].offset + placements[item.buffer_id].size_bytes,
                lifetime.alignment,
            )
            for item in conflicts
        )
        for offset in sorted(candidates):
            candidate = BufferPlacement(lifetime.buffer_id, offset, lifetime.size_bytes)
            if all(
                not _ranges_overlap(candidate, placements[item.buffer_id])
                for item in conflicts
            ):
                placements[lifetime.buffer_id] = candidate
                maximum_end = max(maximum_end, offset + lifetime.size_bytes)
                break
        else:  # pragma: no cover - the greatest conflicting end is a fallback.
            raise RuntimeError("unable to place a static memory lifetime")

    ordered_lifetimes = tuple(sorted(lifetimes, key=lambda item: item.buffer_id))
    ordered_placements = tuple(placements[index] for index in sorted(placements))
    arena_alignment = max((item.alignment for item in lifetimes), default=1)
    arena = MemoryArena(common_device, arena_alignment, _align_up(maximum_end, arena_alignment))
    logical_bytes = sum(item.size_bytes for item in lifetimes)
    peak_live_bytes = max(
        (
            sum(
                item.size_bytes
                for item in lifetimes
                if item.first_use <= event <= item.last_use
            )
            for event in range(len(schedule.kernels) + 1)
        ),
        default=0,
    )
    return MemoryPlan(
        len(schedule.kernels),
        len(schedule.buffers),
        common_device,
        tuple(external_inputs),
        tuple(external_constants),
        tuple(requested_ids),
        ordered_lifetimes,
        ordered_placements,
        arena,
        logical_bytes,
        peak_live_bytes,
    )


def plan_memory(
    schedule: Schedule,
    *,
    constraints: MemoryConstraints | MemoryPlanningPolicy = MemoryConstraints(),  # noqa: B008
) -> MemoryPlan:
    """Derive lifetimes and deterministic arena offsets from ``schedule``."""
    with stage("memory.planning"):
        plan = _plan_memory(schedule, constraints=constraints)
        progress("memory.planning", plan.buffer_count, plan.buffer_count)
    return plan


def render_memory_plan(plan: MemoryPlan) -> str:
    """Render a plan using only canonical, deterministic diagnostic text."""
    validate_memory_plan(plan)
    lines = [
        (
            "memory-plan "
            f"kernels={plan.kernel_count} buffers={plan.buffer_count} "
            f"device={plan.device} "
            f"external_inputs={list(plan.external_input_buffer_ids)} "
            f"external_constants={list(plan.external_constant_buffer_ids)} "
            f"requested={list(plan.requested_output_buffer_ids)}"
        ),
        f"  arena alignment={plan.arena.alignment} size={plan.arena.size_bytes}",
    ]
    for lifetime in plan.lifetimes:
        lines.append(
            f"  lifetime b{lifetime.buffer_id} owner={lifetime.owner} "
            f"first={lifetime.first_use} last={lifetime.last_use} "
            f"shape={lifetime.shape} dtype={lifetime.dtype.name} "
            f"device={lifetime.device} alignment={lifetime.alignment} "
            f"bytes={lifetime.size_bytes}"
        )
    for placement in plan.placements:
        lines.append(
            f"  placement b{placement.buffer_id} offset={placement.offset} "
            f"bytes={placement.size_bytes}"
        )
    return "\n".join(lines)


__all__ = [
    "BufferId",
    "BufferLifetime",
    "BufferPlacement",
    "MemoryArena",
    "MemoryConstraints",
    "MemoryPlan",
    "MemoryPlanningPolicy",
    "plan_memory",
    "render_memory_plan",
    "validate_memory_plan",
]
