"""Schedule-level IR records and validation.

The range IR in :mod:`schedule.fusion.ir` describes one kernel.  This module
describes the smaller amount of information needed to put those kernels in an
ordered graph.  In particular, a ``SymbolicBuffer`` is only a name and an
ownership record; it is deliberately not a physical allocation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from .fusion.ir import Expr, ExprOp, Load, RangeKernel, render_kernel

if TYPE_CHECKING:
    from core.tensor.tensor import TensorNode


class MaterializationReason(str, Enum):
    """Why a graph value was retained as a buffer boundary."""

    REQUESTED_OUTPUT = "REQUESTED_OUTPUT"
    INCOMPATIBLE_FANOUT = "INCOMPATIBLE_FANOUT"
    INCOMPATIBLE_REDUCTION_SCOPE = "INCOMPATIBLE_REDUCTION_SCOPE"
    BACKEND_CAPABILITY = "BACKEND_CAPABILITY"
    KERNEL_INPUT_LIMIT = "KERNEL_INPUT_LIMIT"
    KERNEL_COMPLEXITY_LIMIT = "KERNEL_COMPLEXITY_LIMIT"
    FUTURE_SIDE_EFFECT = "FUTURE_SIDE_EFFECT"


def _freeze_detail(value: object) -> object:
    """Make the small diagnostic values in a materialization immutable."""
    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: _freeze_detail(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_detail(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze_detail(item) for item in value)
    if isinstance(value, np.ndarray):
        result = value.copy()
        result.setflags(write=False)
        return result
    return value


def _node_label(node: object) -> str:
    name = getattr(node, "name", None)
    if name is not None:
        return str(name)
    op = getattr(getattr(node, "op", None), "name", None)
    shape = getattr(node, "shape", None)
    dtype = getattr(node, "dtype", None)
    if op is not None:
        shape_text = "" if shape is None else str(tuple(shape))
        dtype_text = "?"
        if dtype is not None:
            try:
                dtype_text = np.dtype(dtype).name
            except (TypeError, ValueError):
                dtype_text = str(dtype)
        return f"{op}{shape_text}:{dtype_text}"
    return repr(node)


def _identity_contains(value: object, values: tuple[object, ...]) -> bool:
    return any(value is item for item in values)


def _normalize_reason(reason: MaterializationReason | str) -> MaterializationReason:
    if isinstance(reason, MaterializationReason):
        return reason
    try:
        return MaterializationReason[str(reason).upper()]
    except KeyError as error:
        raise ValueError(f"invalid materialization reason: {reason!r}") from error


@dataclass(frozen=True, slots=True, eq=False)
class SymbolicBuffer:
    """A logical buffer associated with one TensorNode.

    ``owner`` is a kernel index in a ``Schedule``.  ``None`` means that the
    value is externally supplied (an input or an immutable array constant).
    No storage, address, or lifetime information belongs in this record.
    """

    node: TensorNode
    owner: int | None = None
    read_only: bool = False

    def __post_init__(self) -> None:
        if self.node is None:
            raise TypeError("symbolic buffer node must not be None")
        if self.owner is not None and (
            not isinstance(self.owner, int)
            or isinstance(self.owner, bool)
            or self.owner < 0
        ):
            raise ValueError(
                "symbolic buffer owner must be a non-negative kernel index"
            )
        if not isinstance(self.read_only, bool):
            raise TypeError("symbolic buffer read_only must be a bool")
        if self.owner is None and not self.read_only:
            raise ValueError("unowned symbolic buffers must be read-only")
        if self.owner is not None and self.read_only:
            raise ValueError("kernel-owned symbolic buffers cannot be read-only")


@dataclass(frozen=True, slots=True, eq=False)
class Materialization:
    """A retained boundary and the evidence for retaining it."""

    node: TensorNode
    reason: MaterializationReason
    consumer: TensorNode | None = None
    details: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.node is None:
            raise TypeError("materialization node must not be None")
        object.__setattr__(self, "reason", _normalize_reason(self.reason))
        if self.consumer is not None and self.consumer is self.node:
            raise ValueError("materialization consumer must differ from its node")
        if not isinstance(self.details, Mapping):
            raise TypeError("materialization details must be a mapping")
        if any(not isinstance(key, str) for key in self.details):
            raise TypeError("materialization detail keys must be strings")
        frozen = {key: _freeze_detail(value) for key, value in self.details.items()}
        object.__setattr__(self, "details", MappingProxyType(frozen))


def _limit(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer or None")
    return value


@dataclass(frozen=True, slots=True)
class KernelLimits:
    """Deterministic optional limits used by a later scheduler pass."""

    max_inputs: int | None = None
    max_complexity: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_inputs", _limit(self.max_inputs, "max_inputs"))
        object.__setattr__(
            self, "max_complexity", _limit(self.max_complexity, "max_complexity")
        )


def is_external_source_node(node: object) -> bool:
    """Whether a source node names storage rather than an inline expression."""
    op = getattr(getattr(node, "op", None), "name", None)
    if op == "INPUT":
        return True
    if op != "CONST":
        return False
    value = getattr(node, "attrs", {}).get("value")
    return isinstance(value, np.ndarray) and value.ndim != 0


def is_inline_source_node(node: object) -> bool:
    """Whether a source node is computed directly in a kernel."""
    op = getattr(getattr(node, "op", None), "name", None)
    return op == "ARANGE" or (op == "CONST" and not is_external_source_node(node))


def is_source_node(node: object) -> bool:
    return is_external_source_node(node) or is_inline_source_node(node)


def _loads_in_expr(root: Expr) -> tuple[Load, ...]:
    result: list[Load] = []
    seen: set[int] = set()

    def visit(expr: Expr) -> None:
        if id(expr) in seen:
            return
        seen.add(id(expr))
        if expr.op is ExprOp.LOAD and isinstance(expr.arg, Load):
            result.append(expr.arg)
        for child in expr.inputs:
            visit(child)

    visit(root)
    return tuple(result)


def _kernel_loads(kernel: RangeKernel) -> tuple[Load, ...]:
    roots = list(kernel.values)
    roots.extend(store.value for store in kernel.stores)
    for store in kernel.stores:
        roots.extend(store.indices)
    result: list[Load] = []
    seen: set[int] = set()
    for root in roots:
        for load in _loads_in_expr(root):
            if id(load) not in seen:
                seen.add(id(load))
                result.append(load)
    return tuple(result)


def _buffer_for_load(
    load_buffer: object, buffers: tuple[SymbolicBuffer, ...]
) -> SymbolicBuffer | None:
    for buffer in buffers:
        if load_buffer is buffer or load_buffer is buffer.node:
            return buffer
    return None


@dataclass(frozen=True, slots=True)
class Schedule:
    """Topologically ordered range kernels and their logical boundaries."""

    kernels: tuple[RangeKernel, ...]
    dependencies: tuple[tuple[int, ...], ...]
    buffers: tuple[SymbolicBuffer, ...]
    boundaries: tuple[Materialization, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "kernels", tuple(self.kernels))
        object.__setattr__(
            self, "dependencies", tuple(tuple(item) for item in self.dependencies)
        )
        object.__setattr__(self, "buffers", tuple(self.buffers))
        object.__setattr__(self, "boundaries", tuple(self.boundaries))

    def validate(self) -> None:
        """Validate kernel-local and schedule-wide structural invariants."""
        for index, kernel in enumerate(self.kernels):
            if not isinstance(kernel, RangeKernel):
                raise TypeError(f"kernel {index} is not a RangeKernel")
            # Deliberately call the public local validator: schedule validation
            # must not silently weaken the invariants of the contained IR.
            kernel.validate()

        kernel_count = len(self.kernels)
        if len(self.dependencies) != kernel_count:
            raise ValueError(
                f"dependency count {len(self.dependencies)} does not match kernel count {kernel_count}"
            )

        for index, dependencies in enumerate(self.dependencies):
            if any(
                not isinstance(dep, int) or isinstance(dep, bool)
                for dep in dependencies
            ):
                raise ValueError(
                    f"dependencies for kernel {index} must be integer indices"
                )
            if len(set(dependencies)) != len(dependencies):
                raise ValueError(f"duplicate dependency index for kernel {index}")
            for dependency in dependencies:
                if dependency < 0 or dependency >= kernel_count:
                    raise ValueError(
                        f"dependency index {dependency} for kernel {index} is out of range"
                    )
                if dependency >= index:
                    raise ValueError(
                        f"dependency index {dependency} for kernel {index} must point to an earlier kernel"
                    )

        # The earlier-index rule makes cycles impossible, but retain an explicit
        # graph check so this remains a useful diagnostic if ordering rules grow.
        visiting: set[int] = set()
        visited: set[int] = set()

        def visit(index: int) -> None:
            if index in visiting:
                raise ValueError(f"dependency cycle detected at kernel {index}")
            if index in visited:
                return
            visiting.add(index)
            for dependency in self.dependencies[index]:
                visit(dependency)
            visiting.remove(index)
            visited.add(index)

        for index in range(kernel_count):
            visit(index)

        self._validate_buffers_and_ownership()
        self._validate_boundaries()
        self._validate_load_dependencies()

    def _validate_buffers_and_ownership(self) -> None:
        buffers = self.buffers
        for index, buffer in enumerate(buffers):
            if not isinstance(buffer, SymbolicBuffer):
                raise TypeError(f"buffer {index} is not a SymbolicBuffer")
            for previous in buffers[:index]:
                if buffer.node is previous.node:
                    raise ValueError(
                        f"TensorNode {_node_label(buffer.node)} has duplicate symbolic buffers"
                    )

        for index, buffer in enumerate(buffers):
            if buffer.owner is None:
                if not buffer.read_only:
                    raise ValueError(f"external buffer {index} must be read-only")
                if not is_external_source_node(buffer.node):
                    raise ValueError(
                        f"unowned buffer {_node_label(buffer.node)} must be an INPUT or non-scalar CONST"
                    )
                continue
            if buffer.owner >= len(self.kernels):
                raise ValueError(
                    f"buffer {_node_label(buffer.node)} owner {buffer.owner} is not a kernel"
                )
            if is_external_source_node(buffer.node):
                raise ValueError(
                    f"source TensorNode {_node_label(buffer.node)} cannot have kernel ownership"
                )

        produced: list[tuple[TensorNode, int]] = []
        for kernel_index, kernel in enumerate(self.kernels):
            for output in kernel.outputs:
                if is_external_source_node(output):
                    raise ValueError(
                        f"kernel {kernel_index} cannot produce source TensorNode {_node_label(output)}"
                    )
                if any(output is previous for previous, _ in produced):
                    raise ValueError(
                        f"TensorNode {_node_label(output)} is produced by multiple kernels"
                    )
                produced.append((output, kernel_index))
                matches = [buffer for buffer in buffers if buffer.node is output]
                if len(matches) != 1:
                    raise ValueError(
                        f"produced TensorNode {_node_label(output)} must have exactly one symbolic buffer"
                    )
                if matches[0].owner != kernel_index:
                    raise ValueError(
                        f"symbolic buffer for {_node_label(output)} has owner {matches[0].owner}; expected kernel {kernel_index}"
                    )

        for buffer in buffers:
            if buffer.owner is None:
                continue
            kernel = self.kernels[buffer.owner]
            if not any(buffer.node is output for output in kernel.outputs):
                raise ValueError(
                    f"buffer {_node_label(buffer.node)} owner kernel {buffer.owner} does not declare it as an output"
                )

    def _validate_boundaries(self) -> None:
        seen: list[TensorNode] = []
        for index, boundary in enumerate(self.boundaries):
            if not isinstance(boundary, Materialization):
                raise TypeError(f"boundary {index} is not a Materialization")
            if any(boundary.node is node for node in seen):
                raise ValueError(
                    f"TensorNode {_node_label(boundary.node)} has duplicate materialization boundaries"
                )
            seen.append(boundary.node)
            buffer = next(
                (item for item in self.buffers if item.node is boundary.node), None
            )
            if buffer is None or buffer.owner is None:
                raise ValueError(
                    f"boundary {_node_label(boundary.node)} does not refer to a retained materialization"
                )
            if not isinstance(boundary.reason, MaterializationReason):
                raise ValueError(
                    f"boundary {index} has an invalid materialization reason"
                )
            if not isinstance(boundary.details, Mapping):
                raise ValueError(f"boundary {index} details must be a mapping")
            if any(not isinstance(key, str) for key in boundary.details):
                raise ValueError(f"boundary {index} detail keys must be strings")

    def _validate_load_dependencies(self) -> None:
        for kernel_index, kernel in enumerate(self.kernels):
            dependencies = self.dependencies[kernel_index]
            for load in _kernel_loads(kernel):
                buffer = _buffer_for_load(load.buffer, self.buffers)
                if buffer is None:
                    raise ValueError(
                        f"load buffer {_node_label(load.buffer)} is not represented by the schedule"
                    )
                if not _identity_contains(load.buffer, kernel.inputs):
                    raise ValueError(
                        f"kernel {kernel_index} load buffer {_node_label(load.buffer)} is not a declared kernel input"
                    )
                if buffer.owner is not None:
                    if buffer.owner == kernel_index:
                        raise ValueError(
                            f"kernel {kernel_index} loads its own materialized output {_node_label(buffer.node)}"
                        )
                    if buffer.owner not in dependencies:
                        raise ValueError(
                            f"kernel {kernel_index} loads materialized buffer {_node_label(buffer.node)} without dependency on kernel {buffer.owner}"
                        )

    def render(self) -> str:
        return render_schedule(self)

    def __str__(self) -> str:
        return self.render()


def _render_detail(value: object) -> str:
    if isinstance(value, Mapping):
        entries = ", ".join(
            f"{key!r}: {_render_detail(value[key])}" for key in sorted(value, key=str)
        )
        return "{" + entries + "}"
    if isinstance(value, (tuple, list)):
        return "(" + ", ".join(_render_detail(item) for item in value) + ")"
    if isinstance(value, frozenset):
        return "{" + ", ".join(sorted(_render_detail(item) for item in value)) + "}"
    if isinstance(value, np.ndarray):
        return np.array2string(value, separator=", ")
    if isinstance(value, np.generic):
        return repr(value.item())
    return repr(value)


def render_schedule(schedule: Schedule) -> str:
    """Render a schedule without addresses or unordered container iteration."""
    lines = [
        f"schedule kernels={len(schedule.kernels)} buffers={len(schedule.buffers)}"
    ]
    for index, dependencies in enumerate(schedule.dependencies):
        lines.append(
            f"  kernel{index} dependencies=[{', '.join(map(str, dependencies))}]"
        )
    for buffer in schedule.buffers:
        owner = "external" if buffer.owner is None else str(buffer.owner)
        lines.append(
            f"  buffer {_node_label(buffer.node)} read_only={buffer.read_only} owner={owner}"
        )
    for boundary in schedule.boundaries:
        consumer = "-" if boundary.consumer is None else _node_label(boundary.consumer)
        details = ", ".join(
            f"{key}={_render_detail(boundary.details[key])}"
            for key in sorted(boundary.details)
        )
        lines.append(
            f"  boundary {_node_label(boundary.node)} reason={boundary.reason.name} "
            f"consumer={consumer} details={{ {details} }}"
        )
    for index, kernel in enumerate(schedule.kernels):
        rendered = render_kernel(kernel).splitlines()
        lines.append(f"  kernel{index}:")
        lines.extend(f"    {line}" for line in rendered)
    return "\n".join(lines)


def validate_schedule(schedule: Schedule) -> None:
    schedule.validate()


__all__ = [
    "KernelLimits",
    "Materialization",
    "MaterializationReason",
    "Schedule",
    "SymbolicBuffer",
    "render_schedule",
    "validate_schedule",
]
