"""Public graph-to-schedule orchestration seam."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from typing import Any, cast

from graph.canonicalize import canonicalize_graph_outputs
from graph.ops import GraphOp
from graph.traversal import compute_users_outputs, topological_order_outputs
from observability import progress, stage

from .fusion.ir import RangeKernel
from .fusion.lower import LoweringResult, lower_rangeified
from .fusion.rangeify import KernelGroup, RangeifyResult, rangeify
from .ir import (
    KernelLimits,
    Materialization,
    MaterializationReason,
    Schedule,
    SymbolicBuffer,
    is_external_source_node,
    is_source_node,
)


def _node(value: object) -> object:
    node = getattr(value, "node", None)
    return node if node is not None else value


def _normalize_outputs(outputs: object) -> tuple[Any, ...]:
    if hasattr(outputs, "op") or hasattr(outputs, "node"):
        values = (_node(outputs),)
    else:
        try:
            values = tuple(_node(value) for value in cast(Iterable[object], outputs))
        except TypeError as error:
            raise TypeError(
                "outputs must be a Tensor, TensorNode, or non-empty iterable"
            ) from error
    if not values:
        raise ValueError("create_schedule requires at least one output")
    if any(not hasattr(value, "op") for value in values):
        raise TypeError("outputs must contain Tensor or TensorNode values")
    return values


def _contains_node(nodes: Iterable[object], target: object) -> bool:
    return any(node is target for node in nodes)


def _unique_nodes(nodes: Iterable[Any]) -> tuple[Any, ...]:
    result: list[Any] = []
    seen: set[int] = set()
    for node in nodes:
        if id(node) not in seen:
            seen.add(id(node))
            result.append(node)
    return tuple(result)


def _add_forced(
    forced: list[Materialization],
    node: Any,
    reason: MaterializationReason,
    details: dict[str, object],
    requested: tuple[Any, ...],
) -> None:
    if is_source_node(node):
        return
    if _contains_node(requested, node):
        raise ValueError(f"cannot split requested {node.op.name} output")
    if any(item.node is node for item in forced):
        return
    forced.append(Materialization(node, reason, details=details))


_REDUCTION_OPS = frozenset({GraphOp.SUM, GraphOp.MAX, GraphOp.ARGMAX})
_UNPROVEN_SCOPE_OPS = frozenset(
    {
        GraphOp.PERMUTE,
        GraphOp.RESHAPE,
        GraphOp.EXPAND,
        GraphOp.SLICE,
        GraphOp.CONCAT,
        GraphOp.GATHER,
    }
)


def _first_reduction_domains(
    node: Any,
    users: dict[Any, tuple[Any, ...]],
) -> tuple[Any, ...]:
    """Return the first reduction domains reached.

    A reduction nested below another reduction is not automatically a fusion
    error.  Compound reductions such as softmax deliberately rely on that
    form, and the inner result is consumed by the next reduction in the same
    domain.  Stopping at the first reduction keeps those compound reductions
    intact while still exposing a reduction that is fed into a later reduction
    domain.
    """
    reductions: list[Any] = []
    queue = deque(users.get(node, ()))
    seen: set[int] = set()
    while queue:
        current = queue.popleft()
        identifier = id(current)
        if identifier in seen:
            continue
        seen.add(identifier)
        if current.op in _REDUCTION_OPS:
            reductions.append(current)
            continue
        queue.extend(users.get(current, ()))
    return tuple(reductions)


def _reduction_axes(node: Any) -> tuple[int, ...] | None:
    if node.op not in _REDUCTION_OPS or len(node.inputs) != 1:
        return None
    raw_axes = node.attrs.get("axis")
    if not isinstance(raw_axes, tuple) or not all(
        isinstance(axis, int) and not isinstance(axis, bool) for axis in raw_axes
    ):
        return None
    rank = len(node.inputs[0].shape)
    axes = tuple(axis + rank if axis < 0 else axis for axis in raw_axes)
    if any(axis < 0 or axis >= rank for axis in axes):
        return None
    return axes


def _reduction_shape_is_valid(node: Any, axes: tuple[int, ...]) -> bool:
    keepdims = node.attrs.get("keepdims")
    if not isinstance(keepdims, bool):
        return False
    input_shape = node.inputs[0].shape
    if keepdims:
        expected = tuple(
            1 if index in axes else size for index, size in enumerate(input_shape)
        )
    else:
        expected = tuple(
            size for index, size in enumerate(input_shape) if index not in axes
        )
    return expected == node.shape


def _scope_paths_are_proven(producer: Any, consumer: Any) -> bool:
    """Whether every producer-to-consumer path preserves coordinate meaning."""
    stack = [(consumer, False)]
    seen: set[tuple[int, bool]] = set()
    found_path = False
    while stack:
        current, unproven = stack.pop()
        state = (id(current), unproven)
        if state in seen:
            continue
        seen.add(state)
        if current is producer:
            found_path = True
            if unproven:
                return False
            continue
        unproven = unproven or current.op in _UNPROVEN_SCOPE_OPS
        stack.extend((child, unproven) for child in current.inputs)
    return found_path


def _reduction_scope_compatible(producer: Any, consumer: Any) -> bool:
    """Prove that ``producer`` does not vary over ``consumer``'s reduction.

    Reduction axes are mapped through the actual broadcast alignment between
    the producer and the consumer's reduction input.  Equal output shapes are
    insufficient: square chained matmuls have equal shapes but the producer's
    output dimension is consumed as the later matmul's reduction dimension.
    Missing axis or shape evidence is deliberately treated as incompatible.
    """
    if not _scope_paths_are_proven(producer, consumer):
        return False
    producer_axes = _reduction_axes(producer)
    consumer_axes = _reduction_axes(consumer)
    if (
        producer_axes is None
        or consumer_axes is None
        or not _reduction_shape_is_valid(producer, producer_axes)
        or not _reduction_shape_is_valid(consumer, consumer_axes)
    ):
        return False
    reduction_input = consumer.inputs[0]
    offset = len(reduction_input.shape) - len(producer.shape)
    if offset < 0:
        return False
    for producer_size, input_size in zip(
        producer.shape, reduction_input.shape[offset:], strict=True
    ):
        if producer_size not in (1, input_size):
            return False
    for axis in consumer_axes:
        producer_axis = axis - offset
        if producer_axis >= 0 and producer.shape[producer_axis] != 1:
            return False
    return True


def _reuse_forced(
    nodes: tuple[Any, ...], requested: tuple[Any, ...]
) -> list[Materialization]:
    """Retain reductions whose values cross an incompatible later domain.

    Lowering a reduction directly inside another reduction domain makes
    the producer run once per consumer-domain element.  That is useful for
    compatible compound reductions, but is pathological for chains such as
    ``reduction -> elementwise -> reduction`` when the domains are not
    compatible: the first reduction is recomputed for every output of the
    second one.  The existing rangeifier then owns the actual boundary and
    dependency construction.
    """
    users = compute_users_outputs(nodes)
    forced: list[Materialization] = []
    for node in nodes:
        if node.op not in _REDUCTION_OPS or _contains_node(requested, node):
            continue
        domains = _first_reduction_domains(node, users)
        if all(_reduction_scope_compatible(node, domain) for domain in domains):
            continue
        direct_users = users.get(node, ())
        forced.append(
            Materialization(
                node,
                MaterializationReason.INCOMPATIBLE_REDUCTION_SCOPE,
                consumer=direct_users[0] if len(direct_users) == 1 else None,
            )
        )
    return forced


def _kernel_complexity(kernel: RangeKernel) -> int:
    """Count unique expression DAG nodes across all kernel roots."""
    roots = list(kernel.values)
    roots.extend(store.value for store in kernel.stores)
    roots.extend(index for store in kernel.stores for index in store.indices)
    roots.extend(store.flat_offset for store in kernel.stores if store.flat_offset is not None)
    seen: set[int] = set()
    stack = roots
    while stack:
        value = stack.pop()
        if not hasattr(value, "inputs") or id(value) in seen:
            continue
        seen.add(id(value))
        stack.extend(value.inputs)
    return len(seen)


def _limit_candidate(
    group: KernelGroup,
    forced: tuple[Materialization, ...],
    requested: tuple[Any, ...],
) -> Any | None:
    candidates = topological_order_outputs(group.outputs)
    for node in candidates:
        if is_source_node(node):
            continue
        if _contains_node(group.outputs, node) or _contains_node(requested, node):
            continue
        if any(item.node is node for item in forced):
            continue
        return node
    return None


def _apply_limits(
    rangeified: RangeifyResult,
    lowered: LoweringResult,
    limits: KernelLimits,
    forced: list[Materialization],
    requested: tuple[Any, ...],
) -> bool:
    for index, kernel in enumerate(lowered.kernels):
        group = rangeified.kernel_groups[index]
        if limits.max_inputs is not None and len(kernel.inputs) > limits.max_inputs:
            candidate = _limit_candidate(group, tuple(forced), requested)
            if candidate is None:
                raise ValueError(
                    f"kernel input limit {limits.max_inputs} cannot be satisfied for kernel {index}"
                )
            _add_forced(
                forced,
                candidate,
                MaterializationReason.KERNEL_INPUT_LIMIT,
                {"limit": limits.max_inputs, "observed": len(kernel.inputs)},
                requested,
            )
            return True
        if limits.max_complexity is None:
            continue
        complexity = _kernel_complexity(kernel)
        if complexity > limits.max_complexity:
            candidate = _limit_candidate(group, tuple(forced), requested)
            if candidate is None:
                raise ValueError(
                    f"kernel complexity limit {limits.max_complexity} cannot be satisfied for kernel {index}"
                )
            _add_forced(
                forced,
                candidate,
                MaterializationReason.KERNEL_COMPLEXITY_LIMIT,
                {"limit": limits.max_complexity, "observed": complexity},
                requested,
            )
            return True
    return False


def _ordered_lowering(
    lowered: LoweringResult,
) -> tuple[tuple[Any, ...], tuple[tuple[Any, ...], ...]]:
    """Stable-topologically order kernels using their materialized loads."""
    kernels = lowered.kernels
    owners: dict[int, int] = {}
    for index, kernel in enumerate(kernels):
        for output in kernel.outputs:
            owners[id(output)] = index
    dependencies: list[set[int]] = []
    for index, loads in enumerate(lowered.materialized_loads):
        current: set[int] = set()
        for node in loads:
            owner = owners.get(id(node))
            if owner is None:
                raise ValueError("materialized load has no owning kernel")
            if owner == index:
                raise ValueError(f"kernel {index} loads its own materialized output")
            current.add(owner)
        dependencies.append(current)

    remaining = set(range(len(kernels)))
    ordered: list[int] = []
    while remaining:
        ready = sorted(
            index for index in remaining if dependencies[index].isdisjoint(remaining)
        )
        if not ready:
            raise ValueError("kernel dependency cycle detected during scheduling")
        ordered.extend(ready)
        remaining.difference_update(ready)

    reordered = tuple(kernels[index] for index in ordered)
    old_to_new = {old: new for new, old in enumerate(ordered)}
    reordered_dependencies = tuple(
        tuple(sorted(old_to_new[owner] for owner in dependencies[index]))
        for index in ordered
    )
    return reordered, reordered_dependencies


def _build_schedule(
    canonical: tuple[Any, ...], rangeified: RangeifyResult, lowered: LoweringResult
) -> Schedule:
    kernels, dependencies = _ordered_lowering(lowered)

    graph_order = topological_order_outputs(canonical)
    buffers: list[SymbolicBuffer] = []
    buffered_nodes: set[int] = set()

    def add_buffer(buffer: SymbolicBuffer) -> None:
        if id(buffer.node) not in buffered_nodes:
            buffered_nodes.add(id(buffer.node))
            buffers.append(buffer)

    for node in graph_order:
        if is_external_source_node(node):
            add_buffer(SymbolicBuffer(node, read_only=True))
    for kernel_index, kernel in enumerate(kernels):
        for output in kernel.outputs:
            add_buffer(SymbolicBuffer(output, owner=kernel_index))

    schedule = Schedule(
        kernels, dependencies, tuple(buffers), rangeified.materializations
    )
    schedule.validate()
    return schedule


def create_schedule(
    outputs: object,
    *,
    limits: KernelLimits | None = None,
) -> Schedule:
    """Canonicalize, rangeify, lower, validate, and return a Schedule."""
    limits = KernelLimits() if limits is None else limits
    if not isinstance(limits, KernelLimits):
        raise TypeError("limits must be KernelLimits or None")
    requested = _normalize_outputs(outputs)
    with stage("scheduler.canonicalization"):
        canonical = _unique_nodes(canonicalize_graph_outputs(requested))
    graph_nodes = topological_order_outputs(canonical)
    forced = _reuse_forced(graph_nodes, canonical)

    while True:
        with stage("scheduler.rangeification"):
            rangeified = rangeify(
                canonical,
                forced_materializations=tuple(forced),
                _canonical=True,
            )
        with stage("scheduler.lowering"):
            lowered = lower_rangeified(rangeified)
        if _apply_limits(rangeified, lowered, limits, forced, canonical):
            continue
        with stage("scheduler.schedule_build"):
            schedule = _build_schedule(canonical, rangeified, lowered)
            progress(
                "scheduler.schedule_build", len(schedule.kernels), len(schedule.kernels)
            )
        return schedule


__all__ = ["create_schedule"]
