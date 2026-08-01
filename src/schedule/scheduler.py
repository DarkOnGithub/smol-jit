"""Public graph-to-schedule orchestration seam."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from backends.backend import BackendCapabilities
from graph.canonicalize import canonicalize_graph_outputs, graph_cache_key_outputs
from graph.ops import GraphOp
from graph.traversal import topological_order_outputs
from observability import progress, stage

from .fusion.lower import LoweringResult, lower_rangeified
from .fusion.rangeify import KernelGroup, RangeifyResult, rangeify
from .fusion.ir import RangeKernel
from .ir import (
    KernelLimits,
    Materialization,
    MaterializationReason,
    Schedule,
    SymbolicBuffer,
    is_external_source_node,
)


_CACHE: dict[tuple[object, ...], Schedule] = {}
_CACHE_HITS = 0


def _node(value: object) -> object:
    node = getattr(value, "node", None)
    return node if node is not None else value


def _normalize_outputs(outputs: object) -> tuple[Any, ...]:
    if hasattr(outputs, "op") or hasattr(outputs, "node"):
        values = (_node(outputs),)
    else:
        try:
            values = tuple(_node(value) for value in outputs)  # type: ignore[union-attr]
        except TypeError as error:
            raise TypeError(
                "outputs must be a Tensor, TensorNode, or non-empty iterable"
            ) from error
    if not values:
        raise ValueError("create_schedule requires at least one output")
    if any(not hasattr(value, "op") for value in values):
        raise TypeError("outputs must contain Tensor or TensorNode values")
    return values


def _same_node(left: object, right: object) -> bool:
    return left is right


def _contains_node(nodes: Iterable[object], target: object) -> bool:
    return any(_same_node(node, target) for node in nodes)


def _add_forced(
    forced: list[Materialization],
    node: Any,
    reason: MaterializationReason,
    details: dict[str, object],
    requested: tuple[Any, ...],
) -> None:
    if (
        is_external_source_node(node)
        or node.op is GraphOp.ARANGE
        or node.op is GraphOp.CONST
    ):
        return
    if _contains_node(requested, node):
        raise ValueError(
            f"backend capability cannot represent requested {node.op.name} output in isolation"
        )
    if any(item.node is node for item in forced):
        return
    forced.append(Materialization(node, reason, details=details))


def _capability_forced(
    nodes: tuple[Any, ...],
    capabilities: BackendCapabilities,
    requested: tuple[Any, ...],
) -> list[Materialization]:
    forced: list[Materialization] = []
    fusion = capabilities.fusion
    if not fusion.dynamic_indexing:
        for node in nodes:
            if node.op is GraphOp.GATHER:
                _add_forced(
                    forced,
                    node,
                    MaterializationReason.BACKEND_CAPABILITY,
                    {"feature": "dynamic_indexing"},
                    requested,
                )
    if not fusion.predicated_loads:
        for node in nodes:
            if node.op in {GraphOp.CONCAT, GraphOp.WHERE}:
                _add_forced(
                    forced,
                    node,
                    MaterializationReason.BACKEND_CAPABILITY,
                    {"feature": "predicated_loads"},
                    requested,
                )
    if not fusion.compound_reductions:
        reductions = tuple(
            node
            for node in nodes
            if node.op in {GraphOp.SUM, GraphOp.MAX, GraphOp.ARGMAX}
        )
        if len(reductions) > 1:
            for node in reductions:
                if _contains_node(requested, node):
                    continue
                _add_forced(
                    forced,
                    node,
                    MaterializationReason.BACKEND_CAPABILITY,
                    {"feature": "compound_reductions"},
                    requested,
                )
    return forced


def _expr_complexity(root: Any, seen: set[int] | None = None) -> int:
    """Count unique expression DAG nodes in a prospective kernel."""
    seen = set() if seen is None else seen

    def visit(value: Any) -> None:
        if not hasattr(value, "inputs"):
            return
        identifier = id(value)
        if identifier in seen:
            return
        seen.add(identifier)
        for child in value.inputs:
            visit(child)

    visit(root)
    return len(seen)


def _kernel_complexity(kernel: RangeKernel) -> int:
    """Count unique expression DAG nodes across all kernel roots."""
    roots = list(kernel.values)
    roots.extend(store.value for store in kernel.stores)
    roots.extend(index for store in kernel.stores for index in store.indices)
    seen: set[int] = set()
    for root in roots:
        _expr_complexity(root, seen)
    return len(seen)


def _limit_candidate(
    group: KernelGroup,
    forced: tuple[Materialization, ...],
    requested: tuple[Any, ...],
) -> Any | None:
    candidates = topological_order_outputs(group.outputs)
    for node in candidates:
        if (
            is_external_source_node(node)
            or node.op is GraphOp.ARANGE
            or node.op is GraphOp.CONST
        ):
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
        complexity = _kernel_complexity(kernel)
        if limits.max_complexity is not None and complexity > limits.max_complexity:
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

    def add_buffer(buffer: SymbolicBuffer) -> None:
        if not any(item.node is buffer.node for item in buffers):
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
    capabilities: BackendCapabilities | None = None,
    limits: KernelLimits | None = None,
    use_cache: bool = True,
) -> Schedule:
    """Canonicalize, rangeify, lower, validate, and return a Schedule."""
    capabilities = BackendCapabilities() if capabilities is None else capabilities
    limits = KernelLimits() if limits is None else limits
    if not isinstance(capabilities, BackendCapabilities):
        raise TypeError("capabilities must be BackendCapabilities or None")
    if not isinstance(limits, KernelLimits):
        raise TypeError("limits must be KernelLimits or None")
    requested = _normalize_outputs(outputs)
    with stage("scheduler.canonicalization"):
        canonical_raw = tuple(canonicalize_graph_outputs(requested))
    canonical = tuple(
        node
        for index, node in enumerate(canonical_raw)
        if not any(node is previous for previous in canonical_raw[:index])
    )
    graph_nodes = topological_order_outputs(canonical)
    graph_key = graph_cache_key_outputs(requested)
    cache_key = (
        graph_key,
        tuple(id(node) for node in requested),
        tuple(id(node) for node in canonical if node.op is GraphOp.INPUT),
        capabilities,
        limits,
    )
    global _CACHE_HITS
    if use_cache and cache_key in _CACHE:
        _CACHE_HITS += 1
        return _CACHE[cache_key]

    forced = _capability_forced(graph_nodes, capabilities, canonical)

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
            progress("scheduler.schedule_build", len(schedule.kernels), len(schedule.kernels))
        if use_cache:
            _CACHE[cache_key] = schedule
        return schedule


def clear_schedule_cache() -> None:
    """Clear the process-local cache (primarily useful for tests)."""
    global _CACHE_HITS
    _CACHE.clear()
    _CACHE_HITS = 0


def schedule_cache_info() -> dict[str, int]:
    return {"size": len(_CACHE), "hits": _CACHE_HITS}


__all__ = ["create_schedule"]
