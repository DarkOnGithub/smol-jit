"""Backward range-demand analysis for the fusion engine.

The pass keeps one small representation of a demand and repeatedly propagates
it through graph operations.  A value is retained only when two different
kernel groups ask for incompatible domains; retained values restart from a
fresh contiguous demand.  There are no candidate plans or profitability
scores in this module.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import cast

from core.tensor.tensor import TensorNode
from graph.canonicalize import canonicalize_graph_outputs
from graph.ops import ELEMENTWISE_OPS, MOVEMENT_OPS, GraphOp
from graph.traversal import compute_users_outputs, topological_order_outputs

from ..ir import (
    Materialization,
    MaterializationReason,
    is_external_source_node,
    is_source_node,
)
from .indexing import (
    broadcast_coordinates,
    concat_coordinates,
    contiguous_coordinates,
    gather_coordinates,
    permute_coordinates,
    reduction_source_coordinates,
    reshape_coordinates,
    slice_coordinates,
)
from .ir import (
    BoundsCheck,
    Expr,
    ExprFactory,
    Range,
    _predicate_and,
    _predicate_not,
)


@dataclass(frozen=True, slots=True)
class Demand:
    """One logical access domain requested from a graph value."""

    node: TensorNode
    coordinates: tuple[Expr, ...]
    predicate: Expr | None
    loop_scope: tuple[Range, ...]
    reduction_scope: tuple[Range, ...]
    requesting_output: TensorNode
    bounds_checks: tuple[BoundsCheck, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "coordinates", tuple(self.coordinates))
        object.__setattr__(self, "loop_scope", tuple(self.loop_scope))
        object.__setattr__(self, "reduction_scope", tuple(self.reduction_scope))
        object.__setattr__(self, "bounds_checks", tuple(self.bounds_checks))


@dataclass(frozen=True, slots=True)
class KernelGroup:
    """Outputs lowered together under one fresh contiguous range domain."""

    outputs: tuple[TensorNode, ...]
    demands: tuple[Demand, ...]
    loop_ranges: tuple[Range, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "demands", tuple(self.demands))
        object.__setattr__(self, "loop_ranges", tuple(self.loop_ranges))
        if not self.outputs:
            raise ValueError("kernel group must have at least one output")


@dataclass(frozen=True, slots=True)
class RangeifyResult:
    """Canonical outputs, propagated evidence, retained boundaries, and groups."""

    outputs: tuple[TensorNode, ...]
    demands: tuple[Demand, ...]
    materializations: tuple[Materialization, ...]
    kernel_groups: tuple[KernelGroup, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "demands", tuple(self.demands))
        object.__setattr__(self, "materializations", tuple(self.materializations))
        object.__setattr__(self, "kernel_groups", tuple(self.kernel_groups))


@dataclass
class _GroupState:
    outputs: tuple[TensorNode, ...]
    seed: Demand
    demands: list[Demand]


@dataclass
class _RangeAllocator:
    next_id: int

    def take(self, count: int) -> int:
        start = self.next_id
        self.next_id += count
        return start


# Phase 2A deliberately keeps this allowlist separate from the broader graph
# operation classifications.  In particular, GATHER is indexing rather than
# movement, and reductions, WHERE, and generic elementwise operations must
# continue to cross incompatible fanout as materialized boundaries.  The
# existing narrow elementwise-to-reduction exception remains below.
_RECOMPUTABLE_MOVEMENT_OPS = frozenset(
    {
        GraphOp.RESHAPE,
        GraphOp.PERMUTE,
        GraphOp.EXPAND,
        GraphOp.SLICE,
        GraphOp.CONCAT,
    }
)
if _RECOMPUTABLE_MOVEMENT_OPS != MOVEMENT_OPS:
    raise RuntimeError(
        "movement recomputation allowlist must cover only pure movement ops"
    )


@dataclass(frozen=True, slots=True)
class _BoundaryReachability:
    """Identity-based strict reachability masks for the canonical graph."""

    bit_by_id: dict[int, int]
    ancestors: dict[int, int]
    descendants: dict[int, int]


def _boundary_reachability(
    canonical: tuple[TensorNode, ...],
) -> _BoundaryReachability:
    """Build strict ancestor and descendant masks in stable graph order."""
    order = topological_order_outputs(canonical)
    bit_by_id = {id(node): 1 << index for index, node in enumerate(order)}
    ancestors: dict[int, int] = {}
    for node in order:
        mask = 0
        for child in node.inputs:
            mask |= bit_by_id[id(child)] | ancestors[id(child)]
        ancestors[id(node)] = mask

    users_by_id = {
        id(node): tuple(users) for node, users in compute_users_outputs(canonical).items()
    }
    descendants: dict[int, int] = {}
    for node in reversed(order):
        mask = 0
        for user in users_by_id.get(id(node), ()):
            mask |= bit_by_id[id(user)] | descendants[id(user)]
        descendants[id(node)] = mask
    return _BoundaryReachability(bit_by_id, ancestors, descendants)


def _refine_requested_groups(
    canonical: tuple[TensorNode, ...],
    requested_groups: tuple[tuple[TensorNode, ...], ...],
    retained: tuple[TensorNode, ...],
) -> tuple[tuple[TensorNode, ...], ...]:
    """Split only shape groups with an outside retained boundary between outputs."""
    reachability = _boundary_reachability(canonical)
    retained_mask = 0
    for node in retained:
        retained_mask |= reachability.bit_by_id.get(id(node), 0)

    refined: list[tuple[TensorNode, ...]] = []
    for group in requested_groups:
        if len(group) < 2:
            refined.append(group)
            continue

        # Requested outputs in this group are retained members.  Excluding this
        # mask is what keeps ancestor-shaped output bundles such as [out, k, v]
        # convex without applying a blanket ancestor exclusion.
        group_retained_mask = 0
        for output in group:
            group_retained_mask |= reachability.bit_by_id.get(id(output), 0)

        def conflicts(
            left: TensorNode,
            right: TensorNode,
            *,
            group_mask: int = group_retained_mask,
        ) -> bool:
            between = (
                reachability.descendants[id(left)] & reachability.ancestors[id(right)]
            ) | (
                reachability.descendants[id(right)] & reachability.ancestors[id(left)]
            )
            return bool(between & retained_mask & ~group_mask)

        # First-fit coloring is stable in the original output order and keeps
        # every pair of compatible outputs in the same refined group.
        colors: list[list[TensorNode]] = []
        for output in group:
            for color in colors:
                if all(not conflicts(output, other) for other in color):
                    color.append(output)
                    break
            else:
                colors.append([output])
        refined.extend(tuple(color) for color in colors)
    return tuple(refined)


def _unique_identity(values: tuple[TensorNode, ...]) -> tuple[TensorNode, ...]:
    result: list[TensorNode] = []
    for value in values:
        if not any(value is previous for previous in result):
            result.append(value)
    return tuple(result)


def _group_requested_outputs(
    outputs: tuple[TensorNode, ...],
) -> tuple[tuple[TensorNode, ...], ...]:
    groups: list[list[TensorNode]] = []
    for output in outputs:
        if is_external_source_node(output):
            continue
        for group in groups:
            # Concrete shapes are the loop-domain contract for this first
            # implementation.  Extent-one axes are represented by constants.
            if group[0].shape == output.shape:
                group.append(output)
                break
        else:
            groups.append([output])
    return tuple(tuple(group) for group in groups)


def _placeholder(
    factory: ExprFactory,
    node: TensorNode,
    coordinates: tuple[Expr, ...],
    predicate: Expr | None,
    bounds: tuple[BoundsCheck, ...],
) -> Expr:
    """Represent a dynamic scalar during analysis without evaluating it."""
    return factory.load(
        node,
        coordinates,
        dtype=node.dtype,
        predicate=predicate,
        bounds_checks=bounds,
    )


def _propagate(
    demand: Demand, allocator: _RangeAllocator, factory: ExprFactory
) -> tuple[Demand, ...]:
    """Apply one operation-specific backward coordinate rule."""
    node = demand.node
    coordinates = demand.coordinates
    predicate = demand.predicate
    bounds = demand.bounds_checks
    scope = demand.reduction_scope

    if is_source_node(node):
        return ()

    if node.op is GraphOp.WHERE:
        condition_coords = broadcast_coordinates(
            coordinates, node.inputs[0].shape, node.shape, factory
        )
        condition = _placeholder(
            factory, node.inputs[0], condition_coords, predicate, bounds
        )
        return (
            Demand(
                node.inputs[0],
                condition_coords,
                predicate,
                demand.loop_scope,
                scope,
                demand.requesting_output,
                bounds,
            ),
            Demand(
                node.inputs[1],
                broadcast_coordinates(
                    coordinates, node.inputs[1].shape, node.shape, factory
                ),
                _predicate_and(factory, predicate, condition),
                demand.loop_scope,
                scope,
                demand.requesting_output,
                bounds,
            ),
            Demand(
                node.inputs[2],
                broadcast_coordinates(
                    coordinates, node.inputs[2].shape, node.shape, factory
                ),
                _predicate_and(factory, predicate, _predicate_not(factory, condition)),
                demand.loop_scope,
                scope,
                demand.requesting_output,
                bounds,
            ),
        )

    # WHERE was handled above because its predicate controls lazy branches.
    if node.op in ELEMENTWISE_OPS and node.op is not GraphOp.WHERE:
        return tuple(
            Demand(
                child,
                broadcast_coordinates(coordinates, child.shape, node.shape, factory),
                predicate,
                demand.loop_scope,
                scope,
                demand.requesting_output,
                bounds,
            )
            for child in node.inputs
        )

    if node.op is GraphOp.RESHAPE:
        child = node.inputs[0]
        return (
            Demand(
                child,
                reshape_coordinates(coordinates, child.shape, node.shape, factory),
                predicate,
                demand.loop_scope,
                scope,
                demand.requesting_output,
                bounds,
            ),
        )
    if node.op is GraphOp.PERMUTE:
        child = node.inputs[0]
        mapped = permute_coordinates(
            coordinates, tuple(node.attrs["dims"]), child.shape
        )
        return (
            Demand(
                child,
                mapped,
                predicate,
                demand.loop_scope,
                scope,
                demand.requesting_output,
                bounds,
            ),
        )
    if node.op is GraphOp.EXPAND:
        child = node.inputs[0]
        mapped = broadcast_coordinates(coordinates, child.shape, node.shape, factory)
        return (
            Demand(
                child,
                mapped,
                predicate,
                demand.loop_scope,
                scope,
                demand.requesting_output,
                bounds,
            ),
        )
    if node.op is GraphOp.SLICE:
        child = node.inputs[0]
        mapped = slice_coordinates(
            coordinates, child.shape, tuple(node.attrs["slices"]), factory
        )
        return (
            Demand(
                child,
                mapped,
                predicate,
                demand.loop_scope,
                scope,
                demand.requesting_output,
                bounds,
            ),
        )
    if node.op is GraphOp.CONCAT:
        mapping = concat_coordinates(
            coordinates,
            tuple(child.shape for child in node.inputs),
            int(node.attrs["axis"]),
            factory,
        )
        return tuple(
            Demand(
                node.inputs[branch.input_index],
                branch.coordinates,
                _predicate_and(factory, predicate, branch.predicate),
                demand.loop_scope,
                scope,
                demand.requesting_output,
                bounds,
            )
            for branch in mapping.branches
        )
    if node.op is GraphOp.GATHER:
        data, index = node.inputs
        mapping = gather_coordinates(
            coordinates,
            data.shape,
            index.shape,
            int(node.attrs["axis"]),
            factory.constant(0, dtype=index.dtype),
            factory,
        )
        index_demand = Demand(
            index,
            mapping.index_coordinates,
            predicate,
            demand.loop_scope,
            scope,
            demand.requesting_output,
            bounds,
        )
        # The placeholder is replaced only structurally; the real lowerer
        # constructs the dynamic index expression in the consumer kernel.
        value = _placeholder(
            factory, index, mapping.index_coordinates, predicate, bounds
        )
        mapping = gather_coordinates(
            coordinates,
            data.shape,
            index.shape,
            int(node.attrs["axis"]),
            value,
            factory,
        )
        data_demand = Demand(
            data,
            mapping.data_coordinates,
            predicate,
            demand.loop_scope,
            scope,
            demand.requesting_output,
            bounds + mapping.bounds_checks,
        )
        return index_demand, data_demand
    if node.op in {GraphOp.SUM, GraphOp.MAX, GraphOp.ARGMAX}:
        child = node.inputs[0]
        axes = tuple(node.attrs["axis"])
        mapping = reduction_source_coordinates(
            coordinates,
            child.shape,
            axes,
            bool(node.attrs["keepdims"]),
            factory,
            range_start=allocator.take(len(axes)),
        )
        return (
            Demand(
                child,
                mapping.source_coordinates,
                predicate,
                demand.loop_scope,
                scope + mapping.ranges,
                demand.requesting_output,
                bounds,
            ),
        )
    raise ValueError(f"no demand propagation rule for {node.op.name}")


def _fresh_seed(node: TensorNode, requesting_output: TensorNode) -> Demand:
    coordinate_map = contiguous_coordinates(node.shape)
    return Demand(
        node,
        coordinate_map.coordinates,
        None,
        coordinate_map.ranges,
        (),
        requesting_output,
    )


def _propagate_fixpoint(
    canonical: tuple[TensorNode, ...],
    requested_groups: tuple[tuple[TensorNode, ...], ...],
    retained: tuple[TensorNode, ...],
) -> tuple[tuple[_GroupState, ...], tuple[TensorNode, ...]]:
    """Propagate from all group roots and return newly required boundaries."""
    groups: list[_GroupState] = []
    for outputs in requested_groups:
        seed = _fresh_seed(outputs[0], outputs[0])
        roots = tuple(
            Demand(output, seed.coordinates, None, seed.loop_scope, (), output)
            for output in outputs
        )
        groups.append(_GroupState(outputs, roots[0], list(roots)))
    requested_nodes = [node for outputs in requested_groups for node in outputs]
    for node in retained:
        if any(node is output for output in requested_nodes):
            continue
        seed = _fresh_seed(node, node)
        groups.append(_GroupState((node,), seed, [seed]))

    allocators = [
        _RangeAllocator(
            max((item.id for item in group.seed.loop_scope), default=-1) + 1
        )
        for group in groups
    ]
    factory = ExprFactory()
    queue: deque[tuple[int, Demand]] = deque(
        (group_index, demand)
        for group_index, group in enumerate(groups)
        for demand in group.demands
    )
    # Demands are representative reachability evidence, not exhaustive,
    # path-sensitive traces.  Propagation rules are structural for a node, so
    # retaining the first FIFO representative is sufficient for lowering.
    seen: list[set[int]] = [set() for _ in groups]
    for group_index, group in enumerate(groups):
        seen[group_index].update(id(demand.node) for demand in group.demands)

    canonical_by_id = {
        id(node): node for node in topological_order_outputs(canonical)
    }
    users_by_id = {
        id(node): tuple(users)
        for node, users in compute_users_outputs(canonical).items()
    }
    group_ids: dict[int, set[int]] = {}
    while queue:
        group_index, demand = queue.popleft()
        group_ids.setdefault(id(demand.node), set()).add(group_index)
        group = groups[group_index]
        # A boundary is traversed only by the group that owns its output.
        if any(demand.node is output for output in group.outputs):
            pass
        elif any(demand.node is node for node in retained):
            continue
        for child in _propagate(demand, allocators[group_index], factory):
            if id(child.node) not in seen[group_index]:
                seen[group_index].add(id(child.node))
                group.demands.append(child)
                queue.append((group_index, child))

    added: list[TensorNode] = []
    for node, ids in group_ids.items():
        if len(ids) < 2:
            continue
        actual = canonical_by_id[node]
        if (
            is_source_node(actual)
            or any(actual is item for item in retained)
            or any(actual is item for item in requested_nodes)
        ):
            continue
        direct_users = _unique_identity(users_by_id.get(node, ()))
        if (
            actual.op in _RECOMPUTABLE_MOVEMENT_OPS
            or (
                actual.op in ELEMENTWISE_OPS
                and actual.op is not GraphOp.WHERE
                and len(direct_users) == 1
                and direct_users[0].op
                in {GraphOp.SUM, GraphOp.MAX, GraphOp.ARGMAX}
            )
        ):
            continue
        added.append(actual)
    return tuple(groups), tuple(_unique_identity(tuple(added)))


def rangeify(
    outputs: TensorNode | tuple[TensorNode, ...] | list[TensorNode],
    *,
    forced_materializations: tuple[Materialization, ...] = (),
    _canonical: bool = False,
) -> RangeifyResult:
    """Canonicalize outputs and compute operation-specific demand evidence."""
    requested = (
        (cast(TensorNode, outputs),)
        if hasattr(outputs, "op")
        else tuple(cast(tuple[TensorNode, ...] | list[TensorNode], outputs))
    )
    if not requested:
        raise ValueError("rangeify requires at least one output")
    canonical = (
        requested
        if _canonical
        else _unique_identity(tuple(canonicalize_graph_outputs(requested)))
    )
    canonical = _unique_identity(canonical)
    requested_groups = _group_requested_outputs(canonical)
    # This order is part of the output/materialization contract.  Refined
    # subgroup order must never become a new source for this flattening.
    requested_nodes = tuple(node for group in requested_groups for node in group)
    base_retained: list[TensorNode] = list(requested_nodes)
    forced_by_id = {id(item.node): item for item in forced_materializations}
    for item in forced_materializations:
        if is_source_node(item.node) or any(
            item.node is node for node in base_retained
        ):
            continue
        if not any(item.node is node for node in base_retained):
            base_retained.append(item.node)

    refinement_count = 0
    while True:
        # Every refinement starts with clean propagation state.  In particular,
        # no demand evidence, expression factory, allocator, or retained node
        # discovered for the previous grouping is carried across the restart.
        retained = list(base_retained)
        while True:
            groups, added = _propagate_fixpoint(
                canonical, requested_groups, tuple(retained)
            )
            if not added:
                break
            for node in added:
                if not any(node is previous for previous in retained):
                    retained.append(node)

        refined_groups = _refine_requested_groups(
            canonical, requested_groups, tuple(retained)
        )
        if len(refined_groups) == len(requested_groups) and all(
            len(left) == len(right)
            and all(first is second for first, second in zip(left, right, strict=True))
            for left, right in zip(
                refined_groups, requested_groups, strict=True
            )
        ):
            break
        refinement_count += 1
        if len(refined_groups) <= len(requested_groups):
            raise AssertionError("requested group refinement must make progress")
        if len(refined_groups) > len(requested_nodes):
            raise AssertionError("requested group refinement exceeded output count")
        if refinement_count >= len(requested_nodes):
            raise AssertionError("requested group refinement did not terminate")
        requested_groups = refined_groups

    order = topological_order_outputs(canonical)
    users = compute_users_outputs(canonical)
    materializations: list[Materialization] = []
    for output in requested_nodes:
        materializations.append(
            Materialization(output, MaterializationReason.REQUESTED_OUTPUT)
        )
    for node in order:
        if not any(node is retained_node for retained_node in retained) or any(
            node is output for output in requested_nodes
        ):
            continue
        forced = forced_by_id.get(id(node))
        if forced is not None:
            materializations.append(forced)
            continue
        direct_users = _unique_identity(users.get(node, ()))
        reason = (
            MaterializationReason.INCOMPATIBLE_REDUCTION_SCOPE
            if node.op in {GraphOp.SUM, GraphOp.MAX, GraphOp.ARGMAX}
            else MaterializationReason.INCOMPATIBLE_FANOUT
        )
        materializations.append(
            Materialization(
                node, reason, consumer=direct_users[0] if direct_users else None
            )
        )

    position = {id(node): index for index, node in enumerate(order)}
    groups = sorted(
        groups,
        key=lambda group: max(position.get(id(node), -1) for node in group.outputs),
    )
    demands = tuple(demand for group in groups for demand in group.demands)
    return RangeifyResult(
        canonical,
        demands,
        tuple(materializations),
        tuple(
            KernelGroup(group.outputs, tuple(group.demands), group.seed.loop_scope)
            for group in groups
        ),
    )


__all__ = ["Demand", "KernelGroup", "RangeifyResult", "rangeify"]
