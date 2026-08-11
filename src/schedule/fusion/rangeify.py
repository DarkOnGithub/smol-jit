"""Identity-based fusion grouping and materialization analysis."""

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


@dataclass(frozen=True, slots=True)
class KernelGroup:
    """Outputs lowered together under one contiguous range domain."""

    outputs: tuple[TensorNode, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "outputs", tuple(self.outputs))
        if not self.outputs:
            raise ValueError("kernel group must have at least one output")


@dataclass(frozen=True, slots=True)
class RangeifyResult:
    """Canonical outputs, retained boundaries, and kernel groups."""

    outputs: tuple[TensorNode, ...]
    materializations: tuple[Materialization, ...]
    kernel_groups: tuple[KernelGroup, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "materializations", tuple(self.materializations))
        object.__setattr__(self, "kernel_groups", tuple(self.kernel_groups))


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
        id(node): tuple(users)
        for node, users in compute_users_outputs(canonical).items()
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
            ) | (reachability.descendants[id(right)] & reachability.ancestors[id(left)])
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
    seen: set[int] = set()
    for value in values:
        if id(value) not in seen:
            seen.add(id(value))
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


def _propagate_fixpoint(
    canonical: tuple[TensorNode, ...],
    requested_groups: tuple[tuple[TensorNode, ...], ...],
    retained: tuple[TensorNode, ...],
) -> tuple[tuple[KernelGroup, ...], tuple[TensorNode, ...]]:
    """Walk each group backward and return newly shared boundaries."""
    groups = [KernelGroup(outputs) for outputs in requested_groups]
    requested_nodes = [node for outputs in requested_groups for node in outputs]
    requested_ids = {id(node) for node in requested_nodes}
    retained_ids = {id(node) for node in retained}
    for node in retained:
        if id(node) in requested_ids:
            continue
        groups.append(KernelGroup((node,)))
    output_ids = [{id(node) for node in group.outputs} for group in groups]
    queue: deque[tuple[int, TensorNode]] = deque(
        (group_index, node)
        for group_index, group in enumerate(groups)
        for node in group.outputs
    )
    seen = [{id(node) for node in group.outputs} for group in groups]

    canonical_by_id = {id(node): node for node in topological_order_outputs(canonical)}
    users_by_id = {
        id(node): tuple(users)
        for node, users in compute_users_outputs(canonical).items()
    }
    group_ids: dict[int, set[int]] = {}
    while queue:
        group_index, node = queue.popleft()
        group_ids.setdefault(id(node), set()).add(group_index)
        # A boundary is traversed only by the group that owns its output.
        if (
            id(node) not in output_ids[group_index]
            and id(node) in retained_ids
        ):
            continue
        for child in node.inputs:
            if id(child) not in seen[group_index]:
                seen[group_index].add(id(child))
                queue.append((group_index, child))

    added: list[TensorNode] = []
    for node, ids in group_ids.items():
        if len(ids) < 2:
            continue
        actual = canonical_by_id[node]
        if (
            is_source_node(actual)
            or id(actual) in retained_ids
            or id(actual) in requested_ids
        ):
            continue
        direct_users = _unique_identity(users_by_id.get(node, ()))
        if actual.op in _RECOMPUTABLE_MOVEMENT_OPS or (
            actual.op in ELEMENTWISE_OPS
            and actual.op is not GraphOp.WHERE
            and len(direct_users) == 1
            and direct_users[0].op in {GraphOp.SUM, GraphOp.MAX, GraphOp.ARGMAX}
        ):
            continue
        added.append(actual)
    return tuple(groups), _unique_identity(tuple(added))


def rangeify(
    outputs: TensorNode | tuple[TensorNode, ...] | list[TensorNode],
    *,
    forced_materializations: tuple[Materialization, ...] = (),
    _canonical: bool = False,
) -> RangeifyResult:
    """Canonicalize outputs and identify shared materialization boundaries."""
    requested = (
        (cast(TensorNode, outputs),)
        if hasattr(outputs, "op")
        else tuple(cast(tuple[TensorNode, ...] | list[TensorNode], outputs))
    )
    if not requested:
        raise ValueError("rangeify requires at least one output")
    canonical = (
        requested if _canonical else tuple(canonicalize_graph_outputs(requested))
    )
    canonical = _unique_identity(canonical)
    requested_groups = _group_requested_outputs(canonical)
    # This order is part of the output/materialization contract.  Refined
    # subgroup order must never become a new source for this flattening.
    requested_nodes = tuple(node for group in requested_groups for node in group)
    base_retained: list[TensorNode] = list(requested_nodes)
    base_retained_ids = {id(node) for node in base_retained}
    forced_by_id = {id(item.node): item for item in forced_materializations}
    for item in forced_materializations:
        node_id = id(item.node)
        if is_source_node(item.node) or node_id in base_retained_ids:
            continue
        base_retained.append(item.node)
        base_retained_ids.add(node_id)

    refinement_count = 0
    while True:
        # Every refinement restarts reachability from the explicitly retained
        # boundaries; boundaries discovered for the prior grouping are local.
        retained = list(base_retained)
        while True:
            groups, added = _propagate_fixpoint(
                canonical, requested_groups, tuple(retained)
            )
            if not added:
                break
            retained.extend(added)

        refined_groups = _refine_requested_groups(
            canonical, requested_groups, tuple(retained)
        )
        if len(refined_groups) == len(requested_groups) and all(
            len(left) == len(right)
            and all(first is second for first, second in zip(left, right, strict=True))
            for left, right in zip(refined_groups, requested_groups, strict=True)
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
    retained_ids = {id(node) for node in retained}
    requested_ids = {id(node) for node in requested_nodes}
    materializations: list[Materialization] = []
    for output in requested_nodes:
        materializations.append(
            Materialization(output, MaterializationReason.REQUESTED_OUTPUT)
        )
    for node in order:
        if id(node) not in retained_ids or id(node) in requested_ids:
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
    return RangeifyResult(
        canonical,
        tuple(materializations),
        tuple(groups),
    )


__all__ = ["KernelGroup", "RangeifyResult", "rangeify"]
