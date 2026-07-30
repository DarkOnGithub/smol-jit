"""Small helpers shared by the structural fusion examples."""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import Tensor, TensorNode  # noqa: E402
from graph.traversal import topological_order_outputs  # noqa: E402
from schedule import KernelLimits, Schedule, create_schedule  # noqa: E402
from schedule.fusion import Expr, ExprOp  # noqa: E402

try:  # Optional comparison aid; the examples remain useful without it.
    from tinygrad import Tensor as TinyTensor  # type: ignore[import-not-found,attr-defined]
except ImportError:  # pragma: no cover - environment dependent
    TinyTensor = None


def tinygrad_available() -> bool:
    return TinyTensor is not None


def tinygrad_tensor() -> Any:
    """Return the optional tinygrad Tensor class as an untyped comparison aid."""
    return TinyTensor


def output_nodes(
    outputs: Tensor | TensorNode | Sequence[Tensor | TensorNode],
) -> tuple[TensorNode, ...]:
    """Normalize public Tensor/TensorNode outputs for graph inspection."""
    items: Iterable[Tensor | TensorNode]
    if isinstance(outputs, (Tensor, TensorNode)):
        items = (outputs,)
    else:
        items = outputs
    result = tuple(
        value.node if isinstance(value, Tensor) else value for value in items
    )
    if not result:
        raise ValueError("at least one output is required")
    return result


def _expression_stats(schedule: Schedule) -> tuple[int, int]:
    seen: set[int] = set()
    ranges = 0
    reductions = 0

    def visit(expr: Expr) -> None:
        nonlocal ranges, reductions
        if id(expr) in seen:
            return
        seen.add(id(expr))
        if expr.op is ExprOp.REDUCE or expr.op is ExprOp.ARG_REDUCE:
            reductions += 1
            metadata = expr.arg
            ranges += len(getattr(metadata, "ranges", ()))
        for child in expr.inputs:
            visit(child)

    for kernel in schedule.kernels:
        ranges += len(kernel.loop_ranges)
        for value in kernel.values:
            visit(value)
        for store in kernel.stores:
            visit(store.value)
            for index in store.indices:
                visit(index)
    return ranges, reductions


def graph_node_count(
    outputs: Tensor | TensorNode | Sequence[Tensor | TensorNode],
) -> int:
    return len(topological_order_outputs(output_nodes(outputs)))


def schedule_summary(
    outputs: Tensor | TensorNode | Sequence[Tensor | TensorNode], *, limits: Any = None
) -> dict[str, Any]:
    """Build a schedule and return structural counts, never executing it."""
    nodes = output_nodes(outputs)
    schedule = create_schedule(outputs, limits=limits)
    schedule.validate()
    ranges, reductions = _expression_stats(schedule)
    reasons = Counter(boundary.reason.name for boundary in schedule.boundaries)
    inputs = {id(node) for kernel in schedule.kernels for node in kernel.inputs}
    produced = sum(len(kernel.outputs) for kernel in schedule.kernels)
    return {
        "schedule": schedule,
        "graph_nodes": graph_node_count(nodes),
        "kernels": len(schedule.kernels),
        "boundaries": len(schedule.boundaries),
        "boundary_reasons": ",".join(
            f"{reason}:{count}" for reason, count in sorted(reasons.items())
        )
        or "-",
        "inputs": len(inputs),
        "outputs": produced,
        "ranges": ranges,
        "reductions": reductions,
    }


def limits_from_cli(max_inputs: int | None, max_complexity: int | None) -> KernelLimits:
    """Translate example CLI limits: ``0`` (or ``None``) means unlimited."""
    values = {"max_inputs": max_inputs, "max_complexity": max_complexity}
    normalized: dict[str, int | None] = {}
    for name, value in values.items():
        if value is None or value == 0:
            normalized[name] = None
        elif value < 0:
            raise ValueError(f"{name} must be non-negative; use 0 to disable it")
        else:
            normalized[name] = value
    return KernelLimits(**normalized)


def tinygrad_metrics(outputs: object | tuple[object, ...]) -> dict[str, int | str]:
    """Return tinygrad kernel/UOp/no-fusion counts without realizing tensors."""
    if TinyTensor is None:
        return {"kernels": "n/a", "uops": "n/a", "no_fusion": "n/a"}
    values: tuple[Any, ...] = outputs if isinstance(outputs, tuple) else (outputs,)
    try:
        seen: set[object] = set()
        uops: list[Any] = []
        for value in values:
            for uop in value.uop.toposort():
                if uop not in seen:
                    seen.add(uop)
                    uops.append(uop)
        first, *rest = values
        schedule = first.schedule_linear(*rest)
        metadata = {
            "BUFFER",
            "CONST",
            "COPY",
            "DEVICE",
            "STACK",
            "UNIQUE",
            "DEFINE_GLOBAL",
            "DEFINE_LOCAL",
            "SINK",
            "END",
        }
        no_fusion = sum(getattr(uop.op, "name", "") not in metadata for uop in uops)
        return {"kernels": len(schedule.src), "uops": len(uops), "no_fusion": no_fusion}
    except Exception as error:  # pragma: no cover - tinygrad-version dependent
        name = type(error).__name__
        return {"kernels": name, "uops": name, "no_fusion": name}
