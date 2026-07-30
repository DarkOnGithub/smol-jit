"""Inspect execution plans for the shared graph-case catalog.

Run ``python example/execution/execution_example.py`` for the default cases,
or pass one or more ``--case`` options from :mod:`example.kernels`.  This is a
plan-inspection example: it exercises scheduling, memory planning, and
execution-plan construction without compiling or launching a runtime.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from backends.backend import Backend  # noqa: E402
from example.kernels import CASES  # noqa: E402
from execution import (  # noqa: E402
    ArenaBufferRef,
    BufferCopy,
    CompiledProgram,
    CompiledProgramManifest,
    ConstantRef,
    ExecutionPlan,
    InputRef,
    KernelCall,
    Synchronize,
    build_execution_plan,
)
from schedule import MemoryPlan, Schedule, create_schedule, plan_memory  # noqa: E402


DEFAULT_CASES = tuple(name for name, _ in CASES)


@dataclass(frozen=True, slots=True)
class InspectionPlaceholder:
    """Opaque, non-executable resource attached to an inspection manifest."""

    kernel_index: int


class InspectionBackend(Backend):
    """Minimal device-validating backend for placeholder resources."""

    def __init__(self) -> None:
        super().__init__("execution-plan-inspection", "cpu")

    def validate_resource(self, resource: object, device: str) -> None:
        if not isinstance(resource, InspectionPlaceholder):
            raise TypeError("resource must be an inspection placeholder")
        if device != self.device:
            raise ValueError("inspection resource device does not match backend")


def _buffer_id(schedule: Schedule, node: object, role: str) -> int:
    matches = [
        index for index, buffer in enumerate(schedule.buffers) if buffer.node is node
    ]
    if len(matches) != 1:
        raise ValueError(f"{role} node must occur exactly once in schedule buffers")
    return matches[0]


def _placeholder_programs(schedule: Schedule) -> tuple[CompiledProgram, ...]:
    """Create manifest-shaped placeholders without lowering or compiling IR."""
    programs: list[CompiledProgram] = []
    for index, kernel in enumerate(schedule.kernels):
        input_ids = tuple(
            _buffer_id(schedule, node, "kernel input") for node in kernel.inputs
        )
        output_ids = tuple(
            _buffer_id(schedule, node, "kernel output") for node in kernel.outputs
        )
        programs.append(
            CompiledProgram(
                CompiledProgramManifest(index, input_ids, output_ids),
                InspectionPlaceholder(index),
            )
        )
    return tuple(programs)


def _ref_text(ref: object) -> str:
    if type(ref) is InputRef:
        return f"input[{ref.input_index}]=>b{ref.logical_buffer_id}"
    if type(ref) is ConstantRef:
        return f"constant[{ref.constant_index}]=>b{ref.logical_buffer_id}"
    if type(ref) is ArenaBufferRef:
        return f"arena[b{ref.logical_buffer_id}+{ref.offset}]"
    return f"<{type(ref).__name__}>"


def _step_text(step: object, device: str) -> str:
    if type(step) is KernelCall:
        args = ", ".join(_ref_text(ref) for ref in step.args)
        return f"type=KernelCall program=p{step.program_id} args=[{args}]"
    if type(step) is BufferCopy:
        return (
            "type=BufferCopy "
            f"source={_ref_text(step.source)}+{step.source_offset} "
            f"destination={_ref_text(step.destination)}+{step.destination_offset} "
            f"nbytes={step.nbytes}"
        )
    if type(step) is Synchronize:
        return f"type=Synchronize device={device}"
    return f"type={type(step).__name__}"


def _buffer_text(schedule: Schedule, memory_plan: MemoryPlan, buffer_id: int) -> str:
    buffer = schedule.buffers[buffer_id]
    spec = buffer.node.spec
    if buffer_id in memory_plan.external_input_buffer_ids:
        location = "external-input"
    elif buffer_id in memory_plan.external_constant_buffer_ids:
        location = "external-constant"
    else:
        placement = next(
            item for item in memory_plan.placements if item.buffer_id == buffer_id
        )
        location = f"arena+{placement.offset} ({placement.size_bytes} B)"
    owner = "external" if buffer.owner is None else f"kernel {buffer.owner}"
    name = buffer.node.name or buffer.node.op.name.lower()
    return (
        f"b{buffer_id}: {name} op={buffer.node.op.name} owner={owner} "
        f"shape={spec.shape} dtype={spec.dtype.name} location={location}"
    )


def _print_case(
    name: str,
    schedule: Schedule,
    memory_plan: MemoryPlan,
    programs: tuple[CompiledProgram, ...],
    plan: ExecutionPlan,
) -> None:
    print(f"=== Case: {name} ===")
    print(
        "summary: "
        f"device={memory_plan.device} kernels={memory_plan.kernel_count} "
        f"buffers={memory_plan.buffer_count} programs={len(programs)} "
        f"steps={len(plan.steps)} arena_bytes={memory_plan.arena.size_bytes} "
        f"logical_bytes={memory_plan.logical_bytes} "
        f"peak_live_bytes={memory_plan.peak_live_bytes}"
    )
    print("buffers:")
    for buffer_id in range(len(schedule.buffers)):
        print(f"  {_buffer_text(schedule, memory_plan, buffer_id)}")
    print("programs:")
    for bundle in programs:
        print(
            f"  p{bundle.manifest.program_id}: inspection placeholder manifest; "
            "resource=InspectionPlaceholder; "
            f"inputs={bundle.manifest.input_buffer_ids} "
            f"outputs={bundle.manifest.output_buffer_ids}"
        )
    print("canonical ExecutionPlan:")
    print(plan.render())
    print("explicit steps:")
    for index, step in enumerate(plan.steps):
        print(f"  {index}: {_step_text(step, memory_plan.device)}")


def _inspect_case(name: str, builder: Callable[[], object]) -> None:
    outputs = builder()
    schedule = create_schedule(outputs, use_cache=False)
    memory_plan = plan_memory(schedule)
    backend = InspectionBackend()
    programs = _placeholder_programs(schedule)
    plan = build_execution_plan(schedule, memory_plan, programs, backend=backend)
    _print_case(name, schedule, memory_plan, programs, plan)


def main() -> None:
    """Build and print deterministic execution-plan diagnostics."""
    cases = dict(CASES)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        action="append",
        choices=tuple(cases),
        help=(
            "case to inspect; repeat for multiple cases "
            f"(default: {', '.join(DEFAULT_CASES)})"
        ),
    )
    args = parser.parse_args()
    selected = tuple(args.case) if args.case else DEFAULT_CASES
    for index, name in enumerate(selected):
        if index:
            print()
        _inspect_case(name, cases[name])


if __name__ == "__main__":
    main()
