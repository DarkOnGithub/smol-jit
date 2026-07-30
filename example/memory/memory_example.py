"""Print static memory plans for representative kernel examples.

Run ``python example/memory/memory_example.py`` for the default cases, or pass
one or more ``--case`` options to inspect entries from the shared
:mod:`example.kernels` catalog.  Each case prints its canonical memory plan
and a compact size summary.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from core import Tensor  # noqa: E402
from example.kernels import CASES  # noqa: E402
from schedule import (  # noqa: E402
    create_schedule,
    plan_memory,
    render_memory_plan,
    validate_memory_plan,
)


DEFAULT_CASES = tuple(name for name, _ in CASES)
KernelBuilder = Callable[[], Tensor | tuple[Tensor, ...]]


def _case_builders() -> dict[str, KernelBuilder]:
    return dict(CASES)


def _render_case(name: str, builder: KernelBuilder) -> str:
    outputs = builder()
    schedule = create_schedule(outputs, use_cache=False)
    schedule.validate()
    plan = plan_memory(schedule)
    validate_memory_plan(plan)

    arena = plan.arena.size_bytes
    logical = plan.logical_bytes
    packing = arena / logical if logical else 1.0
    summary = (
        f"summary: device={plan.device} arena={arena} B "
        f"logical={logical} B peak_live={plan.peak_live_bytes} B "
        f"arena/logical={packing:.2f}x"
    )
    return "\n".join(
        (
            f"=== Memory plan: {name} ===",
            f"schedule: kernels={len(schedule.kernels)} buffers={len(schedule.buffers)}",
            "--- Canonical MemoryPlan ---",
            render_memory_plan(plan),
            summary,
        )
    )


def main() -> None:
    """Parse case selections and print inspectable static memory plans."""
    cases = _case_builders()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        action="append",
        choices=tuple(cases),
        help=(
            "Case to plan; repeat this option for multiple cases "
            f"(default: {', '.join(DEFAULT_CASES)})."
        ),
    )
    args = parser.parse_args()
    selected = tuple(args.case) if args.case else DEFAULT_CASES
    try:
        rendered = tuple(_render_case(name, cases[name]) for name in selected)
    except ValueError as error:
        parser.error(str(error))
    print("\n\n".join(rendered))


if __name__ == "__main__":
    main()
