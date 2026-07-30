"""Print the three IR stages for representative single-kernel examples.

Run ``python example/IR/ir_example.py`` for the default elementwise and
reduction examples, or pass one or more ``--case`` options to inspect entries
from the shared :mod:`example.kernels` catalog.  Each case is shown as its
semantic RangeKernel IR, scheduled kernel IR, and linear kernel IR.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from example.kernels import CASES  # noqa: E402
from core import Tensor  # noqa: E402
from schedule import create_schedule  # noqa: E402
from schedule.fusion import render_kernel  # noqa: E402
from schedule.kernel import (  # noqa: E402
    SerialSchedulePolicy,
    linearize,
    render_linear_kernel,
    render_scheduled_kernel,
    schedule_kernel,
)


DEFAULT_CASES = ("linear_bias_gelu", "softmax", "rmsnorm")
KernelBuilder = Callable[[], Tensor | tuple[Tensor, ...]]


def _case_builders() -> dict[str, KernelBuilder]:
    return dict(CASES)


def _render_case(name: str, builder: KernelBuilder) -> str:
    outputs = builder()
    schedule = create_schedule(outputs, use_cache=False)
    schedule.validate()
    if len(schedule.kernels) != 1:
        raise ValueError(
            f"case {name!r} produces {len(schedule.kernels)} kernels; "
            "the IR example requires exactly one kernel"
        )

    kernel = schedule.kernels[0]
    input_ids = tuple(range(len(kernel.inputs)))
    output_ids = tuple(range(100, 100 + len(kernel.outputs)))
    scheduled = schedule_kernel(
        kernel,
        input_buffer_ids=input_ids,
        output_buffer_ids=output_ids,
        policy=SerialSchedulePolicy(),
    )
    linear = linearize(scheduled)
    return "\n".join(
        (
            f"=== Semantic RangeKernel IR: {name} ===",
            render_kernel(kernel),
            f"=== Scheduled kernel IR: {name} ===",
            render_scheduled_kernel(scheduled),
            f"=== Linear kernel IR: {name} ===",
            render_linear_kernel(linear),
        )
    )


def main() -> None:
    """Parse case selections and print inspectable semantic/scheduled/linear IR."""
    cases = _case_builders()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        action="append",
        choices=tuple(cases),
        help=(
            "Case to render; repeat this option for multiple cases "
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
