"""Axis planning for the C backend.

This module deliberately stops at the backend-neutral scheduled-kernel IR.
The C policy is the serial reference shape: canonical serial loops leave
legal inner loops available for the C compiler's autovectorizer.
"""

from __future__ import annotations

from schedule.fusion.ir import RangeKernel
from schedule.kernel.scheduled import (
    AxisPlan,
    KernelSchedulePolicy,
    SerialSchedulePolicy,
)


class CSchedulePolicy:
    """Deterministic serial policy used by the C backend."""

    name = "c"

    def plan_axes(self, kernel: RangeKernel) -> AxisPlan:
        """Plan canonical serial axes and direct logical range bindings."""
        # Keep the common baseline as the single source of truth for the
        # reduction-range discovery and ordering rules.  No C syntax or
        # compiler-specific vector binding belongs in this pass.
        baseline: KernelSchedulePolicy = SerialSchedulePolicy()
        return baseline.plan_axes(kernel)


__all__ = ["CSchedulePolicy"]
