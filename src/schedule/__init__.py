"""Public scheduling seam and backend-independent schedule IR."""

from backends import BackendCapabilities, FusionCapabilities

from .ir import (
    KernelLimits,
    Materialization,
    MaterializationReason,
    Schedule,
    SymbolicBuffer,
    render_schedule,
    validate_schedule,
)
from .memory import (
    BufferLifetime,
    BufferPlacement,
    MemoryArena,
    MemoryConstraints,
    MemoryPlan,
    MemoryPlanningPolicy,
    plan_memory,
    render_memory_plan,
    validate_memory_plan,
)
from .scheduler import create_schedule

__all__ = [
    "BackendCapabilities",
    "BufferLifetime",
    "BufferPlacement",
    "FusionCapabilities",
    "KernelLimits",
    "Materialization",
    "MaterializationReason",
    "MemoryArena",
    "MemoryConstraints",
    "MemoryPlan",
    "MemoryPlanningPolicy",
    "Schedule",
    "SymbolicBuffer",
    "create_schedule",
    "plan_memory",
    "render_memory_plan",
    "render_schedule",
    "validate_memory_plan",
    "validate_schedule",
]
