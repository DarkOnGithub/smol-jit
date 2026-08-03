"""Optional backend-neutral replay contracts.

The execution plan remains the source of truth.  Backends may return a
replay resource, but common execution never inspects backend-specific fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .ir import ExecutionPlan, KernelCall


class ReplayResource(Protocol):
    """Optional opaque resource accepted by :class:`ExecutionRuntime`."""

    def clear(self) -> None:
        ...

    def validate_replay(self, plan: ExecutionPlan, compiled: object) -> None:
        ...


class Replay(Protocol):
    """Optional backend-neutral replay builder."""

    def build(self, plan: ExecutionPlan, compiled: object, **context: object) -> object | None:
        ...


@dataclass(frozen=True, slots=True)
class ReplayBuild:
    """Backend-neutral replay attempt result."""

    resource: object | None
    reason: str | None = None


class ReplayUnavailable(RuntimeError):
    """A required replay resource could not be constructed."""


def replay_eligibility(plan: ExecutionPlan) -> str | None:
    """Return a stable fallback reason, or ``None`` for kernel-only plans."""
    for index, step in enumerate(plan.steps):
        if type(step) is not KernelCall:
            return (
                "replay requires KernelCall-only execution steps; "
                f"step {index} is {type(step).__name__}"
            )
    return None


def replay_unavailable(
    mode: str, reason: str, *, required_reason: str | None = None
) -> ReplayBuild:
    """Apply the common auto/required replay fallback policy."""
    if mode == "required":
        raise ReplayUnavailable(required_reason or reason)
    return ReplayBuild(None, reason)


__all__ = [
    "Replay",
    "ReplayBuild",
    "ReplayResource",
    "ReplayUnavailable",
    "replay_eligibility",
    "replay_unavailable",
]
