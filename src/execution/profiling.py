"""Immutable, backend-neutral execution profiling observations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class KernelTiming:
    step: int
    program: int
    duration_ns: int

    def __post_init__(self) -> None:
        if type(self.step) is not int or self.step < 0:
            raise ValueError("kernel timing step must be a nonnegative integer")
        if type(self.program) is not int or self.program < 0:
            raise ValueError("kernel timing program must be a nonnegative integer")
        if type(self.duration_ns) is not int or self.duration_ns < 0:
            raise ValueError("kernel timing duration must be nonnegative")


@dataclass(frozen=True, slots=True)
class NativeTiming:
    """Validated caller-owned timing observations returned by a runtime."""

    durations_ns: tuple[int, ...]
    completed_count: int

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 0 for value in self.durations_ns):
            raise ValueError("native timing durations must be nonnegative integers")
        if type(self.completed_count) is not int or not 0 <= self.completed_count <= len(self.durations_ns):
            raise ValueError("native timing completed count is invalid")


@dataclass(frozen=True, slots=True)
class ProfileResult:
    mode: Literal["off", "per_kernel", "replay"]
    total_ns: int
    dispatch_ns: int
    kernel_ns: tuple[KernelTiming, ...] = ()
    launch_count: int = 0
    completed: bool = False
    error_status: int | None = None
    error_step: int | None = None
    error_program: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"off", "per_kernel", "replay"}:
            raise ValueError("profile mode must be off, per_kernel, or replay")
        if type(self.total_ns) is not int or self.total_ns < 0:
            raise ValueError("total_ns must be nonnegative")
        if type(self.dispatch_ns) is not int or self.dispatch_ns < 0:
            raise ValueError("dispatch_ns must be nonnegative")
        if type(self.launch_count) is not int or self.launch_count < 0:
            raise ValueError("launch_count must be nonnegative")
        if type(self.completed) is not bool:
            raise TypeError("completed must be bool")
        if self.error_status is not None and type(self.error_status) is not int:
            raise TypeError("error_status must be int or None")
        if self.error_step is not None and (
            type(self.error_step) is not int or self.error_step < 0
        ):
            raise ValueError("error_step must be nonnegative or None")
        if self.error_program is not None and (
            type(self.error_program) is not int or self.error_program < 0
        ):
            raise ValueError("error_program must be nonnegative or None")
        if type(self.kernel_ns) is not tuple or any(
            type(item) is not KernelTiming for item in self.kernel_ns
        ):
            raise TypeError("kernel_ns must be an exact tuple of KernelTiming records")
        has_error = any(
            marker is not None
            for marker in (self.error_status, self.error_step, self.error_program)
        )
        if self.completed and has_error:
            raise ValueError("completed profile results cannot carry error fields")
        if not self.completed and not has_error:
            raise ValueError("incomplete profile results must carry an error marker")
        if self.error_program is not None and self.error_step is None:
            raise ValueError("profile error program requires an error step")
        if self.mode == "off" and (
            self.dispatch_ns != 0 or self.launch_count != 0 or self.kernel_ns
        ):
            raise ValueError("off profile results cannot claim dispatches or kernel timings")

class ProfilingUnavailable(RuntimeError):
    """The selected backend cannot provide native profiling observations."""


__all__ = ["KernelTiming", "NativeTiming", "ProfileResult", "ProfilingUnavailable"]
