"""Immutable, backend-neutral execution profiling observations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Mapping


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


@dataclass(frozen=True, slots=True, init=False)
class ProfileResult:
    mode: Literal["off", "per_kernel", "replay"]
    total_ns: int
    dispatch_ns: int
    kernel_ns: tuple[KernelTiming, ...]
    launch_count: int
    completed: bool
    error_status: int | None
    error_step: int | None
    error_program: int | None

    def __init__(
        self,
        mode: str,
        total_ns: int,
        dispatch_ns: int,
        kernel_ns: Iterable[KernelTiming] | Mapping[object, int] = (),
        launch_count: int = 0,
        completed: bool = False,
        error_status: int | None = None,
        error_step: int | None = None,
        error_program: int | None = None,
    ) -> None:
        if mode not in {"off", "per_kernel", "replay"}:
            raise ValueError("profile mode must be off, per_kernel, or replay")
        if type(total_ns) is not int or total_ns < 0:
            raise ValueError("total_ns must be nonnegative")
        if type(dispatch_ns) is not int or dispatch_ns < 0:
            raise ValueError("dispatch_ns must be nonnegative")
        if type(launch_count) is not int or launch_count < 0:
            raise ValueError("launch_count must be nonnegative")
        if type(completed) is not bool:
            raise TypeError("completed must be bool")
        if error_status is not None and type(error_status) is not int:
            raise TypeError("error_status must be int or None")
        if error_step is not None and (type(error_step) is not int or error_step < 0):
            raise ValueError("error_step must be nonnegative or None")
        if error_program is not None and (type(error_program) is not int or error_program < 0):
            raise ValueError("error_program must be nonnegative or None")
        if isinstance(kernel_ns, Mapping):
            mapped: list[KernelTiming] = []
            for key, value in kernel_ns.items():
                if not isinstance(key, tuple) or len(key) != 2:
                    raise TypeError("kernel_ns mapping keys must be (step, program) tuples")
                mapped.append(KernelTiming(int(key[0]), int(key[1]), int(value)))
            timings = tuple(mapped)
        else:
            timings = tuple(kernel_ns)
        if any(type(item) is not KernelTiming for item in timings):
            raise TypeError("kernel_ns must contain KernelTiming records")
        has_error = any(
            marker is not None for marker in (error_status, error_step, error_program)
        )
        if completed and has_error:
            raise ValueError("completed profile results cannot carry error fields")
        if not completed and not has_error:
            raise ValueError("incomplete profile results must carry an error marker")
        if error_program is not None and error_step is None:
            raise ValueError("profile error program requires an error step")
        if mode == "off" and (dispatch_ns != 0 or launch_count != 0 or timings):
            raise ValueError("off profile results cannot claim dispatches or kernel timings")
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "total_ns", total_ns)
        object.__setattr__(self, "dispatch_ns", dispatch_ns)
        object.__setattr__(self, "kernel_ns", timings)
        object.__setattr__(self, "launch_count", launch_count)
        object.__setattr__(self, "completed", completed)
        object.__setattr__(self, "error_status", error_status)
        object.__setattr__(self, "error_step", error_step)
        object.__setattr__(self, "error_program", error_program)

    @property
    def kernel_timings(self) -> tuple[KernelTiming, ...]:
        return self.kernel_ns


class ProfilingUnavailable(RuntimeError):
    """The selected backend cannot provide native profiling observations."""


__all__ = ["KernelTiming", "NativeTiming", "ProfileResult", "ProfilingUnavailable"]
