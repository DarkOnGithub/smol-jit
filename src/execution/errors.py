"""Backend-neutral errors raised while executing an ordered plan."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .profiling import ProfileResult

class LaunchError(RuntimeError):
    """A native or physical execution operation returned an error.

    ``status`` is the backend status when one exists.  ``step`` and ``program``
    are attached by :class:`execution.runtime.Executable` after the backend
    reports the error, so backend runtimes remain independent of execution-plan
    records.  ``cause`` is retained for ctypes and exporter failures.
    """

    def __init__(
        self,
        message: str = "execution launch failed",
        *,
        status: int | None = None,
        program: int | None = None,
        step: int | None = None,
        operation: str = "launch",
        cause: BaseException | None = None,
        profile_result: "ProfileResult | None" = None,
        native_timings: tuple[int, ...] = (),
        native_observation: object | None = None,
    ) -> None:
        self.status = status
        self.program = program
        self.step = step
        self.operation = operation
        self.cause = cause
        self.profile_result = profile_result
        self.native_timings = native_timings
        self.native_observation = native_observation
        self.profile_dispatch_ns = 0
        self.profile_launch_count = 0
        self.profile_kernel_timings: tuple[object, ...] = ()
        details = message
        context = []
        if status is not None:
            context.append(f"status={status}")
        if program is not None:
            context.append(f"program={program}")
        if step is not None:
            context.append(f"step={step}")
        if operation:
            context.append(f"operation={operation}")
        if context:
            details += " (" + ", ".join(context) + ")"
        if cause is not None:
            details += f": {cause}"
        super().__init__(details)

    def with_context(
        self,
        *,
        step: int | None,
        program: int | None,
        operation: str,
    ) -> "LaunchError":
        """Return a contextual copy without replacing an earlier context."""
        result = LaunchError(
            str(self).split(" (", 1)[0],
            status=self.status,
            program=self.program if self.program is not None else program,
            step=self.step if self.step is not None else step,
            operation=self.operation if self.operation != "launch" else operation,
            cause=self.cause,
            profile_result=self.profile_result,
            native_timings=self.native_timings,
            native_observation=self.native_observation,
        )
        result.profile_dispatch_ns = self.profile_dispatch_ns
        result.profile_launch_count = self.profile_launch_count
        result.profile_kernel_timings = self.profile_kernel_timings
        return result

    def with_profile(self, result: "ProfileResult") -> "LaunchError":
        """Attach an incomplete observation without changing the error family."""
        self.profile_result = result
        return self


__all__ = ["LaunchError"]
