"""Concrete CPU backend for the scalar C compiler lane."""

from __future__ import annotations

from typing import Literal, cast

from backends.backend import Backend
from execution.ir import CompiledProgram, ExecutionPlan
from execution.replay import ReplayBuild, ReplayUnavailable, replay_unavailable
from schedule.ir import Schedule
from schedule.memory import MemoryPlan

from . import compiler as ccompiler
from .replay import CReplayResource, build_c_replay
from .schedule import CSchedulePolicy


class CBackend(Backend):
    """Linux host CPU backend."""

    def __init__(self, options: ccompiler.COptions | None = None) -> None:
        self.options = ccompiler.COptions() if options is None else options
        if type(self.options) is not ccompiler.COptions:
            raise TypeError("options must be a COptions instance")
        super().__init__(
            "c",
            "cpu",
            schedule_policy=CSchedulePolicy(),
        )

    def compile(self, kernel: object) -> ccompiler.CKernelResource:
        return ccompiler.compile_c_kernel(kernel, self.options)

    def compatibility_signature(self) -> object:
        return (super().compatibility_signature(), self.options)

    def validate_resource(self, resource: object, device: Literal["cpu", "gpu"]) -> None:
        if type(resource) is not ccompiler.CKernelResource:
            raise TypeError("CBackend requires an exact CKernelResource")
        super().validate_resource(resource, device)
        resource.validate()
        if resource.fast_math != self.options.fast_math:
            raise ValueError("C resource fast-math setting does not agree with backend options")
        if self.options.target is not None and resource.target != self.options.target:
            raise ValueError("C resource target does not agree with backend options")
        if resource.config_identity != ccompiler._config_identity(self.options):
            raise ValueError("C resource compiler configuration does not agree with backend options")

    def validate_compiled_program(
        self, manifest: object, resource: object, device: Literal["cpu", "gpu"]
    ) -> None:
        self._validate_manifest_buffers(manifest, resource, device, ccompiler.CKernelResource)

    def clear(self, resource: object) -> None:
        self._clear_exact_resource(resource, ccompiler.CKernelResource)

    def build_replay(self, plan: object, compiled: object, **context: object) -> object | None:
        if self.options.replay == "off":
            return ReplayBuild(None, "replay disabled by C options")
        try:
            return build_c_replay(
                cast(ExecutionPlan, plan),
                cast(tuple[CompiledProgram, ...], compiled),
                schedule=cast(Schedule, context["schedule"]),
                memory_plan=cast(MemoryPlan | None, context.get("memory_plan")),
                options=self.options,
            )
        except (
            ReplayUnavailable,
            ccompiler.CCapabilityError,
            ccompiler.CToolchainError,
            ccompiler.CCompilationError,
            ccompiler.CResourceError,
        ) as error:
            if isinstance(error, ReplayUnavailable):
                raise
            return replay_unavailable(
                self.options.replay,
                f"C replay unavailable: {error}",
                required_reason=f"required C replay construction failed: {error}",
            )

    def clear_replay(self, resource: object) -> None:
        self._clear_exact_resource(resource, CReplayResource)


__all__ = ["CBackend"]
