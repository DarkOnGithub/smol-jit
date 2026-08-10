"""Backend coordinator for the Phase 2 Triton compiler boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, cast

from backends.backend import Backend, BackendCapabilities
from execution.ir import CompiledProgram, ExecutionPlan
from execution.replay import (
    ReplayBuild,
    ReplayUnavailable,
    replay_eligibility,
    replay_unavailable,
)

from .compiler import (
    TritonCompiler,
    TritonKernelResource,
    TritonOptions,
    TritonResourceError,
    select_triton_config,
)
from .replay import (
    TritonReplayBindingError,
    TritonReplayBuildError,
    TritonReplayResource,
    build_triton_replay,
)
from .schedule import TritonSchedulePolicy


@dataclass(frozen=True, slots=True)
class TritonCapabilities(BackendCapabilities):
    """Capability metadata for the detected CUDA device."""

    static_shapes: bool = True
    bfloat16: bool = True
    ordinary_triton_lowering: bool = True
    bounded_config_selection: bool = True
    cuda_graph_support: bool = True
    dot_diagnostic: bool = True
    target: str = "cuda:0"


class TritonBackend(Backend):
    """Triton backend with availability checked at construction, not import."""

    def __init__(
        self,
        options: TritonOptions | None = None,
        *,
        torch_module: object | None = None,
        triton_module: object | None = None,
    ) -> None:
        self.options = TritonOptions() if options is None else options
        if type(self.options) is not TritonOptions:
            raise TypeError("options must be a TritonOptions instance")
        self.compiler = TritonCompiler(
            self.options,
            torch_module=torch_module,
            triton_module=triton_module,
        )
        identity = self.compiler.identity
        capability = identity.compute_capability
        super().__init__(
            "triton",
            "gpu",
            capabilities=TritonCapabilities(
                bfloat16=capability >= (8, 0),
                target=(
                    f"{identity.device} / {identity.device_name} / "
                    f"SM{capability[0]}{capability[1]}"
                ),
            ),
            schedule_policy=cast(Any, TritonSchedulePolicy(128)),
            supports_parallel_compile=False,
        )

    @property
    def runtime_identity(self):
        return self.compiler.identity

    def compile(self, kernel: object) -> TritonKernelResource:
        return self.compiler.compile(kernel)

    def validate_resource(self, resource: object, device: Literal["cpu", "gpu"]) -> None:
        if type(resource) is not TritonKernelResource:
            raise TypeError("TritonBackend requires an exact TritonKernelResource")
        if device != "gpu":
            raise ValueError("Triton backend resources require device='gpu'")
        resource.validate()
        if resource.triton_version != self.runtime_identity.triton_version:
            raise TritonResourceError("Triton resource version does not match backend identity")
        if resource.torch_version != self.runtime_identity.torch_version:
            raise TritonResourceError("Triton resource PyTorch version does not match backend identity")
        if (
            resource.target_device != self.runtime_identity.device
            or resource.device_name != self.runtime_identity.device_name
            or resource.compute_capability != self.runtime_identity.compute_capability
        ):
            raise TritonResourceError("Triton resource device does not match backend identity")
        if (resource.precision, resource.enable_dot, resource.error_checks) != (
            self.options.precision, self.options.enable_dot, self.options.error_checks
        ):
            raise TritonResourceError("Triton resource options do not match backend options")
        expected = select_triton_config(
            resource.program_extents,
            resource.lane_block,
            cast(tuple, tuple(item.dtype for item in (*resource.input_buffers, *resource.output_buffers))),
            dot_selected=resource.dot_selected,
        )
        if resource.config_spec != expected:
            raise TritonResourceError("Triton resource config does not match deterministic selection")

    def validate_compiled_program(
        self, manifest: object, resource: object, device: Literal["cpu", "gpu"]
    ) -> None:
        self._validate_manifest_buffers(manifest, resource, device, TritonKernelResource)

    def clear(self, resource: object) -> None:
        self._clear_exact_resource(resource, TritonKernelResource)

    def build_replay(self, plan: object, compiled: object, **context: object) -> ReplayBuild:
        """Perform only pre-binding eligibility; never create a CUDA graph."""
        del context
        if type(plan) is not ExecutionPlan:
            raise TypeError("Triton replay requires an exact ExecutionPlan")
        if self.options.replay == "off":
            return ReplayBuild(None, "replay disabled by Triton options")
        reason = replay_eligibility(plan)
        if reason is not None:
            return replay_unavailable(self.options.replay, f"Triton replay unavailable: {reason}")
        if type(compiled) is not tuple:
            return replay_unavailable(
                self.options.replay, "Triton replay requires an exact compiled tuple"
            )
        try:
            for item in cast(tuple[CompiledProgram, ...], compiled):
                if type(item) is not CompiledProgram:
                    return replay_unavailable(
                        self.options.replay,
                        "Triton replay requires exact CompiledProgram entries"
                    )
                self.validate_compiled_program(item.manifest, item.resource, "gpu")
        except (TypeError, ValueError, TritonResourceError) as error:
            return replay_unavailable(
                self.options.replay, f"Triton replay static preflight failed: {error}"
            )
        # Required mode must still reach the executable-bound hook, where
        # warmup/capture failures can be reported transactionally.
        return ReplayBuild(None, "Triton replay deferred until executable-bound preparation")

    def build_bound_replay(
        self,
        plan: object,
        compiled: object,
        runtime: object,
        arena: object,
        views: dict[int, object],
        constants: tuple[object, ...],
        stable_inputs: tuple[object, ...] = (),
    ) -> object | None:
        """Build graph replay only after exact executable bindings exist."""
        if type(plan) is not ExecutionPlan:
            raise TypeError("Triton replay requires an exact ExecutionPlan")
        if self.options.replay == "off":
            return None
        try:
            result = build_triton_replay(
                plan,
                compiled,
                runtime=runtime,
                arena=arena,
                views=views,
                constants=constants,
                options=self.options,
                stable_inputs=stable_inputs,
            )
            return result
        except ReplayUnavailable:
            raise
        except TritonReplayBindingError:
            raise
        except TritonReplayBuildError as error:
            reason = f"Triton replay unavailable: {error}"
            try:
                return replay_unavailable(self.options.replay, reason)
            except ReplayUnavailable as unavailable:
                raise unavailable from error

    def clear_replay(self, resource: object) -> None:
        self._clear_exact_resource(resource, TritonReplayResource)


__all__ = ["TritonBackend", "TritonCapabilities"]
