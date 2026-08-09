from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

type DeviceLike = Literal["cpu", "gpu"]

if TYPE_CHECKING:
    from schedule.kernel.linear import LinearKernelIR
    from schedule.kernel.scheduled import KernelSchedulePolicy


@dataclass(frozen=True, slots=True)
class FusionCapabilities:
    """Features a backend permits inside one fused range region.

    These flags describe future backend lowering capability.  They do not
    promise that the structural RangeKernel IR can execute on this backend.
    """

    dynamic_indexing: bool = True
    predicated_loads: bool = True
    compound_reductions: bool = True

    def __post_init__(self) -> None:
        for name in ("dynamic_indexing", "predicated_loads", "compound_reductions"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"fusion capability {name} must be a bool")


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    """Immutable backend capability aggregate."""

    fusion: FusionCapabilities = field(default_factory=FusionCapabilities)

    def __post_init__(self) -> None:
        if not isinstance(self.fusion, FusionCapabilities):
            raise TypeError("backend capabilities fusion must be FusionCapabilities")


class Backend(ABC):
    _name: str
    _device: DeviceLike
    schedule_policy: KernelSchedulePolicy | None
    supports_parallel_compile: bool

    def __init__(
        self,
        name: str,
        device: DeviceLike,
        capabilities: BackendCapabilities | None = None,
        schedule_policy: KernelSchedulePolicy | None = None,
        supports_parallel_compile: bool = False,
    ) -> None:
        if capabilities is not None and not isinstance(
            capabilities, BackendCapabilities
        ):
            raise TypeError("capabilities must be BackendCapabilities or None")
        self._name = name
        self._device = device
        self._capabilities = (
            BackendCapabilities() if capabilities is None else capabilities
        )
        if schedule_policy is not None:
            if not isinstance(getattr(schedule_policy, "name", None), str):
                raise TypeError("schedule_policy must expose a string name")
            if not callable(getattr(schedule_policy, "plan_axes", None)):
                raise TypeError("schedule_policy must provide plan_axes(kernel)")
        if type(supports_parallel_compile) is not bool:
            raise TypeError("supports_parallel_compile must be a bool")
        self.schedule_policy = schedule_policy
        self.supports_parallel_compile = supports_parallel_compile

    @property
    def backend_name(self) -> str:
        return self._name

    @property
    def device(self) -> DeviceLike:
        return self._device

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._capabilities

    def compile(self, kernel: LinearKernelIR) -> object:
        """Compile one LinearKernelIR into an opaque backend resource."""
        raise NotImplementedError("this backend does not implement compilation")

    def validate_resource(self, resource: object, device: DeviceLike) -> None:
        """Validate an opaque resource's selected-device contract."""
        if device != self.device:
            raise ValueError("resource device does not agree with backend device")

    def validate_compiled_program(
        self, manifest: object, resource: object, device: DeviceLike
    ) -> None:
        """Validate an ordered manifest/resource pair before ownership transfer.

        Backends which do not need a resource-specific manifest check inherit
        this no-op seam; keeping the arguments opaque avoids an execution
        package import cycle.
        """
        return

    def _validate_manifest_buffers(
        self, manifest: object, resource: object, device: DeviceLike, resource_type: type[object]
    ) -> None:
        """Validate exact resource metadata against an ordered manifest."""
        from execution.ir import CompiledProgramManifest

        if type(manifest) is not CompiledProgramManifest:
            raise TypeError("compiled program manifest must be exact")
        if type(resource) is not resource_type:
            raise TypeError("compiled resource type does not match backend")
        self.validate_resource(resource, device)
        checked = cast(Any, resource)
        inputs = tuple(item.buffer_id for item in checked.input_buffers)
        outputs = tuple(item.buffer_id for item in checked.output_buffers)
        if manifest.input_buffer_ids != inputs:
            raise ValueError("compiled manifest input IDs do not match resource metadata")
        if manifest.output_buffer_ids != outputs:
            raise ValueError("compiled manifest output IDs do not match resource metadata")

    def build_replay(self, plan: object, compiled: object, **context: object) -> object | None:
        """Optionally construct one backend replay resource for an execution plan."""
        return None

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
        """Optionally construct replay using one executable's bound storage.

        Unlike :meth:`build_replay`, a result from this hook is owned by the
        resulting executable.  The common runtime treats the result as opaque
        (or as an ``execution.replay.ReplayBuild`` value) and releases it with
        ``clear_replay``; compiled resources and the prepare-time replay remain
        owned by :class:`PreparedProgramSet`.
        """
        del plan, compiled, runtime, arena, views, constants, stable_inputs
        return None

    def clear_replay(self, resource: object) -> None:
        """Release an optional replay resource; the base backend owns nothing."""
        clearer = getattr(resource, "clear", None)
        if callable(clearer):
            clearer()

    def _clear_exact_resource(self, resource: object, resource_type: type[object]) -> None:
        """Clear a resource only when it is the exact backend resource type."""
        if type(resource) is not resource_type:
            raise TypeError("resource type does not match backend")
        cast(Any, resource).clear()

    def clear(self, resource: object) -> None:
        """Release one opaque compiled resource; the base backend owns nothing."""
        return
