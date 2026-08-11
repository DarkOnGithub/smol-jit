from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

type DeviceLike = Literal["cpu", "gpu"]

if TYPE_CHECKING:
    from schedule.kernel.linear import LinearKernelIR
    from schedule.kernel.scheduled import KernelSchedulePolicy


class Backend:
    _name: str
    _device: DeviceLike
    schedule_policy: KernelSchedulePolicy | None

    def __init__(
        self,
        name: str,
        device: DeviceLike,
        schedule_policy: KernelSchedulePolicy | None = None,
    ) -> None:
        self._name = name
        self._device = device
        if schedule_policy is not None:
            if not isinstance(getattr(schedule_policy, "name", None), str):
                raise TypeError("schedule_policy must expose a string name")
            if not callable(getattr(schedule_policy, "plan_axes", None)):
                raise TypeError("schedule_policy must provide plan_axes(kernel)")
        self.schedule_policy = schedule_policy

    @property
    def backend_name(self) -> str:
        return self._name

    @property
    def device(self) -> DeviceLike:
        return self._device

    def compatibility_signature(self) -> object:
        """Return immutable backend state that compiled programs depend on."""
        policy = self.schedule_policy
        return (
            type(self),
            self.backend_name,
            self.device,
            None if policy is None else (type(policy), policy.name),
            repr(getattr(self, "options", None)),
            repr(getattr(self, "configuration", None)),
        )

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
