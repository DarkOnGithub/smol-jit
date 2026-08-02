"""Executable-local CUDA Graph replay for the Triton backend.

The module has no import-time Torch dependency.  A replay object is created
only by the executable-bound preparation hook, after the common runtime has
allocated the arena, typed views, and bound constants.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from execution.errors import LaunchError
from execution.ir import (
    ArenaBufferRef,
    CompiledProgram,
    ConstantRef,
    ExecutionPlan,
    InputRef,
    KernelCall,
)
from execution.replay import ReplayBuild, ReplayUnavailable, replay_eligibility

from .compiler import TritonKernelResource, TritonOptions, TritonResourceError


class TritonReplayError(RuntimeError):
    """Base error for executable-local Triton replay preparation."""


class TritonReplayBuildError(TritonReplayError):
    """Warmup, binding, or graph capture failed transactionally."""


class TritonReplayUnavailable(TritonReplayError):
    """The fixed plan cannot use Triton replay."""


class TritonReplayCleanupError(TritonReplayError):
    """Replay storage could not be synchronized during cleanup."""


_ERROR_CATEGORIES = {
    1: "assertion",
    2: "divide/modulo by zero",
    3: "checked cast",
    4: "bounds",
}


def _identity(value: object) -> str:
    """Hash stable plan/manifest metadata without pointer reprs."""
    def jsonable(item: object) -> object:
        if isinstance(item, np.dtype):
            return item.str
        if isinstance(item, tuple):
            return [jsonable(child) for child in item]
        if isinstance(item, list):
            return [jsonable(child) for child in item]
        if isinstance(item, dict):
            return {str(key): jsonable(child) for key, child in item.items()}
        return item

    payload = json.dumps(jsonable(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _metadata_identity(metadata: object) -> tuple[object, ...]:
    dtype = getattr(metadata, "dtype", None)
    return (
        getattr(metadata, "buffer_id", None),
        None if dtype is None else np.dtype(dtype).str,
        getattr(metadata, "shape", None),
        getattr(metadata, "nbytes", None),
        getattr(metadata, "storage_dtype", None),
        getattr(metadata, "storage_extent", getattr(metadata, "extent", None)),
    )


def _resource_identity(resource: TritonKernelResource) -> tuple[object, ...]:
    return (
        resource.artifact_identity,
        resource.source_identity,
        resource.input_buffer_ids,
        resource.output_buffer_ids,
        tuple(_metadata_identity(item) for item in (*resource.input_buffers, *resource.output_buffers)),
        resource.program_extents,
        resource.grid,
        resource.launch_kwargs,
        resource.precision,
        resource.enable_dot,
        resource.error_checks,
        resource.error_capability,
        resource.dot_selected,
        resource.dot_reason,
    )


def _plan_identity(plan: ExecutionPlan, compiled: tuple[CompiledProgram, ...]) -> str:
    manifests = tuple(
        (
            item.manifest.program_id,
            item.manifest.input_buffer_ids,
            item.manifest.output_buffer_ids,
            _resource_identity(cast(TritonKernelResource, item.resource)),
        )
        for item in compiled
    )
    return _identity({"plan": plan.render(), "compiled": manifests})


@dataclass(frozen=True, slots=True)
class _FixedLaunch:
    launcher: Callable[..., object]
    tensors: tuple[object, ...]
    kwargs: object

    def invoke(self) -> object:
        return self.launcher(*self.tensors, **cast(Any, self.kwargs))


class TritonReplayResource:
    """One executable's captured graph and stable replay bindings.

    Kernel resources, constants, and arena views are borrowed.  They are held
    strongly for graph lifetime but are never cleared here; the shared
    ``PreparedProgramSet`` remains their sole owner.
    """

    is_triton_replay_resource = True
    replay_abi_version = "smol-triton-replay-v1"

    def __init__(
        self,
        *,
        runtime: object,
        graph: object | None,
        input_staging: tuple[object, ...],
        replay_error: object,
        input_specs: tuple[tuple[int, np.dtype, int], ...],
        constants: tuple[object, ...],
        arena_views: dict[int, object],
        resources: tuple[TritonKernelResource, ...],
        launches: tuple[_FixedLaunch, ...],
        plan_identity: str,
        manifest_identity: str,
        options: TritonOptions,
        error_capability: bool,
    ) -> None:
        self.device = "gpu"
        self.target_device = "cuda:0"
        self.plan_identity = plan_identity
        self.manifest_identity = manifest_identity
        self.options = options
        self.input_buffer_ids = tuple(item[0] for item in input_specs)
        self.captured_program_ids = tuple(range(len(launches)))
        self.captured_input_specs = input_specs
        self.captured_configs = tuple(
            MappingProxyType(dict(resource.launch_kwargs)) for resource in resources
        )
        self.captured_bindings_identity = _identity(
            {
                "inputs": input_specs,
                "programs": self.captured_program_ids,
                "manifests": manifest_identity,
            }
        )
        self.error_capability = error_capability
        self.error_checks = options.error_checks
        self._runtime = runtime
        self._graph = graph
        self._input_staging = input_staging
        self._replay_error = replay_error
        self._input_specs = input_specs
        self._constants = constants
        self._arena_views = arena_views
        self._resources = resources
        self._launches = launches
        self._lock = threading.RLock()
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def graph(self) -> object:
        if self._closed or self._graph is None:
            raise TritonReplayError("Triton replay graph has been released")
        return self._graph

    @property
    def input_staging(self) -> tuple[object, ...]:
        return self._input_staging

    @property
    def error_tensor(self) -> object:
        return self._replay_error

    @property
    def borrowed_resources(self) -> tuple[TritonKernelResource, ...]:
        return self._resources

    def validate_replay(self, plan: ExecutionPlan, compiled: object) -> None:
        if type(plan) is not ExecutionPlan or type(compiled) is not tuple:
            raise TritonReplayError("Triton replay requires exact plan and compiled tuple")
        if _plan_identity(plan, cast(tuple[CompiledProgram, ...], compiled)) != self.plan_identity:
            raise TritonReplayError("Triton replay plan identity does not match captured graph")

    def _status_error(self) -> None:
        if not self.error_capability or not self.error_checks:
            return
        status = int(cast(Any, self._replay_error).item())
        if status:
            category = _ERROR_CATEGORIES.get(status, f"unknown status {status}")
            raise LaunchError(
                f"Triton replay reported {category} error",
                status=status,
                operation="replay",
            )

    def replay(self, args: tuple[object, ...]) -> None:
        """Copy caller inputs, replay the fixed graph, and check one status.

        The final common argument is the executable's arena-base binding.  It
        is accepted to preserve the common ``Executable`` ABI, but is not
        consumed here: capture already recorded concrete pointers to every
        arena view used by the fixed launches.  Checking identity against that
        post-hook typed view would be brittle because common creates it after
        this bound hook returns.
        """
        with self._lock:
            if self._closed:
                raise TritonReplayError("Triton replay resource has been released")
            expected_count = len(self._input_specs) + len(self._constants) + 1
            if type(args) is not tuple or len(args) != expected_count:
                raise ValueError("Triton replay binding count does not match the captured plan")
            inputs = args[: len(self._input_specs)]
            constants_start = len(self._input_specs)
            for expected, actual in zip(
                self._constants,
                args[constants_start : constants_start + len(self._constants)],
            ):
                if actual is not expected:
                    raise ValueError("Triton replay constant binding is not the captured object")
            runtime = self._runtime
            with runtime._owned_stream_with_handoff(inputs):
                for source, staging, (_, dtype, nbytes) in zip(
                    inputs, self._input_staging, self._input_specs
                ):
                    runtime.validate_external_buffer(source, dtype=dtype, nbytes=nbytes)
                    runtime.copy_bytes_on_owned(source, staging, nbytes=nbytes)
                cast(Any, self._replay_error).zero_()
                cast(Any, self.graph).replay()
                if self.error_capability and self.error_checks:
                    runtime.stream.synchronize()
                    self._status_error()

    def clear(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            sync_error: BaseException | None = None
            try:
                self._runtime.synchronize()
            except (OSError, RuntimeError) as error:
                sync_error = error
            finally:
                self._graph = None
                self._input_staging = ()
                self._replay_error = None
                self._launches = ()
                self._constants = ()
                self._arena_views = {}
                self._resources = ()
                self._runtime = None
            if sync_error is not None:
                raise TritonReplayCleanupError(
                    "CUDA stream synchronization failed during replay cleanup"
                ) from sync_error


def _failure(options: TritonOptions, reason: str) -> ReplayBuild:
    if options.replay == "required":
        raise ReplayUnavailable(reason)
    return ReplayBuild(None, reason)


def _preflight(
    plan: object,
    compiled: object,
    *,
    options: TritonOptions,
) -> str | None:
    if type(plan) is not ExecutionPlan:
        return "Triton replay requires an exact ExecutionPlan"
    reason = replay_eligibility(plan)
    if reason is not None:
        return reason
    if type(compiled) is not tuple:
        return "Triton replay requires an exact compiled tuple"
    checked = cast(tuple[CompiledProgram, ...], compiled)
    if len(checked) != len(plan.compiled_programs):
        return "Triton replay compiled count does not match the plan"
    for index, item in enumerate(checked):
        if type(item) is not CompiledProgram:
            return f"compiled program {index} is not an exact CompiledProgram"
        if item.manifest != plan.compiled_programs[index]:
            return f"compiled program {index} manifest does not match the plan"
        if type(item.resource) is not TritonKernelResource:
            return f"compiled program {index} is not a TritonKernelResource"
        try:
            item.resource.validate()
        except (TypeError, ValueError, TritonResourceError, TritonReplayError) as error:
            return f"compiled program {index} resource validation failed: {error}"
        if item.resource.error_checks != options.error_checks:
            return "Triton replay options error_checks do not match compiled resources"
    return None


def build_triton_replay(
    plan: object,
    compiled: object,
    *,
    runtime: object,
    arena: object,
    views: dict[int, object],
    constants: tuple[object, ...],
    options: TritonOptions,
) -> TritonReplayResource | ReplayBuild:
    """Build one bound replay transaction, including warmup and capture."""
    reason = _preflight(plan, compiled, options=options)
    if reason is not None:
        return _failure(options, f"Triton replay unavailable: {reason}")
    checked_plan = cast(ExecutionPlan, plan)
    checked_compiled = cast(tuple[CompiledProgram, ...], compiled)
    if getattr(runtime, "selected_device", None) != "gpu":
        return _failure(options, "Triton replay runtime is not bound to device='gpu'")
    if type(constants) is not tuple or len(constants) != len(checked_plan.constants):
        return _failure(options, "Triton replay constant bindings do not match the plan")
    validate_arena = getattr(runtime, "validate_arena", None)
    if not callable(validate_arena):
        return _failure(options, "Triton replay runtime cannot validate its arena")
    try:
        validate_arena(arena, "gpu")
    except (TypeError, ValueError, RuntimeError) as error:
        return _failure(options, f"Triton replay arena validation failed: {error}")
    if type(views) is not dict:
        return _failure(options, "Triton replay views must be an exact binding dictionary")

    resources = tuple(cast(TritonKernelResource, item.resource) for item in checked_compiled)
    resource_by_program = {item.manifest.program_id: item for item in checked_compiled}
    for resource in resources:
        if resource.precision != options.precision or resource.enable_dot != options.enable_dot:
            return _failure(options, "Triton replay options do not match compiled resources")

    input_by_id = {ref.logical_buffer_id: ref for ref in checked_plan.inputs}
    constant_by_id = {ref.logical_buffer_id: ref for ref in checked_plan.constants}
    seen_programs: set[int] = set()
    for step in checked_plan.steps:
        if type(step) is not KernelCall:
            return _failure(options, "Triton replay requires KernelCall-only steps")
        if step.program_id in seen_programs:
            return _failure(options, "Triton replay requires one KernelCall per manifest")
        seen_programs.add(step.program_id)
        bundle = resource_by_program.get(step.program_id)
        if bundle is None:
            return _failure(options, f"KernelCall program {step.program_id} has no manifest")
        expected_ids = bundle.manifest.input_buffer_ids + bundle.manifest.output_buffer_ids
        if len(step.args) != len(expected_ids):
            return _failure(options, f"KernelCall program {step.program_id} ABI arity is invalid")
        for ref, logical_id in zip(step.args, expected_ids):
            if getattr(ref, "logical_buffer_id", None) != logical_id:
                return _failure(options, f"KernelCall program {step.program_id} binding order is invalid")
            if logical_id in input_by_id and type(ref) is not InputRef:
                return _failure(options, f"KernelCall input buffer {logical_id} has the wrong reference type")
            if logical_id in constant_by_id and type(ref) is not ConstantRef:
                return _failure(options, f"KernelCall constant buffer {logical_id} has the wrong reference type")
            if (
                logical_id not in input_by_id
                and logical_id not in constant_by_id
                and (type(ref) is not ArenaBufferRef or logical_id not in views)
            ):
                return _failure(options, f"KernelCall arena buffer {logical_id} is not bound")
    if seen_programs != set(range(len(checked_compiled))):
        return _failure(options, "Triton replay requires every compiled manifest to be called")

    metadata_by_id: dict[int, tuple[np.dtype, int]] = {}
    for resource in resources:
        for metadata in (*resource.input_buffers, *resource.output_buffers):
            if metadata.dtype is None or metadata.nbytes is None:
                return _failure(options, "Triton replay requires complete buffer byte metadata")
            current = (np.dtype(metadata.dtype), int(metadata.nbytes))
            previous = metadata_by_id.get(metadata.buffer_id)
            if previous is not None and previous != current:
                return _failure(options, f"buffer {metadata.buffer_id} metadata is inconsistent")
            metadata_by_id[metadata.buffer_id] = current
    input_specs: list[tuple[int, np.dtype, int]] = []
    for ref in checked_plan.inputs:
        metadata = metadata_by_id.get(ref.logical_buffer_id)
        if metadata is None:
            return _failure(options, f"input buffer {ref.logical_buffer_id} is not in a manifest")
        input_specs.append((ref.logical_buffer_id, metadata[0], metadata[1]))

    def resolve(ref: object) -> object:
        if type(ref) is InputRef:
            return staging[ref.input_index]
        if type(ref) is ConstantRef:
            return constants[ref.constant_index]
        if type(ref) is ArenaBufferRef:
            if ref.logical_buffer_id not in views:
                raise TritonReplayBuildError(
                    f"arena view {ref.logical_buffer_id} is missing from bound replay"
                )
            return views[ref.logical_buffer_id]
        raise TritonReplayBuildError("replay KernelCall contains an invalid buffer reference")

    staging: tuple[object, ...] = ()
    staging_parts: list[object] = []
    replay_error: object | None = None
    graph: object | None = None
    partial: TritonReplayResource | None = None
    try:
        for _, dtype, nbytes in input_specs:
            staging_parts.append(runtime.allocate_replay_staging(dtype, nbytes))
        staging = tuple(staging_parts)
        replay_error = runtime.allocate_replay_error()
        launches: list[_FixedLaunch] = []
        for step in checked_plan.steps:
            if type(step) is not KernelCall:
                raise TritonReplayBuildError("Triton replay requires KernelCall-only steps")
            bundle = resource_by_program.get(step.program_id)
            if bundle is None:
                raise TritonReplayBuildError(
                    f"KernelCall program {step.program_id} has no compiled resource"
                )
            call_args = tuple(resolve(ref) for ref in step.args)
            runtime.warmup_fixed(bundle.resource, call_args, replay_error)
            launcher, tensors, kwargs = runtime.prepare_fixed_launch(
                bundle.resource, call_args, replay_error
            )
            launches.append(_FixedLaunch(launcher, tensors, MappingProxyType(dict(kwargs))))
        runtime.synchronize()
        torch_cuda = getattr(getattr(runtime, "_torch", None), "cuda", None)
        graph_type = getattr(torch_cuda, "CUDAGraph", None)
        graph_context = getattr(torch_cuda, "graph", None)
        if not callable(graph_type) or not callable(graph_context):
            raise TritonReplayBuildError("Torch CUDA Graph API is unavailable")
        graph = graph_type()
        partial = TritonReplayResource(
            runtime=runtime,
            graph=None,
            input_staging=staging,
            replay_error=replay_error,
            input_specs=tuple(input_specs),
            constants=constants,
            arena_views=views,
            resources=resources,
            launches=tuple(launches),
            plan_identity=_plan_identity(checked_plan, checked_compiled),
            manifest_identity=_identity(
                tuple(
                    (
                        item.manifest.program_id,
                        item.manifest.input_buffer_ids,
                        item.manifest.output_buffer_ids,
                    )
                    for item in checked_compiled
                )
            ),
            options=options,
            error_capability=any(resource.error_capability for resource in resources),
        )
        with runtime._owned_stream():
            cast(Any, replay_error).zero_()
            with graph_context(graph, stream=runtime.stream):
                for launch in launches:
                    launch.invoke()
        runtime.synchronize()
        # Oracle follow-up: validate that the captured topology can be
        # replayed by the installed driver before exposing the resource.  The
        # dummy staging/arena values are intentionally not semantically
        # checked; their status is input-dependent and is ignored here.
        with runtime._owned_stream():
            cast(Any, replay_error).zero_()
            cast(Any, graph).replay()
            runtime.stream.synchronize()
            cast(Any, replay_error).zero_()
            runtime.stream.synchronize()
        partial._graph = graph
        return partial
    except ReplayUnavailable:
        raise
    except Exception as error:
        if partial is not None:
            with suppress(Exception):
                partial.clear()
        else:
            with suppress(OSError, RuntimeError):
                runtime.synchronize()
        staging_parts.clear()
        raise TritonReplayBuildError(f"Triton replay warmup/capture failed: {error}") from error


__all__ = [
    "TritonReplayBuildError",
    "TritonReplayCleanupError",
    "TritonReplayError",
    "TritonReplayResource",
    "TritonReplayUnavailable",
    "build_triton_replay",
]
