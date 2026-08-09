"""Conversion from validated schedule and memory records to execution IR."""

from __future__ import annotations

import os
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING, cast

import numpy as np

from graph.ops import GraphOp
from observability import progress, stage
from schedule.ir import MaterializationReason, Schedule
from schedule.kernel.linear import LinearKernelIR, linearize
from schedule.kernel.scheduled import schedule_global
from schedule.memory import MemoryPlan, validate_memory_plan

from .ir import (
    ArenaBufferRef,
    CompiledProgram,
    CompiledProgramManifest,
    ConstantRef,
    ExecutionPlan,
    InputBindingMode,
    InputRef,
    KernelCall,
    validate_execution_plan,
)

if TYPE_CHECKING:
    from schedule.fusion.ir import RangeKernel


def _node_device(node: object) -> object:
    spec = getattr(node, "spec", None)
    return getattr(spec, "device", getattr(node, "device", None))


def _buffer_id(schedule: Schedule, node: object, role: str) -> int:
    matches = [index for index, buffer in enumerate(schedule.buffers) if buffer.node is node]
    if len(matches) != 1:
        raise ValueError(f"{role} TensorNode must occur exactly once in schedule buffers")
    return matches[0]


def _kernel_buffer_ids(schedule: Schedule, kernel: RangeKernel) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return (
        tuple(_buffer_id(schedule, node, "kernel input") for node in kernel.inputs),
        tuple(_buffer_id(schedule, node, "kernel output") for node in kernel.outputs),
    )


def _validate_schedule_devices(schedule: Schedule, selected_device: object) -> None:
    if not schedule.buffers:
        raise ValueError("schedule has no buffers and therefore no selected device")
    for index, buffer in enumerate(schedule.buffers):
        if _node_device(buffer.node) != selected_device:
            raise ValueError(f"schedule buffer {index} does not agree with selected device")
    for index, kernel in enumerate(schedule.kernels):
        nodes = (*kernel.inputs, *kernel.outputs)
        if any(_node_device(node) != selected_device for node in nodes):
            raise ValueError(f"schedule kernel {index} does not agree with selected device")


def _validate_external_kinds(schedule: Schedule, memory_plan: MemoryPlan) -> None:
    for logical_id in memory_plan.external_input_buffer_ids:
        node = schedule.buffers[logical_id].node
        if getattr(getattr(node, "op", None), "name", None) != GraphOp.INPUT.name:
            raise ValueError(f"memory-plan input buffer {logical_id} is not an INPUT node")
    for logical_id in memory_plan.external_constant_buffer_ids:
        node = schedule.buffers[logical_id].node
        op = getattr(getattr(node, "op", None), "name", None)
        value = getattr(node, "attrs", {}).get("value")
        if op != GraphOp.CONST.name or not isinstance(value, np.ndarray) or value.ndim == 0:
            raise ValueError(
                f"memory-plan constant buffer {logical_id} is not an immutable ndarray CONST"
            )


def _validate_memory_ownership(schedule: Schedule, memory_plan: MemoryPlan) -> None:
    external = set(memory_plan.external_input_buffer_ids) | set(
        memory_plan.external_constant_buffer_ids
    )
    lifetimes = {lifetime.buffer_id: lifetime for lifetime in memory_plan.lifetimes}
    for logical_id, buffer in enumerate(schedule.buffers):
        if logical_id in external:
            if buffer.owner is not None:
                raise ValueError(f"external buffer {logical_id} is kernel-owned in schedule")
        else:
            lifetime = lifetimes.get(logical_id)
            if lifetime is None or buffer.owner != lifetime.owner:
                raise ValueError(
                    f"owned buffer {logical_id} lifetime owner does not match schedule"
                )


def _validate_requested_outputs(schedule: Schedule, memory_plan: MemoryPlan) -> None:
    requested = tuple(
        _buffer_id(schedule, boundary.node, "requested output")
        for boundary in schedule.boundaries
        if boundary.reason is MaterializationReason.REQUESTED_OUTPUT
    )
    if requested != memory_plan.requested_output_buffer_ids:
        raise ValueError("memory-plan requested outputs do not match schedule boundaries")


def _validate_backend_device(backend: object, selected_device: object) -> None:
    backend_device = getattr(backend, "device", None)
    if backend_device is not None and backend_device != selected_device:
        raise ValueError("backend device does not agree with selected device")


def _validate_compiled_manifest(
    backend: object, manifest: CompiledProgramManifest, resource: object, device: object
) -> None:
    validator = getattr(backend, "validate_compiled_program", None)
    if callable(validator):
        validator(manifest, resource, device)


def _build_execution_plan_impl(
    schedule: Schedule,
    memory_plan: MemoryPlan,
    compiled: tuple[CompiledProgram, ...],
    *,
    backend: object,
    release_compiled_on_failure: bool,
    input_binding_modes: tuple[InputBindingMode, ...] = (),
) -> ExecutionPlan:
    """Build the default serial kernel-call plan for one selected device."""
    if type(schedule) is not Schedule:
        raise TypeError("schedule must be an exact Schedule")
    if type(memory_plan) is not MemoryPlan:
        raise TypeError("memory_plan must be an exact MemoryPlan")
    if type(compiled) is not tuple:
        raise TypeError("compiled must be a tuple of CompiledProgram records")
    if not schedule.kernels:
        raise ValueError("cannot build an execution plan for an empty schedule")
    schedule.validate()
    validate_memory_plan(memory_plan)
    if memory_plan.kernel_count != len(schedule.kernels):
        raise ValueError("memory-plan kernel count does not match schedule")
    if memory_plan.buffer_count != len(schedule.buffers):
        raise ValueError("memory-plan buffer count does not match schedule")
    selected_device = memory_plan.device
    if any(_node_device(buffer.node) != selected_device for buffer in schedule.buffers):
        raise ValueError("schedule and memory plan do not agree on one device")
    _validate_schedule_devices(schedule, selected_device)
    if memory_plan.arena.device != selected_device:
        raise ValueError("memory-plan arena does not agree with selected device")
    _validate_backend_device(backend, selected_device)
    _validate_memory_ownership(schedule, memory_plan)
    _validate_external_kinds(schedule, memory_plan)
    _validate_requested_outputs(schedule, memory_plan)

    if len(compiled) != len(schedule.kernels):
        raise ValueError("compiled program count does not match schedule kernel count")
    for index, bundle in enumerate(compiled):
        if type(bundle) is not CompiledProgram:
            raise TypeError("compiled must contain exact CompiledProgram records")
        if type(bundle.manifest) is not CompiledProgramManifest:
            raise TypeError("compiled bundle manifest must be an exact manifest record")
        if bundle.manifest.program_id != index:
            raise ValueError("compiled program IDs must equal schedule kernel indices")
        input_ids, output_ids = _kernel_buffer_ids(schedule, schedule.kernels[index])
        if bundle.manifest.input_buffer_ids != input_ids:
            raise ValueError(f"compiled manifest {index} input IDs do not match its kernel")
        if bundle.manifest.output_buffer_ids != output_ids:
            raise ValueError(f"compiled manifest {index} output IDs do not match its kernel")

        validator = getattr(backend, "validate_resource", None)
        if not callable(validator):
            raise TypeError("backend must provide callable validate_resource(resource, device)")
        try:
            validator(bundle.resource, selected_device)
            _validate_compiled_manifest(
                backend, bundle.manifest, bundle.resource, selected_device
            )
        except Exception:
            if release_compiled_on_failure:
                for owned in compiled:
                    _compile_clear(backend, owned.resource)
            raise

    input_refs = tuple(
        InputRef(logical_id, index)
        for index, logical_id in enumerate(memory_plan.external_input_buffer_ids)
    )
    constant_refs = tuple(
        ConstantRef(logical_id, index)
        for index, logical_id in enumerate(memory_plan.external_constant_buffer_ids)
    )
    placements = {item.buffer_id: item for item in memory_plan.placements}

    def resolve(logical_id: int):
        if logical_id in memory_plan.external_input_buffer_ids:
            return input_refs[memory_plan.external_input_buffer_ids.index(logical_id)]
        if logical_id in memory_plan.external_constant_buffer_ids:
            return constant_refs[memory_plan.external_constant_buffer_ids.index(logical_id)]
        placement = placements.get(logical_id)
        if placement is None:
            raise ValueError(f"compiled manifest references unknown buffer {logical_id}")
        return ArenaBufferRef(logical_id, placement.offset)

    resolved_outputs = tuple(
        resolve(logical_id) for logical_id in memory_plan.requested_output_buffer_ids
    )
    if any(type(ref) is not ArenaBufferRef for ref in resolved_outputs):
        raise ValueError("requested outputs must resolve to owned arena buffers")
    outputs = cast(tuple[ArenaBufferRef, ...], resolved_outputs)
    manifests = tuple(bundle.manifest for bundle in compiled)
    steps = tuple(
        KernelCall(
            manifest.program_id,
            tuple(resolve(logical_id) for logical_id in (
                *manifest.input_buffer_ids,
                *manifest.output_buffer_ids,
            )),
        )
        for manifest in manifests
    )
    plan = ExecutionPlan(
        input_refs,
        constant_refs,
        outputs,
        manifests,
        steps,
        input_binding_modes,
    )
    validate_execution_plan(plan, memory_plan)
    return plan


def _build_execution_plan(
    schedule: Schedule,
    memory_plan: MemoryPlan,
    compiled: tuple[CompiledProgram, ...],
    *,
    backend: object,
    release_compiled_on_failure: bool,
    input_binding_modes: tuple[InputBindingMode, ...] = (),
) -> ExecutionPlan:
    with stage("execution.plan_build"):
        plan = _build_execution_plan_impl(
            schedule,
            memory_plan,
            compiled,
            backend=backend,
            release_compiled_on_failure=release_compiled_on_failure,
            input_binding_modes=input_binding_modes,
        )
        progress("execution.plan_build", 1, 1)
    return plan


def build_execution_plan(
    schedule: Schedule,
    memory_plan: MemoryPlan,
    compiled: tuple[CompiledProgram, ...],
    *,
    backend: object,
    input_binding_modes: tuple[InputBindingMode, ...] = (),
) -> ExecutionPlan:
    """Build a plan and retain the builder's historical destructive rollback."""
    return _build_execution_plan(
        schedule,
        memory_plan,
        compiled,
        backend=backend,
        release_compiled_on_failure=True,
        input_binding_modes=input_binding_modes,
    )


def _build_execution_plan_nonowning(
    schedule: Schedule,
    memory_plan: MemoryPlan,
    compiled: tuple[CompiledProgram, ...],
    *,
    backend: object,
) -> ExecutionPlan:
    """Build/validate against borrowed resources without clearing them."""
    return _build_execution_plan(
        schedule,
        memory_plan,
        compiled,
        backend=backend,
        release_compiled_on_failure=False,
    )


def _validate_max_workers(max_workers: int | None) -> None:
    if max_workers is not None and (
        not isinstance(max_workers, int) or isinstance(max_workers, bool)
    ):
        raise TypeError("max_workers must be None or a positive integer")
    if max_workers is not None and max_workers <= 0:
        raise ValueError("max_workers must be None or a positive integer")


def _compile_clear(backend: object, resource: object) -> None:
    clearer = getattr(backend, "clear", None)
    if callable(clearer):
        try:
            clearer(resource)
        except Exception:  # noqa: BLE001 - backend cleanup must not mask compile failure
            # Cleanup must not hide the indexed compilation failure.
            return


def _compile_serial(
    kernels: tuple[LinearKernelIR, ...], backend: object
) -> tuple[CompiledProgram, ...]:
    resources: list[object] = []
    compiler = getattr(backend, "compile", None)
    if not callable(compiler):
        raise TypeError("backend must provide callable compile(kernel)")
    try:
        for index, kernel in enumerate(kernels):
            resources.append(compiler(kernel))
            progress("execution.kernel_compilation", index + 1, len(kernels))
    except Exception:
        for resource in resources:
            _compile_clear(backend, resource)
        raise
    return _wrap_compiled_results(kernels, resources, backend)


def _wrap_compiled_results(
    kernels: tuple[LinearKernelIR, ...], resources: list[object], backend: object
) -> tuple[CompiledProgram, ...]:
    """Wrap successful resources, rolling all of them back on coordinator errors."""
    try:
        bundles: list[CompiledProgram] = []
        for index in range(len(kernels)):
            manifest = CompiledProgramManifest(
                index,
                kernels[index].input_buffer_ids,
                kernels[index].output_buffer_ids,
            )
            _validate_compiled_manifest(
                backend, manifest, resources[index], getattr(backend, "device", "cpu")
            )
            bundles.append(CompiledProgram(manifest, resources[index]))
        return tuple(bundles)
    except Exception:
        # Wrapping is coordinator work, so a failure here has no worker future
        # left to reconcile.  Clear raw resources in stable kernel order; clear
        # failures are intentionally swallowed by _compile_clear.
        for index in range(len(resources)):
            _compile_clear(backend, resources[index])
        raise


def _compile_parallel(
    kernels: tuple[LinearKernelIR, ...], backend: object, worker_count: int
) -> tuple[CompiledProgram, ...]:
    compiler = getattr(backend, "compile", None)
    if not callable(compiler):
        raise TypeError("backend must provide callable compile(kernel)")
    executor = ThreadPoolExecutor(max_workers=worker_count)
    futures: dict[Future[object], int] = {
        executor.submit(compiler, kernel): index
        for index, kernel in enumerate(kernels)
    }
    results: dict[int, object] = {}
    failures: dict[int, BaseException] = {}
    try:
        for future in as_completed(futures):
            index = futures[future]
            if future.cancelled():
                continue
            try:
                results[index] = future.result()
                progress("execution.kernel_compilation", len(results), len(kernels))
            except Exception as error:  # noqa: BLE001 - backend compiler errors are opaque
                failures[index] = error
                for pending in futures:
                    if pending is not future:
                        pending.cancel()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    if failures:
        for index in sorted(results):
            _compile_clear(backend, results[index])
        raise failures[min(failures)]

    try:
        resources = [results[index] for index in range(len(kernels))]
    except Exception:
        for index in sorted(results):
            _compile_clear(backend, results[index])
        raise
    return _wrap_compiled_results(kernels, resources, backend)


def compile_kernels(
    kernels: tuple[LinearKernelIR, ...],
    backend: object,
    *,
    max_workers: int | None = None,
) -> tuple[CompiledProgram, ...]:
    """Compile validated linear kernels into coordinator-indexed bundles."""
    if type(kernels) is not tuple:
        raise TypeError("kernels must be an exact tuple of LinearKernelIR records")
    _validate_max_workers(max_workers)
    for index, kernel in enumerate(kernels):
        if type(kernel) is not LinearKernelIR:
            raise TypeError(f"kernel {index} must be an exact LinearKernelIR")
        kernel.validate()
    if not kernels:
        with stage("execution.kernel_compilation", total=0):
            progress("execution.kernel_compilation", 0, 0)
        return ()

    parallel = getattr(backend, "supports_parallel_compile", False)
    if type(parallel) is not bool:
        raise TypeError("backend supports_parallel_compile must be a bool")
    with stage("execution.kernel_compilation", total=len(kernels)):
        if not parallel or max_workers == 1:
            return _compile_serial(kernels, backend)
        worker_count = (
            min(len(kernels), max(1, os.cpu_count() or 1))
            if max_workers is None
            else min(len(kernels), max_workers)
        )
        if worker_count <= 1:
            return _compile_serial(kernels, backend)
        return _compile_parallel(kernels, backend, worker_count)


def compile_schedule(
    schedule: Schedule,
    *,
    backend: object,
    max_workers: int | None = None,
) -> tuple[CompiledProgram, ...]:
    """Schedule, linearize, and compile kernels in global schedule order."""
    policy = getattr(backend, "schedule_policy", None)
    if policy is None:
        raise ValueError("backend has no schedule policy")
    with stage("execution.global_scheduling"):
        scheduled = schedule_global(schedule, policy=policy)
        progress("execution.global_scheduling", len(scheduled), len(schedule.kernels))
    with stage("execution.linearization"):
        linear = tuple(linearize(item) for item in scheduled)
        progress("execution.linearization", len(linear), len(scheduled))
    return compile_kernels(linear, backend, max_workers=max_workers)


__all__ = ["build_execution_plan", "compile_kernels", "compile_schedule"]
