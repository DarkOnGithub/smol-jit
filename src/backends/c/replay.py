"""Deterministic, single-dispatch replay adapter for the host C backend."""

from __future__ import annotations

import ctypes
import os
import shutil
import stat
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from backends._shared import IDENTITY as _IDENTITY
from backends._shared import SYMBOL as _SYMBOL
from backends._shared import TARGET as _TARGET
from backends._shared import json_identity
from execution.ir import (
    ArenaBufferRef,
    CompiledProgram,
    ConstantRef,
    ExecutionPlan,
    InputBindingMode,
    InputRef,
    KernelCall,
)
from execution.replay import ReplayBuild, ReplayUnavailable, replay_eligibility
from schedule.ir import Schedule
from schedule.memory import MemoryPlan

from .compiler import (
    CBufferMetadata,
    CCompilationError,
    CKernelResource,
    ClangProbe,
    COptions,
    CResourceError,
    _config_identity,
    _run,
    build_clang_argv,
)

REPLAY_ABI_VERSION = "smol-c-replay-v1"
_REPLAY_SYMBOL = "replay_"


def _ref_key(ref: object) -> tuple[object, ...]:
    if type(ref) is InputRef:
        return ("input", ref.input_index, ref.logical_buffer_id)
    if type(ref) is ConstantRef:
        return ("constant", ref.constant_index, ref.logical_buffer_id)
    if type(ref) is ArenaBufferRef:
        return ("arena", ref.logical_buffer_id, ref.offset)
    raise ReplayUnavailable(f"replay encountered unsupported buffer reference {type(ref).__name__}")


def _plan_payload(plan: ExecutionPlan, compiled: tuple[CompiledProgram, ...]) -> tuple[object, ...]:
    steps: list[object] = []
    for step in plan.steps:
        if type(step) is not KernelCall:
            raise ReplayUnavailable("replay requires KernelCall-only execution steps")
        steps.append((step.program_id, tuple(_ref_key(ref) for ref in step.args)))
    manifests = tuple(
        (item.program_id, item.input_buffer_ids, item.output_buffer_ids)
        for item in plan.compiled_programs
    )
    artifacts = tuple(
        getattr(bundle.resource, "artifact_identity", "") for bundle in compiled
    )
    return (
        tuple((ref.logical_buffer_id, ref.input_index) for ref in plan.inputs),
        tuple(mode.value for mode in plan.input_binding_modes),
        tuple((ref.logical_buffer_id, ref.constant_index) for ref in plan.constants),
        tuple((ref.logical_buffer_id, ref.offset) for ref in plan.outputs),
        manifests,
        tuple(steps),
        artifacts,
    )


def _expr(ref: object) -> str:
    if type(ref) is InputRef:
        return f"inputs[{ref.input_index}]"
    if type(ref) is ConstantRef:
        return f"constants[{ref.constant_index}]"
    if type(ref) is ArenaBufferRef:
        return f"((unsigned char *)arena + {ref.offset}u)"
    raise ReplayUnavailable("replay source contains an unsupported buffer reference")


def _source(plan: ExecutionPlan, symbol: str) -> str:
    if symbol.startswith(("smol_", "SMOL_")):
        raise ReplayUnavailable("replay symbol uses a reserved backend prefix")
    lines = [
        "#include <stdint.h>",
        "#include <stddef.h>",
        "typedef int32_t (*kernel_fn)(void *const []);",
        f"int32_t {symbol}(void *const inputs[], void *const constants[], void *arena, kernel_fn const kernel_table[]) {{",
    ]
    manifests = {manifest.program_id: manifest for manifest in plan.compiled_programs}
    seen: set[int] = set()
    for step in plan.steps:
        if type(step) is not KernelCall:
            raise ReplayUnavailable("replay requires KernelCall-only execution steps")
        manifest = manifests.get(step.program_id)
        if manifest is None or step.program_id in seen:
            raise ReplayUnavailable(
                f"replay has an invalid or duplicate program {step.program_id}"
            )
        seen.add(step.program_id)
        expressions = ", ".join(_expr(ref) for ref in step.args)
        count = max(1, len(step.args))
        initializer = expressions if expressions else "(void *)0"
        lines += [
            f"    void *args_{manifest.program_id}[{count}] = {{ {initializer} }};",
            f"    int32_t status_{manifest.program_id} = kernel_table[{manifest.program_id}](args_{manifest.program_id});",
            f"    if (status_{manifest.program_id} != 0) return status_{manifest.program_id};",
        ]
    if seen != set(manifests):
        raise ReplayUnavailable("replay plan steps do not cover every compiled program")
    lines += ["    return 0;", "}", ""]
    return "\n".join(lines)


def _metadata(schedule: Schedule, logical_id: int) -> CBufferMetadata:
    spec = schedule.buffers[logical_id].node.spec
    shape = tuple(spec.shape)
    extent = 1
    for item in shape:
        extent *= item
    return CBufferMetadata(logical_id, spec.dtype, shape=shape, extent=extent)


@dataclass(frozen=True, slots=True)
class CReplayResource:
    device: str = "cpu"
    symbol: str = ""
    abi_version: str = REPLAY_ABI_VERSION
    input_count: int = 0
    constant_count: int = 0
    arena_size_bytes: int = 0
    function_table_length: int = 0
    input_buffers: tuple[CBufferMetadata, ...] = ()
    constant_buffers: tuple[CBufferMetadata, ...] = ()
    kernel_artifact_identities: tuple[str, ...] = ()
    manifest_signature: tuple[tuple[int, tuple[int, ...], tuple[int, ...]], ...] = ()
    plan_identity: str = ""
    compiler_identity: str = ""
    target: str = ""
    fast_math: bool = True
    config_identity: str = ""
    artifact_identity: str = ""
    artifact_path: str | None = None
    artifact_dir: str | None = None
    function_table: tuple[int, ...] = ()
    library: object | None = field(default=None, repr=False, compare=False)
    callable: object | None = field(default=None, repr=False, compare=False)
    _closed: bool = field(default=False, repr=False, compare=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    parallelized: bool = False
    input_binding_modes: tuple[InputBindingMode, ...] = ()

    @property
    def closed(self) -> bool:
        return self._closed

    def validate(self, kernels: tuple[CompiledProgram, ...] | None = None) -> None:
        if type(self) is not CReplayResource:
            raise ValueError("replay resource must be exact CReplayResource")
        if self.device != "cpu" or self.abi_version != REPLAY_ABI_VERSION:
            raise ValueError("replay resource device or ABI mismatch")
        if type(self.parallelized) is not bool:
            raise ValueError("replay parallelized metadata is invalid")
        if type(self.fast_math) is not bool:
            raise ValueError("replay fast-math metadata is invalid")
        if not self.target or not _TARGET.fullmatch(self.target):
            raise ValueError("replay compiler metadata is invalid")
        if type(self.arena_size_bytes) is not int or self.arena_size_bytes < 0:
            raise ValueError("replay arena size is invalid")
        if self.closed or not callable(self.callable):
            raise ValueError("replay callable has been released")
        if getattr(self.callable, "restype", None) is not ctypes.c_int32 or tuple(
            getattr(self.callable, "argtypes", ()) or ()
        ) != (
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ):
            raise ValueError("replay callable has the wrong ABI")
        if (
            self.input_count < 0
            or self.constant_count < 0
            or self.function_table_length < 0
        ):
            raise ValueError("replay binding counts are invalid")
        if (
            self.input_count != len(self.input_buffers)
            or self.constant_count != len(self.constant_buffers)
        ):
            raise ValueError("replay binding metadata counts disagree")
        modes = self.input_binding_modes or (
            InputBindingMode.STAGED,
        ) * self.input_count
        if len(modes) != self.input_count or any(
            type(mode) is not InputBindingMode for mode in modes
        ):
            raise ValueError("replay input binding modes are invalid")
        if (
            self.function_table_length != len(self.function_table)
            or self.function_table_length != len(self.kernel_artifact_identities)
        ):
            raise ValueError("replay function table length disagrees")
        if len(self.manifest_signature) != self.function_table_length:
            raise ValueError("replay manifest table length disagrees")
        if tuple(item[0] for item in self.manifest_signature) != tuple(
            range(self.function_table_length)
        ):
            raise ValueError("replay manifest program IDs are not table ordered")
        if any(type(address) is not int or address <= 0 for address in self.function_table):
            raise ValueError("replay function table contains an invalid address")
        if not _SYMBOL.fullmatch(self.symbol):
            raise ValueError("replay symbol is invalid")
        if not all(
            isinstance(item, str) and item for item in self.kernel_artifact_identities
        ):
            raise ValueError("replay borrowed artifact identities are incomplete")
        if not self.symbol or not self.plan_identity or not self.artifact_identity:
            raise ValueError("replay identity metadata is incomplete")
        if not _IDENTITY.fullmatch(self.plan_identity) or not _IDENTITY.fullmatch(
            self.artifact_identity
        ) or not _IDENTITY.fullmatch(self.config_identity):
            raise ValueError("replay identity metadata is invalid")
        for metadata in (*self.input_buffers, *self.constant_buffers):
            if type(metadata) is not CBufferMetadata or metadata.dtype is None:
                raise ValueError("replay buffer metadata is incomplete")
        if kernels is not None:
            if len(kernels) != self.function_table_length:
                raise ValueError("replay kernel table count mismatch")
            expected_parallelized = any(
                getattr(bundle.resource, "parallelized", False) for bundle in kernels
            )
            if self.parallelized != expected_parallelized:
                raise ValueError("replay parallelized metadata disagrees with borrowed kernels")
            for index, bundle in enumerate(kernels):
                resource = bundle.resource
                if type(resource) is not CKernelResource:
                    raise ValueError("replay borrowed resource type mismatch")
                checked = cast(CKernelResource, resource)
                checked.validate()
                if checked.artifact_identity != self.kernel_artifact_identities[index]:
                    raise ValueError("replay borrowed artifact identity mismatch")
                address = ctypes.cast(cast(Any, checked.callable), ctypes.c_void_p).value or 0
                if address != self.function_table[index]:
                    raise ValueError("replay borrowed function table mismatch")

    def clear(self) -> None:
        with self._lock:
            if self._closed:
                return
            object.__setattr__(self, "_closed", True)
            object.__setattr__(self, "callable", None)
            object.__setattr__(self, "library", None)
            object.__setattr__(self, "function_table", ())
            if self.artifact_dir:
                shutil.rmtree(self.artifact_dir, ignore_errors=True)

    def validate_replay(
        self, plan: ExecutionPlan | None = None, compiled: tuple[CompiledProgram, ...] | None = None
    ) -> None:
        self.validate(compiled)
        if plan is not None and self.manifest_signature != tuple(
            (item.program_id, item.input_buffer_ids, item.output_buffer_ids)
            for item in plan.compiled_programs
        ):
            raise ValueError("replay manifest identity does not match the execution plan")
        if plan is not None:
            captured_modes = self.input_binding_modes or (
                InputBindingMode.STAGED,
            ) * self.input_count
            if captured_modes != plan.input_binding_modes:
                raise ValueError("replay input binding modes do not match the execution plan")


def build_c_replay(
    plan: ExecutionPlan,
    compiled: tuple[CompiledProgram, ...],
    *,
    schedule: Schedule,
    options: COptions,
    memory_plan: MemoryPlan | None = None,
) -> ReplayBuild:
    reason = replay_eligibility(plan)
    if reason is not None:
        raise ReplayUnavailable(reason)
    if memory_plan is None:
        raise ReplayUnavailable("replay requires the selected memory plan")
    if len(compiled) != len(plan.compiled_programs):
        raise ReplayUnavailable(
            "replay compiled program count does not match the execution plan"
        )
    if not compiled:
        raise ReplayUnavailable("replay requires at least one compiled kernel")
    manifest_ids = tuple(item.program_id for item in plan.compiled_programs)
    if manifest_ids != tuple(range(len(manifest_ids))):
        raise ReplayUnavailable("replay manifest program IDs are not table ordered")
    step_ids = tuple(step.program_id for step in plan.steps if type(step) is KernelCall)
    if len(step_ids) != len(set(step_ids)) or set(step_ids) != set(manifest_ids):
        raise ReplayUnavailable("replay steps do not provide one valid call per program")
    expected_config = _config_identity(options)
    first = compiled[0].resource
    if type(first) is not CKernelResource:
        raise ReplayUnavailable("replay requires exact C kernel resources")
    compiler_identity = first.compiler_identity
    parts = compiler_identity.split("|", 2)
    if len(parts) != 3:
        raise ReplayUnavailable("replay kernel compiler identity is invalid")
    probe = ClangProbe(parts[0], parts[1], first.target)
    if options.target is not None and first.target != options.target:
        raise ReplayUnavailable("replay borrowed kernel disagrees with selected compiler configuration")
    for bundle in compiled:
        if type(bundle.resource) is not CKernelResource:
            raise ReplayUnavailable("replay requires exact C kernel resources")
        try:
            bundle.resource.validate()
        except CResourceError as error:
            raise ReplayUnavailable("replay borrowed kernel resource validation failed") from error
        kernel_resource = cast(CKernelResource, bundle.resource)
        configuration_matches = (
            kernel_resource.compiler_identity == compiler_identity
            and kernel_resource.target == first.target
            and kernel_resource.fast_math == options.fast_math
            and kernel_resource.config_identity == expected_config
        )
        if not configuration_matches:
            raise ReplayUnavailable(
                "replay borrowed kernel disagrees with selected compiler configuration"
            )
    payload = _plan_payload(plan, compiled)
    plan_identity = json_identity(
        (payload, probe.identity, _config_identity(options), REPLAY_ABI_VERSION)
    )
    symbol = _REPLAY_SYMBOL + plan_identity[:24]
    source = _source(plan, symbol)
    artifact_identity = json_identity(
        (source, plan_identity, probe.identity, _config_identity(options))
    )
    directory = tempfile.mkdtemp(prefix="smol-c-replay-")
    resource: CReplayResource | None = None
    try:
        os.chmod(directory, stat.S_IRWXU)
        root = Path(directory)
        source_path = root / "replay.c"
        library_path = root / "replay.so"
        source_path.write_text(source, encoding="utf-8")
        argv = build_clang_argv(options, probe, source_path, library_path)
        result = _run(list(argv), timeout=options.timeout, cwd=directory)
        if result.returncode:
            raise CCompilationError(
                "clang failed while compiling C23 replay",
                argv=tuple(argv),
                stdout=result.stdout,
                stderr=result.stderr,
                returncode=result.returncode,
            )
        try:
            library = ctypes.CDLL(str(library_path))
            function = getattr(library, symbol)
            function.restype = ctypes.c_int32
            function.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            ]
        except (OSError, AttributeError) as error:
            library = None
            raise CCompilationError("compiled replay library could not be loaded", argv=tuple(argv)) from error
        table = tuple(
            ctypes.cast(
                cast(Any, cast(CKernelResource, bundle.resource).callable), ctypes.c_void_p
            ).value
            or 0
            for bundle in compiled
        )
        resource = CReplayResource(
            symbol=symbol,
            input_count=len(plan.inputs),
            constant_count=len(plan.constants),
            arena_size_bytes=memory_plan.arena.size_bytes,
            function_table_length=len(table),
            input_buffers=tuple(_metadata(schedule, ref.logical_buffer_id) for ref in plan.inputs),
            constant_buffers=tuple(_metadata(schedule, ref.logical_buffer_id) for ref in plan.constants),
            input_binding_modes=plan.input_binding_modes,
            kernel_artifact_identities=tuple(
                cast(CKernelResource, bundle.resource).artifact_identity for bundle in compiled
            ),
            manifest_signature=tuple(
                (item.program_id, item.input_buffer_ids, item.output_buffer_ids)
                for item in plan.compiled_programs
            ),
            plan_identity=plan_identity,
            compiler_identity=probe.identity,
            target=probe.target,
            fast_math=options.fast_math,
            config_identity=_config_identity(options),
            artifact_identity=artifact_identity,
            artifact_path=str(library_path),
            artifact_dir=directory,
            function_table=table,
            library=library,
            callable=function,
            parallelized=any(
                cast(CKernelResource, bundle.resource).parallelized for bundle in compiled
            ),
        )
        try:
            resource.validate_replay(plan, compiled)
        except (ValueError, CResourceError) as error:
            raise ReplayUnavailable("replay resource validation failed") from error
        return ReplayBuild(resource)
    except Exception:
        if resource is not None:
            resource.clear()
        else:
            shutil.rmtree(directory, ignore_errors=True)
        raise


__all__ = ["REPLAY_ABI_VERSION", "CReplayResource", "build_c_replay"]
