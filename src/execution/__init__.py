"""Stable public execution-plan records and construction seam."""

from .builder import build_execution_plan, compile_kernels, compile_schedule
from .errors import LaunchError
from .replay import Replay, ReplayBuild, ReplayResource, ReplayUnavailable, replay_eligibility
from .profiling import KernelTiming, NativeTiming, ProfileResult, ProfilingUnavailable
from .ir import (
    ArenaBufferRef,
    BufferCopy,
    BufferRef,
    CompiledProgram,
    CompiledProgramManifest,
    ConstantRef,
    ExecutionPlan,
    ExecutionStep,
    InputRef,
    KernelCall,
    Synchronize,
    render_execution_plan,
    validate_execution_plan,
)
from .runtime import (
    CompiledProgramResource,
    Executable,
    ExecutionRuntime,
    ExternalBuffer,
    PhysicalArena,
    PhysicalBuffer,
    prepare,
)

__all__ = [
    "ArenaBufferRef",
    "BufferCopy",
    "BufferRef",
    "CompiledProgram",
    "CompiledProgramManifest",
    "CompiledProgramResource",
    "ConstantRef",
    "Executable",
    "ExecutionPlan",
    "ExecutionRuntime",
    "ExecutionStep",
    "ExternalBuffer",
    "InputRef",
    "KernelCall",
    "LaunchError",
    "KernelTiming",
    "NativeTiming",
    "PhysicalArena",
    "PhysicalBuffer",
    "ReplayBuild",
    "Replay",
    "ReplayResource",
    "ReplayUnavailable",
    "ProfileResult",
    "ProfilingUnavailable",
    "Synchronize",
    "build_execution_plan",
    "compile_kernels",
    "compile_schedule",
    "prepare",
    "render_execution_plan",
    "replay_eligibility",
    "validate_execution_plan",
]
