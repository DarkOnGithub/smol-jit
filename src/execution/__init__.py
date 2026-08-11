"""Stable public execution-plan records and construction seam."""

from .builder import build_execution_plan, compile_kernels, compile_schedule
from .errors import LaunchError
from .ir import (
    ArenaBufferRef,
    BufferCopy,
    BufferRef,
    CompiledProgram,
    CompiledProgramManifest,
    ConstantRef,
    ExecutionPlan,
    ExecutionStep,
    InputBindingMode,
    InputRef,
    KernelCall,
    Synchronize,
    render_execution_plan,
    validate_execution_plan,
)
from .profiling import KernelTiming, NativeTiming, ProfileResult, ProfilingUnavailable
from .replay import (
    ReplayBuild,
    ReplayUnavailable,
    replay_eligibility,
)
from .runtime import (
    CompiledProgramResource,
    Executable,
    ExecutionRuntime,
    ExternalBuffer,
    PhysicalArena,
    PhysicalBuffer,
    PreparedProgramSet,
    prepare,
    prepare_program_set,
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
    "InputBindingMode",
    "InputRef",
    "KernelCall",
    "KernelTiming",
    "LaunchError",
    "NativeTiming",
    "PhysicalArena",
    "PhysicalBuffer",
    "PreparedProgramSet",
    "ProfileResult",
    "ProfilingUnavailable",
    "ReplayBuild",
    "ReplayUnavailable",
    "Synchronize",
    "build_execution_plan",
    "compile_kernels",
    "compile_schedule",
    "prepare",
    "prepare_program_set",
    "render_execution_plan",
    "replay_eligibility",
    "validate_execution_plan",
]
