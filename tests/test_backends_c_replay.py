from __future__ import annotations

import ctypes
import shutil
from typing import cast

import numpy as np
import pytest

from backends.c import CBackend, CExecutionRuntime, COptions, CReplayResource
from backends.c.replay import _source
from execution import ArenaBufferRef, CompiledProgram, CompiledProgramManifest, ConstantRef, ExecutionPlan, InputRef, KernelCall, LaunchError
from core import Tensor
from schedule import create_schedule, plan_memory


def test_replay_source_is_static_and_uses_ordered_bindings() -> None:
    plan = ExecutionPlan(
        (InputRef(0, 0),), (ConstantRef(1, 0),), (ArenaBufferRef(2, 32),),
        (CompiledProgramManifest(0, (0, 1), (2,)),),
        (KernelCall(0, (InputRef(0, 0), ConstantRef(1, 0), ArenaBufferRef(2, 32))),),
    )
    source = _source(plan, "replay_test")
    assert "inputs[0]" in source and "constants[0]" in source
    assert "((unsigned char *)arena + 32u)" in source
    assert "kernel_table[0]" in source and "0x" not in source
    assert "#pragma omp" not in source
    assert "smol_" not in source and "SMOL_" not in source


@pytest.mark.skipif(shutil.which("clang") is None, reason="requires clang")
def test_replay_identity_and_function_table_are_deterministic() -> None:
    source = Tensor.input("replay_identity", (4,), dtype="float32")
    schedule = create_schedule(source + 1, use_cache=False)
    memory_plan = plan_memory(schedule)
    backend = CBackend(COptions(clang_path=shutil.which("clang"), replay="required"))
    from execution import build_execution_plan, compile_schedule
    compiled = compile_schedule(schedule, backend=backend)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    first = backend.build_replay(plan, compiled, schedule=schedule, memory_plan=memory_plan)
    second = backend.build_replay(plan, compiled, schedule=schedule, memory_plan=memory_plan)
    left = cast(CReplayResource, first.resource)
    right = cast(CReplayResource, second.resource)
    assert type(left) is CReplayResource and type(right) is CReplayResource
    assert left.symbol.startswith("replay_") and "smol_" not in left.symbol
    assert left.plan_identity == right.plan_identity
    assert left.artifact_identity == right.artifact_identity
    left.validate(compiled)
    right.validate(compiled)
    backend.clear_replay(left)
    backend.clear_replay(right)
    for bundle in compiled:
        backend.clear(bundle.resource)


@pytest.mark.skipif(shutil.which("clang") is None, reason="requires clang")
def test_replay_runs_once_and_normal_resources_remain_usable() -> None:
    source = Tensor.input("replay_run", (4,), dtype="float32")
    schedule = create_schedule(source + 1, use_cache=False)
    memory_plan = plan_memory(schedule)
    backend = CBackend(COptions(clang_path=shutil.which("clang"), replay="required"))
    from execution import build_execution_plan, compile_schedule, prepare
    compiled = compile_schedule(schedule, backend=backend)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = CExecutionRuntime()
    executable = prepare(plan, schedule=schedule, runtime=runtime, memory_plan=memory_plan,
                         compiled=compiled, backend=backend, constants=())
    try:
        result = executable.run((np.arange(4, dtype=np.float32),))[0]
        assert np.asarray(result).tolist() == [1.0, 2.0, 3.0, 4.0]
        assert executable.replay_enabled
    finally:
        executable.clear()
