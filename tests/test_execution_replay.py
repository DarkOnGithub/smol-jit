from __future__ import annotations

import shutil

import numpy as np
import pytest

from backends.c import CBackend, CExecutionRuntime, COptions
from core import Tensor
from execution import prepare, build_execution_plan, compile_schedule
from schedule import create_schedule, plan_memory


@pytest.mark.skipif(shutil.which("clang") is None, reason="requires clang")
def test_real_replay_runs_once_per_executable_run_and_preserves_outputs() -> None:
    source = Tensor.input("execution_replay_source", (4,), dtype="float32")
    constant = np.ones(4, dtype=np.float32)
    schedule = create_schedule(source + Tensor.constant(constant), use_cache=False)
    memory_plan = plan_memory(schedule)
    backend = CBackend(COptions(clang_path=shutil.which("clang"), replay="required"))
    compiled = compile_schedule(schedule, backend=backend)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = CExecutionRuntime()
    executable = prepare(plan, schedule=schedule, runtime=runtime, memory_plan=memory_plan,
                         compiled=compiled, backend=backend, constants=(constant,))
    try:
        output = executable.run((np.arange(4, dtype=np.float32),))[0]
        assert np.asarray(output).tolist() == [1.0, 2.0, 3.0, 4.0]
        assert executable.replay_enabled
    finally:
        executable.clear()


@pytest.mark.skipif(shutil.which("clang") is None, reason="requires clang")
def test_profiled_run_bypasses_replay_and_times_each_normal_kernel() -> None:
    source = Tensor.input("execution_profile_source", (4,), dtype="float32")
    schedule = create_schedule(source + 1, use_cache=False)
    memory_plan = plan_memory(schedule)
    backend = CBackend(COptions(clang_path=shutil.which("clang"), replay="required"))
    compiled = compile_schedule(schedule, backend=backend)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    executable = prepare(plan, schedule=schedule, runtime=CExecutionRuntime(), memory_plan=memory_plan,
                         compiled=compiled, backend=backend, constants=())
    try:
        output, result = executable.run_profiled((np.arange(4, dtype=np.float32),))
        assert np.asarray(output[0]).tolist() == [1.0, 2.0, 3.0, 4.0]
        assert result.mode == "per_kernel"
        assert result.launch_count == 1
        assert len(result.kernel_ns) == 1
        assert result.kernel_ns[0].duration_ns >= 0
    finally:
        executable.clear()
