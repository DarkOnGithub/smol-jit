from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from backends.c import CBackend, CExecutionRuntime, CKernelResource, COptions
from core import Tensor
from execution import build_execution_plan, compile_schedule, prepare
from schedule import create_schedule, plan_memory


CLANG = shutil.which("clang")


_RUNNER = textwrap.dedent(
    """
    import json
    import numpy as np
    import shutil
    from backends.c import CBackend, CExecutionRuntime, COptions
    from core import Tensor
    from execution import build_execution_plan, compile_schedule, prepare
    from schedule import create_schedule, plan_memory

    source = Tensor.input("subprocess_openmp_source", (128,), dtype="float32")
    schedule = create_schedule(source + 1, use_cache=False)
    backend = CBackend(COptions(clang_path=shutil.which("clang"), replay="off"))
    compiled = compile_schedule(schedule, backend=backend)
    resource = compiled[0].resource
    assert resource.parallelized
    memory_plan = plan_memory(schedule)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = CExecutionRuntime()
    executable = prepare(plan, schedule=schedule, runtime=runtime, memory_plan=memory_plan,
                         compiled=compiled, backend=backend, constants=())
    values = np.arange(128, dtype=np.float32)
    try:
        output = np.asarray(executable.run((values,))[0]).tolist()
        try:
            runtime.launch(resource, (values, values))
        except ValueError as error:
            assert "input/output" in str(error)
        else:
            raise AssertionError("parallel normal alias was not rejected")
    finally:
        executable.clear()
    print(json.dumps(output))
    """
)


def _run_subprocess(threads: int) -> list[float]:
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = str(threads)
    result = subprocess.run([sys.executable, "-c", _RUNNER], check=True, cwd=os.getcwd(), env=environment, text=True, capture_output=True)
    return __import__("json").loads(result.stdout)


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_automatic_openmp_matches_expected_output_under_one_two_and_four_threads() -> None:
    expected = [float(index + 1) for index in range(128)]
    for threads in (1, 2, 4):
        assert _run_subprocess(threads) == pytest.approx(expected)


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_illegal_two_dimensional_candidate_compiles_without_parallel_pragma() -> None:
    source = Tensor.input("illegal_openmp_2d", (4, 8), dtype="float32")
    schedule = create_schedule(source + 1, use_cache=False)
    backend = CBackend(COptions(clang_path=CLANG, replay="off"))
    compiled = compile_schedule(schedule, backend=backend)
    resource = compiled[0].resource
    assert not resource.parallelized
    assert "#pragma omp parallel for" not in resource.source
    memory_plan = plan_memory(schedule)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    executable = prepare(plan, schedule=schedule, runtime=CExecutionRuntime(), memory_plan=memory_plan,
                         compiled=compiled, backend=backend, constants=())
    try:
        output = np.asarray(executable.run((np.ones((4, 8), dtype=np.float32),))[0])
        assert np.array_equal(output, np.full((4, 8), 2.0, dtype=np.float32))
    finally:
        executable.clear()


def test_parallelized_resource_retains_alias_safety() -> None:
    function_type = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p))
    function = function_type(lambda _buffers: 0)
    function.restype = ctypes.c_int32
    function.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    from backends.c import CBufferMetadata
    resource = CKernelResource(symbol="kernel", input_buffers=(CBufferMetadata(0, np.dtype("float32"), extent=1),),
                                output_buffers=(CBufferMetadata(1, np.dtype("float32"), extent=1),),
                                compiler_identity="clang|test|native", target="native",
                                config_identity=__import__("backends.c.compiler", fromlist=["_config_identity"])._config_identity(COptions()),
                                artifact_identity="1" * 64, callable=function,
                                source="#pragma omp parallel for\n", parallelized=True)
    with pytest.raises(ValueError, match="input/output"):
        CExecutionRuntime().launch(resource, (np.zeros(1, np.float32),) * 2)
    resource.clear()
