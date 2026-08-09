from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from backends.c import CBackend, CExecutionRuntime, CKernelResource, COptions
from backends.c import compiler as c_compiler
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

    source = Tensor.input("subprocess_openmp_source", (1_000_000,), dtype="float32")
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
    values = np.arange(1_000_000, dtype=np.float32)
    try:
        output = np.asarray(executable.run((values,))[0])
        try:
            runtime.launch(resource, (values, values))
        except ValueError as error:
            assert "input/output" in str(error)
        else:
            raise AssertionError("parallel normal alias was not rejected")
    finally:
        executable.clear()
    print(json.dumps([float(output[0]), float(output[-1]), int(np.count_nonzero(output != values + 1))]))
    """
)


def _run_subprocess(threads: int) -> list[float]:
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = str(threads)
    result = subprocess.run([sys.executable, "-c", _RUNNER], check=True, cwd=os.getcwd(), env=environment, text=True, capture_output=True)
    return __import__("json").loads(result.stdout)


_RANKED_RUNNER = textwrap.dedent(
    """
    import json
    import numpy as np
    import shutil
    from backends.c import CBackend, CExecutionRuntime, COptions
    from core import Tensor
    from execution import build_execution_plan, compile_schedule, prepare
    from schedule import create_schedule, plan_memory

    backend = CBackend(COptions(clang_path=shutil.which("clang"), replay="off"))
    observed = {}
    for shape in ((1_000, 1_000), (100, 100, 100)):
        source = Tensor.input("canonical_openmp_" + "_".join(map(str, shape)), shape, dtype="float32")
        schedule = create_schedule(source + 1, use_cache=False)
        compiled = compile_schedule(schedule, backend=backend)
        assert len(compiled) == 1
        resource = compiled[0].resource
        assert resource.parallelized
        assert resource.source.count("#pragma omp parallel for") == 1
        assert "const float *restrict in_0" in resource.source
        assert "float *restrict out_1" in resource.source
        lines = resource.source.splitlines()
        pragma = next(index for index, line in enumerate(lines) if "#pragma omp parallel for" in line)
        loops = [line for line in lines[pragma:] if line.strip().startswith("for (")]
        assert len(loops) == len(shape)
        assert lines[pragma + 1].strip().startswith("for (")

        memory_plan = plan_memory(schedule)
        plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
        runtime = CExecutionRuntime()
        executable = prepare(plan, schedule=schedule, runtime=runtime, memory_plan=memory_plan,
                             compiled=compiled, backend=backend, constants=())
        values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        try:
            repeated = []
            for _ in range(3):
                output = np.asarray(executable.run((values,))[0])
                repeated.append(
                    [
                        float(output.flat[0]),
                        float(output.flat[-1]),
                        int(np.count_nonzero(output != values + 1)),
                    ]
                )
            observed["x".join(map(str, shape))] = repeated
        finally:
            executable.clear()
    print(json.dumps(observed))
    """
)


def _run_ranked_subprocess(threads: int) -> dict[str, list[list[float]]]:
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = str(threads)
    result = subprocess.run(
        [sys.executable, "-c", _RANKED_RUNNER],
        check=True,
        cwd=os.getcwd(),
        env=environment,
        text=True,
        capture_output=True,
    )
    return __import__("json").loads(result.stdout)


_REDUCTION_RUNNER = textwrap.dedent(
    """
    import json
    import numpy as np
    import shutil
    from backends.c import CBackend, CExecutionRuntime, COptions
    from core import Tensor
    from execution import build_execution_plan, compile_schedule, prepare
    from schedule import create_schedule, plan_memory

    backend = CBackend(COptions(clang_path=shutil.which("clang"), replay="off"))
    source = Tensor.input("openmp_reduction_source", (1_000, 1_000, 2), dtype="float32")
    observed = {}
    values = np.arange(2_000_000, dtype=np.float32).reshape(1_000, 1_000, 2)
    for name, result in (("sum", source.sum(2)), ("max", source.max(2))):
        schedule = create_schedule(result, use_cache=False)
        compiled = compile_schedule(schedule, backend=backend)
        resource = compiled[0].resource
        assert resource.parallelized
        assert "omp reduction" not in resource.source
        memory_plan = plan_memory(schedule)
        plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
        executable = prepare(plan, schedule=schedule, runtime=CExecutionRuntime(), memory_plan=memory_plan,
                             compiled=compiled, backend=backend, constants=())
        try:
            output = np.asarray(executable.run((values,))[0])
            expected = values.sum(2) if name == "sum" else values.max(2)
            observed[name] = [
                float(output.flat[0]),
                float(output.flat[-1]),
                int(np.count_nonzero(output != expected)),
            ]
        finally:
            executable.clear()
    print(json.dumps(observed))
    """
)


def _run_reduction_subprocess(threads: int) -> dict[str, list[list[float]]]:
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = str(threads)
    result = subprocess.run(
        [sys.executable, "-c", _REDUCTION_RUNNER],
        check=True,
        cwd=os.getcwd(),
        env=environment,
        text=True,
        capture_output=True,
    )
    return __import__("json").loads(result.stdout)


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_automatic_openmp_matches_expected_output_under_one_two_and_four_threads() -> None:
    expected = [1.0, 1_000_000.0, 0]
    for threads in (1, 2, 4, 8):
        assert _run_subprocess(threads) == pytest.approx(expected)


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_canonical_two_and_three_dimensional_openmp_matches_numpy_repeatedly() -> None:
    expected = {
        "1000x1000": [1.0, 1_000_000.0, 0],
        "100x100x100": [1.0, 1_000_000.0, 0],
    }
    for threads in (1, 2, 4, 8):
        observed = _run_ranked_subprocess(threads)
        assert observed == {key: [value, value, value] for key, value in expected.items()}


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_private_sum_and_max_reductions_match_numpy_under_bounded_thread_counts() -> None:
    expected = {"sum": [1.0, 3_999_997.0, 0], "max": [1.0, 1_999_999.0, 0]}
    for threads in (1, 2, 4, 8):
        assert _run_reduction_subprocess(threads) == expected


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_parallel_resource_uses_openmp_compiler_flag() -> None:
    probe = c_compiler.probe_clang(CLANG)
    argv = c_compiler.build_clang_argv(
        COptions(clang_path=CLANG), probe, Path("kernel.c"), Path("kernel.so"), parallelized=True
    )
    assert "-fopenmp" in argv


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_canonical_two_dimensional_candidate_compiles_with_one_outer_pragma() -> None:
    source = Tensor.input("canonical_openmp_2d", (1_000, 1_000), dtype="float32")
    schedule = create_schedule(source + 1, use_cache=False)
    backend = CBackend(COptions(clang_path=CLANG, replay="off"))
    compiled = compile_schedule(schedule, backend=backend)
    resource = cast(CKernelResource, compiled[0].resource)
    assert resource.parallelized
    assert resource.source.count("#pragma omp parallel for") == 1
    assert "const float *restrict in_0" in resource.source
    assert "float *restrict out_1" in resource.source
    assert resource.source.count("for (int64_t") == 2
    memory_plan = plan_memory(schedule)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    executable = prepare(plan, schedule=schedule, runtime=CExecutionRuntime(), memory_plan=memory_plan,
                         compiled=compiled, backend=backend, constants=())
    try:
        output = np.asarray(executable.run((np.ones((1_000, 1_000), dtype=np.float32),))[0])
        assert np.array_equal(output, np.full((1_000, 1_000), 2.0, dtype=np.float32))
    finally:
        executable.clear()


@pytest.mark.skipif(CLANG is None, reason="requires clang")
def test_outer_output_loop_parallelizes_around_private_reduction() -> None:
    source = Tensor.input("serial_reduction", (1_000, 1_000, 2), dtype="float32")
    schedule = create_schedule(source.sum(1), use_cache=False)
    backend = CBackend(COptions(clang_path=CLANG, replay="off"))
    compiled = compile_schedule(schedule, backend=backend)
    resources = [cast(CKernelResource, item.resource) for item in compiled]
    try:
        assert len(resources) == 1
        assert resources[0].parallelized
        assert resources[0].source.count("#pragma omp parallel for") == 1
        assert "omp reduction" not in resources[0].source
        assert "float acc_" in resources[0].source
    finally:
        for resource in resources:
            resource.clear()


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
