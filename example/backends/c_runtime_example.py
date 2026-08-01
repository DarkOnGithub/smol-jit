"""Compile and run the shared graph catalog with the host C backend.

Run ``python example/backends/c_runtime_example.py`` for every graph, or pass
one or more ``--case`` options to run selected graphs.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from backends.c import (  # noqa: E402
    CBackend,
    CExecutionRuntime,
    COptions,
    CToolchainError,
    discover_clang,
)
from example.kernels import CASES  # noqa: E402
from execution import (  # noqa: E402
    ExecutionPlan,
    build_execution_plan,
    compile_schedule,
    prepare,
)
from schedule import Schedule, create_schedule, plan_memory  # noqa: E402


def _inputs(plan: ExecutionPlan, schedule: Schedule) -> tuple[np.ndarray, ...]:
    """Make small, deterministic float32 inputs in plan.inputs order."""
    values = []
    for input_index, reference in enumerate(plan.inputs):
        shape = schedule.buffers[reference.logical_buffer_id].node.spec.shape
        size = int(np.prod(shape, dtype=np.int64))
        value = np.linspace(-0.25, 0.25, size, dtype=np.float32).reshape(shape)
        values.append(value + np.float32(0.05 * input_index))
    return tuple(values)


def _gelu(value: np.ndarray) -> np.ndarray:
    cube = value * value * value
    inner = np.float32(0.7978845608028654) * (value + np.float32(0.044715) * cube)
    magnitude = np.maximum(inner, -inner)
    decay = np.exp(np.float32(-2) * magnitude)
    tanh = np.where(inner >= 0, 1, -1) * (1 - decay) / (1 + decay)
    return np.float32(0.5) * value * (1 + tanh)


def _softmax(value: np.ndarray) -> np.ndarray:
    shifted = value - np.max(value, axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / np.sum(exponent, axis=-1, keepdims=True, dtype=np.float32)


def _expected(case: str, inputs: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    """Return the NumPy reference for the supported catalog cases."""
    if case == "linear_bias_gelu":
        x, weight, bias = inputs
        return (_gelu(x @ weight.T + bias),)
    if case == "softmax":
        (x,) = inputs
        return (_softmax(x),)
    if case == "rmsnorm":
        x, weight = inputs
        scale = 1 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(1e-6))
        return (x * scale * weight,)
    if case == "layernorm":
        x, weight, bias = inputs
        mean = np.mean(x, axis=-1, keepdims=True)
        centered = x - mean
        variance = np.mean(centered * centered, axis=-1, keepdims=True)
        return (centered / np.sqrt(variance + np.float32(1e-5)) * weight + bias,)
    if case == "elementwise_fanout":
        (x,) = inputs
        shared = np.maximum(x + 1, 0)
        return shared * 2, shared + 3
    if case == "incompatible_fanout":
        (x,) = inputs
        producer = x + 1
        return (
            np.sum(producer, axis=1, dtype=np.float32),
            np.max(producer, axis=0),
        )
    if case == "broadcast_view_chain":
        x, bias = inputs
        transformed = (x.reshape(6, 4) + bias).reshape(2, 3, 4)
        return (np.exp(transformed.transpose(0, 2, 1)),)
    if case == "multi_reduction_epilogue":
        x, y = inputs
        left = np.sum(x * x, axis=1, dtype=np.float32)
        right = np.sum(y + 1, axis=1, dtype=np.float32)
        return (np.maximum(left + right, 0),)
    if case == "attention":
        query, key, value = inputs
        scale = np.float32(1 / np.sqrt(8))
        scores = (query @ key.transpose(0, 2, 1)) * scale
        return (_softmax(scores) @ value,)
    if case == "masked_attention":
        query, key, value = inputs
        scale = np.float32(1 / np.sqrt(8))
        scores = (query @ key.transpose(0, 2, 1)) * scale
        rows = np.arange(4, dtype=np.int64).reshape(1, 4, 1)
        cols = np.arange(4, dtype=np.int64).reshape(1, 1, 4)
        masked = np.where(cols <= rows, scores, np.float32(-np.inf))
        return (_softmax(masked) @ value,)
    if case == "transformer_fragment":
        x, wq, wk, wv, wo, w1, w2 = inputs
        scale = np.float32(1 / np.sqrt(8))
        query = x @ wq.T
        key = x @ wk.T
        value = x @ wv.T
        scores = (query @ key.transpose(0, 2, 1)) * scale
        attention = _softmax(scores) @ value
        projected = attention @ wo.T
        mlp = _gelu(x @ w1.T) @ w2.T
        return projected, mlp
    raise ValueError(f"no NumPy reference is registered for {case}")


def _validate_outputs(
    case: str, actual: tuple[object, ...], expected: tuple[np.ndarray, ...]
) -> None:
    if len(actual) != len(expected):
        raise AssertionError(
            f"{case}: expected {len(expected)} outputs, received {len(actual)}"
        )
    for index, (actual_value, expected_value) in enumerate(zip(actual, expected)):
        actual_array = np.asarray(actual_value)
        if actual_array.shape != expected_value.shape:
            raise AssertionError(
                f"{case}: output[{index}] shape {actual_array.shape} != "
                f"{expected_value.shape}"
            )
        np.testing.assert_allclose(
            actual_array,
            expected_value,
            rtol=3e-4,
            atol=3e-5,
            err_msg=f"{case}: output[{index}] differs from NumPy reference",
        )


def _run_case(
    name: str, builder: Callable[[], object], clang_path: str
) -> tuple[str, tuple[tuple[int, int], ...]]:
    print(f"\n=== Case: {name} ===")
    executable = None
    try:
        outputs = builder()
        schedule = create_schedule(outputs, use_cache=False)
        memory_plan = plan_memory(schedule)
        backend = CBackend(COptions(clang_path=clang_path, replay="off"))
        compiled = compile_schedule(schedule, backend=backend)
        for kernel_index, bundle in enumerate(compiled):
            source = getattr(bundle.resource, "source", None)
            if not isinstance(source, str):
                raise TypeError("compiled program does not expose generated C source")
            print(f"--- case={name} kernel={kernel_index} C source begin ---")
            print(source, end="" if source.endswith("\n") else "\n")
            print(f"--- case={name} kernel={kernel_index} C source end ---")

        plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
        executable = prepare(
            plan,
            schedule=schedule,
            runtime=CExecutionRuntime(),
            memory_plan=memory_plan,
            compiled=compiled,
            backend=backend,
            constants=(),
        )
        try:
            values = _inputs(plan, schedule)
            expected = _expected(name, values)
            actual, profile = executable.run_profiled(values)
            kernel_timings = tuple(
                (timing.program, timing.duration_ns)
                for timing in profile.kernel_timings
            )
            _validate_outputs(name, actual, expected)
            for index, output in enumerate(actual):
                print(f"output[{index}]:")
                print(np.asarray(output))
        finally:
            executable.clear()
        print("PASS")
        return "PASS", kernel_timings
    except Exception as error:  # noqa: BLE001 - case runner must continue
        print(f"FAIL: {type(error).__name__}: {error}", file=sys.stderr)
        return "FAIL", ()


def main() -> int:
    """Build, compile, execute, and validate selected C-backend graphs."""
    cases = dict(CASES)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        action="append",
        choices=tuple(cases),
        help=(
            "case to run; repeat for multiple cases "
            f"(default: {', '.join(cases)})"
        ),
    )
    args = parser.parse_args()

    try:
        clang_path = discover_clang()
    except CToolchainError as error:
        print(f"error: the C backend example requires clang ({error})", file=sys.stderr)
        return 1

    selected = tuple(args.case) if args.case else tuple(cases)
    results = {status: [] for status in ("PASS", "UNSUPPORTED", "FAIL")}
    timings: dict[str, tuple[tuple[int, int], ...]] = {}
    for name in selected:
        status, kernel_timings = _run_case(name, cases[name], clang_path)
        results[status].append(name)
        timings[name] = kernel_timings

    print("\n=== Summary ===")
    for status in results:
        names = ", ".join(results[status]) or "none"
        print(f"{status}: {len(results[status])} ({names})")
        for name in results[status]:
            for program, duration_ns in timings[name]:
                print(f"  {name} kernel[{program}]: {duration_ns / 1_000:.3f} us")
    return 1 if results["FAIL"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
