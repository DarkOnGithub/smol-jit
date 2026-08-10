from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from _schedule_kernel_helpers import schedule_one, single_kernel

from backends.triton import (
    TorchCudaExecutionRuntime,
    TritonBackend,
    TritonOptions,
)
from backends.triton.schedule import TritonSchedulePolicy
from core import Tensor
from core.tensor import where
from execution import (
    build_execution_plan,
    compile_schedule,
    prepare,
    prepare_program_set,
)
from execution.errors import LaunchError
from execution.ir import (
    CompiledProgram,
    CompiledProgramManifest,
    ExecutionPlan,
    KernelCall,
)
from execution.replay import ReplayUnavailable
from schedule import create_schedule, plan_memory
from schedule.kernel.linear import (
    ConstAttrs,
    LinearInstr,
    LinearKernelIR,
    LinearOp,
    NoAttrs,
    Result,
    ValueType,
    linearize,
)
from schedule.kernel.scheduled import SerialSchedulePolicy


def _target_cuda_available() -> bool:
    try:
        import torch

        return (
            bool(torch.cuda.is_available())
            and int(torch.cuda.device_count()) == 1
            and torch.cuda.get_device_name(0)
            == "NVIDIA GeForce RTX 3070 Laptop GPU"
            and tuple(torch.cuda.get_device_capability(0)) == (8, 6)
        )
    except (AttributeError, ImportError, RuntimeError):
        return False


@pytest.mark.skipif(not _target_cuda_available(), reason="requires the target cuda:0 SM86 GPU")
@pytest.mark.parametrize("shape", [(), (5,), (257,), (3, 4)])
def test_real_renderer_backend_runtime_scalar_tail_and_multidimensional(
    shape: tuple[int, ...],
) -> None:
    import torch

    expression = Tensor.input(f"triton_e2e_{shape}", shape, dtype="float32") + 1
    linear = linearize(
        schedule_one(
            single_kernel(expression), TritonSchedulePolicy(block_size=128)
        )
    )
    backend = TritonBackend(TritonOptions(replay="off"))
    resource = backend.compile(linear)
    runtime = TorchCudaExecutionRuntime(resource_type=type(resource))
    element_count = 1
    for extent in shape:
        element_count *= extent
    source = torch.arange(
        max(1, element_count), device="cuda:0", dtype=torch.float32
    ).reshape(shape)
    destination = torch.empty(shape, device="cuda:0", dtype=torch.float32)
    try:
        assert resource.launch_kwargs == {
            "num_warps": resource.num_warps,
            "num_stages": resource.num_stages,
            "num_ctas": 1,
        }
        assert f"def {resource.symbol}(" in resource.source
        assert "error_ptr" in resource.source
        assert resource.input_buffers[0].shape is None
        with torch.cuda.stream(runtime.stream):
            resource.warmup((source, destination, runtime.error_tensor))
        runtime.synchronize()
        runtime.launch(resource, (source, destination))
        runtime.synchronize()
        torch.testing.assert_close(destination, source + 1)
    finally:
        runtime.clear()
        resource.clear()


@pytest.mark.skipif(not _target_cuda_available(), reason="requires the target cuda:0 SM86 GPU")
def test_real_low_precision_unary_intrinsics_share_one_compile() -> None:
    import torch

    for dtype, torch_dtype in (("float16", torch.float16), ("bfloat16", torch.bfloat16)):
        source = Tensor.input(
            f"triton_bounded_unary_{dtype}", (257,), dtype=dtype, device="gpu"
        )
        expression = source.exp() + source.log() + source.rsqrt() + source.sin() + source.cos()
        schedule = create_schedule(expression, use_cache=False)
        assert len(schedule.kernels) == 1
        memory_plan = plan_memory(schedule)
        backend = TritonBackend(TritonOptions(replay="off"))
        compiled = compile_schedule(schedule, backend=backend)
        resource = compiled[0].resource
        assert all(
            f"tl.{name}((" in resource.source
            for name in ("exp", "log", "rsqrt", "sin", "cos")
        )
        plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
        runtime = TorchCudaExecutionRuntime(resource_type=type(resource))
        executable = prepare(
            plan,
            schedule=schedule,
            runtime=runtime,
            memory_plan=memory_plan,
            compiled=compiled,
            backend=backend,
            constants=(),
        )
        values = torch.linspace(0.25, 2.0, 257, device="cuda:0", dtype=torch_dtype)
        reference = (
            values.float().exp().to(torch_dtype)
            + values.float().log().to(torch_dtype)
            + values.float().rsqrt().to(torch_dtype)
            + values.float().sin().to(torch_dtype)
            + values.float().cos().to(torch_dtype)
        )
        try:
            actual = executable.run((runtime.adapt_buffer(values, writable=False),))[0].tensor
            assert bool(torch.isfinite(actual).all())
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        finally:
            executable.clear()
            runtime.clear()


@pytest.mark.skipif(not _target_cuda_available(), reason="requires the target cuda:0 SM86 GPU")
def test_real_renderer_common_schedule_prepare_run_replay_off() -> None:
    import torch

    expression = Tensor.input("triton_common_e2e", (257,), dtype="float32", device="gpu") + 1
    schedule = create_schedule(expression, use_cache=False)
    memory_plan = plan_memory(schedule)
    backend = TritonBackend(TritonOptions(replay="off"))
    compiled = compile_schedule(schedule, backend=backend)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = TorchCudaExecutionRuntime(resource_type=type(compiled[0].resource))
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
    )
    source = torch.arange(257, device="cuda:0", dtype=torch.float32)
    try:
        result = executable.run((runtime.adapt_buffer(source, writable=False),))
        torch.testing.assert_close(result[0].tensor, source + 1)
        assert executable.replay_reason == "replay disabled by Triton options"
    finally:
        executable.clear()
        runtime.clear()


@pytest.mark.skipif(not _target_cuda_available(), reason="requires the target cuda:0 SM86 GPU")
def test_real_movement_fanout_recomputation_matches_sm86() -> None:
    import torch

    history = Tensor.input(
        "triton_runtime_fanout_history", (2, 3), dtype="float32", device="gpu"
    )
    current = Tensor.input(
        "triton_runtime_fanout_current", (2, 1), dtype="float32", device="gpu"
    )
    concatenated = Tensor.concat((history, current), axis=1)
    history_output = concatenated._slice((slice(None), slice(0, 3)))
    proposal = concatenated._slice((slice(None), slice(3, 4)))
    reduced = (proposal + 1).sum(1)
    schedule = create_schedule((history_output, reduced), use_cache=False)
    assert len(schedule.kernels) == 2

    memory_plan = plan_memory(schedule)
    backend = TritonBackend(TritonOptions(replay="off"))
    compiled = compile_schedule(schedule, backend=backend)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = TorchCudaExecutionRuntime(resource_type=type(compiled[0].resource))
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
    )
    history_values = torch.arange(6, device="cuda:0", dtype=torch.float32).reshape(2, 3)
    current_values = torch.tensor([[10.0], [20.0]], device="cuda:0", dtype=torch.float32)
    values = {history.node: history_values, current.node: current_values}
    inputs = tuple(
        runtime.adapt_buffer(values[schedule.buffers[index].node], writable=False)
        for index in memory_plan.external_input_buffer_ids
    )
    try:
        actual_history, actual_reduced = executable.run(inputs)
        torch.testing.assert_close(actual_history.tensor, history_values)
        torch.testing.assert_close(
            actual_reduced.tensor,
            torch.tensor([11.0, 21.0], device="cuda:0", dtype=torch.float32),
        )
    finally:
        executable.clear()
        runtime.clear()


@pytest.mark.skipif(not _target_cuda_available(), reason="requires the target cuda:0 SM86 GPU")
def test_real_phase3a_history_select_copy_uses_multidimensional_grid() -> None:
    import torch

    history = Tensor.input(
        "triton_phase3a_history", (1, 6144, 3), dtype="float32", device="gpu"
    )
    condition = Tensor.input(
        "triton_phase3a_history_condition",
        (1, 6144, 3),
        dtype="bool",
        device="gpu",
    )
    output = where(condition, history, history + 1)
    schedule = create_schedule(output, use_cache=False)
    assert len(schedule.kernels) == 1
    memory_plan = plan_memory(schedule)
    backend = TritonBackend(TritonOptions(replay="off"))
    compiled = compile_schedule(schedule, backend=backend)
    resource = compiled[0].resource
    assert resource.grid == (48, 3)
    assert "for v_" not in resource.source
    assert "tl.program_id(0)" in resource.source
    assert "tl.program_id(1)" in resource.source
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = TorchCudaExecutionRuntime(resource_type=type(resource))
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
    )
    history_values = torch.arange(
        1 * 6144 * 3, device="cuda:0", dtype=torch.float32
    ).reshape(1, 6144, 3)
    condition_values = (
        torch.arange(1 * 6144 * 3, device="cuda:0") % 3 == 0
    ).reshape(1, 6144, 3)
    values = {history.node: history_values, condition.node: condition_values}
    inputs = tuple(
        runtime.adapt_buffer(values[schedule.buffers[index].node], writable=False)
        for index in memory_plan.external_input_buffer_ids
    )
    try:
        actual = executable.run(inputs)[0].tensor
        torch.testing.assert_close(
            actual, torch.where(condition_values, history_values, history_values + 1)
        )
    finally:
        executable.clear()
        runtime.clear()


@pytest.mark.skipif(not _target_cuda_available(), reason="requires the target cuda:0 SM86 GPU")
def test_real_p58_like_serial_and_map_policies_are_bitwise_equal() -> None:
    """GPU-only regression for the generalized pure-map p58 plan.

    This deliberately remains a target-GPU test: the parent validation lane
    owns its execution while compiler-policy tests run without CUDA here.
    """
    import torch

    state = Tensor.input(
        "triton_p58_like_state", (1, 16, 128, 128), dtype="float32", device="gpu"
    )
    expression = (
        (state.cast(np.float16).cast(np.float32) / 2.0).exp()
        + state * 0.25
    )
    schedule = create_schedule(expression, use_cache=False)
    assert len(schedule.kernels) == 1
    memory_plan = plan_memory(schedule)
    values = torch.linspace(
        -1.0,
        1.0,
        16 * 128 * 128,
        device="cuda:0",
        dtype=torch.float32,
    ).reshape(1, 16, 128, 128)

    def execute(policy: Any) -> tuple[Any, tuple[int, ...]]:
        backend = TritonBackend(TritonOptions(replay="off"))
        backend.schedule_policy = policy
        compiled = compile_schedule(schedule, backend=backend)
        plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
        runtime = TorchCudaExecutionRuntime(resource_type=type(compiled[0].resource))
        executable = prepare(
            plan,
            schedule=schedule,
            runtime=runtime,
            memory_plan=memory_plan,
            compiled=compiled,
            backend=backend,
            constants=(),
        )
        input_buffer = runtime.adapt_buffer(values, writable=False)
        try:
            result = cast(Any, executable.run((input_buffer,))[0]).tensor
            runtime.synchronize()
            output = result.detach().clone()
            torch.cuda.synchronize()
            return output, tuple(cast(Any, compiled[0].resource).grid)
        finally:
            executable.clear()
            runtime.clear()

    serial, serial_grid = execute(SerialSchedulePolicy())
    mapped, mapped_grid = execute(TritonSchedulePolicy(block_size=128))
    assert serial_grid == (1,)
    assert mapped_grid == (16, 128)
    assert torch.equal(serial, mapped)


@pytest.mark.skipif(not _target_cuda_available(), reason="requires the target cuda:0 SM86 GPU")
def test_real_phase3a_padded_state_broadcast_matches_torch() -> None:
    import torch

    state = Tensor.input(
        "triton_phase3a_state", (2, 257, 3), dtype="float32", device="gpu"
    )
    gate = Tensor.input(
        "triton_phase3a_state_gate", (1, 257, 1), dtype="float32", device="gpu"
    )
    output = state + gate * 2
    schedule = create_schedule(output, use_cache=False)
    assert len(schedule.kernels) == 1
    memory_plan = plan_memory(schedule)
    backend = TritonBackend(TritonOptions(replay="off"))
    compiled = compile_schedule(schedule, backend=backend)
    resource = compiled[0].resource
    assert resource.grid == (2, 3, 3)
    assert "for v_" not in resource.source
    assert "mask=" in resource.source
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = TorchCudaExecutionRuntime(resource_type=type(resource))
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
    )
    state_values = torch.linspace(-1, 1, 2 * 257 * 3, device="cuda:0").reshape(
        2, 257, 3
    )
    gate_values = torch.linspace(-0.5, 0.5, 257, device="cuda:0").reshape(1, 257, 1)
    values = {state.node: state_values, gate.node: gate_values}
    inputs = tuple(
        runtime.adapt_buffer(values[schedule.buffers[index].node], writable=False)
        for index in memory_plan.external_input_buffer_ids
    )
    try:
        actual = executable.run(inputs)[0].tensor
        torch.testing.assert_close(actual, state_values + gate_values * 2)
    finally:
        executable.clear()
        runtime.clear()


@pytest.mark.skipif(not _target_cuda_available(), reason="requires the target cuda:0 SM86 GPU")
def test_real_phase3a_positive_index_mod_reshape_matches_torch() -> None:
    import torch

    source = Tensor.input(
        "triton_phase3a_index_source", (256,), dtype="int64", device="gpu"
    )
    output = source.reshape((2, 128))
    schedule = create_schedule(output, use_cache=False)
    assert len(schedule.kernels) == 1
    memory_plan = plan_memory(schedule)
    backend = TritonBackend(TritonOptions(replay="off"))
    compiled = compile_schedule(schedule, backend=backend)
    resource = compiled[0].resource
    assert resource.grid == (2,)
    assert "_smol_floor_mod" in resource.source
    assert "for v_" not in resource.source
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = TorchCudaExecutionRuntime(resource_type=type(resource))
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
    )
    source_values = torch.arange(256, device="cuda:0", dtype=torch.int64)
    inputs = tuple(
        runtime.adapt_buffer(source_values, writable=False)
        for _ in memory_plan.external_input_buffer_ids
    )
    try:
        actual = executable.run(inputs)[0].tensor
        torch.testing.assert_close(actual, source_values.reshape(2, 128))
    finally:
        executable.clear()
        runtime.clear()


@pytest.mark.skipif(not _target_cuda_available(), reason="requires the target cuda:0 SM86 GPU")
def test_real_launch_waits_for_non_owned_producer_stream() -> None:
    import torch

    expression = Tensor.input("triton_stream_launch", (257,), dtype="float32") + 1
    linear = linearize(
        schedule_one(single_kernel(expression), TritonSchedulePolicy(block_size=128))
    )
    backend = TritonBackend(TritonOptions(replay="off"))
    resource = backend.compile(linear)
    runtime = TorchCudaExecutionRuntime(resource_type=type(resource))
    producer = torch.cuda.Stream(device=0)
    source = torch.empty((257,), device="cuda:0", dtype=torch.float32)
    destination = torch.empty_like(source)
    with torch.cuda.stream(producer):
        source.copy_(torch.arange(257, device="cuda:0", dtype=torch.float32))
        source_buffer = runtime.adapt_buffer(source, writable=False)
    destination_buffer = runtime.adapt_buffer(destination)
    try:
        runtime.launch(resource, (source_buffer, destination_buffer))
        runtime.synchronize()
        torch.testing.assert_close(destination, source + 1)
    finally:
        runtime.clear()
        resource.clear()


@pytest.mark.skipif(not _target_cuda_available(), reason="requires the target cuda:0 SM86 GPU")
def test_real_executable_local_replay_parity_and_stable_staging() -> None:
    import torch

    expression = Tensor.input("triton_replay_e2e", (257,), dtype="float32", device="gpu") + 1
    schedule = create_schedule(expression, use_cache=False)
    memory_plan = plan_memory(schedule)
    backend = TritonBackend(TritonOptions(replay="auto"))
    compiled = compile_schedule(schedule, backend=backend)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = TorchCudaExecutionRuntime(resource_type=type(compiled[0].resource))
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
    )
    replay = executable._local_replay_resource
    assert replay is not None
    staging_pointer = replay.input_staging[0].data_ptr()
    try:
        for value in (2.0, 9.0):
            source = torch.full((257,), value, device="cuda:0", dtype=torch.float32)
            result = executable.run((runtime.adapt_buffer(source, writable=False),))
            torch.testing.assert_close(result[0].tensor, source + 1)
            assert replay.input_staging[0].data_ptr() == staging_pointer
        assert executable.replay_reason is None
    finally:
        executable.clear()
        runtime.clear()


@pytest.mark.skipif(not _target_cuda_available(), reason="requires the target cuda:0 SM86 GPU")
def test_real_structural_contraction_ordinary_replay_profile_parity() -> None:
    import torch

    expression = Tensor.input(
        "triton_structural_parity", (2, 768), dtype="float32", device="gpu"
    ).sum(1)
    schedule = create_schedule(expression, use_cache=False)
    memory_plan = plan_memory(schedule)
    prepared_by_mode = {}

    def build(mode: str):
        backend = TritonBackend(TritonOptions(replay=mode))
        compiled = compile_schedule(schedule, backend=backend)
        plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
        runtime = TorchCudaExecutionRuntime(resource_type=type(compiled[0].resource))
        executable = prepare(
            plan,
            schedule=schedule,
            runtime=runtime,
            memory_plan=memory_plan,
            compiled=compiled,
            backend=backend,
            constants=(),
        )
        prepared_by_mode[mode] = (runtime, executable)

    build("off")
    build("auto")
    off_runtime, off_executable = prepared_by_mode["off"]
    auto_runtime, auto_executable = prepared_by_mode["auto"]
    values = torch.arange(2 * 768, device="cuda:0", dtype=torch.float32).reshape(2, 768)
    try:
        ordinary = off_executable.run(
            (off_runtime.adapt_buffer(values, writable=False),)
        )[0].tensor
        replay = auto_executable.run(
            (auto_runtime.adapt_buffer(values, writable=False),)
        )[0].tensor
        profiled_outputs, profile = auto_executable.run_profiled(
            (auto_runtime.adapt_buffer(values, writable=False),)
        )
        profiled = profiled_outputs[0].tensor
        expected = values.sum(dim=1)
        torch.testing.assert_close(ordinary, expected)
        torch.testing.assert_close(replay, ordinary)
        torch.testing.assert_close(profiled, ordinary)
        assert auto_executable.replay_enabled
        assert profile.mode == "per_kernel"
    finally:
        off_executable.clear()
        auto_executable.clear()
        off_runtime.clear()
        auto_runtime.clear()


@pytest.mark.skipif(not _target_cuda_available(), reason="requires the target cuda:0 SM86 GPU")
@pytest.mark.parametrize(("operation", "expected"), [("sum", -3072.0), ("max", -1.0)])
def test_real_lane_select_tail_uses_reduction_identity(operation: str, expected: float) -> None:
    import torch

    source = Tensor.input(
        f"triton_select_tail_real_{operation}",
        (2, 3072),
        dtype="float32",
        device="gpu",
    )
    expression = getattr(where(source >= 0, 1.0, -1.0), operation)(1)
    linear = linearize(
        schedule_one(
            single_kernel(expression), TritonSchedulePolicy(block_size=128)
        )
    )
    assert any(instruction.op is LinearOp.REDUCE_AXIS for instruction in linear.instructions)
    backend = TritonBackend(TritonOptions(replay="off"))
    resource = backend.compile(linear)
    runtime = TorchCudaExecutionRuntime(resource_type=type(resource))
    values = torch.full((2, 3072), -1.0, device="cuda:0", dtype=torch.float32)
    output = torch.empty((2,), device="cuda:0", dtype=torch.float64)
    try:
        runtime.launch(resource, (values, output))
        runtime.synchronize()
        torch.testing.assert_close(
            output, torch.full((2,), expected, device="cuda:0", dtype=torch.float64)
        )
    finally:
        runtime.clear()
        resource.clear()


@pytest.mark.skipif(not _target_cuda_available(), reason="requires the target cuda:0 SM86 GPU")
def test_profiled_run_bypasses_local_replay() -> None:
    import torch

    expression = Tensor.input("triton_profile_replay", (257,), dtype="float32", device="gpu") + 1
    schedule = create_schedule(expression, use_cache=False)
    memory_plan = plan_memory(schedule)
    backend = TritonBackend(TritonOptions(replay="auto"))
    compiled = compile_schedule(schedule, backend=backend)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = TorchCudaExecutionRuntime(resource_type=type(compiled[0].resource))
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
    )
    source = torch.arange(257, device="cuda:0", dtype=torch.float32)
    try:
        result = executable.run_profiled((runtime.adapt_buffer(source, writable=False),))[1]
        assert result.mode == "per_kernel"
        assert len(result.kernel_ns) == 1
        assert executable.replay_enabled
    finally:
        executable.clear()
        runtime.clear()


@pytest.mark.skipif(not _target_cuda_available(), reason="requires the target cuda:0 SM86 GPU")
def test_real_capture_failure_auto_falls_back_and_required_raises(monkeypatch) -> None:
    import torch

    expression = Tensor.input("triton_capture_failure", (257,), dtype="float32", device="gpu") + 1
    schedule = create_schedule(expression, use_cache=False)
    memory_plan = plan_memory(schedule)

    def fail_capture(*args, **kwargs):
        raise RuntimeError("deliberate capture failure")

    monkeypatch.setattr(torch.cuda, "graph", fail_capture)

    auto = TritonBackend(TritonOptions(replay="auto"))
    auto_compiled = compile_schedule(schedule, backend=auto)
    auto_plan = build_execution_plan(schedule, memory_plan, auto_compiled, backend=auto)
    auto_runtime = TorchCudaExecutionRuntime(resource_type=type(auto_compiled[0].resource))
    auto_executable = prepare(
        auto_plan,
        schedule=schedule,
        runtime=auto_runtime,
        memory_plan=memory_plan,
        compiled=auto_compiled,
        backend=auto,
        constants=(),
    )
    try:
        assert not auto_executable.replay_enabled
        assert "deliberate capture failure" in (auto_executable.replay_reason or "")
    finally:
        auto_executable.clear()
        auto_runtime.clear()

    required = TritonBackend(TritonOptions(replay="required"))
    required_compiled = compile_schedule(schedule, backend=required)
    required_plan = build_execution_plan(
        schedule, memory_plan, required_compiled, backend=required
    )
    required_runtime = TorchCudaExecutionRuntime(
        resource_type=type(required_compiled[0].resource)
    )
    try:
        with pytest.raises(ReplayUnavailable, match="deliberate capture failure"):
            prepare(
                required_plan,
                schedule=schedule,
                runtime=required_runtime,
                memory_plan=memory_plan,
                compiled=required_compiled,
                backend=required,
                constants=(),
            )
    finally:
        required_runtime.clear()


@pytest.mark.skipif(not _target_cuda_available(), reason="requires the target cuda:0 SM86 GPU")
def test_real_shared_program_set_owns_distinct_local_graphs() -> None:
    import torch

    expression = Tensor.input("triton_shared_replay", (257,), dtype="float32", device="gpu") + 1
    schedule = create_schedule(expression, use_cache=False)
    memory_plan = plan_memory(schedule)
    backend = TritonBackend(TritonOptions(replay="auto"))
    compiled = compile_schedule(schedule, backend=backend)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = TorchCudaExecutionRuntime(resource_type=type(compiled[0].resource))
    program_set = prepare_program_set(
        plan,
        schedule=schedule,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
    )
    first = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        program_set=program_set,
        constants=(),
    )
    second = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        program_set=program_set,
        constants=(),
    )
    assert first._local_replay_resource is not second._local_replay_resource
    source = torch.arange(257, device="cuda:0", dtype=torch.float32)
    try:
        for executable in (first, second):
            result = executable.run((runtime.adapt_buffer(source, writable=False),))
            torch.testing.assert_close(result[0].tensor, source + 1)
        first.clear()
        first.clear()
        result = second.run((runtime.adapt_buffer(source, writable=False),))
        torch.testing.assert_close(result[0].tensor, source + 1)
    finally:
        first.clear()
        second.clear()
        program_set.close()
        runtime.clear()


@pytest.mark.skipif(not _target_cuda_available(), reason="requires the target cuda:0 SM86 GPU")
def test_real_replay_error_status_is_checked_once_after_graph_replay() -> None:
    expression = LinearKernelIR(
        (),
        (),
        0,
        (
            LinearInstr(
                0,
                LinearOp.CONST,
                Result(0, ValueType(np.dtype("bool"))),
                (),
                ConstAttrs(False),
            ),
            LinearInstr(1, LinearOp.ASSERT, None, (0,), NoAttrs()),
        ),
    )
    backend = TritonBackend(TritonOptions(replay="auto"))
    resource = backend.compile(expression)
    manifest = CompiledProgramManifest(0, (), ())
    compiled = (CompiledProgram(manifest, resource),)
    plan = ExecutionPlan((), (), (), (manifest,), (KernelCall(0, ()),))
    runtime = TorchCudaExecutionRuntime(resource_type=type(resource))
    replay = backend.build_bound_replay(
        plan, compiled, runtime, runtime.zero_arena, {}, ()
    )
    assert replay is not None and replay.error_capability
    try:
        with pytest.raises(LaunchError, match="assertion error"):
            runtime.launch(replay, (runtime.zero_arena,))
    finally:
        backend.clear_replay(replay)
        runtime.clear()
        resource.clear()
