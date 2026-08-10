from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from backends.triton.runtime import (
    TorchCudaBuffer,
    TorchCudaExecutionRuntime,
    torch_dtype_to_engine,
)
from core import Tensor
from execution import LaunchError, NativeTiming, ProfilingUnavailable
from schedule import MemoryConstraints, plan_memory
from schedule.fusion import RangeKernel
from schedule.ir import Schedule, SymbolicBuffer


def _mixed_dtype_plan():
    def owned(name: str, source_shape: tuple[int, ...], output_shape: tuple[int, ...], dtype: object):
        source = Tensor.input(name, source_shape, dtype=dtype, device="gpu").node
        return Tensor._wrap(source).reshape(output_shape).node

    values = (
        owned("triton_mixed_bool", (1, 25), (25,), np.bool_),
        owned("triton_mixed_int8", (1, 17), (17,), np.int8),
        owned("triton_mixed_float32", (1, 2), (2,), np.float32),
        owned("triton_mixed_int64", (1, 1), (1,), np.int64),
    )
    schedule = Schedule(
        (RangeKernel((), (), values, ()),),
        ((),),
        tuple(SymbolicBuffer(value, owner=0) for value in values),
        (),
    )
    return plan_memory(schedule, constraints=MemoryConstraints(1))


def test_torch_dtype_map_is_explicit_including_bfloat16() -> None:
    torch = pytest.importorskip("torch")
    assert torch_dtype_to_engine(torch.bool) == np.dtype("bool")
    assert torch_dtype_to_engine(torch.int64) == np.dtype("int64")
    assert torch_dtype_to_engine(torch.float64) == np.dtype("float64")
    assert torch_dtype_to_engine(torch.bfloat16).itemsize == 2
    with pytest.raises(TypeError, match="unsupported Torch dtype"):
        torch_dtype_to_engine(torch.complex64)


def test_runtime_records_detected_device_identity() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA device probing")
    runtime = TorchCudaExecutionRuntime(torch_module=torch, triton_module=object())
    try:
        assert runtime.device_name == torch.cuda.get_device_name(0)
        assert runtime.compute_capability == tuple(torch.cuda.get_device_capability(0))
    finally:
        runtime.clear()


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="requires CUDA"
)
def test_replay_staging_is_zero_initialized_before_warmup() -> None:
    import torch

    runtime = TorchCudaExecutionRuntime(triton_module=object())
    try:
        integer_staging = runtime.allocate_replay_staging(np.dtype("int64"), 8)
        float_staging = runtime.allocate_replay_staging(np.dtype("float16"), 16)
        assert torch.count_nonzero(integer_staging).item() == 0
        assert torch.count_nonzero(float_staging).item() == 0
    finally:
        runtime.clear()


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="requires CUDA"
)
def test_arena_typed_view_copy_and_alignment() -> None:
    import torch

    from schedule.memory import MemoryArena

    runtime = TorchCudaExecutionRuntime(triton_module=object())
    arena = runtime.allocate_arena(MemoryArena("gpu", 16, 64))
    view = runtime.view(
        arena, offset=0, size_bytes=16, dtype=np.dtype("float32"), shape=(4,)
    )
    assert isinstance(view, TorchCudaBuffer)
    assert view.shape == (4,)
    assert view.dtype == np.dtype("float32")
    assert view.nbytes == 16
    with pytest.raises(ValueError, match="aligned"):
        runtime.view(arena, offset=1, size_bytes=4, dtype=np.dtype("float32"), shape=(1,))

    source = runtime.adapt_buffer(torch.arange(4, device="cuda:0", dtype=torch.float32))
    destination = runtime.adapt_buffer(torch.zeros(4, device="cuda:0", dtype=torch.float32))
    runtime.copy(source, destination, source_offset=4, destination_offset=0, nbytes=8)
    runtime.synchronize()
    assert destination.tensor.tolist() == [1.0, 2.0, 0.0, 0.0]

    matrix_source = torch.arange(12, device="cuda:0", dtype=torch.float32).reshape(3, 4)
    matrix_destination = torch.zeros((3, 4), device="cuda:0", dtype=torch.float32)
    runtime.copy(
        runtime.adapt_buffer(matrix_source),
        runtime.adapt_buffer(matrix_destination),
        source_offset=4,
        destination_offset=16,
        nbytes=16,
    )
    runtime.synchronize()
    assert matrix_destination.flatten().tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]
    runtime.free_arena(arena)
    runtime.clear()
    assert not runtime.zero_arena.freed


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="requires CUDA"
)
def test_triton_views_accept_generated_mixed_dtype_memory_plan() -> None:
    runtime = TorchCudaExecutionRuntime(triton_module=object())
    memory_plan = _mixed_dtype_plan()
    arena = runtime.allocate_arena(memory_plan.arena)
    lifetimes = {item.buffer_id: item for item in memory_plan.lifetimes}
    try:
        for placement in memory_plan.placements:
            lifetime = lifetimes[placement.buffer_id]
            view = runtime.view(
                arena,
                offset=placement.offset,
                size_bytes=placement.size_bytes,
                dtype=lifetime.dtype,
                shape=lifetime.shape,
            )
            assert placement.offset % lifetime.dtype.itemsize == 0
            assert view.nbytes == lifetime.size_bytes
    finally:
        runtime.free_arena(arena)
        runtime.clear()


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="requires CUDA"
)
def test_copy_waits_for_non_owned_producer_stream() -> None:
    import torch

    runtime = TorchCudaExecutionRuntime(triton_module=object())
    producer = torch.cuda.Stream(device=0)
    source = torch.empty((32,), device="cuda:0", dtype=torch.float32)
    destination = torch.zeros((32,), device="cuda:0", dtype=torch.float32)
    with torch.cuda.stream(producer):
        source.fill_(17.0)
        source_buffer = runtime.adapt_buffer(source, writable=False)
    destination_buffer = runtime.adapt_buffer(destination)
    try:
        runtime.copy(
            source_buffer,
            destination_buffer,
            source_offset=0,
            destination_offset=0,
            nbytes=source.nbytes,
        )
        runtime.synchronize()
        assert torch.all(destination == 17.0).item()
    finally:
        runtime.clear()


@dataclass
class _Metadata:
    shape: tuple[int, ...]
    dtype: object
    nbytes: int


class _Launcher:
    def __init__(self, callback):
        self.callback = callback
        self.grids = []

    def __getitem__(self, grid):
        self.grids.append(grid)
        return self.callback


class _Resource:
    device = "gpu"
    input_buffers = (_Metadata((4,), np.dtype("float32"), 16),)
    output_buffers = (_Metadata((4,), np.dtype("float32"), 16),)
    program_extents = (3,)
    num_warps = 4
    num_stages = 2
    error_checks = True

    def __init__(self, callback):
        self.function = _Launcher(callback)


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="requires CUDA"
)
def test_launch_validates_abi_and_reports_error_status() -> None:
    import torch

    runtime = TorchCudaExecutionRuntime(resource_type=_Resource, triton_module=object())
    observed: dict[str, object] = {}
    resource = _Resource(lambda *args, **kwargs: observed.update(kwargs))
    inputs = runtime.adapt_buffer(torch.ones(4, device="cuda:0"), writable=False)
    outputs = runtime.adapt_buffer(torch.zeros(4, device="cuda:0"))
    runtime.launch(resource, (inputs, outputs))
    assert resource.function.grids == [(3,)]
    assert observed["error_ptr"] is runtime.error_tensor
    assert "config" not in observed
    assert observed["num_warps"] == 4
    assert observed["num_stages"] == 2
    with pytest.raises(ValueError, match="argument count"):
        runtime.launch(resource, (inputs,))

    def fail(*args, **kwargs):
        runtime.error_tensor.fill_(4)

    resource = _Resource(fail)
    with pytest.raises(LaunchError) as caught:
        runtime.launch(resource, (inputs, outputs))
    assert caught.value.status == 4
    assert "bounds" in str(caught.value)
    runtime.clear()


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="requires CUDA"
)
def test_launch_timed_uses_cuda_events_and_returns_native_timing() -> None:
    import torch

    runtime = TorchCudaExecutionRuntime(resource_type=_Resource, triton_module=object())
    resource = _Resource(lambda *args, **kwargs: None)
    inputs = runtime.adapt_buffer(torch.ones(4, device="cuda:0"), writable=False)
    outputs = runtime.adapt_buffer(torch.zeros(4, device="cuda:0"))
    observation = runtime.launch_timed(resource, (inputs, outputs))
    assert type(observation) is NativeTiming
    assert observation.completed_count == 1
    assert observation.durations_ns[0] >= 0
    runtime.clear()


def test_timed_launch_without_events_fails_explicitly(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA runtime construction")
    runtime = TorchCudaExecutionRuntime(triton_module=object())
    monkeypatch.setattr(runtime._torch.cuda, "Event", None)
    with pytest.raises(ProfilingUnavailable, match="events"):
        runtime.launch_timed(object(), ())
    runtime.clear()
