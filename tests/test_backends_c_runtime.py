from __future__ import annotations

import ctypes
import os
import shutil
from dataclasses import dataclass
from typing import Any, ClassVar, cast

import numpy as np
import pytest

from backends.c import CBackend, CBufferMetadata, CKernelResource, COptions, compiler
from backends.c.runtime import CExecutionRuntime, CHostBuffer
from core import Tensor
from execution import LaunchError, build_execution_plan, compile_schedule, prepare
from schedule import MemoryConstraints, create_schedule, plan_memory
from schedule.fusion import RangeKernel
from schedule.ir import Schedule, SymbolicBuffer
from schedule.memory import MemoryArena


def _resource(
    callback, *, status: int = 0, extent: int = 1, parallelized: bool = False
) -> CKernelResource:
    function_type = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p))

    def invoke(buffers):
        if status:
            return status
        if extent == 0:
            return 0
        source = ctypes.cast(buffers[0], ctypes.POINTER(ctypes.c_float))
        destination = ctypes.cast(buffers[1], ctypes.POINTER(ctypes.c_float))
        destination[0] = source[0] + 1.0
        return 0

    function = function_type(invoke if callback is None else callback)
    function.restype = ctypes.c_int32
    function.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    resource = CKernelResource(
        symbol="kernel_runtime",
        input_buffers=(CBufferMetadata(0, np.dtype("float32"), extent=extent),),
        output_buffers=(CBufferMetadata(1, np.dtype("float32"), extent=extent),),
        compiler_identity="clang|test|native",
        target="native",
        config_identity=compiler._config_identity(compiler.COptions()),
        artifact_identity="1" * 64,
        callable=function,
        source="#pragma omp parallel for\n" if parallelized else "",
        parallelized=parallelized,
    )
    return resource


def _run_real_schedule(
    expression, inputs: tuple[np.ndarray, ...], *, require_parallel: bool = False
) -> tuple[np.ndarray, ...]:
    backend = CBackend(COptions(clang_path=shutil.which("clang"), replay="off"))
    schedule = create_schedule(expression, use_cache=False)
    memory_plan = plan_memory(schedule)
    compiled = compile_schedule(schedule, backend=backend)
    if require_parallel:
        assert all(cast(CKernelResource, item.resource).parallelized for item in compiled)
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
        return tuple(np.array(value, copy=True) for value in executable.run(inputs))
    finally:
        executable.clear()


def _mixed_dtype_plan():
    def owned(name: str, source_shape: tuple[int, ...], output_shape: tuple[int, ...], dtype: object):
        source = Tensor.input(name, source_shape, dtype=dtype).node
        return Tensor._wrap(source).reshape(output_shape).node

    values = (
        owned("c_mixed_bool", (1, 25), (25,), np.bool_),
        owned("c_mixed_int8", (1, 17), (17,), np.int8),
        owned("c_mixed_float32", (1, 2), (2,), np.float32),
        owned("c_mixed_int64", (1, 1), (1,), np.int64),
    )
    schedule = Schedule(
        (RangeKernel((), (), values, ()),),
        ((),),
        tuple(SymbolicBuffer(value, owner=0) for value in values),
        (),
    )
    return schedule, plan_memory(schedule, constraints=MemoryConstraints(1))


@dataclass
class Exporter:
    data: object
    shape: tuple[int, ...] = (1,)
    dtype: object = np.dtype("float32")
    device: str = "cpu"
    memory_space: str = "cpu"

    @property
    def nbytes(self) -> int:
        return memoryview(cast(Any, self.data)).nbytes


@dataclass
class ClaimedExporter:
    data: object
    claimed_nbytes: int
    shape: tuple[int, ...] = (1,)
    dtype: object = np.dtype("float32")
    device: str = "cpu"
    memory_space: str = "cpu"

    @property
    def nbytes(self) -> int:
        return self.claimed_nbytes


@dataclass
class SizeOnlyExporter:
    data: object
    size_bytes: int
    shape: tuple[int, ...] = (1,)
    dtype: object = np.dtype("float32")
    device: str = "cpu"
    memory_space: str = "cpu"


def test_launch_accepts_readonly_ndarray_and_preserves_output_order() -> None:
    runtime = CExecutionRuntime()
    resource = _resource(None)
    source = np.array([2.0], dtype=np.float32)
    source.flags.writeable = False
    destination = np.zeros(1, dtype=np.float32)
    runtime.launch(resource, (source, destination))
    assert destination[0] == pytest.approx(3.0)
    resource.clear()


def test_generic_exporter_requires_canonical_nbytes_metadata() -> None:
    runtime = CExecutionRuntime()
    resource = _resource(None)
    with pytest.raises(TypeError, match="nbytes"):
        runtime.launch(
            resource,
            (SizeOnlyExporter(np.zeros(1, dtype=np.float32), 4), np.zeros(1, dtype=np.float32)),
        )
    resource.clear()


def test_parallelized_kernel_rejects_input_output_alias_before_native_call() -> None:
    called = []

    def callback(_buffers):
        called.append(True)
        return 0

    runtime = CExecutionRuntime()
    resource = _resource(callback, parallelized=True)
    values = np.array([2.0], dtype=np.float32)
    with pytest.raises(ValueError, match="input/output"):
        runtime.launch(resource, (values, values))
    assert called == []
    resource.clear()


def test_parallelized_kernel_accepts_read_read_input_alias_and_rejects_output_overlap() -> None:
    function_type = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p))
    function = function_type(lambda _buffers: 0)
    resource = CKernelResource(
        symbol="kernel_parallel_aliases",
        input_buffers=(
            CBufferMetadata(0, np.dtype("float32"), extent=1),
            CBufferMetadata(1, np.dtype("float32"), extent=1),
        ),
        output_buffers=(
            CBufferMetadata(2, np.dtype("float32"), extent=1),
            CBufferMetadata(3, np.dtype("float32"), extent=1),
        ),
        compiler_identity="clang|test|native",
        target="native",
        config_identity=compiler._config_identity(compiler.COptions()),
        artifact_identity="2" * 64,
        callable=function,
        source="#pragma omp parallel for\n",
        parallelized=True,
    )
    runtime = CExecutionRuntime()
    shared = np.zeros(1, dtype=np.float32)
    first_output = np.zeros(1, dtype=np.float32)
    second_output = np.zeros(1, dtype=np.float32)
    try:
        runtime.launch(resource, (shared, shared, first_output, second_output))
        with pytest.raises(ValueError, match="output buffers"):
            runtime.launch(resource, (first_output, second_output, shared, shared))
    finally:
        resource.clear()


def test_launch_accepts_zero_copy_generic_readonly_exporter_and_rejects_output() -> None:
    runtime = CExecutionRuntime()
    resource = _resource(None)
    source_array = np.array([4.0], dtype=np.float32)
    source_array.flags.writeable = False
    source = Exporter(source_array)
    destination = np.zeros(1, dtype=np.float32)
    runtime.launch(resource, (source, destination))
    assert destination[0] == pytest.approx(5.0)
    with pytest.raises(ValueError, match="read-only|writable"):
        runtime.launch(resource, (source, source))
    resource.clear()


def test_launch_rejects_noncontiguous_wrong_dtype_and_bad_device() -> None:
    runtime = CExecutionRuntime()
    resource = _resource(None, extent=2)
    with pytest.raises(ValueError, match="C-contiguous"):
        runtime.launch(resource, (np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)[::2], np.zeros(2, np.float32)))
    with pytest.raises(ValueError, match="dtype"):
        runtime.launch(resource, (np.zeros(2, dtype=np.float64), np.zeros(2, np.float32)))
    with pytest.raises(ValueError, match="device"):
        runtime.launch(resource, (Exporter(np.zeros(2, np.float32), shape=(2,), device="gpu"), np.zeros(2, np.float32)))
    resource.clear()


def test_generic_exporter_claimed_span_cannot_overstate_actual_span_or_copy() -> None:
    runtime = CExecutionRuntime()
    resource = _resource(None)
    readonly = np.array([1.0], dtype=np.float32)
    readonly.flags.writeable = False
    for data in (readonly, bytearray(4)):
        claimed = ClaimedExporter(data, shape=(1,), claimed_nbytes=8)
        with pytest.raises(ValueError, match="nbytes|span"):
            runtime.launch(resource, (claimed, np.zeros(1, np.float32)))
        with pytest.raises(ValueError, match="nbytes|span"):
            runtime.copy(
                claimed,
                np.zeros(1, np.float32),
                source_offset=0,
                destination_offset=0,
                nbytes=0,
            )
    resource.clear()


def test_zero_byte_generic_buffers_use_the_process_sentinel() -> None:
    runtime = CExecutionRuntime()
    resource = _resource(None, extent=0)
    readonly = np.empty(0, dtype=np.float32)
    readonly.flags.writeable = False
    writable = ClaimedExporter(bytearray(), shape=(0,), claimed_nbytes=0)
    runtime.launch(resource, (readonly, writable))
    runtime.copy(writable, np.empty(0, dtype=np.float32), source_offset=0, destination_offset=0, nbytes=0)
    runtime.copy(readonly, np.empty(0, dtype=np.float32), source_offset=0, destination_offset=0, nbytes=0)
    resource.clear()


def test_status_and_ctypes_failures_translate_to_launch_error() -> None:
    runtime = CExecutionRuntime()
    failing = _resource(None, status=7)
    with pytest.raises(LaunchError) as caught:
        runtime.launch(failing, (np.zeros(1, np.float32), np.zeros(1, np.float32)))
    assert caught.value.status == 7
    failing.clear()

    class FailingCallable:
        restype = ctypes.c_int32
        argtypes: ClassVar[list[Any]] = [ctypes.POINTER(ctypes.c_void_p)]

        def __call__(self, _args):
            raise RuntimeError("ctypes dispatch failure")

    bad = _resource(None)
    object.__setattr__(bad, "callable", FailingCallable())
    with pytest.raises(LaunchError, match="ctypes dispatch failure"):
        runtime.launch(bad, (np.zeros(1, np.float32), np.zeros(1, np.float32)))
    bad.clear()


def test_arena_alignment_bounds_zero_copy_and_overlap_safe_copy() -> None:
    runtime = CExecutionRuntime()
    arena = runtime.allocate_arena(MemoryArena("cpu", 16, 32))
    view = runtime.view(arena, offset=0, size_bytes=16, dtype=np.float32, shape=(4,))
    assert isinstance(view, CHostBuffer)
    assert view.ctypes.data % np.dtype(np.float32).alignment == 0
    view.array[:] = [1, 2, 3, 4]
    with pytest.raises(ValueError, match="bounds"):
        runtime.view(arena, offset=24, size_bytes=16, dtype=np.float32, shape=(4,))
    runtime.copy(view, view, source_offset=0, destination_offset=4, nbytes=12)
    assert np.asarray(view).tolist() == [1, 1, 2, 3]
    runtime.free_arena(arena)
    with pytest.raises(ValueError, match="freed"):
        runtime.view(arena, offset=0, size_bytes=0)
    zero = runtime.zero_arena
    empty = runtime.view(zero, offset=0, size_bytes=0, dtype=np.float32, shape=(0,))
    assert isinstance(empty, CHostBuffer)
    with pytest.raises(ValueError, match="nonzero"):
        runtime.view(zero, offset=0, size_bytes=4)


def test_c_views_accept_generated_mixed_dtype_memory_plan() -> None:
    _schedule, memory_plan = _mixed_dtype_plan()
    runtime = CExecutionRuntime()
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


def test_synchronize_and_constant_binding_are_synchronous_noops() -> None:
    runtime = CExecutionRuntime()
    constant = np.array([1.0], dtype=np.float32)
    assert runtime.bind_constant(constant) is constant
    assert runtime.synchronize() is None


@pytest.mark.skipif(shutil.which("clang") is None, reason="requires clang")
def test_real_compile_prepare_run_repeatedly_and_clear_lifecycle() -> None:
    source = Tensor.input("phase2_runtime_source", (2, 2), dtype="float32")
    schedule = create_schedule(source + 1, use_cache=False)
    memory_plan = plan_memory(schedule)
    backend = CBackend(COptions(clang_path=shutil.which("clang")))
    compiled = compile_schedule(schedule, backend=backend)
    artifact = getattr(compiled[0].resource, "artifact_path", None)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = CExecutionRuntime()
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
    )
    try:
        first = np.arange(4, dtype=np.float32).reshape(2, 2)
        first.flags.writeable = False
        output = executable.run((first,))[0]
        assert np.asarray(output).tolist() == [[1.0, 2.0], [3.0, 4.0]]
        second = executable.run((np.zeros((2, 2), dtype=np.float32),))[0]
        assert np.asarray(second).tolist() == [[1.0, 1.0], [1.0, 1.0]]
    finally:
        executable.clear()
        executable.clear()
    assert artifact is not None
    assert not os.path.exists(artifact)


@pytest.mark.skipif(shutil.which("clang") is None, reason="requires clang")
def test_real_parallel_broadcast_permutation_and_multi_output_match_numpy() -> None:
    source = Tensor.input("runtime_parallel_broadcast", (2, 3, 4), dtype="float32")
    bias = Tensor.input("runtime_parallel_bias", (4,), dtype="float32")
    source_data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    bias_data = np.arange(4, dtype=np.float32)
    broadcast = _run_real_schedule(source + bias, (source_data, bias_data))[0]
    np.testing.assert_array_equal(broadcast, source_data + bias_data)

    permuted_source = Tensor.input("runtime_parallel_permutation", (2, 3, 4), dtype="float32")
    permuted = _run_real_schedule(permuted_source.transpose(0, 1) + 1, (source_data,))[0]
    np.testing.assert_array_equal(permuted, np.transpose(source_data, (1, 0, 2)) + 1)

    multi_source = Tensor.input("runtime_parallel_multi_output", (2, 3, 4), dtype="float32")
    first, second = _run_real_schedule(
        (multi_source + 1, multi_source * 2), (source_data,)
    )
    np.testing.assert_array_equal(first, source_data + 1)
    np.testing.assert_array_equal(second, source_data * 2)


@pytest.mark.skipif(shutil.which("clang") is None, reason="requires clang")
def test_real_movement_fanout_recomputation_matches_numpy() -> None:
    history = Tensor.input("runtime_fanout_history", (2, 3), dtype="float32")
    current = Tensor.input("runtime_fanout_current", (2, 1), dtype="float32")
    concatenated = Tensor.concat((history, current), axis=1)
    history_output = concatenated._slice((slice(None), slice(0, 3)))
    proposal = concatenated._slice((slice(None), slice(3, 4)))
    reduced = (proposal + 1).sum(1)
    history_values = np.arange(6, dtype=np.float32).reshape(2, 3)
    current_values = np.asarray([[10.0], [20.0]], dtype=np.float32)

    actual = _run_real_schedule(
        (history_output, reduced), (history_values, current_values)
    )
    expected_concat = np.concatenate((history_values, current_values), axis=1)
    expected = (
        expected_concat[:, :3],
        (expected_concat[:, 3:] + 1).sum(axis=1),
    )
    for result, wanted in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, wanted)


@pytest.mark.skipif(shutil.which("clang") is None, reason="requires clang")
def test_real_compile_rank_three_nested_attention_matches_numpy() -> None:
    from core import Tensor

    query = Tensor.input("runtime_attention_q", (2, 3, 4), dtype="float32")
    key = Tensor.input("runtime_attention_k", (2, 3, 4), dtype="float32")
    value = Tensor.input("runtime_attention_v", (2, 3, 4), dtype="float32")
    output = query.matmul(key.transpose(-2, -1)).softmax().matmul(value)
    schedule = create_schedule(output, use_cache=False)
    memory_plan = plan_memory(schedule)
    backend = CBackend(COptions(clang_path=shutil.which("clang")))
    compiled = compile_schedule(schedule, backend=backend)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = CExecutionRuntime()
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
    )
    rng = np.random.default_rng(2026)
    query_data, key_data, value_data = (
        rng.normal(size=(2, 3, 4)).astype(np.float32) for _ in range(3)
    )
    scores = np.matmul(query_data, np.swapaxes(key_data, -1, -2))
    shifted = scores - scores.max(axis=-1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    expected = probabilities @ value_data
    try:
        actual = np.asarray(executable.run((query_data, key_data, value_data))[0])
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
    finally:
        executable.clear()


@pytest.mark.skipif(shutil.which("clang") is None, reason="requires clang")
def test_real_compile_masked_rank_three_attention_matches_numpy() -> None:
    from core import Tensor
    from core.tensor import where

    query = Tensor.input("runtime_masked_attention_q", (2, 3, 4), dtype="float32")
    key = Tensor.input("runtime_masked_attention_k", (2, 3, 4), dtype="float32")
    value = Tensor.input("runtime_masked_attention_v", (2, 3, 4), dtype="float32")
    causal = Tensor.input("runtime_masked_attention_mask", (3, 3), dtype="bool")
    scores = query.matmul(key.transpose(-2, -1))
    output = where(causal, scores, -1.0e9).softmax().matmul(value)
    schedule = create_schedule(output, use_cache=False)
    memory_plan = plan_memory(schedule)
    backend = CBackend(COptions(clang_path=shutil.which("clang")))
    compiled = compile_schedule(schedule, backend=backend)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = CExecutionRuntime()
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
    )
    rng = np.random.default_rng(2027)
    query_data, key_data, value_data = (
        rng.normal(size=(2, 3, 4)).astype(np.float32) for _ in range(3)
    )
    causal_data = np.tril(np.ones((3, 3), dtype=bool))
    scores_data = np.matmul(query_data, np.swapaxes(key_data, -1, -2))
    masked_scores = np.where(causal_data, scores_data, -1.0e9)
    shifted = masked_scores - masked_scores.max(axis=-1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    expected = probabilities @ value_data
    try:
        actual = np.asarray(executable.run((causal_data, query_data, key_data, value_data))[0])
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
    finally:
        executable.clear()


@pytest.mark.skipif(shutil.which("clang") is None, reason="requires clang")
def test_real_compile_dynamic_negative_infinity_attention_mask_matches_numpy() -> None:
    from core.tensor import where

    query = Tensor.input("runtime_dynamic_inf_mask_q", (2, 3, 4), dtype="float32")
    key = Tensor.input("runtime_dynamic_inf_mask_k", (2, 3, 4), dtype="float32")
    value = Tensor.input("runtime_dynamic_inf_mask_v", (2, 3, 4), dtype="float32")
    mask = Tensor.input("runtime_dynamic_inf_mask", (3, 3), dtype="bool")
    scores = query.matmul(key.transpose(-2, -1))
    output = where(mask, scores, float("-inf")).softmax().matmul(value)

    query_data = np.array(
        [[[1.0, 0.0, 0.5, -0.5], [0.0, 1.0, -0.5, 0.5], [0.5, -0.5, 1.0, 0.0]],
         [[-1.0, 0.5, 0.0, 1.0], [0.5, 1.0, -1.0, 0.0], [1.0, 0.0, 0.5, -1.0]]],
        dtype=np.float32,
    )
    key_data = np.array(
        [[[0.5, 1.0, 0.0, -0.5], [1.0, 0.0, 0.5, -1.0], [0.0, 0.5, 1.0, -0.5]],
         [[1.0, -0.5, 0.5, 0.0], [0.0, 1.0, -0.5, 0.5], [0.5, 0.0, 1.0, -1.0]]],
        dtype=np.float32,
    )
    value_data = np.array(
        [[[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0], [2.0, 4.0, 1.0, 3.0]],
         [[-1.0, 0.0, 1.0, 2.0], [2.0, 1.0, 0.0, -1.0], [0.5, -0.5, 1.5, -1.5]]],
        dtype=np.float32,
    )
    mask_data = np.array(
        [[True, False, True], [False, True, True], [True, True, False]], dtype=bool
    )
    schedule = create_schedule(output, use_cache=False)
    memory_plan = plan_memory(schedule)
    backend = CBackend(COptions(clang_path=shutil.which("clang")))
    compiled = compile_schedule(schedule, backend=backend)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = CExecutionRuntime()
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
    )

    scores_data = np.matmul(query_data, np.swapaxes(key_data, -1, -2))
    masked_scores = np.where(mask_data, scores_data, -np.inf)
    shifted = masked_scores - masked_scores.max(axis=-1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    expected = probabilities @ value_data
    try:
        actual = np.asarray(executable.run((mask_data, query_data, key_data, value_data))[0])
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
    finally:
        executable.clear()
