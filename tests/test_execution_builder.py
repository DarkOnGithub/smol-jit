import time
from dataclasses import dataclass

import numpy as np
import pytest

import execution.builder as builder_module
from core import Tensor
from execution import (
    ArenaBufferRef,
    CompiledProgram,
    CompiledProgramManifest,
    ConstantRef,
    InputRef,
    KernelCall,
    build_execution_plan,
    compile_kernels,
    compile_schedule,
)
from schedule import MemoryPlan, plan_memory
from schedule.fusion import RangeKernel
from schedule.ir import Materialization, MaterializationReason, Schedule, SymbolicBuffer
from schedule.kernel.linear import LinearKernelIR, LinearSemantics
from schedule.kernel.scheduled import SerialSchedulePolicy


@dataclass
class FakeBackend:
    device: str = "cpu"

    def __post_init__(self):
        self.validated = []

    def validate_resource(self, resource, device):
        self.validated.append((resource, device))
        if getattr(resource, "device", device) != device:
            raise ValueError("resource device mismatch")


class CompileBackend:
    def __init__(self, *, parallel: bool = False, failures=()):
        self.supports_parallel_compile = parallel
        self.schedule_policy: object = SerialSchedulePolicy()
        self.failures = dict(failures)
        self.started = []
        self.cleared = []
        self.active = 0
        self.max_active = 0

    def compile(self, kernel):
        index = kernel.output_buffer_ids[0]
        self.started.append(index)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.supports_parallel_compile:
                time.sleep((3 - index) * 0.002)
            if index in self.failures:
                raise self.failures[index]
            return f"resource-{index}"
        finally:
            self.active -= 1

    def clear(self, resource):
        self.cleared.append(resource)


def _linear_kernels(count: int) -> tuple[LinearKernelIR, ...]:
    return tuple(
        LinearKernelIR((), (index,), 0, (), LinearSemantics())
        for index in range(count)
    )


def _chain() -> tuple[Schedule, MemoryPlan]:
    source = Tensor.input("builder_source", (4,), dtype="float32").node
    middle = (Tensor._wrap(source) + 1).node
    output = (Tensor._wrap(middle) * 2).node
    kernels = (
        RangeKernel((), (source,), (middle,), ()),
        RangeKernel((), (middle,), (output,), ()),
    )
    schedule = Schedule(
        kernels,
        ((), (0,)),
        (
            SymbolicBuffer(source, read_only=True),
            SymbolicBuffer(middle, owner=0),
            SymbolicBuffer(output, owner=1),
        ),
        (Materialization(output, MaterializationReason.REQUESTED_OUTPUT),),
    )
    return schedule, plan_memory(schedule)


def test_builder_resolves_ids_and_preserves_exact_manifest_abi_order() -> None:
    schedule, memory_plan = _chain()
    backend = FakeBackend()
    resources = (object(), object())
    compiled = tuple(
        CompiledProgram(CompiledProgramManifest(index, inputs, outputs), resource)
        for index, (inputs, outputs, resource) in enumerate(
            (((0,), (1,), resources[0]), ((1,), (2,), resources[1]))
        )
    )

    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    offsets = {placement.buffer_id: placement.offset for placement in memory_plan.placements}
    assert plan.inputs == (InputRef(0, 0),)
    assert plan.constants == ()
    assert plan.outputs == (ArenaBufferRef(2, offsets[2]),)
    assert plan.steps == (
        KernelCall(0, (InputRef(0, 0), ArenaBufferRef(1, offsets[1]))),
        KernelCall(
            1,
            (
                ArenaBufferRef(1, offsets[1]),
                ArenaBufferRef(2, offsets[2]),
            ),
        ),
    )
    assert backend.validated == [(resources[0], "cpu"), (resources[1], "cpu")]
    assert all(not isinstance(step, tuple) for step in plan.steps)


def test_builder_resolves_external_ndarray_constants_separately() -> None:
    source = Tensor.input("constant_builder_source", (2,), dtype="float32").node
    constant = Tensor.constant(np.ones((2,), dtype=np.float32)).node
    output = (Tensor._wrap(source) + 1).node
    schedule = Schedule(
        (RangeKernel((), (source, constant), (output,), ()),),
        ((),),
        (
            SymbolicBuffer(source, read_only=True),
            SymbolicBuffer(constant, read_only=True),
            SymbolicBuffer(output, owner=0),
        ),
        (Materialization(output, MaterializationReason.REQUESTED_OUTPUT),),
    )
    memory_plan = plan_memory(schedule)
    compiled = (
        CompiledProgram(CompiledProgramManifest(0, (0, 1), (2,)), object()),
    )
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=FakeBackend())
    assert plan.constants == (ConstantRef(1, 0),)
    assert isinstance(plan.steps[0], KernelCall)
    assert plan.steps[0].args == (InputRef(0, 0), ConstantRef(1, 0), ArenaBufferRef(2, 0))


def test_builder_rejects_manifest_source_mismatch_and_backend_device_mismatch() -> None:
    schedule, memory_plan = _chain()
    wrong = (CompiledProgram(CompiledProgramManifest(0, (1,), (1,)), object()),)
    with pytest.raises(ValueError, match="input IDs"):
        build_execution_plan(schedule, memory_plan, wrong + wrong, backend=FakeBackend())

    compiled = tuple(
        CompiledProgram(CompiledProgramManifest(index, inputs, outputs), object())
        for index, (inputs, outputs) in enumerate((((0,), (1,)), ((1,), (2,))))
    )
    with pytest.raises(ValueError, match="backend device"):
        build_execution_plan(
            schedule, memory_plan, compiled, backend=FakeBackend(device="gpu")
        )


def test_builder_has_no_implicit_copies_or_barriers() -> None:
    schedule, memory_plan = _chain()
    compiled = tuple(
        CompiledProgram(CompiledProgramManifest(index, inputs, outputs), object())
        for index, (inputs, outputs) in enumerate((((0,), (1,)), ((1,), (2,))))
    )
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=FakeBackend())
    assert all(type(step) is KernelCall for step in plan.steps)


def test_compile_kernels_preserves_order_and_parallelism() -> None:
    backend = CompileBackend(parallel=True)
    result = compile_kernels(_linear_kernels(3), backend, max_workers=3)
    assert [bundle.manifest.program_id for bundle in result] == [0, 1, 2]
    assert [bundle.resource for bundle in result] == ["resource-0", "resource-1", "resource-2"]
    assert backend.max_active > 1


def test_compile_kernels_serializes_non_thread_safe_backends_and_validates_workers() -> None:
    backend = CompileBackend()
    result = compile_kernels(_linear_kernels(3), backend, max_workers=3)
    assert len(result) == 3
    assert backend.max_active == 1
    assert compile_kernels((), backend) == ()
    with pytest.raises(TypeError, match="max_workers"):
        compile_kernels(_linear_kernels(1), backend, max_workers=True)
    with pytest.raises(ValueError, match="max_workers"):
        compile_kernels(_linear_kernels(1), backend, max_workers=0)
    with pytest.raises(TypeError, match="exact tuple"):
        compile_kernels(list(_linear_kernels(1)), backend)  # type: ignore[arg-type]


def test_compile_kernels_indexed_failure_clears_all_successes() -> None:
    first = RuntimeError("index one")
    second = RuntimeError("index two")
    backend = CompileBackend(parallel=True, failures=((1, first), (2, second)))
    with pytest.raises(RuntimeError) as raised:
        compile_kernels(_linear_kernels(4), backend, max_workers=4)
    assert raised.value is first
    assert sorted(backend.cleared) == ["resource-0", "resource-3"]


def test_parallel_result_wrapping_failure_clears_resources_in_index_order(monkeypatch) -> None:
    backend = CompileBackend(parallel=True)

    class FailingCompiledProgram:
        def __new__(cls, manifest, resource):
            if manifest.program_id == 1:
                raise RuntimeError("manifest wrapping failed")
            return (manifest, resource)

    monkeypatch.setattr(builder_module, "CompiledProgram", FailingCompiledProgram)
    with pytest.raises(RuntimeError, match="manifest wrapping failed"):
        compile_kernels(_linear_kernels(4), backend, max_workers=4)
    assert backend.cleared == [
        "resource-0",
        "resource-1",
        "resource-2",
        "resource-3",
    ]


def test_compile_schedule_uses_backend_policy_and_linear_ir_order() -> None:
    schedule, _memory_plan = _chain()
    backend = CompileBackend()
    result = compile_schedule(schedule, backend=backend)
    assert len(result) == len(schedule.kernels)
    assert [bundle.manifest.program_id for bundle in result] == [0, 1]

    backend.schedule_policy = None
    with pytest.raises(ValueError, match="schedule policy"):
        compile_schedule(schedule, backend=backend)
