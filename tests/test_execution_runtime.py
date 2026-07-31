from dataclasses import dataclass, replace

import numpy as np
import pytest

from core import Tensor
from execution import (
    ArenaBufferRef,
    BufferCopy,
    CompiledProgram,
    CompiledProgramManifest,
    ConstantRef,
    Executable,
    InputRef,
    LaunchError,
    Synchronize,
    build_execution_plan,
    prepare,
)
from schedule import MemoryPlan, plan_memory
from schedule.fusion import RangeKernel
from schedule.ir import Materialization, MaterializationReason, Schedule, SymbolicBuffer


@dataclass(frozen=True)
class FakeBuffer:
    shape: tuple[int, ...]
    dtype: np.dtype
    device: str = "cpu"
    nbytes: int = 0
    memory_space: str = "cpu"

    def __post_init__(self):
        if not self.nbytes:
            object.__setattr__(
                self,
                "nbytes",
                int(np.prod(self.shape, dtype=np.int64)) * np.dtype(self.dtype).itemsize,
            )


@dataclass(frozen=True)
class FakeArena:
    name: str
    device: str = "cpu"


@dataclass(frozen=True)
class FakeView:
    arena: FakeArena
    offset: int
    size_bytes: int


class FakeBackend:
    device = "cpu"

    def __init__(self, resource_count=1):
        self.cleared = []
        self.resources = [f"program-{index}" for index in range(resource_count)]

    def validate_resource(self, resource, device):
        assert device == self.device

    def clear(self, resource):
        self.cleared.append(resource)


class FakeReplay:
    def __init__(self):
        self.cleared = False

    def clear(self):
        self.cleared = True


class ReplayBackend(FakeBackend):
    def build_replay(self, plan, compiled, **context):
        return FakeReplay()


class FakeRuntime:
    selected_device = "cpu"

    def __init__(self, *, bind_failure=False, zero_size=False):
        self.zero_arena = FakeArena("zero")
        self.bind_failure = bind_failure
        self.zero_size = zero_size
        self.validated_arenas = []
        self.allocated = []
        self.freed = []
        self.views = []
        self.bound_constants = []
        self.launches = []
        self.copies = []
        self.synchronizations = 0

    def validate_arena(self, arena, device):
        self.validated_arenas.append((arena, device))

    def allocate_arena(self, arena):
        self.allocated.append(arena)
        return FakeArena("allocated")

    def view(self, arena, *, offset, size_bytes):
        view = FakeView(arena, offset, size_bytes)
        self.views.append(view)
        return view

    def free_arena(self, arena):
        self.freed.append(arena)

    def bind_constant(self, buffer):
        if self.bind_failure:
            raise RuntimeError("constant binding failed")
        handle = ("constant", len(self.bound_constants), buffer)
        self.bound_constants.append(handle)
        return handle

    def launch(self, program, args):
        self.launches.append((program, args))

    def copy(self, source, destination, *, source_offset, destination_offset, nbytes):
        self.copies.append(
            (source, destination, source_offset, destination_offset, nbytes)
        )

    def synchronize(self):
        self.synchronizations += 1


def _chain() -> tuple[Schedule, MemoryPlan]:
    source = Tensor.input("runtime_source", (4,), dtype="float32").node
    middle = (Tensor._wrap(source) + 1).node
    output = (Tensor._wrap(middle) * 2).node
    schedule = Schedule(
        (
            RangeKernel((), (source,), (middle,), ()),
            RangeKernel((), (middle,), (output,), ()),
        ),
        ((), (0,)),
        (
            SymbolicBuffer(source, read_only=True),
            SymbolicBuffer(middle, owner=0),
            SymbolicBuffer(output, owner=1),
        ),
        (Materialization(output, MaterializationReason.REQUESTED_OUTPUT),),
    )
    return schedule, plan_memory(schedule)


def _compiled() -> tuple[CompiledProgram, ...]:
    return (
        CompiledProgram(CompiledProgramManifest(0, (0,), (1,)), "program-0"),
        CompiledProgram(CompiledProgramManifest(1, (1,), (2,)), "program-1"),
    )


def test_prepare_runs_repeatedly_and_clears_idempotently() -> None:
    schedule, memory_plan = _chain()
    backend = FakeBackend(2)
    compiled = _compiled()
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = FakeRuntime()
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
    )
    assert isinstance(executable, Executable)
    first = FakeBuffer((4,), np.dtype("float32"))
    second = FakeBuffer((4,), np.dtype("float32"))
    outputs = executable.run((first,))
    executable.run((second,))
    assert len(outputs) == 1
    assert len(runtime.allocated) == 1
    assert len(runtime.views) == 2
    assert runtime.validated_arenas[0] == (runtime.zero_arena, "cpu")
    assert len(runtime.launches) == 4
    executable.clear()
    executable.clear()
    assert len(runtime.freed) == 1
    assert backend.cleared == ["program-0", "program-1"]
    assert executable._views == {}
    assert executable._constants == ()
    assert executable._compiled == ()
    with pytest.raises(RuntimeError, match="cleared"):
        executable.run((first,))


def test_prepare_binds_constants_once_and_dispatches_copy_and_barrier() -> None:
    source = Tensor.input("runtime_constant_source", (2,), dtype="float32").node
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
    compiled = (CompiledProgram(CompiledProgramManifest(0, (0, 1), (2,)), "program-0"),)
    backend = FakeBackend()
    base = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    plan = replace(
        base,
        steps=base.steps
        + (
            BufferCopy(InputRef(0, 0), ArenaBufferRef(2, 0), 0, 0, 4),
            Synchronize(),
        ),
    )
    runtime = FakeRuntime()
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(FakeBuffer((2,), np.dtype("float32")),),
    )
    executable.run((FakeBuffer((2,), np.dtype("float32")),))
    executable.run((FakeBuffer((2,), np.dtype("float32")),))
    assert len(runtime.bound_constants) == 1
    assert len(runtime.copies) == 2
    assert runtime.synchronizations == 2
    assert runtime.launches[0][1][1][0] == "constant"


def test_run_profiled_uses_constant_size_for_constant_to_arena_copy() -> None:
    source = Tensor.input("runtime_profile_constant_source", (2,), dtype="float32").node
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
    compiled = (CompiledProgram(CompiledProgramManifest(0, (0, 1), (2,)), "program-0"),)
    backend = FakeBackend()
    base = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    plan = replace(
        base,
        steps=base.steps
        + (BufferCopy(ConstantRef(1, 0), ArenaBufferRef(2, 0), 4, 0, 4),),
    )
    runtime = FakeRuntime()
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(FakeBuffer((2,), np.dtype("float32")),),
    )

    _, profile = executable.run_profiled((FakeBuffer((2,), np.dtype("float32")),))

    assert profile.completed
    assert len(runtime.copies) == 1
    assert runtime.copies[0][0] == runtime.bound_constants[0]
    assert runtime.copies[0][2:] == (4, 0, 4)
    executable.clear()


def test_prepare_uses_zero_arena_for_zero_size_without_allocating_or_freeing() -> None:
    value = (Tensor.input("runtime_zero", (0,), dtype="float32") + 1).node
    schedule = Schedule(
        (RangeKernel((), (), (value,), ()),),
        ((),),
        (SymbolicBuffer(value, owner=0),),
        (Materialization(value, MaterializationReason.REQUESTED_OUTPUT),),
    )
    memory_plan = plan_memory(schedule)
    compiled = (CompiledProgram(CompiledProgramManifest(0, (), (0,)), "program-0"),)
    backend = FakeBackend()
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = FakeRuntime()
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
    )
    executable.run(())
    assert runtime.allocated == []
    assert runtime.freed == []
    assert runtime.views == [FakeView(runtime.zero_arena, 0, 0)]


def test_prepare_rolls_back_arena_and_resources_on_constant_failure() -> None:
    source = Tensor.input("runtime_rollback_source", (2,), dtype="float32").node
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
    compiled = (CompiledProgram(CompiledProgramManifest(0, (0, 1), (2,)), "program-0"),)
    backend = FakeBackend()
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = FakeRuntime(bind_failure=True)
    with pytest.raises(RuntimeError, match="constant binding"):
        prepare(
            plan,
            schedule=schedule,
            runtime=runtime,
            memory_plan=memory_plan,
            compiled=compiled,
            backend=backend,
            constants=(FakeBuffer((2,), np.dtype("float32")),),
        )
    assert len(runtime.allocated) == 1
    assert len(runtime.freed) == 1
    assert backend.cleared == ["program-0"]


def test_run_rejects_binding_metadata_and_device_mismatches() -> None:
    schedule, memory_plan = _chain()
    compiled = _compiled()
    backend = FakeBackend(2)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=FakeRuntime(),
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
    )
    with pytest.raises(ValueError, match="shape"):
        executable.run((FakeBuffer((3,), np.dtype("float32")),))
    with pytest.raises(ValueError, match="device"):
        executable.run((FakeBuffer((4,), np.dtype("float32"), device="gpu"),))


def test_run_rejects_external_copy_source_overflow_before_dispatch() -> None:
    schedule, memory_plan = _chain()
    compiled = _compiled()
    backend = FakeBackend(2)
    base = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    plan = replace(
        base,
        steps=base.steps
        + (BufferCopy(InputRef(0, 0), ArenaBufferRef(1, 0), 13, 0, 4),),
    )
    runtime = FakeRuntime()
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
    )
    with pytest.raises(ValueError, match="source binding"):
        executable.run((FakeBuffer((4,), np.dtype("float32")),))
    assert runtime.copies == []


def test_launch_error_gets_first_step_and_program_context() -> None:
    schedule, memory_plan = _chain()
    compiled = _compiled()
    backend = FakeBackend(2)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)

    class FailingRuntime(FakeRuntime):
        def launch(self, program, args):
            raise LaunchError("native status", status=13)

    executable = prepare(
        plan,
        schedule=schedule,
        runtime=FailingRuntime(),
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
    )
    with pytest.raises(LaunchError) as caught:
        executable.run((FakeBuffer((4,), np.dtype("float32")),))
    assert caught.value.status == 13
    assert caught.value.step == 0
    assert caught.value.program == 0
    executable.clear()


def test_run_profiled_times_normal_launches_and_warmup_repetitions() -> None:
    schedule, memory_plan = _chain()
    compiled = _compiled()
    backend = FakeBackend(2)
    runtime = FakeRuntime()
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
    )
    outputs, profile = executable.run_profiled((FakeBuffer((4,), np.dtype("float32")),))
    assert len(outputs) == 1
    assert profile.mode == "per_kernel"
    assert profile.launch_count == 2
    assert profile.completed
    assert tuple((item.step, item.program) for item in profile.kernel_ns) == ((0, 0), (1, 1))
    steady = executable.run_profiled_repeated(
        (FakeBuffer((4,), np.dtype("float32")),), warmup=2, repetitions=3
    )
    assert len(steady) == 3
    assert len(runtime.launches) == 2 + (2 * 2) + (2 * 3)
    with pytest.raises(ValueError):
        executable.run_profiled_repeated((), repetitions=0)
    executable.clear()


def test_run_profiled_bypasses_replay_and_reports_normal_launches() -> None:
    schedule, memory_plan = _chain()
    compiled = _compiled()
    backend = ReplayBackend(2)
    runtime = FakeRuntime()
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    executable = prepare(plan, schedule=schedule, runtime=runtime, memory_plan=memory_plan,
                         compiled=compiled, backend=backend, constants=())
    assert executable.replay_enabled
    _, profile = executable.run_profiled((FakeBuffer((4,), np.dtype("float32")),))
    assert profile.mode == "per_kernel"
    assert profile.launch_count == 2
    assert len(runtime.launches) == 2
    executable.clear()


def test_profiled_normal_launch_error_preserves_status_and_partial_timing() -> None:
    schedule, memory_plan = _chain()
    compiled = _compiled()
    backend = FakeBackend(2)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)

    class FailingRuntime(FakeRuntime):
        def launch(self, program, args):
            raise LaunchError("profile status", status=17)

    executable = prepare(plan, schedule=schedule, runtime=FailingRuntime(), memory_plan=memory_plan,
                         compiled=compiled, backend=backend, constants=())
    with pytest.raises(LaunchError) as caught:
        executable.run_profiled((FakeBuffer((4,), np.dtype("float32")),))
    assert caught.value.profile_result is not None
    assert not caught.value.profile_result.completed
    assert caught.value.profile_result.error_status == 17
    assert caught.value.profile_result.error_step == 0
    assert caught.value.profile_result.error_program == 0
    assert caught.value.profile_result.launch_count == 1
    executable.clear()
