import threading
from dataclasses import dataclass, replace

import numpy as np
import pytest

from backends import Backend
from core import Tensor
from execution import (
    ArenaBufferRef,
    BufferCopy,
    CompiledProgram,
    CompiledProgramManifest,
    ConstantRef,
    Executable,
    InputBindingMode,
    InputRef,
    LaunchError,
    NativeTiming,
    ReplayBuild,
    ReplayUnavailable,
    Synchronize,
    build_execution_plan,
    prepare,
    prepare_program_set,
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


class PhysicalFakeBuffer(FakeBuffer):
    @property
    def strides(self) -> tuple[int, ...]:
        itemsize = np.dtype(self.dtype).itemsize
        stride = itemsize
        values = []
        for extent in reversed(self.shape):
            values.append(stride)
            stride *= extent
        return tuple(reversed(values))

    @property
    def is_contiguous(self) -> bool:
        return True

    def data_ptr(self) -> int:
        return 1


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
        self.configuration = 0

    def compatibility_signature(self):
        return type(self), self.device, self.configuration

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
    def __init__(self, resource_count=1):
        super().__init__(resource_count)
        self.replay_builds = 0
        self.replay_cleared = []

    def build_replay(self, plan, compiled, **context):
        self.replay_builds += 1
        return FakeReplay()

    def clear_replay(self, resource):
        self.replay_cleared.append(resource)
        resource.clear()


class BoundReplayBackend(FakeBackend):
    def __init__(self, resource_count=1, *, events=None, fail=False):
        super().__init__(resource_count)
        self.bound = None
        self.bound_replay = None
        self.events = [] if events is None else events
        self.fail = fail

    def build_bound_replay(self, plan, compiled, runtime, arena, views, constants):
        self.bound = (runtime, arena, dict(views), constants)
        if self.fail:
            raise RuntimeError("bound replay construction failed")
        self.bound_replay = FakeReplay()
        return self.bound_replay

    def clear_replay(self, resource):
        self.events.append("replay")
        resource.clear()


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

    def view(self, arena, *, offset, size_bytes, dtype, shape, writable):
        del dtype, shape, writable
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


def test_stable_inputs_use_the_stable_subset_and_require_prepare_identity() -> None:
    schedule, memory_plan = _chain()
    compiled = _compiled()
    backend = FakeBackend(2)
    base = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    plan = replace(base, input_binding_modes=(InputBindingMode.STABLE,))
    stable = PhysicalFakeBuffer((4,), np.dtype("float32"))
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=FakeRuntime(),
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
        stable_inputs=(stable,),
    )
    executable.run((stable,))
    with pytest.raises(ValueError, match="prepare-time adapter"):
        executable.run((FakeBuffer((4,), np.dtype("float32")),))
    executable.clear()

    with pytest.raises(ValueError, match="STABLE input subset"):
        prepare(
            plan,
            schedule=schedule,
            runtime=FakeRuntime(),
            memory_plan=memory_plan,
            compiled=compiled,
            backend=backend,
            constants=(),
        )


def test_stable_preparation_fails_closed_without_physical_storage_evidence() -> None:
    schedule, memory_plan = _chain()
    compiled = _compiled()
    backend = FakeBackend(2)
    base = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    plan = replace(base, input_binding_modes=(InputBindingMode.STABLE,))

    class NoPointer:
        shape = (4,)
        dtype = np.dtype("float32")
        device = "cpu"
        nbytes = 16
        memory_space = "cpu"
        strides = (4,)
        is_contiguous = True

    with pytest.raises(TypeError, match="data pointer"):
        prepare(
            plan,
            schedule=schedule,
            runtime=FakeRuntime(),
            memory_plan=memory_plan,
            compiled=compiled,
            backend=backend,
            constants=(),
            stable_inputs=(NoPointer(),),
        )


def test_stable_storage_rebinding_is_rejected_before_launch() -> None:
    schedule, memory_plan = _chain()
    compiled = _compiled()
    backend = FakeBackend(2)
    plan = replace(
        build_execution_plan(schedule, memory_plan, compiled, backend=backend),
        input_binding_modes=(InputBindingMode.STABLE,),
    )

    class MutablePhysical:
        shape = (4,)
        dtype = np.dtype("float32")
        device = "cpu"
        nbytes = 16
        memory_space = "cpu"
        strides = (4,)
        is_contiguous = True

        def __init__(self):
            self.pointer = 101

        def data_ptr(self):
            return self.pointer

    stable = MutablePhysical()
    runtime = FakeRuntime()
    executable = prepare(
        plan,
        schedule=schedule,
        runtime=runtime,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
        constants=(),
        stable_inputs=(stable,),
    )
    try:
        executable.run((stable,))
        stable.pointer = 202
        with pytest.raises(ValueError, match="physical binding changed"):
            executable.run((stable,))
        assert len(runtime.launches) == 2
    finally:
        executable.clear()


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


def test_bound_replay_is_built_after_bindings_and_bypasses_shared_dispatch() -> None:
    schedule, memory_plan = _chain()
    compiled = _compiled()
    events = []
    backend = BoundReplayBackend(2, events=events)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = FakeRuntime()
    executable = prepare(
        plan, schedule=schedule, runtime=runtime, memory_plan=memory_plan,
        compiled=compiled, backend=backend, constants=(),
    )
    assert backend.bound is not None
    assert backend.bound[0] is runtime
    assert backend.bound[1] is executable._arena
    assert backend.bound[2] == executable._views
    assert executable.replay_enabled

    executable.run((FakeBuffer((4,), np.dtype("float32")),))
    assert runtime.launches[0][0] is backend.bound_replay
    assert len(runtime.launches) == 1
    executable.clear()


def test_bound_replay_failure_rolls_back_bound_storage_and_programs() -> None:
    schedule, memory_plan = _chain()
    compiled = _compiled()
    backend = BoundReplayBackend(2, fail=True)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    runtime = FakeRuntime()
    with pytest.raises(RuntimeError, match="bound replay construction"):
        prepare(
            plan, schedule=schedule, runtime=runtime, memory_plan=memory_plan,
            compiled=compiled, backend=backend, constants=(),
        )
    assert backend.bound is not None
    assert len(runtime.freed) == 1
    assert backend.cleared == ["program-0", "program-1"]


@pytest.mark.parametrize("bound_result", [None, ReplayBuild(None, "capture unavailable")])
def test_required_replay_rejects_missing_bound_resource(bound_result) -> None:
    schedule, memory_plan = _chain()
    compiled = _compiled()

    class RequiredBackend(FakeBackend):
        options = type("Options", (), {"replay": "required"})()

        def __init__(self, result):
            super().__init__(2)
            self.result = result

        def build_bound_replay(self, *args, **kwargs):
            return self.result

    backend = RequiredBackend(bound_result)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    with pytest.raises(ReplayUnavailable, match="capture unavailable|required replay"):
        prepare(
            plan,
            schedule=schedule,
            runtime=FakeRuntime(),
            memory_plan=memory_plan,
            compiled=compiled,
            backend=backend,
            constants=(),
        )
    assert backend.cleared == ["program-0", "program-1"]


def test_bound_replay_cleanup_precedes_arena_and_program_set_cleanup() -> None:
    schedule, memory_plan = _chain()
    compiled = _compiled()
    events = []
    backend = BoundReplayBackend(2, events=events)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)

    class OrderedRuntime(FakeRuntime):
        def free_arena(self, arena):
            events.append("arena")
            super().free_arena(arena)

    executable = prepare(
        plan, schedule=schedule, runtime=OrderedRuntime(), memory_plan=memory_plan,
        compiled=compiled, backend=backend, constants=(),
    )
    executable.clear()
    assert events == ["replay", "arena"]
    assert backend.cleared == ["program-0", "program-1"]


def test_native_timing_hook_supplies_kernel_durations() -> None:
    schedule, memory_plan = _chain()
    compiled = _compiled()
    backend = FakeBackend(2)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)

    class TimedRuntime(FakeRuntime):
        def __init__(self):
            super().__init__()
            self.native_durations = iter((101, 202))

        def launch_timed(self, program, args):
            super().launch(program, args)
            return NativeTiming((next(self.native_durations),), 1)

    runtime = TimedRuntime()
    executable = prepare(
        plan, schedule=schedule, runtime=runtime, memory_plan=memory_plan,
        compiled=compiled, backend=backend, constants=(),
    )
    _, profile = executable.run_profiled((FakeBuffer((4,), np.dtype("float32")),))
    assert tuple(item.duration_ns for item in profile.kernel_ns) == (101, 202)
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


def test_leased_profile_completes_after_clear_marks_executable_closed() -> None:
    schedule, memory_plan = _chain()
    backend = FakeBackend(2)
    compiled = _compiled()
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    executable = prepare(
        plan, schedule=schedule, runtime=FakeRuntime(), memory_plan=memory_plan,
        compiled=compiled, backend=backend, constants=(),
    )

    class ClearEntryCondition(threading.Condition):
        def __init__(self):
            super().__init__()
            self.entered = threading.Event()

        def __enter__(self):
            result = super().__enter__()
            self.entered.set()
            return result

    condition = ClearEntryCondition()
    executable._condition = condition
    clear_thread = threading.Thread(target=executable.clear)
    try:
        with executable._run_lease():
            condition.entered.clear()
            clear_thread.start()
            assert condition.entered.wait(5)
            with condition:
                assert executable._cleared
            outputs, profile = executable._run_profiled_impl(
                (FakeBuffer((4,), np.dtype("float32")),)
            )
            assert len(outputs) == 1
            assert profile.completed
            assert clear_thread.is_alive()
        clear_thread.join(5)
        assert not clear_thread.is_alive()
        with pytest.raises(RuntimeError, match="cleared"):
            executable.run((FakeBuffer((4,), np.dtype("float32")),))
    finally:
        if clear_thread.is_alive():
            clear_thread.join(5)
        executable.clear()


def test_prepared_program_set_shares_kernels_replay_and_keeps_arenas_independent() -> None:
    schedule, memory_plan = _chain()
    backend = ReplayBackend(2)
    compiled = _compiled()
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    program_set = prepare_program_set(
        plan, schedule=schedule, memory_plan=memory_plan,
        compiled=compiled, backend=backend,
    )
    first_runtime = FakeRuntime()
    second_runtime = FakeRuntime()
    first = prepare(
        plan, schedule=schedule, runtime=first_runtime, memory_plan=memory_plan,
        program_set=program_set, constants=(),
    )
    second = prepare(
        plan, schedule=schedule, runtime=second_runtime, memory_plan=memory_plan,
        program_set=program_set, constants=(),
    )
    assert backend.replay_builds == 1
    assert first._arena is not second._arena
    program_set.close()
    first.clear()
    assert backend.cleared == []
    second.run((FakeBuffer((4,), np.dtype("float32")),))
    second.clear()
    assert len(backend.replay_cleared) == 1
    assert backend.cleared == ["program-0", "program-1"]
    second.clear()
    with pytest.raises(RuntimeError, match="creator reference"):
        prepare(
            plan, schedule=schedule, runtime=FakeRuntime(), memory_plan=memory_plan,
            program_set=program_set, constants=(),
        )


def test_failed_borrow_only_releases_its_arena_and_reference() -> None:
    schedule, memory_plan = _chain()
    backend = FakeBackend(2)
    compiled = _compiled()
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    program_set = prepare_program_set(
        plan, schedule=schedule, memory_plan=memory_plan,
        compiled=compiled, backend=backend,
    )
    first = prepare(
        plan, schedule=schedule, runtime=FakeRuntime(), memory_plan=memory_plan,
        program_set=program_set, constants=(),
    )
    class FailingViewRuntime(FakeRuntime):
        def view(self, arena, *, offset, size_bytes, dtype, shape, writable):
            raise RuntimeError("view allocation failed")

    failed_runtime = FailingViewRuntime()
    with pytest.raises(RuntimeError, match="view allocation"):
        prepare(
            plan, schedule=schedule, runtime=failed_runtime,
            memory_plan=memory_plan, program_set=program_set,
            constants=(),
        )
    assert backend.cleared == []
    assert len(failed_runtime.freed) == 1
    program_set.close()
    first.run((FakeBuffer((4,), np.dtype("float32")),))
    first.clear()
    assert backend.cleared == ["program-0", "program-1"]


def test_program_set_mismatch_and_creation_failure_preserve_exact_counts() -> None:
    schedule, memory_plan = _chain()
    compiled = _compiled()
    backend = FakeBackend(2)
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    program_set = prepare_program_set(
        plan, schedule=schedule, memory_plan=memory_plan,
        compiled=compiled, backend=backend,
    )
    executable = prepare(
        plan, schedule=schedule, runtime=FakeRuntime(), memory_plan=memory_plan,
        program_set=program_set, constants=(),
    )
    mismatch = replace(plan, steps=plan.steps + (Synchronize(),))
    with pytest.raises(ValueError, match="incompatible"):
        prepare(
            mismatch, schedule=schedule, runtime=FakeRuntime(),
            memory_plan=memory_plan, program_set=program_set, constants=(),
        )
    assert program_set.reference_count == 2
    backend.configuration = 1
    with pytest.raises(ValueError, match="incompatible"):
        prepare(
            plan, schedule=schedule, runtime=FakeRuntime(),
            memory_plan=memory_plan, program_set=program_set, constants=(),
        )
    assert program_set.reference_count == 2
    program_set.close()
    executable.clear()

    class FailingReplayBackend(FakeBackend):
        def build_replay(self, plan, compiled, **context):
            raise RuntimeError("replay construction failed")

    failed_backend = FailingReplayBackend(2)
    with pytest.raises(RuntimeError, match="replay construction"):
        prepare_program_set(
            plan, schedule=schedule, memory_plan=memory_plan,
            compiled=compiled, backend=failed_backend,
        )
    assert failed_backend.cleared == ["program-0", "program-1"]


def test_program_set_tracks_default_backend_subclass_configuration() -> None:
    class ConfigurableBackend(Backend):
        def __init__(self) -> None:
            super().__init__("configurable", "cpu")
            self.configuration = 0
            self.resources = ["program-0", "program-1"]
            self.cleared: list[str] = []

        def validate_resource(self, resource, device):
            assert device == self.device

        def clear(self, resource):
            self.cleared.append(resource)

    schedule, memory_plan = _chain()
    compiled = _compiled()
    backend = ConfigurableBackend()
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    program_set = prepare_program_set(
        plan,
        schedule=schedule,
        memory_plan=memory_plan,
        compiled=compiled,
        backend=backend,
    )
    backend.configuration = 1
    with pytest.raises(ValueError, match="incompatible"):
        prepare(
            plan,
            schedule=schedule,
            runtime=FakeRuntime(),
            memory_plan=memory_plan,
            program_set=program_set,
            constants=(),
        )
    assert program_set.reference_count == 1
    program_set.close()
    assert backend.cleared == ["program-0", "program-1"]


@pytest.mark.parametrize("profiled", [False, True])
def test_clear_waits_for_active_run_before_freeing_arena(profiled: bool) -> None:
    schedule, memory_plan = _chain()
    backend = FakeBackend(2)
    compiled = _compiled()
    plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)

    class BlockingRuntime(FakeRuntime):
        def __init__(self):
            super().__init__()
            self.entered = threading.Event()
            self.release = threading.Event()

        def launch(self, program, args):
            self.entered.set()
            assert self.release.wait(5)
            super().launch(program, args)

    runtime = BlockingRuntime()
    executable = prepare(
        plan, schedule=schedule, runtime=runtime, memory_plan=memory_plan,
        compiled=compiled, backend=backend, constants=(),
    )
    run_error = []

    def invoke():
        try:
            if profiled:
                executable.run_profiled((FakeBuffer((4,), np.dtype("float32")),))
            else:
                executable.run((FakeBuffer((4,), np.dtype("float32")),))
        except Exception as error:  # noqa: BLE001 - diagnostic aid
            run_error.append(error)

    runner = threading.Thread(target=invoke)
    runner.start()
    assert runtime.entered.wait(5)
    clearer = threading.Thread(target=executable.clear)
    clearer.start()
    clearer.join(0.05)
    assert clearer.is_alive()
    assert runtime.freed == []
    runtime.release.set()
    runner.join(5)
    clearer.join(5)
    assert run_error == []
    assert len(runtime.freed) == 1
