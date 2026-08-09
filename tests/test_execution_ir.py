from dataclasses import FrozenInstanceError

import pytest

from core import Tensor
from execution import (
    ArenaBufferRef,
    BufferCopy,
    CompiledProgramManifest,
    ExecutionPlan,
    InputBindingMode,
    InputRef,
    KernelCall,
    Synchronize,
    render_execution_plan,
    validate_execution_plan,
)
from schedule import plan_memory
from schedule.fusion import RangeKernel
from schedule.ir import Materialization, MaterializationReason, Schedule, SymbolicBuffer


def _plan_memory():
    source = Tensor.input("ir_source", (4,), dtype="float32").node
    value = (Tensor._wrap(source) + 1).node
    schedule = Schedule(
        (RangeKernel((), (source,), (value,), ()),),
        ((),),
        (SymbolicBuffer(source, read_only=True), SymbolicBuffer(value, owner=0)),
        (Materialization(value, MaterializationReason.REQUESTED_OUTPUT),),
    )
    return schedule, plan_memory(schedule)


def test_exact_frozen_records_and_deterministic_rendering() -> None:
    _schedule, memory_plan = _plan_memory()
    manifest = CompiledProgramManifest(0, (0,), (1,))
    plan = ExecutionPlan(
        (InputRef(0, 0),),
        (),
        (ArenaBufferRef(1, 0),),
        (manifest,),
        (
            KernelCall(0, (InputRef(0, 0), ArenaBufferRef(1, 0))),
            BufferCopy(InputRef(0, 0), ArenaBufferRef(1, 0), 0, 0, 4),
            Synchronize(),
        ),
    )

    validate_execution_plan(plan, memory_plan)
    assert render_execution_plan(plan) == render_execution_plan(plan)
    assert "kernel program=0 args=[input[0]=>b0, arena[b1+0]]" in str(plan)
    assert "copy source=input[0]=>b0+0" in str(plan)
    assert "synchronize" in str(plan)
    assert plan.input_binding_modes == (InputBindingMode.STAGED,)
    assert "mode=STAGED" in str(plan)
    with pytest.raises(FrozenInstanceError):
        plan.steps = ()  # type: ignore[misc]


def test_local_validator_rejects_unknown_variants_and_bad_output_placement() -> None:
    _schedule, memory_plan = _plan_memory()
    manifest = CompiledProgramManifest(0, (0,), (1,))

    class UnknownRef(InputRef):
        pass

    with pytest.raises(TypeError, match="exact InputRef"):
        validate_execution_plan(
            ExecutionPlan((UnknownRef(0, 0),), (), (ArenaBufferRef(1, 0),), (manifest,), ()),
            memory_plan,
        )

    with pytest.raises(ValueError, match="every compiled manifest"):
        validate_execution_plan(
            ExecutionPlan(
                (InputRef(0, 0),),
                (),
                (ArenaBufferRef(1, 0),),
                (manifest,),
                (),
            ),
            memory_plan,
        )


def test_copy_destination_must_be_owned_and_ranges_are_checked() -> None:
    _schedule, memory_plan = _plan_memory()
    manifest = CompiledProgramManifest(0, (0,), (1,))
    plan = ExecutionPlan(
        (InputRef(0, 0),),
        (),
        (ArenaBufferRef(1, 0),),
        (manifest,),
        (
            KernelCall(0, (InputRef(0, 0), ArenaBufferRef(1, 0))),
            BufferCopy(InputRef(0, 0), ArenaBufferRef(1, 0), 0, 1, 16),
        ),
    )
    with pytest.raises(ValueError, match="destination range"):
        validate_execution_plan(plan, memory_plan)

    with pytest.raises(TypeError):
        BufferCopy(InputRef(0, 0), InputRef(0, 0), 0, 0, 1)  # type: ignore[arg-type]


def test_copy_arena_source_range_overflow_is_rejected() -> None:
    _schedule, memory_plan = _plan_memory()
    manifest = CompiledProgramManifest(0, (0,), (1,))
    plan = ExecutionPlan(
        (InputRef(0, 0),),
        (),
        (ArenaBufferRef(1, 0),),
        (manifest,),
        (
            KernelCall(0, (InputRef(0, 0), ArenaBufferRef(1, 0))),
            BufferCopy(ArenaBufferRef(1, 0), ArenaBufferRef(1, 0), 1, 0, 16),
        ),
    )
    with pytest.raises(ValueError, match="source range"):
        validate_execution_plan(plan, memory_plan)


def test_manifest_and_call_have_no_launch_metadata() -> None:
    assert set(CompiledProgramManifest.__slots__) == {
        "program_id",
        "input_buffer_ids",
        "output_buffer_ids",
    }
    assert set(KernelCall.__slots__) == {"program_id", "args"}


def test_input_binding_modes_are_aligned_and_typed() -> None:
    _schedule, _memory_plan = _plan_memory()
    manifest = CompiledProgramManifest(0, (0,), (1,))
    with pytest.raises(ValueError, match="count"):
        ExecutionPlan(
            (InputRef(0, 0),),
            (),
            (ArenaBufferRef(1, 0),),
            (manifest,),
            (KernelCall(0, (InputRef(0, 0), ArenaBufferRef(1, 0))),),
            (InputBindingMode.STAGED, InputBindingMode.STABLE),
        )
    with pytest.raises(TypeError, match="InputBindingMode"):
        ExecutionPlan(
            (InputRef(0, 0),),
            (),
            (ArenaBufferRef(1, 0),),
            (manifest,),
            (KernelCall(0, (InputRef(0, 0), ArenaBufferRef(1, 0))),),
            ("stable",),  # type: ignore[arg-type]
        )
