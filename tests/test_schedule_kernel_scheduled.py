"""Focused contract tests for ``schedule.kernel.scheduled``."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from core import Tensor
from schedule import create_schedule
from schedule.kernel import resolve_buffer_ids, schedule_global
from schedule.fusion.ir import (
    ArgReduce,
    ExprFactory,
    ExprOp,
    Range,
    RangeKind,
    Reduce,
    ReduceOp,
    TieBreak,
)

from _schedule_kernel_helpers import (
    loads_in_expr,
    lexical_statements,
    nested_for_axis_ids,
    replace_first_statement,
    schedule_one,
    scheduled,
    single_kernel,
    statements_of_type,
    swap_first_statements,
    walk_expr,
)


AxisBinding = scheduled.AxisBinding
AxisPlan = scheduled.AxisPlan
Block = scheduled.Block
ComputeReduction = scheduled.ComputeReduction
For = scheduled.For
RangeBinding = scheduled.RangeBinding
ScheduledAxis = scheduled.ScheduledAxis
ScheduledKernelIR = scheduled.ScheduledKernelIR
WriteStore = scheduled.WriteStore


def test_serial_baseline_binds_each_logical_range_once_and_nests_deterministically() -> None:
    value = Tensor.input("serial_source", (2, 3), dtype="float32") + 1
    kernel = single_kernel(value)
    ir = schedule_one(kernel)

    assert ir.source is kernel
    assert ir.input_buffer_ids == (0,)
    assert ir.output_buffer_ids == (100,)
    assert tuple(axis.binding for axis in ir.axes) == (
        AxisBinding.SERIAL,
        AxisBinding.SERIAL,
    )
    assert tuple(axis.extent for axis in ir.axes) == (2, 3)
    assert tuple(binding.range_id for binding in ir.bindings) == tuple(
        range_.id for range_ in kernel.loop_ranges
    )
    for axis, binding, range_ in zip(ir.axes, ir.bindings, kernel.loop_ranges):
        assert binding.axis_ids == (axis.id,)
        assert binding.strides == (1,)
        assert binding.offset == 0
        assert binding.extent == range_.extent
        assert not binding.needs_mask
    assert nested_for_axis_ids(ir.body) == tuple(axis.id for axis in ir.axes)
    assert statements_of_type(ir, WriteStore) == (WriteStore(0),)
    scheduled.validate_scheduled_kernel(ir)


def test_records_are_immutable_and_axis_plan_is_a_policy_boundary() -> None:
    axis = ScheduledAxis(4, 8, AxisBinding.SERIAL)
    binding = RangeBinding(7, (4,), (1,), 0, 8)
    plan = AxisPlan((axis,), (binding,))
    assert plan.axes == (axis,)
    assert plan.bindings == (binding,)
    with pytest.raises((AttributeError, TypeError)):
        axis.extent = 9  # type: ignore[misc]

    class MalformedPolicy:
        name = "malformed"

        def plan_axes(self, kernel):
            return AxisPlan((axis,), ())

    kernel = single_kernel(Tensor.input("policy_source", (8,), dtype="float32") + 1)
    with pytest.raises((ValueError, TypeError, KeyError), match="binding|range|0"):
        schedule_one(kernel, MalformedPolicy())


def test_parallel_candidate_validation_requires_one_outer_serial_nonreduction_axis() -> None:
    kernel = single_kernel(Tensor.input("candidate_validation", (2, 8), dtype="float32") + 1)
    baseline = schedule_one(kernel)
    forged_inner = replace(
        baseline,
        axes=tuple(
            replace(axis, parallel_candidate=index == 1)
            for index, axis in enumerate(baseline.axes)
        ),
    )
    with pytest.raises(ValueError, match="outermost"):
        forged_inner.validate()

    forged_binding = replace(
        baseline,
        axes=tuple(
            replace(
                axis,
                parallel_candidate=index == 0,
                binding=AxisBinding.PROGRAM if index == 0 else axis.binding,
            )
            for index, axis in enumerate(baseline.axes)
        ),
    )
    with pytest.raises(ValueError, match="SERIAL"):
        forged_binding.validate()

    forged_many = replace(
        baseline,
        axes=tuple(replace(axis, parallel_candidate=True) for axis in baseline.axes),
    )
    with pytest.raises(ValueError, match="at most one"):
        forged_many.validate()


def test_policy_contract_rejects_affine_binding_that_can_escape_without_a_mask() -> None:
    source = Tensor.input("unmasked_policy_source", (4,), dtype="float32") + 1
    kernel = single_kernel(source)
    axis = ScheduledAxis(0, 4, AxisBinding.SERIAL)

    class UnmaskedPolicy:
        name = "unmasked"

        def plan_axes(self, kernel):
            return AxisPlan(
                (axis,),
                (RangeBinding(kernel.loop_ranges[0].id, (0,), (2,), 0, 4),),
            )

    with pytest.raises((ValueError, TypeError), match="mask|extent|stride"):
        schedule_one(kernel, UnmaskedPolicy())


@pytest.mark.parametrize(
    "value",
    [
        Tensor.input("broadcast_base", (1, 3), dtype="float32").expand(2, 3)
        + Tensor.input("broadcast_rhs", (2, 1), dtype="float32"),
        Tensor.input("reshape_base", (2, 3), dtype="float32").reshape(3, 2),
        Tensor.input("permute_base", (2, 3), dtype="float32").permute(1, 0),
    ],
    ids=["broadcast", "reshape", "permute"],
)
def test_scheduling_keeps_source_view_and_broadcast_expr_dags_by_identity(value) -> None:
    kernel = single_kernel(value)
    ir = schedule_one(kernel)
    assert ir.source is kernel
    assert tuple(statement.store_index for statement in statements_of_type(ir, WriteStore)) == tuple(
        range(len(kernel.stores))
    )
    for source_store, scheduled_store in zip(
        kernel.stores, statements_of_type(ir, WriteStore)
    ):
        assert source_store.value in tuple(walk_expr(source_store.value))
        assert scheduled_store.store_index < len(kernel.stores)
    # No scheduled expression copy may replace the immutable source DAG.
    assert ir.source.stores[0].value is kernel.stores[0].value
    assert ir.source.stores[0].indices is kernel.stores[0].indices


def test_predicates_concat_and_gather_metadata_survive_scheduling() -> None:
    left = Tensor.input("scheduled_concat_left", (2, 2), dtype="float32")
    right = Tensor.input("scheduled_concat_right", (2, 1), dtype="float32")
    concat_kernel = single_kernel(Tensor.concat((left, right), axis=1))
    concat_value = concat_kernel.stores[0].value
    assert concat_value.op is ExprOp.SELECT
    concat_loads = loads_in_expr(concat_value)
    assert len(concat_loads) == 2
    assert all(load.predicate is not None for load in concat_loads)
    concat_ir = schedule_one(concat_kernel)
    assert concat_ir.source.stores[0].value is concat_value

    data = Tensor.input("scheduled_gather_data", (2, 5, 4), dtype="float32")
    indices = Tensor.input("scheduled_gather_indices", (2, 4), dtype="int64")
    gather_kernel = single_kernel(data.gather(1, indices))
    gather_load = next(
        load for load in loads_in_expr(gather_kernel.stores[0].value) if load.buffer is data.node
    )
    assert len(gather_load.bounds_checks) == 1
    assert gather_load.bounds_checks[0].index is gather_load.indices[1]
    assert gather_load.bounds_checks[0].extent == 5
    gather_ir = schedule_one(gather_kernel)
    assert gather_ir.source.stores[0].value is gather_kernel.stores[0].value


@pytest.mark.parametrize("method,op", [("sum", ReduceOp.SUM), ("max", ReduceOp.MAX)])
def test_serial_reductions_are_before_the_store_and_bind_declared_axes(method, op) -> None:
    source = Tensor.input(f"{method}_scheduled", (2, 3, 4), dtype="float32")
    kernel = single_kernel(getattr(source, method)((2, 0), keepdims=True))
    ir = schedule_one(kernel)
    reductions = statements_of_type(ir, ComputeReduction)
    stores = statements_of_type(ir, WriteStore)
    assert len(reductions) == 1
    assert len(stores) == 1
    reduction = reductions[0]
    assert reduction.expression is kernel.stores[0].value
    assert isinstance(reduction.expression.arg, Reduce)
    assert reduction.expression.arg.op is op
    declared = reduction.expression.arg.ranges
    binding_by_range = {binding.range_id: binding for binding in ir.bindings}
    assert reduction.axis_ids == tuple(
        axis_id
        for range_ in declared
        for axis_id in binding_by_range[range_.id].axis_ids
    )
    axis_by_id = {axis.id: axis for axis in ir.axes}
    assert tuple(
        axis_by_id[axis_id].extent for axis_id in reduction.axis_ids
    ) == tuple(range_.extent for range_ in declared)
    lexical = lexical_statements(ir)
    assert lexical.index(reductions[0]) < lexical.index(stores[0])
    assert reduction.result_id == 0


@pytest.mark.parametrize("method,op", [("sum", ReduceOp.SUM), ("max", ReduceOp.MAX)])
def test_multi_axis_reductions_preserve_declared_range_order(method, op) -> None:
    source = Tensor.input(f"multi_axis_{method}_scheduled", (2, 3, 4), dtype="float32")
    kernel = single_kernel(getattr(source, method)((0, 2), keepdims=True))
    ir = schedule_one(kernel)
    reduction = statements_of_type(ir, ComputeReduction)[0]
    metadata = reduction.expression.arg
    assert isinstance(metadata, Reduce)
    assert metadata.op is op
    assert tuple(item.extent for item in metadata.ranges) == (2, 4)
    binding_by_range = {binding.range_id: binding for binding in ir.bindings}
    assert reduction.axis_ids == tuple(
        axis_id
        for range_ in metadata.ranges
        for axis_id in binding_by_range[range_.id].axis_ids
    )
    assert all(axis.binding is AxisBinding.SERIAL for axis in ir.axes)


@pytest.mark.parametrize(
    "value",
    [
        Tensor.scalar(3, dtype="float32") + 1,
        Tensor.input("serial_zero_rank", (), dtype="float32") + 1,
    ],
    ids=["scalar", "zero-rank"],
)
def test_serial_scalar_and_zero_rank_kernels_use_empty_axis_fallback(value) -> None:
    kernel = single_kernel(value)
    ir = schedule_one(kernel)
    scheduled.validate_scheduled_kernel(ir)
    assert ir.axes == ()
    assert ir.bindings == ()
    assert ir.body.statements == (WriteStore(0),)


def test_argmax_keeps_first_tie_metadata_and_reduction_epilogue() -> None:
    source = Tensor.input("argmax_scheduled", (2, 3), dtype="float32")
    value = source.argmax(1) + 1
    kernel = single_kernel(value)
    reduction = statements_of_type(schedule_one(kernel), ComputeReduction)
    assert len(reduction) == 1
    expression = reduction[0].expression
    assert expression.op is ExprOp.ARG_REDUCE
    assert isinstance(expression.arg, ArgReduce)
    assert expression.arg.tie_break is TieBreak.FIRST
    assert reduction[0].result_id == 0
    assert any(item.op is ExprOp.ADD for item in walk_expr(kernel.stores[0].value))


def test_compound_softmax_reductions_are_stable_topological_and_singleton() -> None:
    source = Tensor.input("compound_scheduled", (2, 4), dtype="float32")
    kernel = single_kernel(source.softmax())
    ir = schedule_one(kernel)
    reductions = statements_of_type(ir, ComputeReduction)
    assert len(reductions) == 2
    assert [item.expression.op for item in reductions] == [ExprOp.REDUCE, ExprOp.REDUCE]
    assert [item.expression.arg.op for item in reductions] == [ReduceOp.MAX, ReduceOp.SUM]
    assert [item.result_id for item in reductions] == [0, 1]
    assert reductions[0].expression in tuple(walk_expr(reductions[1].expression))
    assert tuple(statement.axis_id for statement in statements_of_type(ir, For)) == tuple(
        binding.axis_ids[0]
        for range_ in kernel.loop_ranges
        for binding in ir.bindings
        if binding.range_id == range_.id
    )
    assert statements_of_type(ir, WriteStore) == (WriteStore(0),)


def test_compound_reductions_are_inside_row_scope_before_inner_output_store_loop() -> None:
    source = Tensor.input("compound_scope_scheduled", (2, 4), dtype="float32")
    kernel = single_kernel(source.softmax())
    ir = schedule_one(kernel)

    bindings = {binding.range_id: binding for binding in ir.bindings}
    row_axis = bindings[kernel.loop_ranges[0].id].axis_ids[0]
    output_axis = bindings[kernel.loop_ranges[1].id].axis_ids[0]
    outer = ir.body.statements[0]
    assert isinstance(outer, For)
    assert outer.axis_id == row_axis

    # The reductions are row-scoped: they occur after entering the row loop,
    # but before entering the inner output-coordinate loop.
    row_statements = outer.body.statements
    inner_index = next(
        index
        for index, statement in enumerate(row_statements)
        if isinstance(statement, For) and statement.axis_id == output_axis
    )
    assert inner_index == 2
    assert all(
        isinstance(statement, ComputeReduction)
        for statement in row_statements[:inner_index]
    )
    assert [statement.result_id for statement in row_statements[:inner_index]] == [0, 1]

    inner = row_statements[inner_index]
    assert isinstance(inner, For)
    assert tuple(
        statement.store_index
        for statement in inner.body.statements
        if isinstance(statement, WriteStore)
    ) == (0,)
    assert not any(
        isinstance(statement, WriteStore) for statement in row_statements
    )


def test_multiple_stores_preserve_requested_source_store_order() -> None:
    source = Tensor.input("multi_store_scheduled", (4,), dtype="float32")
    schedule = create_schedule((source + 1, source * 2), use_cache=False)
    schedule.validate()
    kernel = schedule.kernels[0]
    ir = schedule_one(kernel, inputs=(11,), outputs=(21, 22))
    assert ir.input_buffer_ids == (11,)
    assert ir.output_buffer_ids == (21, 22)
    assert tuple(item.store_index for item in statements_of_type(ir, WriteStore)) == (0, 1)


def test_global_scheduler_preserves_dependency_order_and_global_buffer_ids() -> None:
    """Schedule a stable producer/consumer graph in global buffer order."""
    source = Tensor.input("global_dependency_source", (2, 3), dtype="float32")
    producer = source + 1
    graph_schedule = create_schedule(
        (producer, producer.sum(1)),
        use_cache=False,
    )
    graph_schedule.validate()
    assert len(graph_schedule.kernels) == 2
    assert graph_schedule.dependencies == ((), (0,))

    result = schedule_global(
        graph_schedule,
        policy=scheduled.SerialSchedulePolicy(),
    )
    assert len(result) == len(graph_schedule.kernels)
    assert tuple(item.source for item in result) == graph_schedule.kernels
    assert tuple(
        (item.input_buffer_ids, item.output_buffer_ids) for item in result
    ) == (((0,), (1,)), ((1,), (2,)))
    for item, kernel in zip(result, graph_schedule.kernels):
        assert (item.input_buffer_ids, item.output_buffer_ids) == resolve_buffer_ids(
            graph_schedule, kernel
        )
        scheduled.validate_scheduled_kernel(item)


def test_rendering_is_compact_stable_and_contains_no_addresses() -> None:
    kernel = single_kernel(Tensor.input("render_scheduled", (3,), dtype="float32") + 1)
    ir = schedule_one(kernel)
    renderer = getattr(ir, "render", None)
    if renderer is None:
        renderer = scheduled.render_scheduled_kernel
    text = renderer()
    assert text == renderer()
    assert "scheduled kernel inputs=[0] outputs=[100]" in text
    assert "serial" in text
    assert "for" in text
    assert "store #0" in text
    assert "0x" not in text


def test_validation_rejects_malformed_axis_result_store_and_buffer_references() -> None:
    kernel = single_kernel(Tensor.input("malformed_scheduled", (4,), dtype="float32") + 1)
    ir = schedule_one(kernel)

    def check(candidate, pattern):
        with pytest.raises((ValueError, TypeError), match=pattern):
            scheduled.validate_scheduled_kernel(candidate)

    duplicate_axes = replace(ir, axes=(ir.axes[0], replace(ir.axes[0], extent=4)))
    check(duplicate_axes, "axis|unique|duplicate")

    unknown_binding = replace(
        ir,
        bindings=(replace(ir.bindings[0], axis_ids=(999,)),),
    )
    check(unknown_binding, "axis|reference|declared")

    wrong_store = replace(
        ir, body=replace_first_statement(ir.body, WriteStore, WriteStore(99))
    )
    check(wrong_store, "store")

    wrong_buffer_counts = replace(ir, input_buffer_ids=())
    check(wrong_buffer_counts, "input|buffer|count")

    nonserial_for = replace(
        ir,
        axes=(replace(ir.axes[0], binding=AxisBinding.PROGRAM),),
        body=Block((For(ir.axes[0].id, Block((WriteStore(0),))),)),
    )
    check(nonserial_for, "serial|For|axis")


def test_validation_rejects_unowned_reduction_and_result_use_order() -> None:
    source = Tensor.input("bad_reduction_source", (2, 3), dtype="float32")
    kernel = single_kernel(source.sum(1))
    ir = schedule_one(kernel)
    reduction = statements_of_type(ir, ComputeReduction)[0]

    foreign_factory = ExprFactory()
    foreign_loop = Range(100, 2, RangeKind.LOOP)
    foreign_reduce = Range(101, 3, RangeKind.REDUCE)
    foreign_load = foreign_factory.load(source.node, (foreign_factory.axis(foreign_loop),), dtype=np.float32)
    foreign_expr = foreign_factory.reduce(
        ReduceOp.SUM,
        (foreign_reduce,),
        foreign_load,
        0.0,
        dtype=np.float32,
    )
    malformed = replace(
        ir,
        body=replace_first_statement(
            ir.body,
            ComputeReduction,
            replace(reduction, expression=foreign_expr),
        ),
    )
    with pytest.raises((ValueError, TypeError), match="source|reduction|owned"):
        scheduled.validate_scheduled_kernel(
            malformed
        )

    use_before_define = replace(
        ir,
        body=swap_first_statements(ir.body, ComputeReduction, WriteStore),
    )
    with pytest.raises((ValueError, TypeError), match="before|topolog|result"):
        scheduled.validate_scheduled_kernel(use_before_define)
