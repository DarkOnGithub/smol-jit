import numpy as np
import pytest

from core import Tensor
from graph.traversal import (
    compute_use_counts_outputs,
    compute_users_outputs,
    topological_order_outputs,
)
from schedule.fusion import (
    BoundsCheck,
    BoundsPolicy,
    ExprFactory,
    ExprOp,
    Range,
    RangeKernel,
    RangeKind,
    ReduceOp,
    Store,
    render_kernel,
)


def test_zero_extents_are_valid_but_negative_extents_are_not() -> None:
    zero_loop = Range(0, 0, RangeKind.LOOP)
    zero_reduce = Range(1, 0, RangeKind.REDUCE)
    assert zero_loop.extent == zero_reduce.extent == 0

    factory = ExprFactory()
    check = BoundsCheck(factory.constant(0, np.int32), 0)
    assert check.extent == 0
    with pytest.raises(ValueError, match="non-negative"):
        Range(2, -1, RangeKind.LOOP)
    with pytest.raises(ValueError, match="non-negative"):
        BoundsCheck(factory.constant(0, np.int32), -1)


def test_hash_consing_and_safe_local_simplification() -> None:
    factory = ExprFactory()
    axis = Range(0, 8, RangeKind.LOOP)
    index = factory.axis(axis, np.int32)
    zero = factory.constant(0, np.int32)
    one = factory.constant(1, np.int32)

    assert factory.add(index, zero) is index
    assert factory.mul(one, index) is index
    assert factory.mod(index, one).arg == np.int32(0)
    assert factory.add(index, zero) is factory.add(index, zero)
    assert (
        factory.add(factory.constant(2, np.int32), factory.constant(3, np.int32)).arg
        == 5
    )


def test_unary_constants_remain_expression_nodes_for_lowering() -> None:
    factory = ExprFactory()
    literal = factory.constant(2.0, np.float32)
    for operation, create in (
        (ExprOp.NEG, factory.neg),
        (ExprOp.EXP, factory.exp),
        (ExprOp.LOG, factory.log),
        (ExprOp.RSQRT, factory.rsqrt),
        (ExprOp.SIN, factory.sin),
        (ExprOp.COS, factory.cos),
    ):
        expression = create(literal)
        assert expression.op is operation
        assert expression.inputs == (literal,)
    assert (
        factory.add(
            factory.constant(2.0, np.float32), factory.constant(3.0, np.float32)
        ).op
        is ExprOp.ADD
    )

    symbolic_float = factory.load(
        Tensor.input("float_source", (), dtype="float32").node,
        (),
        dtype=np.float32,
    )
    assert (
        factory.mod(symbolic_float, factory.constant(1.0, np.float32)).op is ExprOp.MOD
    )


def test_constant_comparisons_preserve_operand_dtypes() -> None:
    factory = ExprFactory()
    left = factory.constant(2, np.int32)
    right = factory.constant(3, np.int32)
    assert factory.lt(left, right).op is ExprOp.CONST
    assert bool(factory.lt(left, right).arg) is True
    assert bool(factory.le(left, right).arg) is True
    assert bool(factory.gt(left, right).arg) is False
    assert bool(factory.ge(left, right).arg) is False
    assert bool(factory.eq(left, right).arg) is False

    assert bool(
        factory.lt(factory.constant(-1, np.int32), factory.constant(1, np.int32)).arg
    )
    assert bool(
        factory.eq(factory.constant(2, np.int32), factory.constant(2, np.int32)).arg
    )


def test_guarded_select_and_bounds_checks_validate() -> None:
    factory = ExprFactory()
    axis = Range(0, 4, RangeKind.LOOP)
    source = Tensor.input("source", (4,), dtype="int32").node
    index = factory.axis(axis)
    predicate = factory.compare(ExprOp.LT, index, factory.constant(2))
    check = BoundsCheck(index, 4, BoundsPolicy.ERROR)
    load = factory.load(
        source, (index,), dtype=np.int32, predicate=predicate, bounds_checks=(check,)
    )
    selected = factory.select(predicate, load, factory.constant(0, np.int32))
    kernel = RangeKernel(
        (axis,), (source,), (source,), (Store(source, (index,), selected),)
    )

    kernel.validate()
    assert "predicate=" in render_kernel(kernel)
    assert "ERROR" in render_kernel(kernel)

    unguarded = factory.load(source, (index,), dtype=np.int32)
    ordinary_select = RangeKernel(
        (axis,),
        (source,),
        (source,),
        (Store(source, (index,), factory.select(predicate, unguarded, unguarded)),),
    )
    ordinary_select.validate()
    assert "load(" in render_kernel(ordinary_select)


def test_structurally_equal_load_and_reduce_metadata_hash_cons() -> None:
    factory = ExprFactory()
    loop_a = Range(0, 2, RangeKind.LOOP)
    loop_b = Range(0, 2, RangeKind.LOOP)
    reduce_a = Range(1, 3, RangeKind.REDUCE)
    reduce_b = Range(1, 3, RangeKind.REDUCE)
    source = Tensor.input("source", (2,), dtype="int32").node
    index_a = factory.axis(loop_a, np.int32)
    index_b = factory.axis(loop_b, np.int32)
    load_a = factory.load(source, (index_a,), dtype=np.int32)
    load_b = factory.load(source, (index_b,), dtype=np.int32)
    assert load_a is load_b

    value = factory.add(index_a, factory.axis(reduce_a), dtype=np.int32)
    same_value = factory.add(index_b, factory.axis(reduce_b), dtype=np.int32)
    reduced_a = factory.reduce(ReduceOp.SUM, (reduce_a,), value, 0, dtype=np.int32)
    reduced_b = factory.reduce(ReduceOp.SUM, (reduce_b,), same_value, 0, dtype=np.int32)
    assert reduced_a is reduced_b

    output = Tensor.input("output", (), dtype="int32").node
    RangeKernel(
        (loop_b,),
        (source, output),
        (output,),
        (Store(output, (), reduced_a),),
    ).validate()


def test_store_value_dtype_and_store_index_reduction_scope_are_validated() -> None:
    factory = ExprFactory()
    loop = Range(0, 1, RangeKind.LOOP)
    reduction = Range(1, 2, RangeKind.REDUCE)
    source = Tensor.input("source", (1,), dtype="int32").node
    output = Tensor.input("output", (1,), dtype="int32").node
    index = factory.axis(loop, np.int32)
    value = factory.reduce(
        ReduceOp.SUM,
        (reduction,),
        factory.axis(reduction, np.int32),
        0,
        dtype=np.int32,
    )
    # A reduction range used by a store index is still collected and checked
    # against another reduction with the same ID.
    duplicate = factory.reduce(
        ReduceOp.SUM,
        (Range(1, 2, RangeKind.REDUCE),),
        factory.neg(factory.axis(Range(1, 2, RangeKind.REDUCE), np.int32)),
        0,
        dtype=np.int32,
    )
    kernel = RangeKernel(
        (loop,),
        (source, output),
        (output,),
        (Store(output, (factory.add(index, value, dtype=np.int32),), duplicate),),
    )
    with pytest.raises(ValueError, match="duplicate range id"):
        kernel.validate()

    wrong_dtype = RangeKernel(
        (loop,),
        (source, output),
        (output,),
        (Store(output, (index,), factory.constant(0, np.float32)),),
    )
    with pytest.raises(ValueError, match="does not match output dtype"):
        wrong_dtype.validate()


def test_reduction_and_scope_validation() -> None:
    factory = ExprFactory()
    loop = Range(1, 2, RangeKind.LOOP)
    reduction = Range(2, 3, RangeKind.REDUCE)
    value = factory.add(factory.axis(loop), factory.axis(reduction))
    reduced = factory.reduce(ReduceOp.SUM, (reduction,), value, 0, dtype=np.int32)
    output = Tensor.input("output", (), dtype="int32").node
    RangeKernel((loop,), (output,), (output,), (Store(output, (), reduced),)).validate()

    escaped = factory.axis(reduction, np.int32)
    malformed = RangeKernel(
        (loop,), (output,), (output,), (Store(output, (), escaped),)
    )
    with pytest.raises(ValueError, match="out of scope"):
        malformed.validate()


def test_multi_output_traversal_keeps_shared_producers() -> None:
    source = Tensor.input("source", (2,), dtype="int32").node
    shared = (Tensor._wrap(source) + 1).node
    left = (Tensor._wrap(shared) * 2).node
    right = (Tensor._wrap(shared) - 2).node
    order = topological_order_outputs((left, right))
    assert order.index(shared) < order.index(left) < order.index(right)
    assert order.count(shared) == 1
    assert compute_use_counts_outputs((left, right))[shared] == 2
    assert compute_users_outputs((left, right))[shared] == (left, right)


def test_kernel_render_defines_shared_expression_once_and_uses_references() -> None:
    factory = ExprFactory()
    loop = Range(0, 4, RangeKind.LOOP)
    source = Tensor.input("render_source", (4,), dtype="int32").node
    output = Tensor.input("render_output", (4,), dtype="int32").node
    index = factory.axis(loop, np.int32)
    loaded = factory.load(source, (index,), dtype=np.int32)
    shared = factory.add(loaded, factory.constant(1, np.int32))
    value = factory.add(shared, shared)
    kernel = RangeKernel(
        (loop,), (source,), (output,), (Store(output, (index,), value),)
    )

    rendered = render_kernel(kernel)

    # Nested rendering would contain two copies of the shared add and load.
    # The kernel renderer emits each identity once.
    assert rendered.count(" = add(") == 2
    assert rendered.count("load(render_source") == 1
    assert "e3 = add(e1, e2:int32)" in rendered
    assert "e4 = add(e3, e3:int32)" in rendered


def test_kernel_render_is_deterministic_for_equivalent_expression_dags() -> None:
    def build() -> str:
        factory = ExprFactory()
        loop = Range(0, 4, RangeKind.LOOP)
        source = Tensor.input("stable_source", (4,), dtype="int32").node
        output = Tensor.input("stable_output", (4,), dtype="int32").node
        index = factory.axis(loop, np.int32)
        loaded = factory.load(source, (index,), dtype=np.int32)
        shared = factory.add(loaded, factory.constant(1, np.int32))
        value = factory.add(shared, shared)
        return render_kernel(
            RangeKernel(
                (loop,), (source,), (output,), (Store(output, (index,), value),)
            )
        )

    assert build() == build()
