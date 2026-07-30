"""Small test-only helpers for the scheduled-kernel IR tests."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from core import Tensor
from schedule import create_schedule


scheduled = pytest.importorskip("schedule.kernel.scheduled")


def single_kernel(value: Tensor):
    schedule = create_schedule(value, use_cache=False)
    assert len(schedule.kernels) == 1
    schedule.validate()
    return schedule.kernels[0]


def schedule_one(kernel, policy=None, inputs=None, outputs=None):
    if policy is None:
        policy = scheduled.SerialSchedulePolicy()
    if inputs is None:
        inputs = tuple(range(len(kernel.inputs)))
    if outputs is None:
        outputs = tuple(range(100, 100 + len(kernel.outputs)))
    return scheduled.schedule_kernel(
        kernel,
        input_buffer_ids=tuple(inputs),
        output_buffer_ids=tuple(outputs),
        policy=policy,
    )


def walk_statements(statement) -> Iterator[Any]:
    """Yield statements in lexical order, including container statements."""
    yield statement
    if isinstance(statement, scheduled.Block):
        for child in statement.statements:
            yield from walk_statements(child)
    elif isinstance(statement, scheduled.For):
        yield from walk_statements(statement.body)


def statements_of_type(ir, kind):
    return tuple(item for item in walk_statements(ir.body) if isinstance(item, kind))


def lexical_statements(ir):
    return tuple(walk_statements(ir.body))


def replace_first_statement(block, kind, replacement):
    """Return a body with the first statement of ``kind`` replaced."""
    replaced = False

    def visit(current):
        nonlocal replaced
        children = []
        for statement in current.statements:
            if not replaced and isinstance(statement, kind):
                children.append(replacement)
                replaced = True
            elif isinstance(statement, scheduled.For):
                children.append(replace(statement, body=visit(statement.body)))
            else:
                children.append(statement)
        return replace(current, statements=tuple(children))

    from dataclasses import replace

    return visit(block)


def swap_first_statements(block, first_kind, second_kind):
    """Swap the first two requested statement kinds in one containing block."""
    from dataclasses import replace

    def visit(current):
        first = next(
            (index for index, statement in enumerate(current.statements)
             if isinstance(statement, first_kind)),
            None,
        )
        second = next(
            (index for index, statement in enumerate(current.statements)
             if isinstance(statement, second_kind)),
            None,
        )
        if first is not None and second is not None:
            statements = list(current.statements)
            statements[first], statements[second] = statements[second], statements[first]
            return replace(current, statements=tuple(statements))
        return replace(
            current,
            statements=tuple(
                replace(statement, body=visit(statement.body))
                if isinstance(statement, scheduled.For)
                else statement
                for statement in current.statements
            ),
        )

    return visit(block)


def nested_for_axis_ids(block) -> tuple[int, ...]:
    """Return the lexical axis path for a serial nest."""
    if not block.statements:
        return ()
    first = block.statements[0]
    if not isinstance(first, scheduled.For):
        return ()
    return (first.axis_id,) + nested_for_axis_ids(first.body)


def walk_expr(root):
    seen: set[int] = set()

    def visit(value):
        if id(value) in seen:
            return
        seen.add(id(value))
        yield value
        for child in value.inputs:
            yield from visit(child)

    yield from visit(root)


def loads_in_expr(root):
    from schedule.fusion.ir import ExprOp, Load

    return tuple(
        value.arg
        for value in walk_expr(root)
        if value.op is ExprOp.LOAD and isinstance(value.arg, Load)
    )
