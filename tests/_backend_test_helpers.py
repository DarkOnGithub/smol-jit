"""Shared fixtures for backend compiler and runtime tests."""

from __future__ import annotations

import types
from typing import ClassVar

import numpy as np

from core import Tensor
from schedule import MemoryConstraints, MemoryPlan, plan_memory
from schedule.fusion import RangeKernel
from schedule.ir import Schedule, SymbolicBuffer


def fake_triton_modules() -> tuple[types.ModuleType, types.ModuleType]:
    class Config:
        calls: ClassVar[list[tuple[dict[str, object], dict[str, object]]]] = []

        def __init__(self, kwargs, **options):
            self.calls.append((dict(kwargs), dict(options)))

    torch = types.ModuleType("torch")
    torch.__version__ = "2.11.0+cu130"
    torch.version = types.SimpleNamespace(cuda="13.0")  # type: ignore[attr-defined]
    torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda index: "Test CUDA GPU",
        get_device_capability=lambda index: (8, 6),
    )
    triton = types.ModuleType("triton")
    triton.__version__ = "3.6.0"
    triton.Config = Config  # type: ignore[attr-defined]
    triton.jit = lambda function: function  # type: ignore[attr-defined]
    return torch, triton


def mixed_dtype_memory_plan(*, prefix: str, device: str) -> tuple[Schedule, MemoryPlan]:
    def owned(
        name: str,
        source_shape: tuple[int, ...],
        output_shape: tuple[int, ...],
        dtype: object,
    ):
        source = Tensor.input(
            f"{prefix}_{name}", source_shape, dtype=dtype, device=device
        ).node
        return Tensor._wrap(source).reshape(output_shape).node

    values = (
        owned("bool", (1, 25), (25,), np.bool_),
        owned("int8", (1, 17), (17,), np.int8),
        owned("float32", (1, 2), (2,), np.float32),
        owned("int64", (1, 1), (1,), np.int64),
    )
    schedule = Schedule(
        (RangeKernel((), (), values, ()),),
        ((),),
        tuple(SymbolicBuffer(value, owner=0) for value in values),
        (),
    )
    return schedule, plan_memory(schedule, constraints=MemoryConstraints(1))
