from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from execution import KernelTiming, ProfileResult


def test_profile_records_are_immutable_and_validate_modes() -> None:
    timing = KernelTiming(1, 7, 12)
    result = ProfileResult(
        "per_kernel", 30, 20, (timing,), 1, True
    )
    assert result.kernel_timings == (timing,)
    with pytest.raises(FrozenInstanceError):
        result.total_ns = 31  # type: ignore[misc]
    with pytest.raises(ValueError):
        ProfileResult("bad", 0, 0)
    with pytest.raises(ValueError):
        KernelTiming(0, 0, -1)


def test_profile_mapping_is_canonicalized_without_overhead_inference() -> None:
    result = ProfileResult("replay", 100, 60, {(2, 9): 40}, 1, True)
    assert result.kernel_ns == (KernelTiming(2, 9, 40),)
    assert not hasattr(result, "launch_overhead_ns")


@pytest.mark.parametrize(
    "kwargs",
    (
        {"completed": True, "error_status": 1},
        {"completed": False},
        {"completed": True, "error_program": 2},
        {"mode": "off", "dispatch_ns": 1},
        {"mode": "off", "launch_count": 1},
        {"mode": "off", "kernel_ns": (KernelTiming(0, 0, 1),)},
    ),
)
def test_profile_result_rejects_inconsistent_completion_context_and_off_mode(kwargs) -> None:
    values = {"mode": "per_kernel", "total_ns": 10, "dispatch_ns": 0}
    values.update(kwargs)
    with pytest.raises((TypeError, ValueError)):
        ProfileResult(**values)


def test_incomplete_profile_may_identify_copy_without_a_program() -> None:
    result = ProfileResult(
        "per_kernel", 10, 0, completed=False, error_step=1
    )
    assert result.error_status is None
    assert result.error_program is None
