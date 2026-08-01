from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from core import Tensor
from observability import observer_scope, stage
from schedule import create_schedule, plan_memory


class _Observer:
    def __init__(self) -> None:
        self.records: list[tuple[object, ...]] = []

    def on_stage_start(self, name: str, **_context: object) -> None:
        self.records.append(("start", name))

    def on_stage_end(self, name: str, **context: object) -> None:
        self.records.append(("end", name, context.get("error")))

    def on_progress(
        self, name: str, completed: int, total: int, **_context: object
    ) -> None:
        self.records.append(("progress", name, completed, total))

def test_observer_scope_nests_and_restores() -> None:
    outer = _Observer()
    inner = _Observer()
    with observer_scope(outer):
        with stage("outer"):
            with observer_scope(inner):
                with stage("inner"):
                    pass
            with pytest.raises(ValueError):
                with stage("failure"):
                    raise ValueError("expected")

    assert [record[1] for record in inner.records if record[0] in {"start", "end"}] == [
        "inner",
        "inner",
    ]
    assert outer.records[1:3] == [
        ("start", "failure"),
        ("end", "failure", "ValueError"),
    ]


def test_representative_schedule_stages_emit() -> None:
    observer = _Observer()
    value = Tensor.input("value", (4,)) + 1
    with observer_scope(observer):
        schedule = create_schedule(value, use_cache=False)
        plan_memory(schedule)

    names = [record[1] for record in observer.records if record[0] == "start"]
    assert names == [
        "scheduler.canonicalization",
        "scheduler.rangeification",
        "scheduler.lowering",
        "scheduler.schedule_build",
        "memory.planning",
    ]
    assert ("progress", "scheduler.schedule_build", len(schedule.kernels), len(schedule.kernels)) in observer.records


def test_cli_flag_and_stderr_observer_format(capsys: pytest.CaptureFixture[str]) -> None:
    path = Path(__file__).parents[1] / "references" / "models" / "run.py"
    spec = importlib.util.spec_from_file_location("smol_infer_run", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    args = module.build_parser().parse_args(["--no-progress"])
    assert args.no_progress is True
    module.StderrObserver().on_stage_start("test.phase")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "progress start test.phase\n"
