from __future__ import annotations

import pytest

import run as cli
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
    with observer_scope(outer), stage("outer"):
        with observer_scope(inner), stage("inner"):
            pass
        with pytest.raises(ValueError), stage("failure"):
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
        schedule = create_schedule(value)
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


def test_cli_flag_and_stderr_observer_format(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    args = cli.build_parser().parse_args(["--no-progress"])
    assert args.no_progress is True
    times = iter((10.0, 10.25))
    monkeypatch.setattr(cli.time, "perf_counter", lambda: next(times))
    observer = cli.StderrObserver()
    observer.on_stage_start("run.model_load")
    observer.on_stage_end("run.model_load")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "[done] Model loaded (0.25s)\n"
