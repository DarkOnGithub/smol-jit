"""Small, optional observability hooks for long-running inference stages."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Protocol


class Observer(Protocol):
    """The deliberately small observer contract."""

    def on_stage_start(self, name: str, **context: object) -> None: ...

    def on_stage_end(self, name: str, **context: object) -> None: ...

    def on_progress(
        self, name: str, completed: int, total: int, **context: object
    ) -> None: ...

_current: ContextVar[Observer | None] = ContextVar("smol_infer_observer", default=None)


@contextmanager
def observer_scope(observer: Observer | None) -> Iterator[None]:
    """Install an observer for this context and reliably restore its parent."""
    token = _current.set(observer)
    try:
        yield
    finally:
        _current.reset(token)


def _stage_start(name: str, /, **context: object) -> None:
    observer = _current.get()
    if observer is not None:
        observer.on_stage_start(name, **context)


def _stage_end(name: str, /, **context: object) -> None:
    observer = _current.get()
    if observer is not None:
        observer.on_stage_end(name, **context)


@contextmanager
def stage(name: str, /, **context: object) -> Iterator[None]:
    """Report a balanced stage while preserving the original exception."""
    _stage_start(name, **context)
    try:
        yield
    except BaseException as error:
        end_context = dict(context)
        end_context["error"] = type(error).__name__
        try:
            _stage_end(name, **end_context)
        except BaseException:
            # Observer failures must not replace the exception from the work.
            pass
        raise
    else:
        _stage_end(name, **context)


def progress(name: str, completed: int, total: int, /, **context: object) -> None:
    observer = _current.get()
    if observer is not None:
        observer.on_progress(name, completed, total, **context)


__all__ = ["Observer", "observer_scope", "progress", "stage"]
