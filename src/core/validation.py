"""Small shared validation helpers used by the core IR schemas."""

from __future__ import annotations


def require_integer(value: object, name: str, *, nonnegative: bool = False) -> int:
    """Return *value* as an integer, optionally requiring it to be non-negative.

    Boolean values are rejected even though :class:`bool` is an ``int``
    subclass.  The exception types and messages are part of the schema
    validation contract.
    """
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value
