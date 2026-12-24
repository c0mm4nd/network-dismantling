"""Shared argument handling for the public Python API."""

from collections.abc import Callable
from functools import wraps
from operator import index
from typing import ParamSpec, TypeVar

_P = ParamSpec("_P")
_R = TypeVar("_R")


def renamed_keywords(**aliases: str):
    """Accept v0.1.0 keywords while exposing the canonical signature."""

    def decorate(func: Callable[_P, _R]) -> Callable[_P, _R]:
        @wraps(func)
        def call(*args, **kwargs):
            for old, new in aliases.items():
                if old in kwargs:
                    if new in kwargs:
                        raise TypeError(f"Specify only one of {old!r} and {new!r}")
                    kwargs[new] = kwargs.pop(old)
            # Python also rejects an alias supplied alongside a positional value.
            return func(*args, **kwargs)

        return call

    return decorate


def validate_budget(budget: int) -> int:
    """Accept integer indices, including NumPy integers, without rounding."""
    if isinstance(budget, bool):
        raise TypeError("budget must be an integer")
    value = index(budget)
    if value < 0:
        raise ValueError("budget must be non-negative")
    return value


def selection(old_keyword: str, *, directed: bool = False, edges: bool = False):
    """Validate before any training, checkpoint loading or search."""

    def decorate(func: Callable[_P, _R]) -> Callable[_P, _R]:
        @renamed_keywords(**{old_keyword: "budget"})
        @wraps(func)
        def select(self, G, budget):
            budget = validate_budget(budget)
            if budget == 0:
                return []
            # Preserve each algorithm's validation of unsupported graph types.
            if not G.is_multigraph() and G.is_directed() == directed:
                if not G or (edges and not G.edges):
                    return []
            return func(self, G, budget)

        return select

    return decorate


def legacy_attribute(name: str) -> property:
    """Keep a writable v0.1.0 spelling backed by the canonical attribute."""
    return property(
        lambda self: getattr(self, name),
        lambda self, value: setattr(self, name, value),
    )
