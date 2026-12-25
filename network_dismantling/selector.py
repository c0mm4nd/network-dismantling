from abc import ABC, abstractmethod
from collections.abc import Hashable
from typing import ClassVar, Literal, Generic, TypeVar

import networkx as nx

from ._api import validate_budget

__all__ = ["ElementSelector", "selector_id", "validate_budget"]

_Element = TypeVar("_Element", bound=Hashable)


class ElementSelector(ABC, Generic[_Element]):
    """Choose distinct nodes or edges without mutating the input graph."""

    element_kind: ClassVar[Literal["node", "edge"] | None] = None

    @abstractmethod
    def select(self, G: nx.Graph, budget: int) -> list[_Element]:
        """Return up to budget eligible elements in removal order."""


def selector_id(cls: type) -> str:
    """Return the stable identifier used in evaluator labels and benchmark data."""
    # A subclass represents a different method unless it opts in explicitly.
    return vars(cls).get("_selector_id", cls.__name__)
