"""Combine selection and removal without depending on a learning framework."""

from abc import ABC, abstractmethod
from typing import Any

import networkx as nx

from ._api import renamed_keywords, validate_budget
from .operators import DismantlingOperator, EdgeRemovalOperator, NodeRemovalOperator
from .selector import ElementSelector


class DismantlingStrategy(ABC):
    """Return a residual graph and the selected elements in removal order."""

    @abstractmethod
    @renamed_keywords(num_nodes="budget")
    def dismantle(self, G: nx.Graph, budget: int) -> tuple[nx.Graph, list[Any]]:
        """Apply at most budget removals to a copy of G."""


class NetworkDismantler(DismantlingStrategy):
    """Pair a selector with the matching removal operator.

    Node and edge selectors declare their element kind. Other selectors can
    supply an explicit operator. A custom operator can declare element_kind
    to opt into compatibility checks.
    """

    def __init__(
        self, selector: ElementSelector, operator: DismantlingOperator | None = None
    ):
        kind = getattr(selector, "element_kind", None)
        if operator is None:
            if kind == "node":
                operator = NodeRemovalOperator()
            elif kind == "edge":
                operator = EdgeRemovalOperator()
            else:
                raise TypeError(
                    "Provide an operator for a selector without an element kind"
                )
        expected = getattr(operator, "element_kind", None)
        if kind is not None and expected is not None and kind != expected:
            raise TypeError(
                f"{type(selector).__name__} selects {kind} elements, "
                f"but {type(operator).__name__} expects {expected} elements"
            )
        self.selector = selector
        self.operator = operator

    @renamed_keywords(num_elements="budget")
    def dismantle(self, G: nx.Graph, budget: int) -> tuple[nx.Graph, list[Any]]:
        """Apply at most budget removals to a copy of G and return it with the cut."""
        budget = validate_budget(budget)
        # Positional forwarding supports third-party selectors with older signatures.
        selected = self.selector.select(G, budget) if budget else []
        return self.operator.operate(G, selected), selected
