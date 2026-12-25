from abc import abstractmethod
from collections.abc import Hashable

import networkx as nx

from ..selector import ElementSelector


class EdgeSelector(ElementSelector[tuple[Hashable, Hashable]]):
    """Select edges without modifying the graph or its labels."""

    element_kind = "edge"

    @abstractmethod
    def select(self, G: nx.Graph, budget: int) -> list[tuple[Hashable, Hashable]]:
        """Return up to budget distinct edges in removal order."""
