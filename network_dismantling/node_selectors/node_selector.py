from abc import abstractmethod
from collections.abc import Hashable

import networkx as nx

from ..selector import ElementSelector


class NodeSelector(ElementSelector[Hashable]):
    """Select nodes without modifying the graph or its labels."""

    element_kind = "node"

    @abstractmethod
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget distinct nodes in removal order."""
