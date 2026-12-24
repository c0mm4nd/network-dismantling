from abc import ABC, abstractmethod
from typing import Any

import networkx as nx
import torch.nn as nn

from ._api import renamed_keywords, validate_budget
from .operators.operator import DismantlingOperator
from .selector import ElementSelector


class DismantlingStrategy(nn.Module, ABC):
    """
    Abstract class for dismantling strategies.

    A dismantling strategy is a method to remove nodes from a graph in order to dismantle it.
    """

    @abstractmethod
    @renamed_keywords(num_nodes="budget")
    def dismantle(self, G: nx.Graph, budget: int) -> tuple[nx.Graph, list[Any]]:
        """Return the residual graph and the elements chosen in removal order."""


class NetworkDismantler:
    """
    Class to dismantle a network using a given selector and operator.

    The network dismantler dismantles a network by selecting elements (nodes or edges) using a selector and then removing
    them using an operator.
    """

    def __init__(self, selector: ElementSelector, operator: DismantlingOperator):
        """
        Initialize the network dismantler.

        :param selector: Element selector
        :param operator: Dismantling operator
        """
        self.selector = selector
        self.operator = operator

    @renamed_keywords(num_elements="budget")
    def dismantle(self, G: nx.Graph, budget: int) -> tuple[nx.Graph, list[Any]]:
        """Apply at most budget removals to a copy of G and return it with the cut."""
        budget = validate_budget(budget)
        # Positional forwarding supports third-party selectors with older signatures.
        selected = self.selector.select(G, budget) if budget else []
        return self.operator.operate(G, selected), selected
