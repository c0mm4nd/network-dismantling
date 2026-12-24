from abc import ABC, abstractmethod
from typing import Any

import networkx as nx


class DismantlingOperator(ABC):
    @abstractmethod
    def operate(self, G: nx.Graph, elements: list[Any]) -> nx.Graph:
        """
        Perform the dismantling operation on the graph.

        :param G: The input graph
        :param elements: Elements to operate on
        :return: A modified copy of the graph
        """
        pass
