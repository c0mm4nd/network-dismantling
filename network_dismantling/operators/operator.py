from abc import ABC, abstractmethod
from typing import ClassVar, Literal, Any

import networkx as nx


class DismantlingOperator(ABC):
    element_kind: ClassVar[Literal["node", "edge"] | None] = None

    @abstractmethod
    def operate(self, G: nx.Graph, elements: list[Any]) -> nx.Graph:
        """
        Perform the dismantling operation on the graph.

        :param G: The input graph
        :param elements: Elements to operate on
        :return: A modified copy of the graph
        """
        pass
