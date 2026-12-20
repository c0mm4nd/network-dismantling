"""Adaptive community dismantling following Musciotto and Miccichè (2023)."""

from collections.abc import Callable, Iterable
from typing import Any

import networkx as nx

from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


class CommunityBridge(NodeSelector):
    """Maximize external degree inside a largest community after each repartition."""

    def __init__(
        self,
        partition: Callable[[nx.Graph], Iterable[set]] | None = None,
        seed: int = 0,
    ):
        self.partition = partition
        self.seed = seed

    def select(self, G: nx.Graph, num_nodes: int) -> list[Any]:
        require_simple_undirected(G)
        graph = G.copy()
        selected = []
        for _ in range(num_nodes):
            if not graph.number_of_edges():
                break
            groups = (
                list(self.partition(graph))
                if self.partition is not None
                else nx.community.louvain_communities(
                    graph, weight=None, seed=self.seed
                )
            )
            if not nx.community.is_partition(graph, groups):
                raise ValueError("Expected a partition of the residual graph")
            largest = max(groups, key=len)
            if len(largest) < 3:
                break
            node = max(
                (v for v in graph if v in largest),
                key=lambda v: sum(w not in largest for w in graph[v]),
            )
            selected.append(node)
            graph.remove_node(node)
        return selected
