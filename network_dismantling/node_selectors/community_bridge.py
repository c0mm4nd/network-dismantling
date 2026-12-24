"""Adaptive community dismantling following Musciotto and Miccichè (2023)."""

from collections.abc import Callable, Hashable, Iterable

import networkx as nx

from .._api import selection
from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


class CommunityBridge(NodeSelector):
    """Repartition and rank by external degree after every deletion.

    Set global_ranking=True for the published code's graph-wide ranking.
    The default preserves the preprint's largest-community restriction.
    """

    def __init__(
        self,
        partition: Callable[[nx.Graph], Iterable[set]] | None = None,
        seed: int = 0,
        *,
        global_ranking: bool = False,
    ):
        self.partition = partition
        self.seed = seed
        self.global_ranking = global_ranking

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Target intercommunity bridges while eligible candidates remain. Requires a
        simple undirected graph.
        """
        require_simple_undirected(G)
        graph = G.copy()
        selected = []
        for _ in range(budget):
            if self.global_ranking and len(graph) <= 3:
                break
            if not self.global_ranking and not graph.number_of_edges():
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
            if self.global_ranking:
                membership = {v: c for c in groups for v in c}

                def priority(v):
                    degree = len(graph[v])
                    internal = sum(u in membership[v] for u in graph[v])
                    return degree - internal, degree, internal

                node = max(graph, key=priority)
            else:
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
