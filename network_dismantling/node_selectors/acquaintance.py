"""Acquaintance immunization, Cohen et al. (2003), doi:10.1103/PhysRevLett.91.247901."""

import heapq
import random
from typing import Any

import networkx as nx

from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


class AcquaintanceImmunization(NodeSelector):
    """Return the first k distinct nominations on the original graph.

    A uniformly sampled respondent nominates a uniformly sampled neighbor.
    Thus a node's nomination probability is proportional to the sum of the
    reciprocal degrees of its neighbors. Independent exponential clocks with
    these rates give the same order of first nominations without retrying
    duplicates. This offline implementation scans all edges. Isolates cannot
    be nominated. An integer seed reproduces a run on the same node ordering.
    """

    def __init__(self, seed: int | None = None):
        self.seed = seed

    def select(self, G: nx.Graph, num_nodes: int) -> list[Any]:
        require_simple_undirected(G)
        rng = random.Random(self.seed)

        def arrival(node: Any) -> float:
            rate = sum(1 / G.degree[v] for v in G[node])
            return rng.expovariate(rate)

        return heapq.nsmallest(num_nodes, (v for v in G if G[v]), key=arrival)
