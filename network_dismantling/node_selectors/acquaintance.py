"""Acquaintance immunization, Cohen et al. (2003), doi:10.1103/PhysRevLett.91.247901."""

import heapq
import random
from collections.abc import Hashable

import networkx as nx

from .._api import renamed_keywords, selection, validate_budget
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

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Sample acquaintances without replacement, excluding isolated vertices.
        Requires a simple undirected graph.
        """
        require_simple_undirected(G)
        rng = random.Random(self.seed)

        def arrival(node: Hashable) -> float:
            rate = sum(1 / G.degree[v] for v in G[node])
            return rng.expovariate(rate)

        return heapq.nsmallest(budget, (v for v in G if G[v]), key=arrival)

    @renamed_keywords(num_nodes="budget")
    def select_sparse(self, adjacency, budget: int):
        """Return nominated row indices for an unweighted, simple CSR graph.

        The random stream and tie order match select() on vertices ordered
        from zero through n-1. CSR avoids a Python object for each edge.
        """
        budget = validate_budget(budget)
        import numpy as np
        from scipy.sparse import csr_array

        a = csr_array(adjacency, dtype=float, copy=True)
        a.sum_duplicates()
        a.eliminate_zeros()
        a.sort_indices()
        if a.shape[0] != a.shape[1] or a.diagonal().any() or (a != a.T).nnz:
            raise ValueError("Expected a symmetric matrix with zero diagonal")
        a.data.fill(1)
        degree = np.diff(a.indptr)
        rates = a @ (1.0 / np.maximum(1, degree))
        active = np.flatnonzero(degree)
        rng = random.Random(self.seed)
        times = np.fromiter(
            (rng.expovariate(float(r)) for r in rates[active]),
            dtype=float,
            count=len(active),
        )
        return active[np.argsort(times, kind="stable")[: max(0, budget)]]
