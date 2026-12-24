"""Trophic analysis-based dismantling (Liu et al., Nature Communications 2026).

https://doi.org/10.1038/s41467-026-74467-1
"""

from collections.abc import Hashable

import networkx as nx
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import lsmr, spsolve

from .._api import selection
from ..node_selectors.node_selector import NodeSelector


class TAD(NodeSelector):
    """Rank nodes once by network incoherence on an unweighted directed graph.

    Both endpoints of a strictly backward link receive (1 + level drop)^2.
    Equal levels follow the strict inequality in the paper's Results section
    and the authors' implementation. By default ties follow graph node order.
    Use reference_solver=True to match the authors’ LSMR and argsort settings.
    """

    def __init__(self, *, reference_solver: bool = False):
        # The published evaluation uses LSMR and NumPy's descending argsort.
        self.reference_solver = reference_solver

    @staticmethod
    def scores(G: nx.DiGraph, *, reference_solver: bool = False) -> dict[Hashable, float]:
        if not G.is_directed() or G.is_multigraph() or nx.number_of_selfloops(G):
            raise nx.NetworkXNotImplemented("TAD requires a loop-free simple DiGraph")
        nodes = list(G)
        if not G.number_of_edges():
            return dict.fromkeys(nodes, 0.0)

        adjacency = nx.to_scipy_sparse_array(
            G, nodelist=nodes, weight=None, dtype=float
        )
        incoming = adjacency.sum(axis=0)
        outgoing = adjacency.sum(axis=1)
        laplacian = (diags(incoming + outgoing) - adjacency - adjacency.T).tocsc()

        if reference_solver:
            heights = lsmr(laplacian, incoming - outgoing)[0]
            heights -= heights.min()
        else:
            # Eq. (3) determines heights up to a constant per weak component.
            # Fix one height in each, including every isolated vertex.
            index = {node: i for i, node in enumerate(nodes)}
            free = np.ones(len(nodes), dtype=bool)
            for component in nx.weakly_connected_components(G):
                free[min(index[v] for v in component)] = False
            heights = np.zeros(len(nodes))
            heights[free] = spsolve(
                laplacian[free][:, free],
                (incoming - outgoing)[free],
                permc_spec="MMD_AT_PLUS_A",
            )

        src, dst = adjacency.nonzero()
        drop = heights[src] - heights[dst]
        # Only the default direct solver suppresses roundoff at equal heights.
        backward = drop > (0.0 if reference_solver else 1e-10)
        weight = (1 + drop[backward]) ** 2
        scores = np.zeros(len(nodes))
        np.add.at(scores, src[backward], weight)
        np.add.at(scores, dst[backward], weight)
        return dict(zip(nodes, scores.tolist()))

    @selection("num_nodes", directed=True)
    def select(self, G: nx.DiGraph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Rank directed vertices by their TAD scores to fragment the strongly connected
        core.
        """
        scores = self.scores(G, reference_solver=self.reference_solver)
        if self.reference_solver:
            nodes = list(scores)
            order = np.argsort(list(scores.values()))[::-1]
            return [nodes[i] for i in order[:budget]]
        return sorted(scores, key=lambda v: -round(scores[v], 10))[:budget]
