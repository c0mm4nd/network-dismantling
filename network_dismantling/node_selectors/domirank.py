"""Static DomiRank, Engsig et al. (Nature Communications, 2024)."""

from collections.abc import Hashable

import networkx as nx
import numpy as np
from scipy.sparse import eye
from scipy.sparse.linalg import eigsh, spsolve

from .._api import selection
from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


class DomiRank(NodeSelector):
    """Set competition to a fraction of the stability limit, with theta = 1."""

    def __init__(self, competition: float = 0.5):
        if not 0 < competition < 1:
            raise ValueError("competition must lie strictly between 0 and 1")
        self.competition = competition

    def scores(self, G: nx.Graph) -> dict[Hashable, float]:
        require_simple_undirected(G)
        if not G.number_of_edges():
            return dict.fromkeys(G, 0.0)
        a = nx.to_scipy_sparse_array(G, weight=None, dtype=float, format="csr")
        # Use a reproducible starting vector without changing global RNG state.
        smallest = eigsh(
            a,
            k=1,
            which="SA",
            return_eigenvectors=False,
            v0=np.random.default_rng(0).normal(size=len(G)),
        )[0]
        sigma = -self.competition / smallest
        values = spsolve(eye(len(G), format="csr") + sigma * a, sigma * a.sum(axis=1))
        return dict(zip(G, values.tolist()))

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Rank vertices once by decreasing dominance score.
        """
        scores = self.scores(G)
        return sorted(G, key=lambda n: round(scores[n], 12), reverse=True)[:budget]
