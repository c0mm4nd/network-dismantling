"""NetShield, Tong et al. (2010), doi:10.1109/ICDM.2010.54."""

from collections.abc import Hashable

import networkx as nx
import numpy as np
from scipy.sparse.linalg import eigsh

from .._api import selection
from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


class NetShield(NodeSelector):
    """Greedily approximate the drop in the adjacency spectral radius.

    Algorithm 1 uses a single unit leading eigenvector on the original graph.
    On disconnected graphs it can concentrate on one component. If the
    largest eigenvalue is repeated, the leading eigenvector is not unique.
    Edge weights are ignored.
    """

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Greedily reduce spectral radius on a simple undirected graph.
        """
        require_simple_undirected(G)
        nodes = list(G)
        if not G.number_of_edges():
            return nodes[:budget]

        adjacency = nx.to_scipy_sparse_array(
            G, nodelist=nodes, weight=None, dtype=float, format="csr"
        )
        values, vectors = eigsh(adjacency, k=1, which="LA", v0=np.ones(len(G)))
        u = vectors[:, 0]
        scores = 2 * values[0] * u**2
        selected = []
        for _ in range(min(budget, len(nodes))):
            # Treat roundoff differences between symmetric nodes as ties.
            best = scores.max()
            i = np.argmax(np.isclose(scores, best, rtol=1e-12, atol=1e-14))
            selected.append(nodes[i])
            scores[i] = -np.inf
            # Only neighbors acquire a new overlap penalty in the shield value.
            neighbors = adjacency.indices[adjacency.indptr[i] : adjacency.indptr[i + 1]]
            scores[neighbors] -= 2 * u[i] * u[neighbors]
        return selected
