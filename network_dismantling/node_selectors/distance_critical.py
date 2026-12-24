"""Unit-cost distance-based critical nodes, Salemi and Buchanan (2022)."""

from collections.abc import Hashable

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .._api import selection
from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


class DistanceCriticalNodes(NodeSelector):
    """Exactly minimize surviving pairs at distance <= cutoff on small graphs.

    Returns one optimal set in input order. Prefixes need not be optimal.
    Each MILP uses a growing subset of short path constraints.
    """

    def __init__(self, cutoff: int = 2):
        if not isinstance(cutoff, int) or cutoff < 1:
            raise ValueError("cutoff must be a positive integer")
        self.cutoff = cutoff

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs from the selected set.

        Minimize pairs within the distance cutoff. Return the cut set in input order.
        Requires a simple undirected graph.
        """
        require_simple_undirected(G)
        n = len(G)
        if budget >= n or not G.number_of_edges():
            return list(G)[:budget]
        ids = {v: i for i, v in enumerate(G)}
        # Binary x_v deletes v. Continuous y_uv pays for a surviving pair.
        pairs = {}
        rows = [0] * n
        columns = list(range(n))
        lower = [budget]
        residual = G.copy()
        solution = None
        while True:
            before = len(lower)
            for u, paths in nx.all_pairs_shortest_path(residual, cutoff=self.cutoff):
                for v, path in paths.items():
                    if ids[u] >= ids[v]:
                        continue
                    y = pairs.setdefault((u, v), n + len(pairs))
                    if solution is not None and solution[y] > 0.5:
                        continue
                    # Every surviving short path implies y_uv = 1.
                    rows.extend([len(lower)] * (len(path) + 1))
                    columns.extend(ids[w] for w in path)
                    columns.append(y)
                    lower.append(1)
            if len(lower) == before:
                return [v for v in G if v not in residual]
            m = len(pairs)
            matrix = coo_matrix(
                (np.ones(len(rows)), (rows, columns)), shape=(len(lower), n + m)
            )
            constraints = LinearConstraint(
                matrix, lower, [budget] + [np.inf] * (len(lower) - 1)
            )
            result = milp(
                c=[0] * n + [1] * m,
                integrality=[1] * n + [0] * m,
                bounds=Bounds(0, 1),
                constraints=constraints,
                options={"mip_rel_gap": 0.0},
            )
            if not result.success:
                raise RuntimeError(result.message)
            solution = result.x
            residual = G.copy()
            residual.remove_nodes_from(v for v in G if solution[ids[v]] > 0.5)
