from collections.abc import Hashable

import networkx as nx
import numpy as np
from scipy.sparse import diags

from .._api import renamed_keywords, selection, validate_budget
from ..utils.common import require_simple_undirected
from ..utils.trees import split_forest
from .node_selector import NodeSelector


class GND(NodeSelector):
    """
    GND (Generalized Network Dismantling) algorithm.

    Handles nonunit node removal costs using node-weighted spectral bisection
    based on a node-weighted Laplacian operator.

    Reference:
    Ren, X.-L., Gleinig, N., Helbing, D., & Antulov-Fantulin, N. (2019).
    Generalized network dismantling. PNAS, 116(14), 6554-6559.
    DOI: 10.1073/pnas.1806108116

    Key Features:
    - Supports arbitrary nonnegative node removal costs
    - Uses spectral bisection with node-weighted Laplacian
    - Includes optional reinsertion step (GNDR variant)
    - For nonunit costs: removes medium-sized nodes first (not high-degree)
    """

    def __init__(
        self,
        node_costs=None,
        power=2,
        epsilon=0.001,
        max_iterations=500,
        use_reinsertion=False,
    ):
        """
        Initialize GND selector.

        Args:
            node_costs: Dict mapping nodes to removal costs (default: None = unit costs)
            power: Power for Laplacian operator (default: 2)
            epsilon: Convergence threshold (default: 0.01)
            max_iterations: Maximum iterations for power method (default: 100)
            use_reinsertion: Whether to use reinsertion (GNDR variant) (default: False)
        """
        self.node_costs = node_costs
        self.power = power
        self.epsilon = epsilon
        self.max_iterations = max_iterations
        self.use_reinsertion = use_reinsertion

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Split components by weighted spectral cuts. Reinsertion can shorten the
        result. Requires a simple undirected graph.
        """
        require_simple_undirected(G)
        costs = {v: float((self.node_costs or {}).get(v, 1.0)) for v in G}
        if any(not np.isfinite(c) or c < 0 for c in costs.values()):
            raise ValueError("Node costs must be finite and nonnegative")
        graph = G.copy()
        removed = []
        while graph and len(removed) < budget:
            component = max(nx.connected_components(graph), key=len)
            if len(component) == 1:
                break
            part = graph.subgraph(component)
            # Subgraph views can iterate a set in hash-dependent order.
            nodes = [v for v in graph if v in component]
            a = nx.to_scipy_sparse_array(part, nodelist=nodes, weight=None, dtype=float)
            w = diags([costs[v] for v in nodes])
            b = a @ w + w @ a - a
            laplacian = diags(b.sum(axis=1)) - b
            vector = self._power_iteration(
                laplacian, self.power, self.epsilon, self.max_iterations
            )
            side = {v for v, x in zip(nodes, vector) if x >= 0}
            cut = self._weighted_vertex_cover(
                part, side, component - side, costs, budget - len(removed), nodes
            )
            if not cut:
                raise nx.NetworkXError("Empty cut on a connected component")
            removed.extend(cut)
            graph.remove_nodes_from(cut)
        if self.use_reinsertion:
            return self._reinsertion(G, removed, costs)
        return removed

    @renamed_keywords(Lw="weighted_laplacian")
    def _power_iteration(self, weighted_laplacian, power, epsilon, max_iterations):
        """Shift the spectrum and project out the constant mode (Ren et al.)."""
        n = weighted_laplacian.shape[0]
        v = np.random.default_rng(0).normal(size=n)
        v -= v.mean()
        v /= np.linalg.norm(v)
        bound = np.asarray(abs(weighted_laplacian).sum(axis=1)).max()
        for _ in range(max_iterations):
            previous = v
            for _ in range(power):
                candidate = bound * v - weighted_laplacian @ v
                candidate -= candidate.mean()
                norm = np.linalg.norm(candidate)
                if norm < 1e-14:
                    return v
                v = candidate / norm
            if np.linalg.norm(previous - v) < epsilon:
                break
        return v

    def _weighted_vertex_cover(
        self, G, partition_1, partition_2, costs, num_nodes, nodes=None
    ):
        """Greedy cost per uncovered *crossing* edge on the bipartite cut."""
        crossing = nx.Graph()
        crossing.add_nodes_from(G if nodes is None else nodes)
        crossing.add_edges_from(nx.edge_boundary(G, partition_1, partition_2))
        selected = []
        while crossing.number_of_edges() and len(selected) < num_nodes:
            node = min(
                (v for v in crossing if crossing.degree[v]),
                key=lambda v: costs[v] / crossing.degree[v],
            )
            selected.append(node)
            crossing.remove_node(node)
        return selected

    def _reinsertion(self, G, nodes_to_remove, costs):
        """Recover expensive vertices without increasing the achieved LCC size."""
        residual = G.copy()
        residual.remove_nodes_from(nodes_to_remove)
        limit = max(map(len, nx.connected_components(residual)), default=0)
        for v in sorted(nodes_to_remove, key=costs.get, reverse=True):
            residual.add_node(v)
            residual.add_edges_from((v, w) for w in G[v] if w in residual)
            if len(nx.node_connected_component(residual, v)) > limit:
                residual.remove_node(v)
        return [v for v in nodes_to_remove if v not in residual]


class CoreHD(NodeSelector):
    """
    CoreHD (Core Highest Degree) dismantling strategy.

    This algorithm recursively removes nodes of the highest degree from the 2-core of the network.
    It is a fast and efficient algorithm for network dismantling and decycling, as described in:

    Zdeborová, L., Zhang, P., & Zhou, H. J. (2016). Fast and simple decycling and dismantling
    of networks. Scientific Reports, 6(1), 37954. https://doi.org/10.1038/srep37954

    The algorithm works as follows:
    1. Find the 2-core of the network (subgraph where all nodes have degree >= 2)
    2. Identify the node with the largest degree in the 2-core (random choice if tied)
    3. Remove the node and update the 2-core
    4. Repeat until the 2-core is empty or desired number of nodes removed
    """

    def __init__(self, seed=0):
        self.seed = seed

    @renamed_keywords(graph="G")
    def decycle(self, G: nx.Graph, budget: int | None = None) -> list[Hashable]:
        """Algorithm 1. Peel vertices falling below degree two after each cut."""
        import random

        require_simple_undirected(G)
        if budget is not None:
            budget = validate_budget(budget)
        rng = random.Random(self.seed)
        core = nx.k_core(G, k=2)
        removed = []
        while core and (budget is None or len(removed) < budget):
            maximum = max(dict(core.degree).values())
            cut = rng.choice([v for v in core if core.degree[v] == maximum])
            removed.append(cut)
            pending = [cut]
            while pending:
                v = pending.pop()
                if v in core:
                    pending.extend(u for u in core[v] if core.degree[u] <= 2)
                    core.remove_node(v)
        return removed

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Decycle by highest core degree, then split the remaining trees.
        """
        if not G:
            return []
        order = self.decycle(G, budget)
        forest = G.copy()
        forest.remove_nodes_from(order)
        order.extend(split_forest(forest, budget - len(order)))
        return order

    @renamed_keywords(fraction="target_fraction")
    def dismantling_set(self, G: nx.Graph, target_fraction=0.01) -> list[Hashable]:
        """Target an LCC of at most target_fraction times the original node count."""
        from ..utils.removal_curve import reinsert

        order = self.decycle(G)
        forest = G.copy()
        forest.remove_nodes_from(order)
        order.extend(split_forest(forest, len(forest), target_fraction * len(G)))
        return reinsert(G, order + list(forest), target_fraction)
