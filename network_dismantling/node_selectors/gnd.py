import networkx as nx
import numpy as np
from scipy.sparse import diags

from ..utils.common import require_simple_undirected
from typing import List
from tqdm import tqdm  # type: ignore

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

    def select(self, G: nx.Graph, num_nodes: int) -> List[int]:
        """
        Select nodes using GND algorithm.

        Args:
            G: Graph to dismantle
            num_nodes: Number of nodes to select

        Returns:
            List of node indices to remove
        """
        require_simple_undirected(G)
        costs = {v: float((self.node_costs or {}).get(v, 1.0)) for v in G}
        if any(not np.isfinite(c) or c < 0 for c in costs.values()):
            raise ValueError("Node costs must be finite and nonnegative")
        graph = G.copy()
        removed = []
        while graph and len(removed) < num_nodes:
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
                part, side, component - side, costs, num_nodes - len(removed), nodes
            )
            if not cut:
                raise nx.NetworkXError("Empty cut on a connected component")
            removed.extend(cut)
            graph.remove_nodes_from(cut)
        if self.use_reinsertion:
            return self._reinsertion(G, removed, costs)
        return removed

    def _power_iteration(self, Lw, power, epsilon, max_iterations):
        """Shift the spectrum and project out the constant mode (Ren et al.)."""
        n = Lw.shape[0]
        v = np.random.default_rng(0).normal(size=n)
        v -= v.mean()
        v /= np.linalg.norm(v)
        bound = np.asarray(abs(Lw).sum(axis=1)).max()
        for _ in range(max_iterations):
            previous = v
            for _ in range(power):
                candidate = bound * v - Lw @ v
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

    def _get_2core_subgraph(self, G: nx.Graph) -> nx.Graph:
        """
        Get the 2-core of the graph.

        The 2-core is the maximal subgraph where all nodes have degree >= 2.

        :param G: The graph.
        :return: The 2-core subgraph.
        """
        # Get the core numbers for all nodes
        core_numbers = nx.core_number(G)

        # Get nodes that belong to the 2-core or higher
        nodes_in_2core = [node for node, core in core_numbers.items() if core >= 2]

        # Return the subgraph induced by these nodes
        return G.subgraph(nodes_in_2core).copy()

    def select(self, G: nx.Graph, num_nodes: int) -> List[int]:
        """
        Dismantle the graph by removing nodes based on the CoreHD algorithm.

        Removes nodes of highest degree from the 2-core recursively.

        :param G: The graph to dismantle.
        :param num_nodes: The number of nodes to remove.
        :return: A list of node indices to remove.
        """
        # Make a copy of the graph to avoid modifying the original
        G_work = G.copy()
        nodes_to_remove = []

        for _ in tqdm(range(num_nodes), desc="CoreHD Dismantling"):
            # Get the 2-core of the current graph
            two_core = self._get_2core_subgraph(G_work)

            # If the 2-core is empty, the remaining graph is a forest
            # We can break trees by removing any remaining nodes
            if two_core.number_of_nodes() == 0:
                # Get any remaining node
                remaining_nodes = list(G_work.nodes())
                if len(remaining_nodes) == 0:
                    break
                # For tree-breaking, we can just pick any node (e.g., highest degree)
                degrees = dict(G_work.degree())
                if degrees:
                    node_to_remove = max(degrees, key=degrees.get)
                else:
                    break
            else:
                # Find the node with highest degree in the 2-core
                degrees_in_2core = dict(two_core.degree())
                node_to_remove = max(degrees_in_2core, key=degrees_in_2core.get)

            # Remove the selected node
            nodes_to_remove.append(node_to_remove)
            G_work.remove_node(node_to_remove)

        return nodes_to_remove
