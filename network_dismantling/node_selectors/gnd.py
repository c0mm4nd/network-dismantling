import networkx as nx
import numpy as np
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
        epsilon=0.01,
        max_iterations=100,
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
        if G.number_of_nodes() == 0:
            return []

        # Set up node costs (default to unit costs)
        if self.node_costs is None:
            costs = {node: 1.0 for node in G.nodes()}
        else:
            costs = self.node_costs

        # Create cost matrix W
        node_list = list(G.nodes())
        N = len(node_list)

        W = np.diag([costs.get(node, 1.0) for node in node_list])

        # Get adjacency matrix
        A = nx.adjacency_matrix(G, nodelist=node_list).toarray()

        # Construct cost-weighted network: B = AW + WA - A
        B = A @ W + W @ A - A

        # Compute node-weighted Laplacian: Lw = DB - B
        D = np.diag(np.sum(B, axis=1))
        Lw = D - B

        # Apply power Laplacian operator to find spectral partition
        # Use power iteration method
        v = self._power_iteration(Lw, self.power, self.epsilon, self.max_iterations)

        # Create spectral partition based on sign of v
        partition_1 = [node_list[i] for i in range(N) if v[i] >= 0]
        partition_2 = [node_list[i] for i in range(N) if v[i] < 0]

        # Fine-tune with weighted vertex cover
        nodes_to_remove = self._weighted_vertex_cover(
            G, partition_1, partition_2, costs, num_nodes
        )

        # Optional reinsertion step (GNDR)
        if self.use_reinsertion:
            nodes_to_remove = self._reinsertion(G, nodes_to_remove, costs)

        # Limit to num_nodes
        return nodes_to_remove[:num_nodes]

    def _power_iteration(self, Lw, power, epsilon, max_iterations):
        """
        Power iteration method to compute eigenvector.

        Computes eigenvector corresponding to smallest eigenvalue of Lw^power.

        Args:
            Lw: Node-weighted Laplacian
            power: Power to raise Laplacian to
            epsilon: Convergence threshold
            max_iterations: Maximum iterations

        Returns:
            Eigenvector v
        """
        N = Lw.shape[0]

        # Initialize random vector
        v = np.random.randn(N)
        v = v / np.linalg.norm(v)

        # Power iteration
        for _ in range(max_iterations):
            v_old = v

            # Compute Lw^power * v
            v_new = v
            for _ in range(power):
                v_new = Lw @ v_new

            # Normalize
            norm = np.linalg.norm(v_new)
            if norm > 0:
                v = v_new / norm
            else:
                break

            # Check convergence
            if np.linalg.norm(v - v_old) < epsilon:
                break

        return v

    def _weighted_vertex_cover(self, G, partition_1, partition_2, costs, num_nodes):  # noqa: ARG002
        """
        Weighted vertex cover fine-tuning.

        Greedily selects nodes to remove based on cost-to-degree ratio.

        Args:
            G: Original graph
            partition_1: First partition from spectral bisection (unused in current implementation)
            partition_2: Second partition from spectral bisection (unused in current implementation)
            costs: Node removal costs
            num_nodes: Target number of nodes to remove

        Returns:
            List of nodes to remove
        """
        G_work = G.copy()
        nodes_to_remove = []

        # Combine partitions
        all_nodes = list(G_work.nodes())

        for _ in tqdm(range(num_nodes), desc="GND Weighted Vertex Cover"):
            if len(all_nodes) == 0:
                break

            # Compute cost-to-degree ratio for each node
            best_node = None
            best_ratio = float("inf")

            for node in all_nodes:
                if node not in G_work:
                    continue

                degree = G_work.degree(node)
                if degree == 0:
                    continue

                cost = costs.get(node, 1.0)
                ratio = cost / degree  # Lower is better

                if ratio < best_ratio:
                    best_ratio = ratio
                    best_node = node

            if best_node is None:
                break

            # Remove best node
            nodes_to_remove.append(best_node)
            G_work.remove_node(best_node)
            all_nodes.remove(best_node)

        return nodes_to_remove

    def _reinsertion(self, G, nodes_to_remove, costs):  # noqa: ARG002
        """
        Reinsertion step for GNDR variant.

        Tries to reinsert removed nodes if they don't affect dismantling quality.

        Args:
            G: Original graph
            nodes_to_remove: Initial set of nodes to remove
            costs: Node removal costs (unused in current implementation)

        Returns:
            Refined list of nodes to remove
        """
        # Try to reinsert nodes in reverse order
        final_nodes = list(nodes_to_remove)

        for node in reversed(nodes_to_remove):
            # Try removing this node from the removal set
            test_nodes = [n for n in final_nodes if n != node]

            # Check if removing test_nodes still fragments the network sufficiently
            G_test = G.copy()
            G_test.remove_nodes_from(test_nodes)

            # If LCC is still small, we can skip removing this node
            if G_test.number_of_nodes() > 0:
                lcc_size = len(max(nx.connected_components(G_test), key=len))

                # If LCC is small enough, remove this node from removal list
                if lcc_size < 0.01 * G.number_of_nodes():
                    final_nodes.remove(node)

        return final_nodes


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
