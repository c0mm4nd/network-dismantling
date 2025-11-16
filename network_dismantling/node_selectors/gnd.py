import networkx as nx
import numpy as np
from typing import List
from scipy.sparse import csr_matrix  # type: ignore
from tqdm import tqdm  # type: ignore

from .node_selector import NodeSelector


class GND(NodeSelector):
    """
    Dismantling strategy that removes nodes based on their GND score.

    This dismantling strategy removes nodes based on their GND score, which is a measure of the importance of a node in
    the graph. The nodes with the highest GND score are removed first.
    """

    def __init__(self, c=1, epsilon=0.01, max_iterations=100):
        """
        Initialize the dismantling strategy.

        :param c: The damping factor.
        :param epsilon: The convergence threshold.
        :param max_iterations: The maximum number of iterations.
        """
        self.c = c
        self.epsilon = epsilon
        self.max_iterations = max_iterations

    def select(self, G: nx.Graph, num_nodes: int) -> List[int]:
        """
        Dismantle the graph by removing nodes based on their GND score.

        :param G: The graph to dismantle.
        :param num_nodes: The number of nodes to remove.
        :return: A list of node indices to remove.
        """
        A = nx.adjacency_matrix(G)
        N = A.shape[0]
        D = np.array(A.sum(axis=1)).flatten()
        L = csr_matrix(np.diag(D) - A)

        x = np.random.rand(N)
        x = x / np.linalg.norm(x)

        for _ in tqdm(range(self.max_iterations), desc="GND Dismantling"):
            x_old = x
            x = L.dot(x) + self.c * x
            x = x / np.linalg.norm(x)
            if np.linalg.norm(x - x_old) < self.epsilon:
                break

        scores = np.abs(x)
        nodes_to_remove = np.argsort(scores)[::-1][:num_nodes]
        return nodes_to_remove.tolist()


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
