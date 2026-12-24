from collections.abc import Hashable

import networkx as nx

from .._api import legacy_attribute, renamed_keywords, selection, validate_budget
from .node_selector import NodeSelector


class BruteForce(NodeSelector):
    """Find a minimum vertex cut for a component size bound by exact search.

    If the depth or budget is insufficient, fall back to adaptive degree.
    """

    target_size_ratio = legacy_attribute("target_fraction")

    @renamed_keywords(target_size_ratio="target_fraction")
    def __init__(self, target_fraction=0.1, max_depth=None):
        """
        Initialize the dismantling strategy.

        :param target_fraction: The target size ratio of the largest connected component after dismantling.
        :param max_depth: The maximum depth of the brute-force search. If not set, the number of nodes to remove is used.
        """
        self.target_fraction = target_fraction
        self.max_depth = max_depth

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Seek an LCC of at most target_fraction times the original size. Fall back to
        degree.
        """
        target_size = int(len(G) * self.target_fraction)
        if self.is_dismantled(G, target_size):
            return []

        depth = budget if self.max_depth is None else min(budget, self.max_depth)
        if target_size <= 0:
            if target_size == 0 and depth >= len(G):
                return list(G)
            return self.greedy_fallback(G, budget)

        nodes = list(G)
        index = {v: i for i, v in enumerate(nodes)}
        neighbors = [sum(1 << index[u] for u in G[v]) for v in nodes]
        full = (1 << len(nodes)) - 1

        def witness(live):
            """Find a connected set of target_size + 1 surviving vertices."""
            while live:
                frontier = live & -live
                component = 0
                while frontier:
                    bit = frontier & -frontier
                    live ^= bit
                    component |= bit
                    if component.bit_count() > target_size:
                        return component
                    frontier = (frontier | neighbors[bit.bit_length() - 1]) & live
            return 0

        # Every feasible solution must hit the witness. Explore high degrees
        # first for an early upper bound, then break ties in original node order.
        best = None
        pending = [(0, 0)]
        while pending:
            cut, kept = pending.pop()
            if cut.bit_count() > depth:
                continue
            live = full ^ cut
            group = witness(live)
            if not group:
                candidate = tuple(i for i in range(len(nodes)) if cut & (1 << i))
                if best is None or len(candidate) < depth or candidate < best:
                    best = candidate
                    depth = len(candidate)
            elif cut.bit_count() < depth:
                group &= ~kept
                choices = []
                while group:
                    bit = group & -group
                    group ^= bit
                    degree = (neighbors[bit.bit_length() - 1] & live).bit_count()
                    choices.append((degree, bit))
                # Partition solutions by the first vertex cut in this group.
                # Later branches must keep earlier choices, avoiding duplicates.
                branches = []
                for _, bit in sorted(choices, reverse=True):
                    branches.append((cut | bit, kept))
                    kept |= bit
                pending.extend(reversed(branches))

        if best is not None:
            return [nodes[i] for i in best]
        return self.greedy_fallback(G, budget)

    def is_dismantled(self, G: nx.Graph, target_size: int) -> bool:
        """
        Check if the graph is dismantled.

        :param G: The graph to check.
        :param target_size: The target size of the largest connected component.
        :return: True if the largest connected component is at most the target size, False otherwise.
        """
        largest_cc = max(nx.connected_components(G), key=len, default=set())
        return len(largest_cc) <= target_size

    @renamed_keywords(num_nodes="budget")
    def greedy_fallback(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """
        Greedy fallback dismantling strategy.

        This dismantling strategy removes nodes greedily, by removing the node with the highest degree until the target
        number of nodes is removed.

        :param G: The graph to dismantle.
        :param budget: The number of nodes to remove.
        :return: A list of node indices to remove.
        """
        budget = validate_budget(budget)
        nodes_to_remove = []
        working_graph = G.copy()
        for _ in range(min(budget,len(G))):
            node_to_remove = max(working_graph.nodes(), key=working_graph.degree)
            nodes_to_remove.append(node_to_remove)
            working_graph.remove_node(node_to_remove)
        return nodes_to_remove
