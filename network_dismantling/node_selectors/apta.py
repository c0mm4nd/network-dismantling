"""Articulation point targeted attack, Tian et al. (2017), doi:10.1038/ncomms14223."""

from collections.abc import Hashable

import networkx as nx

from .._api import selection
from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


def _fragment_sizes(component: nx.Graph) -> dict[Hashable, int]:
    """Largest surviving fragment for each cut vertex in one connected component.

    In a DFS tree each child subtree with no back edge above its parent
    becomes a separate fragment on deleting that parent. All remaining
    vertices form one more fragment. An explicit stack handles long paths.
    """
    root = next(iter(component))
    order = {root: 0}
    low = {root: 0}
    size = {v: 1 for v in component}
    separated = dict.fromkeys(component, 0)
    largest = dict.fromkeys(component, 0)
    stack = [(root, iter(component[root]))]

    while stack:
        node, neighbors = stack[-1]
        for neighbor in neighbors:
            if neighbor not in order:
                order[neighbor] = low[neighbor] = len(order)
                stack.append((neighbor, iter(component[neighbor])))
                break
            if len(stack) == 1 or neighbor != stack[-2][0]:
                low[node] = min(low[node], order[neighbor])
        else:
            stack.pop()
            if stack:
                parent = stack[-1][0]
                size[parent] += size[node]
                low[parent] = min(low[parent], low[node])
                if low[node] >= order[parent]:
                    separated[parent] += size[node]
                    largest[parent] = max(largest[parent], size[node])

    remaining = len(component) - 1
    fragments = {}
    for node in component:
        biggest = max(largest[node], remaining - separated[node])
        if biggest < remaining:  # at least two nonempty fragments
            fragments[node] = biggest
    return fragments


class APTA(NodeSelector):
    """Split a largest component at its most destructive articulation point.

    Consider all components tied for largest, minimize the largest fragment
    of the affected component, and break ties in graph node order. Stop if
    none of these components has a cut vertex. Each round takes O(n + m).
    """

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Split the largest component until no eligible articulation point remains.
        Requires a simple undirected graph.
        """
        require_simple_undirected(G)
        graph = G.copy()
        selected = []
        for _ in range(min(budget, len(graph))):
            components = list(nx.connected_components(graph))
            largest = max(map(len, components))
            if largest < 3:
                break
            scores = {}
            for nodes in components:
                if len(nodes) == largest:
                    scores.update(_fragment_sizes(graph.subgraph(nodes)))
            if not scores:
                break
            node = min((v for v in graph if v in scores), key=scores.__getitem__)
            selected.append(node)
            graph.remove_node(node)
        return selected
