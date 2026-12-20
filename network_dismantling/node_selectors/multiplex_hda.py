"""Duplex high-degree adaptive removal (Osat et al., Nature Communications 2017)."""

from typing import Any

import networkx as nx

from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


def _largest_mutual_component(a: nx.Graph, b: nx.Graph) -> set[Any]:
    """Refine connected components until each block is connected in both layers."""
    pending = [set(a)]
    blocks = []
    while pending:
        nodes = pending.pop()
        for layer in (a, b):
            pieces = list(nx.connected_components(layer.subgraph(nodes)))
            if len(pieces) > 1:
                pending.extend(pieces)
                break
        else:
            blocks.append(nodes)
    rank = {v: i for i, v in enumerate(a)}
    return max(blocks, key=lambda block: (len(block), -min(rank[v] for v in block)))


class MultiplexHDA(NodeSelector):
    """Recompute degree products inside the largest mutually connected component.

    Pass the second layer to the constructor and the first layer to select.
    Each selected label denotes a physical node shared by both layers.
    """

    def __init__(self, second_layer: nx.Graph):
        self.second_layer = second_layer

    def select(self, G: nx.Graph, num_nodes: int) -> list[Any]:
        require_simple_undirected(G)
        require_simple_undirected(self.second_layer)
        if G.nodes != self.second_layer.nodes:
            raise ValueError("Both layers must have the same node labels")
        a, b = G.copy(), self.second_layer.copy()
        selected = []
        for _ in range(min(len(G), num_nodes)):
            component = _largest_mutual_component(a, b)
            if len(component) < 2:
                break
            left, right = a.subgraph(component), b.subgraph(component)
            node = max(
                (v for v in a if v in component),
                key=lambda v: left.degree[v] * right.degree[v],
            )
            selected.append(node)
            a.remove_node(node)
            b.remove_node(node)
        return selected
