"""Duplex high-degree adaptive removal (Osat et al., Nature Communications 2017)."""

from collections.abc import Hashable

import networkx as nx

from .._api import selection
from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


class MultiplexHDA(NodeSelector):
    """Recompute degree products inside the largest mutually connected component.

    Pass the second layer to the constructor and the first layer to select.
    Each selected label denotes a physical node shared by both layers.
    """

    def __init__(
        self, second_layer: nx.Graph, *, batch_size: int = 1, stop_size: int = 1
    ):
        if batch_size < 1 or stop_size < 1:
            raise ValueError("Positive batch and stopping sizes required")
        self.batch_size = batch_size
        self.stop_size = stop_size
        self.second_layer = second_layer

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Rank aligned vertices across both layers until the mutual component target is
        met. Requires a simple undirected graph.
        """
        require_simple_undirected(G)
        require_simple_undirected(self.second_layer)
        if G.nodes != self.second_layer.nodes:
            raise ValueError("Both layers must have the same node labels")
        # Blocks can only split under removals. Unchanged blocks need no traversal.
        layers = [{v: set(h[v]) for v in h} for h in (G, self.second_layer)]
        rank = {v: i for i, v in enumerate(G)}
        pending = [set(G)] if G else []
        selected = []
        while pending and len(selected) < budget:
            nodes = pending.pop()
            if len(nodes) <= self.stop_size:
                continue
            for adj in layers:
                remaining = nodes.copy()
                parts = []
                while remaining:
                    start = remaining.pop()
                    piece = {start}
                    stack = [start]
                    while stack:
                        fresh = adj[stack.pop()] & remaining
                        stack.extend(fresh)
                        piece.update(fresh)
                        remaining.difference_update(fresh)
                    parts.append(piece)
                if len(parts) > 1:
                    pending.extend(parts)
                    break
            else:

                def priority(v):
                    product = len(layers[0][v] & nodes) * len(layers[1][v] & nodes)
                    return -product, rank[v]

                count = min(self.batch_size, budget - len(selected))
                cuts = sorted(nodes, key=priority)[:count]
                selected.extend(cuts)
                pending.append(nodes.difference(cuts))
            pending = [c for c in pending if len(c) > self.stop_size]
            pending.sort(key=lambda c: (len(c), -min(map(rank.get, c))))
        return selected
