"""Published decision examples. These are separate from performance targets."""

import networkx as nx
from network_dismantling import node_selectors as node, edge_selectors as edge


def adjacency(rows):
    g = nx.Graph()
    g.add_nodes_from(range(1, len(rows) + 1))
    for u, neighbors in enumerate(rows, 1):
        g.add_edges_from((u, v) for v in neighbors)
    return g


def compare():
    # Zhang et al., AAAI 2017 Fig. 1, Example 2. Multiple optimal collapsers.
    g = adjacency(
        [
            [2, 7],
            [3, 5, 7],
            [4, 8, 9],
            [5, 9, 10],
            [6, 11],
            [11, 17],
            [8, 12, 13],
            [9, 14],
            [10, 14, 15],
            [11, 15],
            [16, 17],
            [13],
            [14, 16],
            [15],
            [16],
            [17],
            [],
        ]
    )
    reference = g.copy()
    reference.remove_node(11)
    if (
        set(nx.k_core(reference, 3)) != {3, 4, 8, 9, 10, 14, 15}
        or len(nx.k_core(g, 3)) != 15
    ):
        raise ValueError("Unexpected core illustration")
    (cut,) = node.CollapsedCore(3).select(g, 1)
    g.remove_node(cut)
    yield "Zhang2017-Ex2", "CollapsedCore-vertices", len(nx.k_core(g, 3)), 7
