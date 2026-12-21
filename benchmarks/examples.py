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

    # Zhang et al., TKDE Fig. 5, Example 5. The four weak edges have support two.
    g = adjacency(
        [
            [2, 3, 4, 5, 7],
            [3, 5, 6],
            [4, 5, 6, 7],
            [6, 7],
            [6, 7, 8, 9],
            [7, 8, 9],
            [8, 9],
            [9],
            [],
        ]
    )
    weak = {e for e in g.edges if len(set(g[e[0]]) & set(g[e[1]])) == 2}
    if weak != {(1, 2), (2, 6), (1, 4), (4, 6)} or len(nx.k_truss(g, 4)) != 9:
        raise ValueError("Unexpected truss illustration")
    (cut,) = node.CollapsedTruss(4).select(g, 1)
    g.remove_node(cut)
    survivors = set(nx.k_truss(g, 4))
    yield "Zhang2020-Ex5", "CollapsedTruss-label-errors", len(
        survivors ^ {5, 6, 7, 8, 9}
    ) + int(cut != 3), 0

    # Zhu Fig. 1. Triangle spans three singletons, square spans two pairs.
    g = adjacency([[3, 5], [7, 8, 9], [4], [], [6], [], [], [], []])
    # A radius-zero pool yields exactly the two published candidates.
    order = node.CIDR(radius=0, pool_size=2).select(g, 2)
    yield "Zhu2018-Fig1", "CIDR-label-errors", sum(
        a != b for a, b in zip(order, [1, 2], strict=True)
    ), 0

    # Medya et al. Examples 2.3 and 2.5, two K4s connected by a matching.
    g = nx.disjoint_union(nx.complete_graph(4), nx.complete_graph(4))
    g.add_edges_from([(2, 4), (3, 5)])
    for count, ref in [(1, 4), (2, 0)]:
        h = g.copy()
        cuts = edge.GreedyCoreCut(3).select(g, count)
        h.remove_edges_from(cuts)
        yield f"Medya-Fig3-b{count}", "GreedyCoreCut-vertices", len(
            nx.k_core(h, 3)
        ), ref
