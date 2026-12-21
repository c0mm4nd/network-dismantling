"""Salemi & Buchanan, Tables 3–6 and online supplement Tables 1–5."""

import networkx as nx
from network_dismantling.node_selectors import DistanceCriticalNodes


CASES = [
    (3, 5, 41),
    (3, 10, 6),
    (3, 15, 0),
    (4, 5, 44),
    (4, 10, 6),
    (4, 15, 0),
    (5, 5, 45),
    (5, 10, 6),
    (5, 15, 0),
]


def pairs_after(cutoff, budget):
    g = nx.karate_club_graph()
    removal = DistanceCriticalNodes(cutoff).select(g, budget)
    if (
        len(removal) != budget
        or len(set(removal)) != budget
        or not set(removal) <= set(g)
    ):
        raise ValueError("Invalid deletion budget")
    g.remove_nodes_from(removal)
    paths = nx.all_pairs_shortest_path_length(g, cutoff=cutoff)
    return sum(len(lengths) - 1 for _, lengths in paths) // 2
