"""Salemi & Buchanan, Tables 3–6 and online supplement Tables 1–5."""

import networkx as nx
import pytest

from network_dismantling.node_selectors import DistanceCriticalNodes


@pytest.mark.parametrize(
    "cutoff,budget,pairs",
    [
        (3, 5, 41),
        (3, 10, 6),
        (3, 15, 0),
        (4, 5, 44),
        (4, 10, 6),
        (4, 15, 0),
        (5, 5, 45),
        (5, 10, 6),
        (5, 15, 0),
    ],
)
def test_karate_optimum(cutoff, budget, pairs):
    g = nx.karate_club_graph()
    removal = DistanceCriticalNodes(cutoff).select(g, budget)
    assert len(set(removal)) == budget
    g.remove_nodes_from(removal)
    paths = nx.all_pairs_shortest_path_length(g, cutoff=cutoff)
    assert sum(len(lengths) - 1 for _, lengths in paths) == 2 * pairs
