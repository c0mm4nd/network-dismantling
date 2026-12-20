from itertools import combinations

import networkx as nx
import pytest

from network_dismantling.node_selectors import DistanceCriticalNodes


def pairs(graph, deleted, k):
    residual = graph.copy()
    residual.remove_nodes_from(deleted)
    return (
        sum(
            len(paths) - 1
            for _, paths in nx.all_pairs_shortest_path_length(residual, cutoff=k)
        )
        // 2
    )


@pytest.mark.parametrize("k", [1, 2, 4])
def test_matches_exhaustive_search(k):
    graph = nx.convert_node_labels_to_integers(nx.grid_2d_graph(3, 3))
    graph = nx.relabel_nodes(graph, {1: "x"})
    optimum = min(pairs(graph, cut, k) for cut in combinations(graph, 2))
    selected = DistanceCriticalNodes(k).select(graph, 2)
    assert len(selected) == len(set(selected)) == 2
    assert pairs(graph, selected, k) == optimum
    assert len(graph) == 9


def test_degenerate_budgets():
    assert DistanceCriticalNodes().select(nx.empty_graph(3), 2) == [0, 1]
    assert DistanceCriticalNodes().select(nx.path_graph(2), 8) == [0, 1]
    with pytest.raises(ValueError):
        DistanceCriticalNodes(0)
