import networkx as nx
import pytest

from network_dismantling.edge_selectors import ShapleyCoreCut


def test_permutation_conservation():
    graph = nx.barbell_graph(4, 1)
    graph.add_edge(0, "leaf")
    method = ShapleyCoreCut(samples=15, seed=3)
    scores = method.scores(graph)
    assert sum(scores.values()) == pytest.approx(9)
    assert (0, "leaf") not in scores
    assert method.select(graph, 3) == sorted(scores, key=scores.get, reverse=True)[:3]
    assert graph.number_of_edges() == 15


def test_one_sample_charges_first_cut():
    assert sorted(ShapleyCoreCut(samples=1).scores(nx.cycle_graph(4)).values()) == [
        0,
        0,
        0,
        4,
    ]
    assert ShapleyCoreCut().select(nx.path_graph(4), 4) == []
    with pytest.raises(ValueError):
        ShapleyCoreCut(samples=0)
