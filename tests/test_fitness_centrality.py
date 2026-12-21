import networkx as nx
import pytest

from network_dismantling.node_selectors import FitnessCentrality


def test_fitness_map():
    graph = nx.star_graph(4)
    graph.add_node("alone")
    values = FitnessCentrality().scores(graph)
    for node in graph:
        assert values[node] == pytest.approx(
            0.01 + sum(1 / values[w] for w in graph[node]), rel=0.011
        )
    assert FitnessCentrality().select(graph, 1) == [0]
    with pytest.raises(nx.PowerIterationFailedConvergence):
        FitnessCentrality(max_iter=1).scores(graph)


def test_recalculation_and_oversized_budget():
    graph = nx.disjoint_union(nx.star_graph(4), nx.star_graph(2))
    selected = FitnessCentrality(adaptive=True).select(graph, 20)
    assert selected[:2] == [0, 5]
    assert set(selected) == set(graph)
    assert FitnessCentrality().select(graph, -1) == []


def test_figure_three_chain_maxima():
    from benchmarks.figures import chain_maxima

    assert chain_maxima() == {2, 99}
