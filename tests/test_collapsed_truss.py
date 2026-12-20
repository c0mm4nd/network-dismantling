import networkx as nx
import pytest

from network_dismantling.node_selectors import CollapsedTruss


def test_selects_vertex_shared_by_triangles():
    graph = nx.windmill_graph(4, 3)
    graph.add_edges_from((1, i) for i in range(30, 50))
    assert CollapsedTruss().select(graph, 4) == [0]
    assert len(graph) == 29
    assert CollapsedTruss(k=4).select(graph, 4) == []


def test_truss_budget_and_support():
    assert CollapsedTruss().select(nx.cycle_graph(6), 1) == []
    assert len(CollapsedTruss(4).select(nx.complete_graph(5), 10)) == 2
    with pytest.raises(ValueError):
        CollapsedTruss(2)
