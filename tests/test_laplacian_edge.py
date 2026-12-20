import networkx as nx

from network_dismantling.edge_selectors import LaplacianEdgeDismantling


def test_split_largest_component_first():
    graph = nx.barbell_graph(4, 0)
    graph.add_edge("x", "y")
    assert LaplacianEdgeDismantling().select(graph, 1) == [(3, 4)]
    assert graph.has_edge(3, 4)


def test_seeded_cut_sequences():
    graph = nx.cycle_graph(8)
    method = LaplacianEdgeDismantling(seed=2)
    cuts = method.select(graph, 50)
    assert method.select(graph, 1) == cuts[:1]
    assert len(cuts) == len(set(cuts)) == graph.number_of_edges()
    assert method.select(nx.empty_graph(4), 1) == []
