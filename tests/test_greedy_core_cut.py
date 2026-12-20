import networkx as nx
import pytest

from network_dismantling.edge_selectors import GreedyCoreCut


def test_removes_larger_ring_first():
    graph = nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(5))
    graph.add_edge(0, "leaf")
    cuts = GreedyCoreCut().select(graph, 10)
    assert len(cuts) == 2
    assert set(cuts[0]) < set(range(3, 8))
    assert set(cuts[1]) < {0, 1, 2}
    assert graph.number_of_edges() == 9


def test_empty_core_and_no_immediate_gain():
    assert GreedyCoreCut().select(nx.path_graph(8), 2) == []
    assert len(GreedyCoreCut().select(nx.complete_graph(4), 1)) == 1
    with pytest.raises(ValueError):
        GreedyCoreCut(0)
