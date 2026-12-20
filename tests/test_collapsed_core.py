import networkx as nx
import pytest

from network_dismantling import NetworkDismantler
from network_dismantling.node_selectors import CollapsedCore
from network_dismantling.operators import NodeRemovalOperator


def test_followers_are_not_charged():
    graph = nx.disjoint_union(nx.complete_graph(4), nx.cycle_graph(8))
    graph.add_edge(0, "leaf")
    after, removed = NetworkDismantler(
        CollapsedCore(2), NodeRemovalOperator()
    ).dismantle(graph, 1)
    assert removed[0] in range(4, 12)
    assert len(after) == 12 and len(nx.k_core(after, 2)) == 4
    assert len(graph) == 13


def test_empty_core_and_threshold():
    assert CollapsedCore().select(nx.Graph(), 2) == []
    assert CollapsedCore().select(nx.path_graph(8), 5) == []
    assert len(CollapsedCore(3).select(nx.complete_graph(4), 5)) == 1
    with pytest.raises(ValueError):
        CollapsedCore(0)
