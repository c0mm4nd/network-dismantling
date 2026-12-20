import networkx as nx
import pytest

from network_dismantling.node_selectors import CommunityBridge


def test_partition_updated_and_small_communities_stop():
    sizes = []

    def groups(g):
        sizes.append(len(g))
        return [set(g) & {0, 1, 2}, {3, 4}]

    graph = nx.path_graph(5)
    assert CommunityBridge(groups).select(graph, 4) == [2]
    assert sizes == [5, 4]
    assert len(graph) == 5


def test_louvain_bridge_and_bad_partition():
    graph = nx.barbell_graph(5, 0)
    assert CommunityBridge().select(graph, 1)[0] in (4, 5)
    assert CommunityBridge().select(nx.empty_graph(3), 2) == []
    with pytest.raises(ValueError):
        CommunityBridge(lambda g: [{0}]).select(graph, 1)
