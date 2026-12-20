import networkx as nx
import pytest

from network_dismantling.node_selectors import MultiplexHDA


def test_mutual_connectivity_requires_repeated_refinement():
    a = nx.path_graph(7)
    b = nx.Graph([(0, 2), (2, 4), (4, 6), (1, 3), (3, 5)])
    assert MultiplexHDA(b).select(a, 4) == []
    with pytest.raises(ValueError):
        MultiplexHDA(b).select(nx.path_graph(5), 2)


def test_degree_product_and_shared_removals():
    a = nx.Graph([(0, 1), (0, 2), (0, 3), (0, 4), (1, 5)])
    b = nx.Graph([(1, 0), (1, 2), (1, 3), (1, 4), (1, 5)])
    assert MultiplexHDA(b).select(a, 3) == [1]
    assert len(a) == len(b) == 6
    assert MultiplexHDA(a).select(a, 1) == [0]
