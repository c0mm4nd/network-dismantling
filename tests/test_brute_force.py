import networkx as nx
import pytest
from network_dismantling.node_selectors import BruteForce


@pytest.mark.parametrize("n",range(2,10))
def test_exact_path_budget(n):
    # Removing b vertices leaves at most b+1 segments of length at most 2.
    graph=nx.path_graph(n)
    cut=BruteForce(target_size_ratio=2/n).select(graph,n)
    assert len(cut)==n//3
    graph.remove_nodes_from(cut)
    assert max(map(len,nx.connected_components(graph)))<=2


def test_full_deletion_and_empty_target():
    method=BruteForce(target_size_ratio=0)
    assert method.select(nx.Graph(),9)==[]
    assert len(method.select(nx.complete_graph(5),6))==5
