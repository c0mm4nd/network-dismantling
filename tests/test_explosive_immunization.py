import networkx as nx
import pytest
from network_dismantling.node_selectors import ExplosiveImmunization


@pytest.mark.parametrize("size", [3, 5, 7, 9])
def test_small_batches_terminate_and_split_paths(size):
    selector = ExplosiveImmunization()
    graph = nx.path_graph(size)
    assert selector.select(graph,1)==[size//2]
    order = selector.select(graph, size+1)
    assert len(order)==len(set(order))
    graph.remove_nodes_from(order)
    assert graph.number_of_edges()==0
