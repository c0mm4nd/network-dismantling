import networkx as nx
import pytest

from network_dismantling import DismantlingStrategy, NetworkDismantler
from network_dismantling.edge_selectors import GirvanNewman
from network_dismantling.node_selectors import Degree
from network_dismantling.operators import EdgeRemovalOperator, NodeRemovalOperator
from network_dismantling.operators.basic import TemporalNodeNeighborEdgesRemovalOperator


def test_default_operator_uses_kind_even_for_tuple_labels():
    graph = nx.path_graph([(0, 1), (1, 2), (2, 3), (3, 4)])
    node_model = NetworkDismantler(Degree())
    assert isinstance(node_model, DismantlingStrategy)
    nodes_left, nodes = node_model.dismantle(graph, 1)
    assert nodes == [(1, 2)] and len(nodes_left) == 3
    edges_left, edges = NetworkDismantler(GirvanNewman()).dismantle(graph, 1)
    assert edges == [((1, 2), (2, 3))]
    assert len(edges_left) == 4 and nx.number_connected_components(edges_left) == 2
    assert graph.size() == 3


@pytest.mark.parametrize(
    "selector,operator",
    [
        (Degree(), EdgeRemovalOperator()),
        (GirvanNewman(), NodeRemovalOperator()),
        (GirvanNewman(), TemporalNodeNeighborEdgesRemovalOperator()),
    ],
)
def test_mismatch_rejected_before_selection(selector, operator):
    with pytest.raises(TypeError, match="expects"):
        NetworkDismantler(selector, operator)


def test_custom_pair_and_legacy_positional_forwarding():
    class First:
        def select(self, graph, count):
            return list(graph)[:count]

    with pytest.raises(TypeError, match="Provide an operator"):
        NetworkDismantler(First())
    model = NetworkDismantler(First(), NodeRemovalOperator())
    assert model.dismantle(nx.path_graph(3), num_elements=1)[1] == [0]
