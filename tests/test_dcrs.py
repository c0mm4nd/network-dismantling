import networkx as nx
import torch
from network_dismantling.node_selectors import DCRSSelector


def test_small_graph_role_neighbors_and_budget():
    graph = nx.path_graph(["x", "y", "z"])
    model = DCRSSelector(epochs=1, device="cpu")
    roles = model._create_role_adj(graph, model._get_degree_features(graph))
    torch.testing.assert_close(roles.to_dense(), torch.full((3, 3), 1 / 3))
    with torch.random.fork_rng(devices=[]):
        assert set(model.select(graph, 5)) == set(graph)
    assert len(graph) == 3


def test_dcrs_empty_and_singleton():
    model = DCRSSelector(device="cpu")
    assert model.select(nx.Graph(), 2) == []
    assert model.select(nx.empty_graph(1), 1) == [0]
    assert model.select(nx.path_graph(4), 0) == []
