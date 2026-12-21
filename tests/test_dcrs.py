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


def test_outgoing_attention_conserves_source_mass():
    from network_dismantling.node_selectors.dcrs import GDN

    layer = GDN(1, 1)
    with torch.no_grad():
        layer.fc.weight.fill_(1)
        layer.fc.bias.zero_()
    x = torch.tensor([[6.0], [1.0], [1.0], [1.0]])
    edges = torch.tensor([[0, 0, 0, 1, 2, 3], [1, 2, 3, 0, 0, 0]])
    torch.testing.assert_close(
        layer(x, edges).flatten(), torch.tensor([3.0, 2.0, 2.0, 2.0])
    )


def test_sparse_dcrs_matches_dense_loss_and_gradient():
    from network_dismantling.node_selectors.dcrs import DCRS

    x = torch.tensor([0.1, 0.5, 0.8], requires_grad=True)
    a = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    result = DCRS(0.4, 2, 4).loss(x, a.to_sparse(), mean=False)
    reference = (1 + x[:, None] * a).reciprocal().prod(dim=0).sum() + x.sum()
    torch.testing.assert_close(result, reference)
    torch.testing.assert_close(
        torch.autograd.grad(result, x)[0], torch.autograd.grad(reference, x)[0]
    )


def test_dcrs_linear_initialization():
    from network_dismantling.node_selectors.dcrs import GDN

    torch.manual_seed(17)
    layer = GDN(16, 32)
    torch.manual_seed(17)
    expected = torch.nn.Linear(16, 32)
    torch.testing.assert_close(layer.fc.weight, expected.weight)
