import networkx as nx
import torch

from network_dismantling.node_selectors import SPR
from network_dismantling.node_selectors.spr import _inputs, _loss, _RoleRanker


def test_spr_loss_and_gradient():
    graph = nx.barbell_graph(3, 1)
    x, roles, features, channels = _inputs(graph, 3, 1)
    assert channels[2].tolist() == [[0, 1, 2], [4, 5, 6]]
    with torch.random.fork_rng(devices=[]):
        model = _RoleRanker()
        scores = model(x, roles, features, channels)
        loss = _loss(scores, channels[1])
        direct = (
            sum((1 + scores[[i, *graph[i]]]).reciprocal().prod() for i in graph)
            + scores.sum()
        )
        torch.testing.assert_close(loss, direct)
        loss.backward()
        for layer in model.filters:
            assert torch.isfinite(layer.coef.grad).all()
            assert layer.coef.grad.abs().sum() > 0


def test_fit_reproducible_without_triangles():
    graph = nx.path_graph(["a", 2, "b", 4, 5])
    graph.add_node("alone")
    rng = torch.get_rng_state()
    method = SPR(epochs=3)
    a = method.select(graph, 10)
    assert a[:2] == method.select(graph, 2)
    assert set(a) == set(graph) and len(graph) == 6
    assert torch.equal(torch.get_rng_state(), rng)
    assert method.select(nx.empty_graph(3), 2) == [0, 1]


def test_spr_vertex_channel_matches_normalized_adjacency():
    from network_dismantling.node_selectors.spr import _Filter

    graph = nx.path_graph(5)
    graph.add_node(5)
    edges = torch.tensor(list(graph.edges))
    layer = _Filter()
    x = torch.randn(len(graph), 8)
    a = torch.tensor(nx.to_numpy_array(graph), dtype=x.dtype) + torch.eye(len(graph))
    scale = torch.diag(a.sum(1).rsqrt())
    normalized = scale @ a @ scale
    dense = sum(
        c * torch.linalg.matrix_power(normalized, i) for i, c in enumerate(layer.coef)
    )
    torch.testing.assert_close(
        layer.vertex_channel(x, edges), dense @ layer.projection(x)
    )


def test_spr_dropout_reproducible_and_local_to_training():
    graph = nx.barbell_graph(4, 2)
    model = SPR(epochs=4, role_dropout=0.2, simplex_dropout=0.1, seed=3)
    state = torch.random.get_rng_state()
    assert model.select(graph, 4) == model.select(graph, 4)
    assert torch.equal(state, torch.random.get_rng_state())


def test_spr_polynomial_initializations():
    from network_dismantling.node_selectors.spr import _Filter

    layer = _Filter()
    layer.initialize_polynomial(2, 0.5, "PPR")
    torch.testing.assert_close(layer.coef, torch.tensor([0.5, 0.25, 0.25]))
    layer.initialize_polynomial(2, 0.5, "NPPR")
    torch.testing.assert_close(layer.coef, torch.tensor([4.0, 2.0, 1.0]) / 7)
    layer.initialize_polynomial(10, 0.5, "Random")
    torch.testing.assert_close(layer.coef.abs().sum(), torch.tensor(1.0))


def test_training_input_and_coalesced_support():
    from network_dismantling.node_selectors.spr import _support_degree

    graph = nx.karate_club_graph()
    features, roles, factors, channels = _inputs(graph, 12, 0)
    assert features.shape == (34, 8)
    torch.testing.assert_close(
        features[:, 0], torch.tensor([graph.degree[v] / 17 for v in graph])
    )
    assert factors.shape[1] == 14
    assert roles.max() < 12
    for indices in channels[1:]:
        incidence = torch.zeros(len(graph), len(indices))
        for i, vs in enumerate(indices):
            incidence[vs, i] = 1
        expected = (incidence @ incidence.T != 0).sum(0)
        assert torch.equal(_support_degree(indices, len(graph)), expected)
