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
            sum((1 + scores[list(graph[i])]).reciprocal().prod() for i in graph)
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


def test_spr_weighted_chebyshev_matches_dense_and_gradients():
    from network_dismantling.node_selectors.spr import _Filter

    layer = _Filter().double()
    layer.initialize_polynomial(5, 0.4, "PPR")
    layer.double()
    with torch.no_grad():
        layer.coef[1] += 0.5
    x = torch.randn(5, 8, dtype=torch.double, requires_grad=True)
    logits = torch.tensor([[0.1], [-1.2], [0.9]], dtype=x.dtype, requires_grad=True)
    h = x.new_tensor([[1, 0, 1], [1, 1, 0], [0, 1, 1], [0, 0, 1], [0, 0, 0]])
    vertices, groups = h.nonzero().T
    actual = layer(x, vertices, groups, logits)
    w = logits.flatten().softmax(0)
    degree = h @ w
    d = torch.diag(degree.masked_fill(degree == 0, 1).rsqrt())
    transition = d @ h @ torch.diag(w / h.sum(0)) @ h.T @ d
    scaled = torch.eye(len(x), dtype=x.dtype) - 2 * transition
    terms = [torch.eye(len(x), dtype=x.dtype), scaled]
    for _ in range(4):
        terms.append(2 * scaled @ terms[-1] - terms[-2])
    coef = layer.coefficients()
    torch.testing.assert_close(coef.sum(), x.new_tensor(1.0))
    expected = sum(a * t for a, t in zip(coef, terms, strict=True)) @ layer.project(x)
    torch.testing.assert_close(actual, expected)
    variables = (x, logits, layer.coef)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), variables),
        torch.autograd.grad(expected.sum(), variables),
    )


def test_extreme_role_scores_keep_finite_gradients():
    from network_dismantling.node_selectors.spr import _Filter

    layer = _Filter()
    logits = torch.tensor([[500.0], [-500.0]], requires_grad=True)
    x = torch.randn(4, 8)
    groups = torch.tensor([0, 0, 1, 1])
    out = layer(x, torch.arange(4), groups, logits)
    # Hard membership cancels the weight within each disjoint role.
    torch.testing.assert_close(
        out, layer(x, torch.arange(4), groups, torch.zeros_like(logits))
    )
    out.sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_rolx_rank_is_selected_by_description_length():
    import numpy as np
    from network_dismantling.node_selectors.spr import _roles, _description_length

    data = np.ones((8, 3))
    labels, factors = _roles(data, 3, 42)
    assert factors.shape == (1, 3)
    assert labels.tolist() == [0] * 8
    assert _description_length(data, np.ones((8, 1)), np.ones((1, 3))) == 0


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


def test_training_input_and_simplex_order():

    graph = nx.karate_club_graph()
    features, roles, factors, channels = _inputs(graph, 12, 0)
    assert features.shape == (34, 8)
    torch.testing.assert_close(
        features[:, 0], torch.tensor([graph.degree[v] / 17 for v in graph])
    )
    assert factors.shape[1] == 14
    assert roles.max() < 12
    assert [indices.shape[1] for indices in channels] == [1, 2, 3]
    assert len(channels[1]) == graph.size()
    assert len(channels[2]) == sum(nx.triangles(graph).values()) // 3
