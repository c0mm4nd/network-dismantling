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
