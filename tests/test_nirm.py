import networkx as nx
import torch

from network_dismantling.node_selectors.nirm import NIRM, _Ranker, _features


def test_nirm_features_and_legacy_weights(tmp_path):
    with torch.random.fork_rng():
        state = _Ranker().state_dict()
    for weight in state.values():
        weight.zero_()
    for name in ("conv1.", "conv2.", "conv3."):
        state[name + "att_l"] = state.pop(name + "att_src")
        state[name + "att_r"] = state.pop(name + "att_dst")
        state[name + "lin_l.weight"] = state[name + "lin_r.weight"] = state.pop(
            name + "lin.weight"
        )
    path = tmp_path / "model.pt"
    torch.save({"model_state_dict": state}, path)
    selector = NIRM(path)
    graph = nx.path_graph(["left", 5, "right"])
    graph.add_node(-1)
    assert selector.select(graph, 2) == [5, "left"]
    assert selector.select(nx.Graph(), 1) == []
    assert selector.select(nx.empty_graph(3), 4) == [0, 1, 2]
    torch.testing.assert_close(_features(graph)[0], torch.tensor([0.5, 1, 1, 0, 1.0]))


def test_sparse_pooling_matches_dense_equations():
    graph = nx.path_graph(5)
    with torch.random.fork_rng():
        torch.manual_seed(7)
        net = _Ranker().eval()
    a = torch.tensor(nx.to_numpy_array(graph), dtype=torch.float32)
    edges = a.nonzero().T
    x = _features(graph)
    h = net.conv3(net.conv2(net.conv1(net.lin1(x), edges), edges), edges)
    mean = torch.nn.functional.normalize(a + torch.eye(5), p=1, dim=1)
    expected = x[:, 0] + ((h @ h.T) * mean).sum(1) + net.lin2(mean @ h).flatten()
    torch.testing.assert_close(net(x, edges), expected)
