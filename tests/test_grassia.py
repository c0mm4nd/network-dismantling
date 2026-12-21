import networkx as nx
import pytest
import torch
from network_dismantling.node_selectors.grassia import GrassiaGAT, features


def test_features_follow_training_order():
    g = nx.path_graph(3)
    expected = torch.tensor(
        [[1 / 24, 0, 0.5, 1], [1 / 6, 0, 1, 1], [1 / 24, 0, 0.5, 1]]
    )
    torch.testing.assert_close(features(g), expected)
    assert not features(nx.empty_graph(2)).any()


def test_checkpoint_rejected_before_loading(tmp_path):
    p = tmp_path / "bad.h5"
    p.write_bytes(b"wrong model")
    with pytest.raises(ValueError, match="checkpoint"):
        GrassiaGAT.load(p)


def test_attention_matches_dense_inference():
    g = nx.karate_club_graph()
    model = GrassiaGAT().eval()
    with torch.no_grad():
        h = features(g)
        mask = torch.as_tensor(
            nx.to_numpy_array(g, weight=None) + torch.eye(len(g)).numpy()
        ).bool()
        for conv, linear in zip(model.convolutional_layers, model.linear_layers):
            z = conv.lin(h).reshape(len(g), 10, 5)
            source = (z * conv.att_src).sum(2)
            target = (z * conv.att_dst).sum(2)
            logits = torch.nn.functional.leaky_relu(
                target[:, None] + source[None, :], 0.2
            )
            alpha = logits.masked_fill(~mask[:, :, None], -torch.inf).softmax(1)
            aggregate = torch.einsum("ijh,jhd->ihd", alpha, z)
            h = torch.nn.functional.elu(aggregate.flatten(1) + conv.bias + linear(h))
        for layer in model.fullyconnected_layers:
            h = torch.nn.functional.elu(layer(h))
        torch.testing.assert_close(
            torch.tensor(list(model.scores(g).values())), h.flatten().sigmoid()
        )


def test_static_lcc_protocol_reconsiders_skipped_nodes():
    from network_dismantling.node_selectors import GDM

    g = nx.path_graph(7)
    scores = {v: 0 for v in g}
    scores.update({2: 4, 0: 3, 5: 2, 6: 1})
    assert GDM._lcc_order(g, scores, 3) == [2, 5, 0]
