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
            alpha = logits.masked_fill(~mask[:, :, None], -torch.inf).softmax(0)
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


def test_release_flow_needs_checkpoint():
    from network_dismantling.node_selectors import GDM

    with pytest.raises(ValueError, match="checkpoint"):
        GDM(release_flow=True)


def test_release_flow_grid():
    from math import isfinite
    from pathlib import Path
    from benchmarks import grid
    from benchmarks.check import read

    root = Path(__file__).parents[1] / "benchmarks/results"
    baselines = read(root / "baselines.csv", ["graph", "method"])
    models = grid.manifest()
    expected = {(name, digest) for name in grid.TARGETS for digest in models}
    best = {}
    for filename in ("grid.csv", "grid_release.csv"):
        rows = read(root / filename, ["graph", "sha256"])
        assert rows.keys() == expected
        auc = {key: float(row["auc"]) for key, row in rows.items()}
        assert all(isfinite(x) and x > 0 for x in auc.values())
        for name, (_, target) in grid.TARGETS.items():
            value = min(auc[name, digest] for digest in models)
            assert (
                100 * value / float(baselines[name, "GDM"]["mind_auc"]) <= 1.03 * target
            )
            best[filename, name] = value
    assert (
        sum(
            best["grid_release.csv", name] < best["grid.csv", name]
            for name in grid.TARGETS
        )
        >= 7
    )


def test_release_flow_fixed_checkpoint():
    import os
    from pathlib import Path
    from benchmarks import baselines, core_gdm
    from benchmarks.check import read
    from network_dismantling.node_selectors import GDM

    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE to replay the fixed GDM checkpoint")
    root = Path(__file__).parents[1] / "benchmarks/results"
    rows = read(root / "grid_release.csv", ["graph", "sha256"])
    weights = baselines.checkpoint(Path(cache))
    model = GDM(checkpoint=weights)
    assert model.model.release_flow
    reference, _ = core_gdm.release(Path(cache) / "coregdm", weights)
    for name in baselines.TARGETS:
        g = baselines.graph(name)
        scores = model.model.scores(g)
        expected = core_gdm.predictions(g, reference)
        assert scores == pytest.approx(expected, abs=2e-6)
        order = GDM._lcc_order(g, scores, len(g), stop_below=len(g) * 0.1)
        assert order == GDM._lcc_order(g, expected, len(g), stop_below=len(g) * 0.1)
        assert baselines.order_auc(g, order) == pytest.approx(
            float(rows[name, baselines.DIGEST]["auc"])
        )


def test_reject_corrupt_cached_gdm_weights(tmp_path):
    from benchmarks import baselines, grid

    name = next(iter(grid.manifest().values()))
    for filename in ("gdm.h5", name):
        (tmp_path / filename).write_bytes(b"wrong model")
    with pytest.raises(ValueError, match="GDM checkpoint checksum mismatch"):
        baselines.checkpoint(tmp_path)
    with pytest.raises(ValueError, match="GDM checkpoint checksum mismatch"):
        next(grid.load_models(tmp_path))
