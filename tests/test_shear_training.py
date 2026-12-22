import networkx as nx
import torch
import pytest
from network_dismantling.edge_selectors import SHEARSelector


def test_anc_rewards_add_up_to_negative_curve():
    model = SHEARSelector(hidden_dim=8, batch_size=256)
    model.train(num_episodes=1, anc_reward=True)
    g = model.memory[0][0]
    assert len(model.memory) == g.size()
    order = [action for _, action, _, _ in model.memory]
    reward = sum(r for _, _, r, _ in model.memory)
    assert reward == pytest.approx(-model.evaluate_attack_sequence(g, order))


def test_edge_batch_matches_individual_endpoint_products():
    model = SHEARSelector(hidden_dim=8)
    g = nx.florentine_families_graph()
    data = model.graph_to_torch(g)
    vectors = model.encoder(data.x, data.edge_index)
    edges, _, labels = model.get_state(g)
    ids = {v: i for i, v in enumerate(g)}
    assert labels == list(g.edges)
    for value, (u, v) in zip(edges, labels, strict=True):
        expected = torch.nn.functional.normalize(
            vectors[ids[u]] * vectors[ids[v]], dim=0
        )
        torch.testing.assert_close(value, expected)


def test_supplementary_anc_runs():
    from pathlib import Path
    from benchmarks.check import read
    from benchmarks.shear import TARGETS, area

    path = Path(__file__).parents[1] / "benchmarks/results/shear_anc.csv"
    rows = read(path, ["graph", "seed"])
    assert len(rows) == 3 * len(TARGETS)
    for seed in map(str, range(3)):
        curves = set()
        for name in TARGETS:
            row = rows[name, seed]
            curve = tuple(map(float, row["validation"].split()))
            assert len(curve) == 5 and all(0 <= x <= 1 for x in curve)
            curves.add(curve)
            assert 0 <= area(name, row) <= 1
        assert len(curves) == 1
