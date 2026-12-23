from copy import deepcopy
from pathlib import Path
from benchmarks.shear_splits import group_split_edges
import os
from statistics import mean, median

import networkx as nx
import pytest
import torch
from torch.nn import functional as F

from benchmarks import shear, shear_dqn, shear_splits
from benchmarks.check import read
from benchmarks.extended import expect
from network_dismantling.edge_selectors import SHEARSelector
from network_dismantling.edge_selectors.shear_dqn import batch_values, pack, update


def model():
    return SHEARSelector(paper=True, hidden_dim=8, batch_size=3, buffer_size=6)


def test_sum_aggregation_matches_dense_equations():
    m = model()
    g = nx.barbell_graph(3, 2)
    encoder = m.encoder
    x = m.get_node_features(g)
    a = torch.tensor(nx.to_numpy_array(g), dtype=x.dtype)
    h = F.normalize(encoder.initial(x).relu(), dim=1)
    for _ in range(3):
        h = torch.cat((encoder.own(h), encoder.neighbors(a @ h)), dim=1).relu()
    vectors, graph, edges = m.get_state(g)
    torch.testing.assert_close(graph, h.sum(0))
    expected = torch.stack([F.normalize(h[u] * h[v], dim=0) for u, v in edges])
    torch.testing.assert_close(torch.stack(vectors), expected)
    decoder = m.q_network
    costs = torch.stack(
        [
            decoder.W5((torch.outer(b, graph) @ decoder.W4.weight.T).diagonal().relu())[
                0
            ]
            for b in expected
        ]
    )
    torch.testing.assert_close(decoder(vectors, graph), costs)
    assert m.select(g, 1) == [edges[int(decoder(vectors, graph).argmin())]]


def test_disjoint_training_batch_matches_separate_graphs_and_terminal_target():
    m = model()
    graphs = [nx.path_graph(2), nx.cycle_graph(4), nx.star_graph(5)]
    states = [pack(m, g) for g in graphs]
    values, counts, penalty = batch_values(m.encoder, m.q_network, states)
    expected = []
    for g in graphs:
        edges, summary, _ = m.get_state(g)
        expected.append(m.q_network(edges, summary))
    assert counts.tolist() == [1, 4, 5]
    torch.testing.assert_close(values, torch.cat(expected))
    costs = [0.0, 0.1, 0.05]
    transitions = [
        (states[0], 0, costs[0], None),
        (states[1], 1, costs[1], states[0]),
        (states[2], 3, costs[2], states[1]),
    ]
    targets = torch.tensor(costs)
    targets[1] += m.gamma * expected[0].min().item()
    targets[2] += m.gamma * expected[1].min().item()
    loss = (values[[0, 2, 8]] - targets).square().sum() + 0.01 * penalty
    assert update(m, deepcopy(m.encoder), transitions, 0.01) == pytest.approx(
        loss.item(), abs=1e-6
    )
    assert all(p.grad is None for p in m.target_q_network.parameters())


def test_train_steps_respects_batch_size_sync_and_round_trip(tmp_path):
    m = model()
    history = []

    def observe(step, selector):
        history.append((step, len(selector.memory)))
        if step % 2 == 0:
            for a, b in zip(
                selector.target_q_network.parameters(),
                selector.q_network.parameters(),
                strict=True,
            ):
                torch.testing.assert_close(a, b)

    m.train_steps(4, sync_interval=2, callback=observe)
    assert history == [(1, 6), (2, 6), (3, 6), (4, 6)]
    path = tmp_path / "model.pt"
    m.save_model(path)
    restored = model()
    restored.load_model(path)
    g = nx.florentine_families_graph()
    assert restored.select(g, 6) == m.select(g, 6)
    with pytest.raises(ValueError, match="matching"):
        SHEARSelector().load_model(path)
    with pytest.raises(ValueError):
        m.train_steps(0)
    with pytest.raises(ValueError):
        m.train(1)


ROOT = Path(shear.__file__).parent / "results"


def test_validation_checkpoint_is_shared_across_datasets_and_replay_all_anc():
    rows = read(ROOT / "shear_dqn.csv", ["graph", "seed"])
    assert len(rows) == 9
    for seed in map(str, range(3)):
        histories = set()
        for name in shear.TARGETS:
            row = rows[name, seed]
            assert 0 < shear.area(name, row) < 1
            history = tuple(map(float, row["validation"].split()))
            assert len(history) == len(shear_dqn.CHECKS) * 15
            assert all(0 <= v <= 1 for v in history)
            histories.add(history)
            best = min(
                range(len(shear_dqn.CHECKS)),
                key=lambda i: mean(history[15 * i : 15 * (i + 1)]),
            )
            assert int(row["step"]) == shear_dqn.CHECKS[best]
        assert len(histories) == 1


@pytest.mark.parametrize("seed", range(12))
def test_split_grouping_preserves_or_improves_every_prefix(seed):
    import random

    g = nx.relabel_nodes(nx.gnp_random_graph(14, 0.23, seed=seed), {0: "zero"})
    edges = list(g.edges)
    random.Random(seed).shuffle(edges)
    grouped = group_split_edges(g, edges)
    assert set(grouped) == set(edges)
    a, b = g.copy(), g.copy()

    def pairs(h):
        return sum(len(c) * (len(c) - 1) // 2 for c in nx.connected_components(h))

    for before, after in zip(edges, grouped, strict=True):
        a.remove_edge(*before)
        b.remove_edge(*after)
        assert pairs(b) <= pairs(a)
    with pytest.raises(ValueError):
        group_split_edges(g, edges[:-1])


def test_step_based_orders_with_split_grouping():
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE for Jazz")
    results = {}
    for name, _, raw, grouped in shear_splits.scores(
        ROOT, Path(cache), read, expect, "shear_dqn.csv"
    ):
        assert grouped <= raw
        results.setdefault(name, []).append(grouped)
    for name, (_, _, target) in shear.TARGETS.items():
        assert median(results[name]) <= target * 1.03
