"""Check the optional SPR stage independently on both TAS networks."""

import os
from pathlib import Path

import networkx as nx
import pytest

from benchmarks import spr_replay
from benchmarks.check import read
from benchmarks.extended import expect
from network_dismantling.node_selectors import SPR
from network_dismantling.utils.removal_curve import reinsert, target_count

ROOT = Path(spr_replay.__file__).parent / "results"


def remaining(g, order):
    h = g.copy()
    h.remove_nodes_from(order)
    return max(map(len, nx.connected_components(h)), default=0)


def test_author_stage_size_and_feasibility():
    points = list(spr_replay.comparisons(ROOT, read, expect))
    assert len(points) == 8
    assert all(actual == ref for _, _, actual, ref in points)
    for row in read(ROOT / "spr_replay.csv", ["graph", "seed"]).values():
        g = spr_replay.network(row["graph"])
        raw = list(map(int, row["order"].split()))
        cuts = list(map(int, row["author"].split()))
        limit = 0.01 * len(g)
        count = target_count(g, raw)
        assert remaining(g, raw[:count]) <= limit < remaining(g, raw[: count - 1])
        assert remaining(g, cuts) <= limit
        # Every surviving cut is necessary for this particular set.
        h = g.copy()
        h.remove_nodes_from(cuts)
        for v in cuts:
            h.add_node(v)
            h.add_edges_from((v, u) for u in g[v] if u in h)
            assert len(nx.node_connected_component(h, v)) > limit
            h.remove_node(v)


def test_author_reinsertion():
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE to run the pinned SPR functions")
    author = spr_replay.release(Path(cache))
    for row in read(ROOT / "spr_replay.csv", ["graph", "seed"]).values():
        g = spr_replay.network(row["graph"])
        order = list(map(int, row["order"].split()))
        result = author(g, order[: target_count(g, order)])
        assert result == list(map(int, row["author"].split()))
        assert result == reinsert(g, order, graph_order=True)


@pytest.mark.parametrize("seed", range(4))
def test_training_ranks_one_forward_pass_per_epoch(seed, monkeypatch):
    from network_dismantling.node_selectors.spr import _RoleRanker
    import torch

    ranks = []
    original = _RoleRanker.forward

    def capture(self, *args):
        assert self.training
        scores = original(self, *args)
        ranks.append(torch.topk(scores.detach(), len(scores)).indices.tolist())
        return scores

    monkeypatch.setattr(_RoleRanker, "forward", capture)
    g = nx.relabel_nodes(
        nx.fast_gnp_random_graph(120, 0.03, seed=seed), {7: "a", 9: (1, 2)}
    )
    before = g.copy()
    opts = dict(seed=seed, epochs=3)
    raw = SPR(**opts).select(g, len(g))
    assert len(ranks) == 3
    orders = [[list(g)[i] for i in row] for row in ranks]
    assert raw == min(orders, key=lambda order: target_count(g, order))
    assert raw[:5] == SPR(**opts).select(g, 5)
    assert nx.utils.graphs_equal(g, before)


def test_early_stopping_and_no_refinement(monkeypatch):
    from network_dismantling.node_selectors import spr

    observed = []

    def record(g, order):
        observed.append(order)
        return 10

    monkeypatch.setattr(spr, "target_count", record)
    ranking = SPR(epochs=100).select(nx.path_graph(120), 120)
    assert len(observed) == 25
    assert ranking == observed[0]


@pytest.mark.parametrize("name", spr_replay.tas.CONFIG)
def test_paper_config(name):
    cfg = spr_replay.tas.CONFIG[name]
    assert cfg["gamma"] == 1
    assert 1e-4 <= cfg["lr"] <= 1e-2
    assert 1e-5 <= cfg["weight_decay"] <= 1e-2
