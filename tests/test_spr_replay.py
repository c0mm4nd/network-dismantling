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


def test_refined_size_and_feasibility():
    points = list(spr_replay.comparisons(ROOT, read, expect))
    assert len(points) == 8
    assert all(actual <= ref for _, _, actual, ref in points)
    for row in read(ROOT / "spr_replay.csv", ["graph", "seed"]).values():
        g = spr_replay.network(row["graph"])
        raw = list(map(int, row["order"].split()))
        cuts = list(map(int, row["refined"].split()))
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
def test_refine_option_preserves_legal_order_and_training(seed):
    g = nx.relabel_nodes(
        nx.fast_gnp_random_graph(120, 0.03, seed=seed), {7: "a", 9: (1, 2)}
    )
    before = g.copy()
    opts = dict(seed=seed, epochs=3)
    raw = SPR(**opts).select(g, len(g))
    model = SPR(**opts, refine=True)
    order = model.select(g, len(g))
    assert len(order) == len(g) and set(order) == set(g)
    assert order == SPR.refine_order(g, raw)
    assert order[:5] == model.select(g, 5)
    assert target_count(g, order) <= len(reinsert(g, raw))
    assert nx.utils.graphs_equal(g, before)


def test_small_target_and_invalid_order():
    g = nx.path_graph(9)
    assert SPR.refine_order(g, list(g)) == list(g)
    with pytest.raises(ValueError):
        SPR.refine_order(g, [2, 2, 4])
