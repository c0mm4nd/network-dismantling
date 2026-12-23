"""Compare the sparse path with the dense calculation in Code/TAD_analysis.py."""

from benchmarks.tad_refined import refine_order
import os
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from scipy.sparse.linalg import lsmr

from benchmarks import tad
from benchmarks.check import read


def dense_order(g):
    # get_levels and the static "back" ranking from the pinned release.
    vertices = list(g)
    a = nx.to_numpy_array(g, nodelist=vertices, weight=None)
    incoming = a.sum(axis=0)
    outgoing = a.sum(axis=1)
    h = lsmr(np.diag(incoming + outgoing) - a - a.T, incoming - outgoing)[0]
    h -= h.min()
    delta = h[None, :] - h[:, None]
    weights = a * np.where(delta < 0, (delta - 1) ** 2, 0)
    scores = weights.sum(axis=1) + weights.sum(axis=0)
    return [vertices[i] for i in np.argsort(scores)[::-1]]


def trajectory(g, order):
    result = []
    for percent in tad.BUDGETS:
        h = g.copy()
        h.remove_nodes_from(order[: round(percent * len(g) / 100)])
        result.append(max(map(len, nx.strongly_connected_components(h))))
    return result


@pytest.mark.parametrize("name", [g for g, n in tad.NETWORKS.items() if n <= 1250])
def test_dense_and_sparse_gscc_trajectories(name):
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE for the original TAD networks")
    root = Path(cache) / tad.REVISION
    root.mkdir(parents=True, exist_ok=True)
    tad.fetch(name, root)
    g = nx.read_graphml(root / (name + ".graphml"))
    g.remove_edges_from(list(nx.selfloop_edges(g)))
    assert len(g) == tad.NETWORKS[name]
    dense = dense_order(g)
    sparse = tad.TAD(reference_solver=True).select(g, len(g))
    scores = trajectory(g, dense)
    assert scores == trajectory(g, sparse)
    if name == "net_green_eggs":
        # The original dense rule and our implementation agree even
        # though the release's saved curve has GSCC 2 at this budget.
        assert sparse == dense
        assert scores[tad.BUDGETS.index(10)] == 4
        assert tad.REFERENCE_COUNTS[name][tad.BUDGETS.index(10)] == 2
    rows = read(
        Path(tad.__file__).parent / "results/tad.csv", ["graph", "budget_percent"]
    )
    for budget, size in zip(tad.BUDGETS, scores, strict=True):
        assert size / len(g) == pytest.approx(float(rows[name, str(budget)]["gscc"]))


@pytest.mark.parametrize("name", tad.NETWORKS)
def test_all_refined_prefixes_replay_on_author_graphs(name):
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE for the original TAD networks")
    root = Path(cache) / tad.REVISION
    root.mkdir(parents=True, exist_ok=True)
    tad.fetch(name, root)
    g = nx.read_graphml(root / (name + ".graphml"))
    g.remove_edges_from(list(nx.selfloop_edges(g)))
    row = read(Path(tad.__file__).parent / "results/tad_refined.csv", ["graph"])[name,]
    before = row["static"].split()
    after = row["refined"].split()
    assert set(before) == set(after) <= set(g)
    sizes = trajectory(g, after)
    assert sizes == list(map(int, row["sizes"].split()))
    assert all(a <= b for a, b in zip(sizes, trajectory(g, before), strict=True))
    if len(g) <= 500:
        assert refine_order(g, before) == after
