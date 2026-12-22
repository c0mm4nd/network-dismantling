"""Verify complete GSCC trajectories against independent forward deletion."""

import os
from pathlib import Path

import networkx as nx
import pytest

from benchmarks import tad, tad_curves as curves
from benchmarks.check import read
from benchmarks.extended import expect
from benchmarks.quality import meets

ROOT = Path(curves.__file__).parent / "results"


@pytest.mark.parametrize("seed", range(10))
def test_monotone_curve_matches_every_networkx_deletion(seed):
    g = nx.fast_gnp_random_graph(36, seed / 50, seed=seed, directed=True)
    g = nx.relabel_nodes(g, {0: "mixed", 1: (1, 2)})
    order = tad.TAD().select(g, len(g))
    actual = curves.trajectory(g, order)
    assert curves.decode(curves.encode(actual), len(g)) == actual
    for v, count in zip(order, actual, strict=True):
        assert count == max(map(len, nx.strongly_connected_components(g)))
        g.remove_node(v)


@pytest.mark.parametrize(
    "text",
    ["", "0:4", "1:1", "0:4 0:1", "0:4 1:4 2:1", "0:4 2:1", "0:4 4:1", "0:3 1:0"],
)
def test_invalid_breakpoints(text):
    with pytest.raises(ValueError):
        curves.decode(text, 4)


def test_all_reference_areas():
    rows = list(curves.compare(ROOT, read, expect))
    assert len(rows) == 15
    assert all(meets(metric, value, ref) for _, metric, value, ref in rows)
    records = read(ROOT / "tad_curves.csv", ["graph"])
    same = worse = 0
    for name, n in curves.NETWORKS.items():
        actual, ref = [
            curves.decode(records[name,][field], n)
            for field in ("measured", "reference")
        ]
        same += sum(x == y for x, y in zip(actual, ref, strict=True))
        worse += sum(x > y for x, y in zip(actual, ref, strict=True))
    assert same == 48334
    assert worse == 4


@pytest.mark.parametrize("name", curves.NETWORKS)
def test_every_published_prefix(name):
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE to replay the TAD release")
    root = Path(cache) / tad.REVISION
    root.mkdir(exist_ok=True, parents=True)
    g, expected = curves.load(root, name)
    row = read(ROOT / "tad_curves.csv", ["graph"])[name,]
    nodes = list(g)
    order = [nodes[i] for i in map(int, row["order"].split())]
    assert curves.encode(expected) == row["reference"]
    assert curves.encode(curves.trajectory(g, order)) == row["measured"]
    # Numerical solver and tie ordering can differ across platforms.
    current = tad.TAD(reference_solver=True).select(g, len(g))
    current_sizes = curves.trajectory(g, current)
    assert meets("TAD-AUC", sum(current_sizes), sum(expected))
    if len(g) <= 500:
        for v, count in zip(order, curves.decode(row["measured"], len(g)), strict=True):
            assert max(map(len, nx.strongly_connected_components(g))) == count
            g.remove_node(v)
