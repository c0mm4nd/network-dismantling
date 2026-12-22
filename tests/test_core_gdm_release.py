import os
from pathlib import Path

import networkx as nx
import pytest

from benchmarks import core_gdm
from benchmarks.check import read
from network_dismantling.utils.trees import split_rooted_forest


def test_release_scores_and_whole_orders():
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE for the GAT weights")
    model = core_gdm.CoreGDM(checkpoint=core_gdm.checkpoint(Path(cache)))
    rows = read(Path(core_gdm.__file__).parent / "results/core_gdm.csv", ["graph"])
    forest_cases = 0
    for name, g, limit in core_gdm.cases():
        row = rows[name,]
        scores = core_gdm.unpack(row, g)
        assert model.model.scores(nx.k_core(g, 2)) == pytest.approx(scores, abs=2e-6)
        expected = list(map(int, row["reference"].split()))
        assert model.select(g, len(expected)) == expected
        assert core_gdm.prefix(g, limit, expected) == len(expected)
        forest_cases += int(int(row["core_steps"]) < len(expected))
    assert forest_cases == 8


@pytest.mark.parametrize("seed", range(10))
def test_rooted_tree_centroids(seed):
    g = nx.random_labeled_tree(31, seed=seed)
    g = nx.relabel_nodes(g, {1: "a", 4: (4,)})
    order = split_rooted_forest(g.copy(), len(g))
    assert set(order) == set(g)
    for v in order:
        tree = nx.node_connected_component(g, v)
        assert len(tree) == max(map(len, nx.connected_components(g)))
        g.remove_node(v)
        assert all(
            len(c) * 2 <= len(tree)
            for c in nx.connected_components(g.subgraph(tree - {v}))
        )
