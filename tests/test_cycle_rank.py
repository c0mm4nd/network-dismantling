import os
from pathlib import Path

import networkx as nx
import pytest

from benchmarks import cycle_rank, email_cores
from benchmarks.check import read
from network_dismantling.edge_selectors import BPDH_Accurate


@pytest.mark.parametrize("seed", range(16))
def test_same_order_as_recomputing_bridges(seed):
    g = nx.gnp_random_graph(15, (seed % 8) / 8, seed=seed)
    g = nx.relabel_nodes(g, {0: "zero", 3: (1, 2)})
    h = g.copy()
    expected = []
    while not nx.is_forest(h):
        bridges = set(map(frozenset, nx.bridges(h)))
        candidates = (e for e in h.edges if frozenset(e) not in bridges)
        edge = min(candidates, key=lambda e: sum(h.degree[v] for v in e))
        expected.append(edge)
        h.remove_edge(*edge)
    for k in [0, 1, 7, g.size()]:
        assert BPDH_Accurate().select(g, k) == expected[:k]


def test_email_forest_unchanged():
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE for Email")
    g = email_cores.graph(Path(cache))
    rows = read(
        Path(email_cores.__file__).parent / "results/email_cores.csv", ["method"]
    )
    row = rows["BPDH_Accurate",]
    expected = [
        tuple(map(int, e.split("-"))) for e in row["cuts"].split()[: int(row["forest"])]
    ]
    cuts = BPDH_Accurate().select(g, g.size())
    assert cuts == expected
    assert cycle_rank.certify(g, cuts) == (4319, 4319)
