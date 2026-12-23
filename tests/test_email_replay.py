"""Check the forest transition and final component sizes on the original input."""

from pathlib import Path
from benchmarks.forest_diagnostic import refine_forest_cut
import os
import networkx as nx
import pytest
from benchmarks.email_cores import graph
from benchmarks.check import read
from network_dismantling.edge_selectors import BPDH


@pytest.mark.parametrize("method", ["BPDH", "BPDH_Accurate"])
def test_email_cut_prefixes(method):
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE to download the original Email graph")
    g = graph(Path(cache))
    path = Path(__file__).parents[1] / "benchmarks/results/email_cores.csv"
    row = read(path, ["method"])[method,]
    cuts = [tuple(map(int, pair.split("-"))) for pair in row["cuts"].split()]
    refined = refine_forest_cut(g, cuts, 11)
    assert len(refined) <= {"BPDH": 4447, "BPDH_Accurate": 4458}[method]
    h = g.copy()
    h.remove_edges_from(refined)
    assert nx.is_forest(h)
    assert max(map(len, nx.connected_components(h))) <= 11
    forest = int(row["forest"])
    for i, pair in enumerate(row["cuts"].split(), 1):
        g.remove_edge(*map(int, pair.split("-")))
        if i == forest - 1:
            assert not nx.is_forest(g)
        if i == forest:
            assert nx.is_forest(g)
    assert max(map(len, nx.connected_components(g))) == int(row["largest"]) <= 11
