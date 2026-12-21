"""Check the forest transition and final component sizes on the original input."""

from pathlib import Path
import os
import networkx as nx
import pytest
from benchmarks.email_cores import graph
from benchmarks.check import read


@pytest.mark.parametrize("method", ["BPDH", "BPDH_Accurate"])
def test_email_cut_prefixes(method):
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE to download the original Email graph")
    g = graph(Path(cache))
    path = Path(__file__).parents[1] / "benchmarks/results/email_cores.csv"
    row = read(path, ["method"])[method,]
    forest = int(row["forest"])
    for i, pair in enumerate(row["cuts"].split(), 1):
        g.remove_edge(*map(int, pair.split("-")))
        if i == forest - 1:
            assert not nx.is_forest(g)
        if i == forest:
            assert nx.is_forest(g)
    assert max(map(len, nx.connected_components(g))) == int(row["largest"]) <= 11
