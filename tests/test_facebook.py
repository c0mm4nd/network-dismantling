import os
from pathlib import Path

import networkx as nx
import pytest

from benchmarks import facebook
from benchmarks.check import read
from benchmarks.quality import meets
from network_dismantling.node_selectors import CollapsedCore, CollapsedTruss
from network_dismantling.selector import selector_id

ROOT = Path(__file__).parents[1] / "benchmarks/results"


@pytest.mark.parametrize(
    "model,peel", [(CollapsedCore, nx.k_core), (CollapsedTruss, nx.k_truss)]
)
def test_facebook_trace(model, peel):
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE for the SNAP Facebook graph")
    g = facebook.graph(Path(cache))
    name = selector_id(model)
    k, before, target = facebook.REFERENCES[name]
    row = read(ROOT / "facebook.csv", ["method"])[name,]
    cuts = list(map(int, row["cuts"].split()))
    assert model(k, paper_order=True).select(g, 20) == cuts
    initial = peel(g, k)
    assert len(initial) == before and set(cuts) <= set(initial)
    g.remove_nodes_from(cuts)
    survivors = peel(g, k)
    assert len(survivors) == int(row["after"])
    followers = set(initial) - set(survivors) - set(cuts)
    assert meets(name + "-followers", len(followers) / before, target / before)
