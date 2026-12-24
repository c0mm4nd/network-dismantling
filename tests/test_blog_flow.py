import math
import os
from pathlib import Path

import networkx as nx
import pytest

from benchmarks import blogs, blog_flow
from benchmarks.check import read
from network_dismantling.directed import DNE, DNE_MF

ROOT = Path(blog_flow.__file__).parent / "results"


@pytest.mark.parametrize("model", [DNE_MF(), DNE(use_mean_field=False)])
def test_paper_ranking_matches_static_scores(model):
    g = nx.gnp_random_graph(19, 0.23, seed=7, directed=True)
    assert not model.adaptive
    initial = model._compute_directed_entropy(g)
    expected = sorted(
        g, key=lambda v: model._compute_dne_score(g, v, initial), reverse=True
    )
    assert model.select(g, len(g)) == expected
    with pytest.raises(ValueError):
        model.select(g, -1)
    assert len(g) == 19


@pytest.mark.parametrize("tau", blog_flow.TARGETS)
def test_sink_conventions(tau):
    m = DNE_MF(tau=tau)
    g = nx.DiGraph([(0, 1)])
    assert m.received_information(g) == pytest.approx(tau * math.exp(-tau))
    assert m.received_information(g, absorbing_sinks=True) == pytest.approx(
        -math.expm1(-tau)
    )
    assert m.compute_nri(
        g, g.to_undirected().to_directed(), absorbing_sinks=True
    ) == pytest.approx(1 / (1 + math.exp(-tau)))
    g.add_node("isolated")
    assert m.received_information(g, absorbing_sinks=True) == pytest.approx(
        -math.expm1(-tau)
    )


def test_correlation_joins_by_node_and_rejects_corrupt_trace():
    scores = read(ROOT / "blogs.csv", ["method", "rank"])
    assert blog_flow.correlation(scores) > 0.999995
    a, b = scores["DNE_MF", "1"], scores["DNE_MF", "1224"]
    a["node"], b["node"] = b["node"], a["node"]
    assert blog_flow.correlation(scores) < 0.999995


def test_replay_bg():
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE for the directed BG graph")
    g = blogs.blogs(Path(cache))
    scores = read(ROOT / "blogs.csv", ["method", "rank"])
    m = DNE_MF()
    initial = m._compute_directed_entropy(g)
    for i in (1, 306, 612, 1224):
        row = scores["DNE_MF", str(i)]
        assert m._compute_dne_score(g, row["node"], initial) == pytest.approx(
            float(row["score"]), abs=1e-8
        )
    curves = {
        s: read(
            ROOT / ("blog_absorbing.csv" if s else "blog_flow.csv"), ["rank", "tau"]
        )
        for s in [False, True]
    }
    for i in range(len(g) + 1):
        if i:
            row = scores["DNE_MF", str(i)]
            g.remove_node(row["node"])
            assert int(row["largest"]) == max(
                map(len, nx.weakly_connected_components(g)), default=0
            )
        if i in (0, 306, 612, 1100):
            for t in blog_flow.TARGETS:
                for s, curve in curves.items():
                    value = DNE_MF(t).received_information(g, absorbing_sinks=s)
                    assert value == pytest.approx(
                        float(curve[str(i), str(t)]["ri"]), abs=1e-8
                    )
