"""Compare Wu et al. Tables 5 and 6 and check every removal prefix."""

import os
from pathlib import Path

import networkx as nx
import pytest

from benchmarks import mhrl_operators, schneider, wu, wu_refinement
from benchmarks.check import read
from benchmarks.extended import expect
from benchmarks.quality import meets
from network_dismantling.node_selectors.mhrl import _refine

ROOT = Path(wu.__file__).parent / "results"


@pytest.mark.parametrize("operators", [(), ("swap", "swap"), ("reversal",), "shift"])
def test_invalid_rules(operators):
    with pytest.raises(ValueError, match="operators"):
        schneider.MHRL(operators=operators)


@pytest.mark.parametrize("operators", mhrl_operators.RULES)
@pytest.mark.parametrize("epsilon", [0.0, 1.0])
def test_action_subset(operators, epsilon):
    search = schneider.MHRL(
        operators=operators, epsilon=epsilon, random_state=11, max_iterations=50
    )
    assert set(search.action_space) == set(operators)
    actions = {
        i for i, op in enumerate(("swap", "shift", "reverse")) if op in operators
    }
    assert {search._choose() for _ in range(100)} == actions
    search.select(nx.path_graph(10), 10)
    assert all(set(row) == actions for row in search.Q_table.values())


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("method", [schneider.MHRL, schneider.AMH])
def test_search_refinement(seed, method):
    g = nx.relabel_nodes(nx.fast_gnp_random_graph(18, 0.19, seed=seed), {1: "mixed"})
    options = dict(random_state=seed, max_iterations=50)
    before = method(**options).select(g, len(g))
    model = method(**options, refine=True)
    after = model.select(g, len(g))
    assert set(g) == set(after) and len(after) == len(g)
    assert model.select(g, 4) == after[:4]
    assert all(
        a <= b for a, b in zip(wu.curve(g, after), wu.curve(g, before), strict=True)
    )
    for i in range(1, len(g)):
        candidate = after.copy()
        candidate[i - 1], candidate[i] = candidate[i], candidate[i - 1]
        assert schneider.robustness(g, after) <= schneider.robustness(g, candidate)


def test_table_6_and_full_policy():
    from io import StringIO

    stream = StringIO()
    mhrl_operators.report(ROOT, stream)
    assert stream.getvalue() == (ROOT / "wu_table6.csv").read_text()
    rows = list(mhrl_operators.summaries(ROOT))
    assert len(rows) == 56
    misses = {(name, i) for name, i, v, r in rows if not meets("MHRL-R", v, r)}
    assert misses <= {("Jazz", 6), ("Jazz", 7), ("Fat200", 4)}


@pytest.mark.parametrize("method", ["MHRL", "AMH"])
def test_matched_refinement(method):
    rows = list(wu_refinement.scores(ROOT, method, expect))
    assert len(rows) == 8
    for _, old, value, target in rows:
        assert value <= old
        assert meets(method + "-R", value, target)


def test_invalid_traces():
    for row in (
        dict(order="0 1 1", lcc="2 1 0"),
        dict(order="0 1 2", lcc="0 1 0"),
        dict(order="0 1 2", lcc="1 2 0"),
        dict(order="0 1 2", lcc="2 1 1"),
    ):
        with pytest.raises(ValueError, match="trace"):
            wu.score(row, 3)


@pytest.fixture(scope="module")
def graphs():
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE to replay all Wu network curves")
    return dict(wu_refinement.graphs(Path(cache)))


def test_table_2_topology(graphs):
    statistics = {
        "Airports-Brazil": (4, 0.636, 2.185),
        "Fat200": (18, 0.730, 9.288),
        "Ce-Gt": (10, 0.589, 3.735),
        "Email-univ": (8, 0.220, 3.606),
        "USAir97": (6, 0.625, 2.738),
    }
    for name, (diameter, clustering, distance) in statistics.items():
        g = graphs[name]
        assert (len(g), g.size()) == wu.REAL[name][:2]
        assert wu.digest(g) == wu.TOPOLOGY[name]
        assert nx.diameter(g) == diameter
        assert nx.average_clustering(g) == pytest.approx(clustering, abs=0.0005)
        assert nx.average_shortest_path_length(g) == pytest.approx(distance, abs=0.0005)


def test_replay_ablation_curves(graphs):
    rows = read(ROOT / "mhrl_operators.csv", ["graph", "rule", "seed"])
    for (name, rule, seed), row in rows.items():
        g = graphs[name]
        order = list(map(int, row["order"].split()))
        assert wu.curve(g, order) == list(map(int, row["lcc"].split()))
        if name == "David-Copperfield" and seed == "0":
            model = schneider.MHRL(
                random_state=0, operators=mhrl_operators.RULES[int(rule) - 1]
            )
            assert model.select(g, len(g)) == order


@pytest.mark.parametrize("method", ["MHRL", "AMH"])
def test_refined_curves(graphs, method):
    rows = read(ROOT / f"wu_{method.lower()}_refined.csv", ["graph", "seed"])
    for (name, seed), row in rows.items():
        g = graphs[name]
        order = list(map(int, row["order"].split()))
        assert wu.curve(g, order) == list(map(int, row["lcc"].split()))
        refined = _refine(g, order)
        assert refined == list(map(int, row["refined"].split()))
        assert wu.curve(g, refined) == list(map(int, row["after"].split()))
