"""A local ranking refinement with the published actor left unchanged."""

from pathlib import Path
import networkx as nx
import pytest
from scipy.integrate import simpson

from benchmarks.check import read
from benchmarks.mind_refined import MIND, REFERENCE, WINDOW, curve, graph
from network_dismantling.utils.removal_curve import refine_prefixes


@pytest.mark.parametrize("width", range(3, 17))
def test_mind_lookahead_on_bottlenecks(width):
    g = nx.barbell_graph(width, 0)
    model = MIND()
    order = model.select(g, len(g))
    assert model.select(g, 1) == order[:1]
    assert refine_prefixes(g, order, WINDOW)[0] in {width - 1, width}


@pytest.mark.parametrize("window", [1, 2, 5, 20])
@pytest.mark.parametrize("seed", range(5))
def test_refinement_matches_local_exchanges(window, seed):
    g = nx.relabel_nodes(nx.gnp_random_graph(17, 0.14, seed=seed), {3: "mixed"})
    order = list(g)[:13]
    expected = order.copy()
    for i in reversed(range(1, len(order))):
        if i % window == 0:
            continue
        trial = expected.copy()
        trial[i - 1], trial[i] = trial[i], trial[i - 1]
        if curve(g, trial)[i - 1] < curve(g, expected)[i - 1]:
            expected = trial
    assert refine_prefixes(g, order, window) == expected
    assert all(a <= b for a, b in zip(curve(g, expected), curve(g, order), strict=True))


def test_invalid_prefix():
    with pytest.raises(ValueError):
        refine_prefixes(nx.path_graph(3), [1], -1)
    for order in ([0, 0], [4]):
        with pytest.raises(ValueError):
            refine_prefixes(nx.path_graph(3), order, 3)


@pytest.mark.parametrize("name", REFERENCE)
def test_table5_prefixes(name):
    root = Path(__file__).parents[1] / "benchmarks/results"
    g = graph(name)
    n = len(g)
    saved = read(root / "mind_refined.csv", ["graph"])[name,]
    original = read(root / "mind.csv", ["graph"])[name,]
    before = saved["original"].split()
    after = saved["refined"].split()
    assert after == refine_prefixes(g, before, WINDOW, 0.1 * n)
    if n < 300:
        model = MIND(0.1, allow_self_loops=True)
        assert model.select(g, n) == before
        assert model.select(g, 3) == before[:3]
    raw = curve(g, before)
    improved = curve(g, after)
    assert min(improved[:-1]) >= 0.1 * n > improved[-1]
    assert len(improved) <= len(raw)
    assert all(a <= b for a, b in zip(improved, raw))
    for values, col in [(raw, "original_auc"), (improved, "refined_auc")]:
        assert simpson([x / n for x in values], dx=1) == pytest.approx(
            float(saved[col])
        )
    assert float(saved["original_auc"]) == pytest.approx(float(original["mind_auc"]))
    assert float(saved["refined_auc"]) <= float(saved["original_auc"])
