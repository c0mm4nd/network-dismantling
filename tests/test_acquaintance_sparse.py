from pathlib import Path
import networkx as nx
import numpy as np
import pytest

from benchmarks import acquaintance, acquaintance_full as large
from benchmarks.check import read
from benchmarks.extended import expect
from network_dismantling.node_selectors import AcquaintanceImmunization


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("truncated", [True, False])
def test_sparse_simulation_matches_networkx(seed, truncated):
    rng = np.random.default_rng(seed)
    matrix = large.sample(500, 2.2, rng, truncated)
    graph = nx.from_scipy_sparse_array(matrix)
    selector = AcquaintanceImmunization(seed)
    order = selector.select_sparse(matrix, len(graph))
    assert order.tolist() == selector.select(graph, len(graph))
    assert selector.select_sparse(matrix, 5).tolist() == order[:5].tolist()
    for ranking in [
        np.concatenate([order, list(nx.isolates(graph))]).astype(int),
        rng.permutation(len(graph)),
    ]:
        assert large.peak(matrix, ranking) == acquaintance.peak(graph, ranking.tolist())


def test_sparse_invalid_and_isolated_vertices():
    selector = AcquaintanceImmunization(0)
    for bad in [np.ones((3, 2)), np.eye(4), np.array([[0, 1], [0, 0]])]:
        with pytest.raises(ValueError):
            selector.select_sparse(bad, 2)
    assert not selector.select_sparse(np.zeros((4, 4)), 4).size


def test_full_size_simulation_and_controls():
    root = Path(large.__file__).parent / "results"
    results = list(large.comparisons(root, read, expect))
    assert len(results) == 5
    for (_, _, _, value), target in zip(results, large.TARGETS.values(), strict=True):
        assert value <= target + 0.02


def test_first_distinct_nominations_match_two_stage_sampling(monkeypatch):
    """Enumerate all respondent/neighbor choices and compare the clock rates."""
    from fractions import Fraction
    import random

    g = nx.house_graph()
    g.add_edge(0, 5)
    g.add_node(6)
    probability = dict.fromkeys(g, Fraction(0))
    for respondent in g:
        for neighbor in g[respondent]:
            probability[neighbor] += Fraction(1, len(g) * g.degree[respondent])

    rates = []

    def capture(self, rate):
        rates.append(rate)
        return len(rates)

    monkeypatch.setattr(random.Random, "expovariate", capture)
    nominated = AcquaintanceImmunization().select(g, len(g))
    assert set(nominated) == {v for v in g if probability[v]}
    # Conditioning on any previously nominated set cancels the common factor N.
    assert rates == pytest.approx([float(len(g) * probability[v]) for v in nominated])
