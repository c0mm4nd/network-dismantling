import networkx as nx
import numpy as np
import pytest

from network_dismantling.edge_selectors import (
    EigenScoreCutSelector,
    NaiveEdgeCutSelector,
    PathAttackGreedySelector,
    PathAttackLPSelector,
)
from network_dismantling.utils.common import randomized_rounding

SELECTORS = (
    PathAttackLPSelector,
    EigenScoreCutSelector,
    NaiveEdgeCutSelector,
    PathAttackGreedySelector,
)


@pytest.mark.parametrize("cls", SELECTORS)
def test_invalid_desired_path(cls):
    with pytest.raises(ValueError, match="start at source"):
        cls(0, 2, [1, 2])
    with pytest.raises(ValueError, match="cycles"):
        cls(0, 2, [0, 1, 0, 2])
    with pytest.raises(ValueError, match="not found"):
        cls(0, 2, [0, 2]).select(nx.path_graph(3), 1)


@pytest.mark.parametrize("cls", SELECTORS)
def test_protected_path_and_budget(cls):
    g = nx.Graph([(0, 1), (1, 2), (2, 3), (0, 3), (0, 4), (4, 3)])
    original = g.copy()
    desired = [0, 1, 2, 3]
    method = cls(0, 3, desired)
    assert method.select(g, 0) == []
    assert len(method.select(g, 1)) == 1
    cut = method.select(g, 2)
    assert nx.utils.graphs_equal(g, original)
    assert len(cut) == 2
    g.remove_edges_from(cut)
    assert list(nx.all_shortest_paths(g, 0, 3)) == [desired]
    assert method.select(g, 2) == []


def test_lp_prefers_lower_cost_and_handles_equal_distances():
    g = nx.cycle_graph(4)
    nx.set_edge_attributes(g, 1.0, "cost")
    g[0][3]["cost"] = 7
    assert PathAttackLPSelector(0, 2, [0, 1, 2]).select(g, 2) == [(2, 3)]


@pytest.mark.parametrize("cls", SELECTORS)
def test_tied_route_after_shortcuts_removed(cls):
    g = nx.Graph(
        [(0, 1), (1, 2), (2, 3), (0, 3), (0, 4), (4, 3), (0, 5), (5, 4), (5, 2)]
    )
    path = [0, 1, 2, 3]
    order = cls(0, 3, path).select(g, g.size())
    g.remove_edges_from(order)
    assert list(nx.all_shortest_paths(g, 0, 3)) == [path]


def test_shared_cut_can_replace_a_previous_greedy_choice():
    from benchmarks.routes import cases

    _, g, p = next(cases())
    for batch in (1, 2, 10):
        model = PathAttackGreedySelector(0, 8, p, batch_size=batch)
        assert model.select(g, g.size()) == [(7, 8)]


def test_eigen_cut_on_bipartite_miller_figure():
    from benchmarks.routes import cases

    _, g, p = next(cases())
    assert nx.is_bipartite(g)
    assert EigenScoreCutSelector(0, 8, p).select(g, g.size()) == [(7, 8)]


@pytest.mark.parametrize("success_on", [1, 2, 100, None])
def test_rounding_retries_and_fallback(monkeypatch, success_on):
    graph = nx.cycle_graph(3)
    nx.set_edge_attributes(graph, 1, "weight")
    draws = 0

    def draw(size):
        nonlocal draws
        draws += 1
        # One constraint gives ceil(log(4)) = 2 draws per attempt.
        return np.full(size, 0.25 if (draws + 1) // 2 == success_on else 0.75)

    monkeypatch.setattr(np.random, "rand", draw)
    cuts, entropy, tries = randomized_rounding(
        graph, 0, 2, [(0, 1), (0, 2), (1, 2)], np.array([0, 0.5, 0]), 1, [0, 1, 2], 2
    )
    assert cuts == [(0, 2)]
    assert entropy == 0.5
    assert tries == (success_on or 101)
    assert draws == 2 * (success_on or 100)
    assert graph.number_of_edges() == 3
