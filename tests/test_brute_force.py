import networkx as nx
import pytest
from network_dismantling.node_selectors import BruteForce


@pytest.mark.parametrize("n", range(2, 10))
def test_exact_path_budget(n):
    # Removing b vertices leaves at most b+1 segments of length at most 2.
    graph = nx.path_graph(n)
    cut = BruteForce(target_size_ratio=2 / n).select(graph, n)
    assert len(cut) == n // 3
    graph.remove_nodes_from(cut)
    assert max(map(len, nx.connected_components(graph))) <= 2


def test_full_deletion_and_empty_target():
    method = BruteForce(target_size_ratio=0)
    assert method.select(nx.Graph(), 9) == []
    assert len(method.select(nx.complete_graph(5), 6)) == 5


@pytest.mark.parametrize("seed", range(12))
def test_matches_exhaustive_including_ties(seed):
    from itertools import combinations

    g = nx.fast_gnp_random_graph(9, (seed % 5 + 1) / 6, seed=seed)
    g = nx.relabel_nodes(g, {0: "a", 1: (1, 2)})
    original = g.copy()
    for limit in (0, 1, 2, 4, 9):
        ratio = limit / len(g)
        exact = next(
            list(cuts)
            for k in range(len(g) + 1)
            for cuts in combinations(g, k)
            if all(
                len(c) <= limit
                for c in nx.connected_components(g.subgraph(set(g) - set(cuts)))
            )
        )
        for depth, budget in (
            (len(g), len(g)),
            (len(exact), len(g)),
            (len(g), len(exact)),
            (0, 4),
            (3, 2),
        ):
            model = BruteForce(ratio, max_depth=depth)
            expected = (
                exact
                if len(exact) <= min(depth, budget)
                else model.greedy_fallback(g, budget)
            )
            assert model.select(g, budget) == expected
            assert nx.utils.graphs_equal(g, original)


def test_exact_independent_optima():
    from benchmarks import component_order
    from benchmarks.quality import meets
    from benchmarks.report import evidence

    rows = list(component_order.compare())
    assert len({name for name, *_ in rows}) == 14
    for _, metric, actual, ref in rows:
        assert evidence(metric) == "independent optimization"
        assert actual == ref
        assert not meets(metric, actual - 1, ref)
        assert not meets(metric, actual + 1, ref)


def test_residual_validation():
    from benchmarks.component_order import optimum, verify

    g = nx.path_graph(4)
    assert optimum(g, 4) == 0
    assert optimum(g, 0) == 4
    with pytest.raises(ValueError, match="exceeds"):
        verify(g, [0], 2)
    with pytest.raises(ValueError, match="Invalid"):
        verify(g, [1, 1], 2)
