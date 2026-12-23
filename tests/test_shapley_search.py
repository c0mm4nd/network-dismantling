from pathlib import Path
from statistics import median

import networkx as nx
import pytest

from benchmarks import shapley_seeds as runs
from benchmarks.check import read
from network_dismantling.edge_selectors import ShapleyCoreCut


def test_30_seed_karate_curves():
    directory = Path(runs.__file__).parent / "results"
    rows = read(directory / "shapley_seeds.csv", ["seed"])
    base = read(directory / "shapley.csv", ["seed"])
    assert set(rows) == {(str(i),) for i in runs.SEEDS}
    curves = []
    for key, row in rows.items():
        if key in base:
            assert row == base[key]
        assert runs.run(int(key[0]))[1] == row["cuts"]
        curves.append(runs.curve(row["cuts"]))
    assert [median(run[i] for run in curves) for i in (4, 9)] == [16, 16]


@pytest.mark.parametrize("seed", range(20))
def test_algorithm_two_returns_one_ranking(seed):
    g = nx.relabel_nodes(
        nx.fast_gnp_random_graph(14, 0.35, seed=seed), {1: "a", 2: (2, 3)}
    )
    snapshot = g.copy()
    method = ShapleyCoreCut(k=2, samples=12, seed=seed)
    scores = method.scores(g)
    expected = sorted(scores, key=scores.get, reverse=True)
    for budget in (1, 4, 8, g.size()):
        assert method.select(g, budget) == expected[:budget]
    assert nx.utils.graphs_equal(g, snapshot)


def test_no_early_stop_after_core_collapse():
    graph = nx.cycle_graph(6)
    assert len(ShapleyCoreCut().select(graph, 6)) == 6


@pytest.mark.parametrize("budget,target", [(5, 12), (10, 6)])
def test_karate_independent_optima(budget, target):
    assert runs.optimum(nx.karate_club_graph(), 3, budget) == target


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("seed", range(5))
def test_integer_program_matches_exhaustive_deletion(k, seed):
    from itertools import combinations

    g = nx.fast_gnp_random_graph(7, 0.55, seed=seed)
    for budget in (0, 1, 2):
        expected = len(g)
        for chosen in combinations(g.edges, min(budget, g.size())):
            h = g.copy()
            h.remove_edges_from(chosen)
            expected = min(expected, len(nx.k_core(h, k)))
        assert runs.optimum(g, k, budget) == expected
