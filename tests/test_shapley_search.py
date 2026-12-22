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
    counts = {method: [] for method in ("cuts", "adaptive", "beam")}
    g = nx.karate_club_graph()
    for key, row in rows.items():
        if key in base:
            for field in ("cuts", "adaptive"):
                assert row[field] == base[key][field]
        for method in counts:
            counts[method].append(runs.curve(row[method]))
        before = counts["cuts"][-1]
        after = counts["beam"][-1]
        assert all(x <= y for x, y in zip(after, before, strict=True))
        assert after[4] <= 12 and after[9] <= 6
        policy = ShapleyCoreCut(
            k=3, samples=1603, seed=int(key[0]), beam_width=runs.WIDTH
        )
        order = policy.select(g, 10)
        assert " ".join(f"{u}-{v}" for u, v in order) == row["beam"]
        h = g.copy()
        h.remove_edges_from(policy.select(g, 5))
        assert len(nx.k_core(h, 3)) <= 12
    assert [median(run[i] for run in counts["adaptive"]) for i in (4, 9)] == [13, 6]


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("seed", range(10))
def test_no_worse_than_initial_curve(seed, adaptive):
    g = nx.relabel_nodes(
        nx.fast_gnp_random_graph(14, 0.35, seed=seed), {1: "a", 2: (2, 3)}
    )
    snapshot = g.copy()
    args = dict(k=2, samples=12, seed=seed, adaptive=adaptive)
    for budget in (1, 4, 8):
        before = ShapleyCoreCut(**args).select(g, budget)
        after = ShapleyCoreCut(**args, beam_width=3).select(g, budget)
        assert len(after) <= len(before) <= budget
        left, right = g.copy(), g.copy()
        for i, edge in enumerate(before):
            left.remove_edge(*edge)
            if i < len(after):
                right.remove_edge(*after[i])
            else:
                assert not nx.k_core(right, 2)
            assert len(nx.k_core(right, 2)) <= len(nx.k_core(left, 2))
    assert nx.utils.graphs_equal(g, snapshot)


def test_invalid_beam_and_early_collapse():
    for width in (-1, 2.5):
        with pytest.raises(ValueError, match="beam_width"):
            ShapleyCoreCut(beam_width=width)
    method = ShapleyCoreCut(beam_width=4)
    assert method.select(nx.path_graph(6), 8) == []
    assert len(method.select(nx.cycle_graph(6), 6)) == 1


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
