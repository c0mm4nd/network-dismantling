import networkx as nx
import pytest

from network_dismantling.edge_selectors import ShapleyCoreCut


def test_permutation_conservation():
    graph = nx.barbell_graph(4, 1)
    graph.add_edge(0, "leaf")
    method = ShapleyCoreCut(samples=15, seed=3)
    scores = method.scores(graph)
    assert sum(scores.values()) == pytest.approx(9)
    assert (0, "leaf") not in scores
    assert method.select(graph, 3) == sorted(scores, key=scores.get, reverse=True)[:3]
    assert graph.number_of_edges() == 15


def test_one_sample_charges_first_cut():
    assert sorted(ShapleyCoreCut(samples=1).scores(nx.cycle_graph(4)).values()) == [
        0,
        0,
        0,
        4,
    ]
    assert ShapleyCoreCut().select(nx.path_graph(4), 4) == []
    with pytest.raises(ValueError):
        ShapleyCoreCut(samples=0)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_incremental_peeling_matches_full_core_recomputation(k):
    import random

    g = nx.relabel_nodes(nx.barbell_graph(5, 2), {0: "a"})
    core = nx.k_core(g, k)
    totals = dict.fromkeys(core.edges, 0)
    order = list(totals)
    rng = random.Random(7)
    for _ in range(15):
        rng.shuffle(order)
        h = core.copy()
        core_size = len(core)
        for edge in order:
            h.remove_edge(*edge)
            remaining = len(nx.k_core(h, k))
            totals[edge] += core_size - remaining
            core_size = remaining
    assert ShapleyCoreCut(k, 15, 7).scores(g) == {e: v / 15 for e, v in totals.items()}


def test_karate_static_replay():
    from pathlib import Path
    from benchmarks.check import read
    from benchmarks.extended import expect
    from benchmarks import shapley

    root = Path(shapley.__file__).parent / "results"
    results = shapley.comparisons(root, read, expect)
    assert [v for _, _, v, _ in results] == [16, 15]


def test_coalition_keeps_non_candidates_in_the_core():
    g = nx.complete_graph(4)
    # Removing either edge alone keeps the 2-core intact. Removing
    # both peels just their shared vertex, leaving a triangle.
    edges = [(1, 0), (0, 2)]
    scores = ShapleyCoreCut(2, samples=100, candidates=iter(edges)).scores(g)
    assert list(scores) == edges
    assert sum(scores.values()) == pytest.approx(1)
    assert all(0 < x < 1 for x in scores.values())
    assert ShapleyCoreCut(candidates=[]).select(g, 3) == []


@pytest.mark.parametrize("edges", [[(1, 0), (0, 1)], [(0, 1)] * 2, [(0, 8)], [(0, 5)]])
def test_candidate_validation(edges):
    g = nx.complete_graph(4)
    g.add_edge(0, 5)
    with pytest.raises(ValueError, match="candidate"):
        ShapleyCoreCut(candidates=edges).scores(g)
