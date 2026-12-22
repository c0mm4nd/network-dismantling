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


def test_adaptive_drops_redundant_edges_and_stops_on_collapse():
    g = nx.disjoint_union(nx.cycle_graph(5), nx.cycle_graph(3))
    cuts = ShapleyCoreCut(2, 100, adaptive=True).select(g, 8)
    assert len(cuts) == 2
    assert g.size() == 8
    for edge in cuts:
        assert nx.k_core(g, 2).has_edge(*edge)
        g.remove_edge(*edge)
    assert not nx.k_core(g, 2)


def test_karate_static_and_adaptive_replay():
    from pathlib import Path
    from benchmarks.check import read
    from benchmarks.extended import expect
    from benchmarks import shapley

    root = Path(shapley.__file__).parent / "results"
    for adaptive, counts in [(False, [16, 15]), (True, [12, 6])]:
        results = shapley.comparisons(root, read, expect, adaptive=adaptive)
        assert [v for _, _, v, _ in results] == counts
