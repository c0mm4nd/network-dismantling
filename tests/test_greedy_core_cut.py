import networkx as nx
import pytest

from network_dismantling.edge_selectors import GreedyCoreCut


def test_removes_larger_ring_first():
    graph = nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(5))
    graph.add_edge(0, "leaf")
    cuts = GreedyCoreCut().select(graph, 10)
    assert len(cuts) == 2
    assert set(cuts[0]) < set(range(3, 8))
    assert set(cuts[1]) < {0, 1, 2}
    assert graph.number_of_edges() == 9


def test_empty_core_and_no_immediate_gain():
    assert GreedyCoreCut().select(nx.path_graph(8), 2) == []
    assert len(GreedyCoreCut().select(nx.complete_graph(4), 1)) == 1
    with pytest.raises(ValueError):
        GreedyCoreCut(0)


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_all_choices_match_exhaustive_minimum(k):
    for seed in range(24):
        g = nx.gnp_random_graph(10, (seed % 8) / 8, seed=seed)
        g = nx.relabel_nodes(g, {0: "center"})
        h = nx.k_core(g, k)
        cuts = GreedyCoreCut(k).select(g, 6)
        for edge in cuts:

            def survivors(e):
                trial = h.copy()
                trial.remove_edge(*e)
                return len(nx.k_core(trial, k))

            assert h.has_edge(*edge)
            assert survivors(edge) == min(map(survivors, h.edges))
            h.remove_edge(*edge)
            h = nx.k_core(h, k)
        assert not h or len(cuts) == 6


def test_enron_replay():
    import os
    from pathlib import Path
    from benchmarks import enron
    from benchmarks.check import read

    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE for the SNAP Enron graph")
    rows = read(Path(enron.__file__).parent / "results/enron.csv", ["budget"])
    g = enron.graph(Path(cache))
    for budget, before, after, cuts in enron.run(g):
        row = rows[str(budget),]
        assert (before, after, cuts) == (
            int(row["before"]),
            int(row["after"]),
            row["cuts"],
        )
