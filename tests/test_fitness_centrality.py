import networkx as nx
import pytest

from network_dismantling.node_selectors import FitnessCentrality


def test_fitness_map():
    graph = nx.star_graph(4)
    graph.add_node("alone")
    values = FitnessCentrality().scores(graph)
    for node in graph:
        assert values[node] == pytest.approx(
            0.01 + sum(1 / values[w] for w in graph[node]), rel=0.011
        )
    assert FitnessCentrality().select(graph, 1) == [0]
    with pytest.raises(nx.PowerIterationFailedConvergence):
        FitnessCentrality(max_iter=1).scores(graph)


def test_recalculation_and_oversized_budget():
    graph = nx.disjoint_union(nx.star_graph(4), nx.star_graph(2))
    selected = FitnessCentrality(adaptive=True).select(graph, 20)
    assert selected[:2] == [0, 5]
    assert set(selected) == set(graph)
    with pytest.raises(ValueError):
        FitnessCentrality().select(graph, -1)


def test_figure_three_chain_maxima():
    from benchmarks.figures import chain_maxima

    assert chain_maxima() == {2, 99}


def test_area_over_curve_prefers_higher_values():
    from benchmarks.quality import meets
    from benchmarks.regression import regressions
    from benchmarks.report import evidence

    metric = "FitnessCentrality-lcc-AOC"
    key = ("Karate", metric)
    assert meets(metric, 0.90, 0.877)
    assert meets(metric, 0.857, 0.877)
    assert not meets(metric, 0.856, 0.877)
    assert evidence(metric) == "publication or release"
    assert evidence("FitnessCentrality-label-errors") == "published labels"
    base = {key: (0.88, 0.877)}
    assert list(regressions({key: (0.87, 0.877)}, base))
    assert not list(regressions({key: (0.89, 0.877)}, base))


def test_area_trace_against_direct_deletion():
    from benchmarks.fitness import trace

    g = nx.karate_club_graph()
    for v, count, lcc, eff in trace(g.copy()):
        g.remove_node(v)
        assert count == sum(d != 0 for _, d in g.degree)
        assert lcc == max(map(len, nx.connected_components(g)), default=0)
        assert eff == pytest.approx(nx.global_efficiency(g))


def test_fitness_replay():
    from pathlib import Path
    import os
    from benchmarks import fitness
    from benchmarks.check import read

    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE to download Jazz, Train and Dolphins")
    rows = read(
        Path(fitness.__file__).parent / "results/fitness.csv", ["graph", "rank"]
    )
    for name, g in fitness.networks(Path(cache)):
        assert (len(g), g.size()) == fitness.REFERENCES[name][:2]
        for i, (v, active, lcc, eff) in enumerate(fitness.trace(g), 1):
            row = rows[name, str(i)]
            assert row["node"] == str(v)
            assert int(row["nonisolated"]) == active
            assert int(row["lcc"]) == lcc
            assert float(row["efficiency"]) == pytest.approx(eff)
