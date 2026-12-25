import networkx as nx
import numpy as np
import pytest

from network_dismantling import NetworkDismantler, registry
from network_dismantling.evaluators import (
    DistancePairsMetric,
    SpectralRadiusMetric,
    available_metrics,
    evaluate_metrics,
)


@pytest.mark.parametrize("directed", [False, True])
def test_metric_discovery_and_empty_graph(directed):
    graph = nx.DiGraph() if directed else nx.Graph()
    keys = available_metrics(directed=directed)
    assert keys == tuple(sorted(set(keys)))
    assert evaluate_metrics(graph, keys) == dict.fromkeys(keys, 0)
    assert evaluate_metrics(graph) == {"gscc" if directed else "lcc": 0}


def test_connected_and_short_pairs_on_disconnected_graph():
    graph = nx.disjoint_union(nx.path_graph(4), nx.path_graph(2))
    graph.add_node("isolated")
    metrics = [
        "nodes",
        "edges",
        "nonisolated_nodes",
        "connected_pairs",
        *(DistancePairsMetric(k) for k in range(4)),
    ]
    assert evaluate_metrics(graph, metrics) == {
        "nodes": 7,
        "edges": 4,
        "nonisolated_nodes": 6,
        "connected_pairs": 7,
        "Pairs Within 0 Hops": 0,
        "Pairs Within 1 Hops": 4,
        "Pairs Within 2 Hops": 6,
        "Pairs Within 3 Hops": 7,
    }
    with pytest.raises(ValueError):
        DistancePairsMetric(-1)
    with pytest.raises(TypeError):
        DistancePairsMetric(True)
    with pytest.raises(nx.NetworkXNotImplemented):
        DistancePairsMetric(1).compute(graph.to_directed())


def test_mutual_vs_one_way_reachability():
    graph = nx.DiGraph([(0, 1), (1, 0), (1, 2)])
    graph.add_node(3)
    names = ["scc_count", "wcc_count", "reachable_pairs", "strong_pairs", "efficiency"]
    assert evaluate_metrics(graph, names) == {
        "scc_count": 3,
        "wcc_count": 2,
        "reachable_pairs": 4,
        "strong_pairs": 1,
        "efficiency": pytest.approx(3.5 / 12),
    }
    model = NetworkDismantler(registry.create("StrongPairGreedy"))
    run = model.run(graph, 1, metrics=names)
    assert run.metrics == evaluate_metrics(run.residual, names)
    with pytest.raises(ValueError):
        evaluate_metrics(graph, "connected_pairs")


@pytest.mark.parametrize("size", [4, 65])
def test_weighted_spectral_radius_against_dense_eigenvalues(size):
    graph = nx.path_graph(size)
    nx.set_edge_attributes(graph, -3.0, "cost")
    graph.add_node("isolate")
    expected = max(abs(np.linalg.eigvalsh(nx.to_numpy_array(graph, weight="cost"))))
    metrics = evaluate_metrics(
        graph, ["spectral_radius", SpectralRadiusMetric(weight="cost")]
    )
    assert metrics["spectral_radius"] == pytest.approx(expected / 3)
    assert metrics["Spectral Radius (cost)"] == pytest.approx(expected)
    nx.set_edge_attributes(graph, 0, "cost")
    assert SpectralRadiusMetric("cost").compute(graph) == 0
    with pytest.raises(nx.NetworkXNotImplemented):
        SpectralRadiusMetric().compute(nx.DiGraph())


def test_same_objectives_as_karate_checks():
    graph = nx.Graph(nx.karate_club_graph().edges)
    graph.remove_nodes_from([0, 33])
    distances = dict(nx.all_pairs_shortest_path_length(graph))
    assert evaluate_metrics(graph, [DistancePairsMetric(2), "nonisolated_nodes"]) == {
        "Pairs Within 2 Hops": sum(
            0 < d <= 2 for ds in distances.values() for d in ds.values()
        )
        // 2,
        "nonisolated_nodes": len(graph) - nx.number_of_isolates(graph),
    }
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_metrics(graph, [DistancePairsMetric(2), DistancePairsMetric(2)])
