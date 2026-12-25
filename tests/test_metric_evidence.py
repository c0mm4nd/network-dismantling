import networkx as nx
import pytest

from network_dismantling.evaluators import (
    DistancePairsMetric,
    KCoreSizeMetric,
    KTrussSizeMetric,
    LCCSizeMetric,
    SpectralRadiusMetric,
    available_metrics,
    evaluate_metrics,
    metric_evidence,
    removal_curve,
)


@pytest.mark.parametrize("directed", [False, True])
def test_scope_partition_and_citations(directed):
    covered = set()
    for scope in ("nd", "related", "diagnostic"):
        keys = available_metrics(directed=directed, scope=scope)
        assert keys and covered.isdisjoint(keys)
        for key in keys:
            info = metric_evidence(key, directed=directed)
            assert info.scope == scope and info.note
            if scope == "diagnostic":
                assert info.source is None and info.locator is None
            else:
                assert info.source.startswith("https://") and info.locator
        covered.update(keys)
    assert covered == set(available_metrics(directed=directed))


def test_only_direct_evidence_in_nd_filter():
    assert available_metrics(scope="nd") == (
        "components",
        "efficiency",
        "lcc",
        "pair_connectivity",
        "slcc",
    )
    assert available_metrics(scope="nd", directed=True) == ("gscc", "gwcc")
    assert metric_evidence("efficiency", directed=True).scope == "related"
    assert metric_evidence("connected_pairs").scope == "related"
    assert metric_evidence("nonisolated_nodes", directed=True).scope == "diagnostic"
    assert metric_evidence(DistancePairsMetric(2)).scope == "related"
    assert metric_evidence(KCoreSizeMetric(3)).scope == "nd"
    assert metric_evidence(KTrussSizeMetric(3)).scope == "related"
    assert metric_evidence(SpectralRadiusMetric()).scope == "related"
    assert metric_evidence(SpectralRadiusMetric("cost")).scope == "diagnostic"


def test_evidence_is_not_inherited_by_custom_metrics_or_other_graph_types():
    class Different(LCCSizeMetric):
        def compute(self, G):
            return -1

    for metric in (Different(), "unknown", "gscc"):
        with pytest.raises(ValueError):
            metric_evidence(metric)
    with pytest.raises(ValueError):
        metric_evidence(KCoreSizeMetric(2), directed=True)
    with pytest.raises(ValueError):
        available_metrics(scope="unknown")


def test_pair_connectivity_normalizes_over_survivors_for_node_and_edge_cuts():
    graph = nx.path_graph(4)
    keys = ["connected_pairs", "pair_connectivity"]
    curve = removal_curve(graph, [1, 0, 2, 3], metrics=keys)
    assert curve.pairs == (6, 1, 1, 0, 0)
    assert curve.metrics["pair_connectivity"] == (1, 1 / 3, 1, 0, 0)
    edges = removal_curve(graph, [(1, 2), (0, 1)], element="edge", metrics=keys)
    assert edges.metrics["pair_connectivity"] == (1, 2 / 6, 1 / 6)
    graph.remove_node(1)
    assert evaluate_metrics(graph, keys) == {
        "connected_pairs": 1,
        "pair_connectivity": 1 / 3,
    }


def test_metric_guide_cites_each_source_and_covers_every_key():
    from pathlib import Path

    guide = (Path(__file__).resolve().parents[1] / "docs/evaluation.md").read_text()
    for directed in (False, True):
        for name in available_metrics(directed=directed):
            assert f"`{name}`" in guide
            info = metric_evidence(name, directed=directed)
            if info.source:
                assert f"]({info.source})" in guide
    for metric in (DistancePairsMetric(2), KCoreSizeMetric(2), KTrussSizeMetric(3)):
        assert f"]({metric_evidence(metric).source})" in guide
