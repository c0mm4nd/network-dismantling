"""Resolve metric names consistently across single runs and order replay."""

from collections.abc import Callable, Iterable

import networkx as nx

from .evaluator import EvaluationMetric
from .objectives import (
    NodeCountMetric,
    EdgeCountMetric,
    NonisolatedNodesMetric,
    ConnectedPairsMetric,
    DistancePairsMetric,
    SpectralRadiusMetric,
    NumSCCMetric,
    NumWCCMetric,
    ReachablePairsMetric,
    DirectedEfficiencyMetric,
)
from .structure import (
    SLCCSizeMetric,
    CycleRankMetric,
    GWCCSizeMetric,
    GSCCSizeMetric,
    StronglyConnectedPairsMetric,
)
from .avg_clustering import AvgClusteringMetric
from .avg_path_length import AvgPathLengthMetric
from .global_efficiency import GlobalEfficiencyMetric
from .lcc_size import LCCSizeMetric
from .num_components import NumComponentsMetric

_COMMON: dict[str, Callable[[], EvaluationMetric]] = {
    "nodes": NodeCountMetric,
    "edges": EdgeCountMetric,
    "nonisolated_nodes": NonisolatedNodesMetric,
}
_UNDIRECTED: dict[str, Callable[[], EvaluationMetric]] = {
    **_COMMON,
    "connected_pairs": ConnectedPairsMetric,
    "spectral_radius": SpectralRadiusMetric,
    "lcc": LCCSizeMetric,
    "slcc": SLCCSizeMetric,
    "components": NumComponentsMetric,
    "efficiency": GlobalEfficiencyMetric,
    "cycle_rank": CycleRankMetric,
    "avg_path_length": AvgPathLengthMetric,
    "avg_clustering": AvgClusteringMetric,
}
_DIRECTED: dict[str, Callable[[], EvaluationMetric]] = {
    **_COMMON,
    "scc_count": NumSCCMetric,
    "wcc_count": NumWCCMetric,
    "reachable_pairs": ReachablePairsMetric,
    "efficiency": DirectedEfficiencyMetric,
    "gscc": GSCCSizeMetric,
    "gwcc": GWCCSizeMetric,
    "strong_pairs": StronglyConnectedPairsMetric,
}


def available_metrics(*, directed: bool = False) -> tuple[str, ...]:
    """Return the built-in metric keys for one graph type, sorted by name."""
    return tuple(sorted(_DIRECTED if directed else _UNDIRECTED))


def evaluate_metrics(
    G: nx.Graph, metrics: Iterable[str | EvaluationMetric] | None = None
) -> dict[str, float]:
    """Evaluate names or metric instances directly on a graph.

    The default is LCC for undirected graphs and GSCC for directed graphs.
    Parameterized and custom metric instances use their own name as the key.
    """
    requested = _resolve_metrics(G.is_directed(), metrics)
    return {name: metric.compute(G) for name, metric in requested.items()}


def _resolve_metrics(
    directed: bool, metrics: Iterable[str | EvaluationMetric] | None
) -> dict[str, EvaluationMetric]:
    choices = _DIRECTED if directed else _UNDIRECTED
    if metrics is None:
        metrics = ["gscc" if directed else "lcc"]
    if isinstance(metrics, str):
        metrics = [metrics]
    selected = {}
    for item in metrics:
        if isinstance(item, str):
            if item not in choices:
                raise ValueError(
                    f"Invalid metric {item!r} for this graph. Choose from {', '.join(choices)}"
                )
            name, metric = item, choices[item]()
        elif isinstance(item, EvaluationMetric):
            name, metric = item.name, item
        else:
            raise TypeError("Expected a metric name or EvaluationMetric instance")
        if name in selected:
            raise ValueError(f"Duplicate metric {name!r}")
        selected[name] = metric
    return selected
