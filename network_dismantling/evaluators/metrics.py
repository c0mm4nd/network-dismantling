"""Resolve metric names consistently across single runs and order replay."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import networkx as nx

from .evaluator import EvaluationMetric
from .objectives import (
    NodeCountMetric,
    EdgeCountMetric,
    NonisolatedNodesMetric,
    ConnectedPairsMetric,
    PairConnectivityMetric,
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
    KCoreSizeMetric,
    KTrussSizeMetric,
    GWCCSizeMetric,
    GSCCSizeMetric,
    StronglyConnectedPairsMetric,
)
from .avg_clustering import AvgClusteringMetric
from .avg_path_length import AvgPathLengthMetric
from .global_efficiency import GlobalEfficiencyMetric
from .lcc_size import LCCSizeMetric
from .num_components import NumComponentsMetric

_COMMON: dict[str, type[EvaluationMetric]] = {
    "nodes": NodeCountMetric,
    "edges": EdgeCountMetric,
    "nonisolated_nodes": NonisolatedNodesMetric,
}
_UNDIRECTED: dict[str, type[EvaluationMetric]] = {
    **_COMMON,
    "pair_connectivity": PairConnectivityMetric,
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
_DIRECTED: dict[str, type[EvaluationMetric]] = {
    **_COMMON,
    "scc_count": NumSCCMetric,
    "wcc_count": NumWCCMetric,
    "reachable_pairs": ReachablePairsMetric,
    "efficiency": DirectedEfficiencyMetric,
    "gscc": GSCCSizeMetric,
    "gwcc": GWCCSizeMetric,
    "strong_pairs": StronglyConnectedPairsMetric,
}


_Scope = Literal["nd", "related", "diagnostic"]


@dataclass(frozen=True)
class MetricEvidence:
    """Evidence for a graph observable, independent of any curve aggregation."""

    scope: _Scope
    source: str | None
    locator: str | None
    note: str


def _diagnostic(note: str) -> MetricEvidence:
    return MetricEvidence("diagnostic", None, None, note)


_EVIDENCE = {
    LCCSizeMetric: MetricEvidence(
        "nd",
        "https://doi.org/10.1038/s41467-021-25485-8",
        "Grassia et al., Fig. 8",
        "Raw LCC size. The dismantling curve divides by the original vertex count.",
    ),
    SLCCSizeMetric: MetricEvidence(
        "nd",
        "https://doi.org/10.1038/s41467-021-25485-8",
        "Grassia et al., Fig. 8",
        "Second component size. Its peak along the order locates a transition.",
    ),
    NumComponentsMetric: MetricEvidence(
        "nd",
        "https://doi.org/10.1016/j.ipm.2025.104295",
        "Wu et al., Fig. 5B",
        "Count all remaining components, including isolated vertices.",
    ),
    GlobalEfficiencyMetric: MetricEvidence(
        "nd",
        "https://doi.org/10.1038/s41598-018-31902-8",
        "Wandelt et al., Fig. 17",
        "Mean inverse distance on the residual graph. Unreachable pairs contribute zero.",
    ),
    PairConnectivityMetric: MetricEvidence(
        "nd",
        "https://www.sciencedirect.com/science/article/pii/S0378437126010071",
        "Network Fragmentation Entropy, pairwise connectivity (PC)",
        "Probability that two distinct remaining vertices are connected. Fewer than two gives zero here.",
    ),
    GSCCSizeMetric: MetricEvidence(
        "nd",
        "https://doi.org/10.1038/s41467-026-74467-1",
        "Liu et al., Fig. 2a",
        "Raw largest strong component size. TAD AUC uses the pre-cut trajectory.",
    ),
    GWCCSizeMetric: MetricEvidence(
        "nd",
        "https://doi.org/10.1016/j.chaos.2025.116404",
        "Wu et al., connectivity criterion following Eq. 9",
        "Raw largest weak component size. The paper normalizes by the original vertex count.",
    ),
    KCoreSizeMetric: MetricEvidence(
        "nd",
        "https://arxiv.org/abs/2401.10028",
        "Peng et al., text preceding Eq. 2",
        "Count vertices across all branches. Eq. 2 uses their fraction after edge cuts.",
    ),
    ConnectedPairsMetric: MetricEvidence(
        "related",
        "https://github.com/fanchangjun/FINDER/blob/dde6f724abca765a2b8eba418cb7f40ccefb4629/code/FINDER_CN/src/lib/utils.cpp#L106-L144",
        "Fan et al., FINDER_CN getRobustness",
        "Raw unordered pair count. The critical-node score divides by the original number of pairs.",
    ),
    DistancePairsMetric: MetricEvidence(
        "related",
        "https://doi.org/10.1287/ijoc.2021.1136",
        "Salemi and Buchanan, distance-based critical node problem",
        "Undirected surviving pairs at distance at most the specified hop limit.",
    ),
    StronglyConnectedPairsMetric: MetricEvidence(
        "related",
        "https://doi.org/10.1145/3228332",
        "Paudel et al., directed critical node problem",
        "Unordered pairs with paths in both directions.",
    ),
    SpectralRadiusMetric: MetricEvidence(
        "related",
        "https://doi.org/10.1109/ICDM.2010.54",
        "Tong et al., Sec. 3",
        "Residual adjacency spectral radius. NetShield evaluates the drop from the original graph.",
    ),
    NonisolatedNodesMetric: MetricEvidence(
        "related",
        "https://doi.org/10.1088/2632-072x/ada845",
        "Servedio et al., Sec. 3.3 and Fig. 5",
        "Raw numerator of the surviving non-isolated fraction in the undirected attack benchmark.",
    ),
    NumSCCMetric: MetricEvidence(
        "related",
        "https://doi.org/10.3390/info15020084",
        "Directed Criminal Networks, Fig. 4",
        "Strong component count in a directed disruption study.",
    ),
    DirectedEfficiencyMetric: MetricEvidence(
        "related",
        "https://doi.org/10.3390/info15020084",
        "Directed Criminal Networks, Eq. 15",
        "Ordered inverse distances. This implementation uses unweighted hops.",
    ),
    KTrussSizeMetric: MetricEvidence(
        "related",
        "https://doi.org/10.1109/TKDE.2018.2880976",
        "Zhang et al., collapsed truss problem",
        "Residual truss vertex count. The paper counts followers excluding the selected vertices.",
    ),
    NodeCountMetric: _diagnostic("Residual graph size and budget accounting."),
    EdgeCountMetric: _diagnostic(
        "Residual edge count includes the effect of vertex cuts."
    ),
    AvgPathLengthMetric: _diagnostic("Average distance within one largest component."),
    AvgClusteringMetric: _diagnostic(
        "Mean local clustering including zero coefficients."
    ),
    CycleRankMetric: _diagnostic(
        "Independent cycle count, useful to check whether a forest remains."
    ),
    NumWCCMetric: _diagnostic("Number of weak components, distinct from GWCC size."),
    ReachablePairsMetric: _diagnostic(
        "Ordered paths in at least one direction, distinct from mutual reachability."
    ),
}


def metric_evidence(
    metric: str | EvaluationMetric, *, directed: bool = False
) -> MetricEvidence:
    """Return the source, locator and limitations for one built-in metric.

    The graph type distinguishes identically named keys such as efficiency.
    Supply an instance for a parameterized metric. Custom implementations do
    not inherit the evidence of a built-in class.
    """
    choices = _DIRECTED if directed else _UNDIRECTED
    if isinstance(metric, str):
        if metric not in choices:
            raise ValueError(f"Unknown metric {metric!r} for this graph type")
        metric = choices[metric]()
    cls = type(metric)
    if cls not in choices.values() and (
        directed or cls not in (KCoreSizeMetric, KTrussSizeMetric, DistancePairsMetric)
    ):
        raise ValueError(f"No evidence entry for {cls.__name__} on this graph type")
    if directed and cls is NonisolatedNodesMetric:
        return _diagnostic("Incident arc count criterion extended to directed graphs.")
    if isinstance(metric, SpectralRadiusMetric) and metric.weight is not None:
        return _diagnostic("Weighted variant of the unweighted spectral baseline.")
    return _EVIDENCE[cls]


def available_metrics(
    *, directed: bool = False, scope: _Scope | None = None
) -> tuple[str, ...]:
    """List metric keys, optionally restricting results to a research context.

    Use nd for network dismantling, related for adjacent problems and
    diagnostic for utilities without a verified matching ND evaluation.
    Omitting scope preserves the complete list. Parameterized metrics have
    no string key and can be queried with metric_evidence(instance).
    """
    if scope not in (None, "nd", "related", "diagnostic"):
        raise ValueError("Expected nd, related or diagnostic")
    choices = _DIRECTED if directed else _UNDIRECTED
    return tuple(
        sorted(
            name
            for name in choices
            if scope is None or metric_evidence(name, directed=directed).scope == scope
        )
    )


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
