"""Combine selection and removal without depending on a learning framework."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import networkx as nx

from . import evaluators as ev
from ._api import renamed_keywords, validate_budget
from .operators import DismantlingOperator, EdgeRemovalOperator, NodeRemovalOperator
from .selector import ElementSelector


@dataclass
class DismantlingResult:
    """Selected elements, residual graph, final metric values and optional connectivity trace."""

    residual: nx.Graph
    removed: list[Any]
    metrics: dict[str, float]
    curve: ev.RemovalCurve | None
    removed_nodes: int
    removed_edges: int


_UNDIRECTED: dict[str, Callable[[], ev.EvaluationMetric]] = {
    "lcc": ev.LCCSizeMetric,
    "slcc": ev.SLCCSizeMetric,
    "components": ev.NumComponentsMetric,
    "efficiency": ev.GlobalEfficiencyMetric,
    "cycle_rank": ev.CycleRankMetric,
    "avg_path_length": ev.AvgPathLengthMetric,
    "avg_clustering": ev.AvgClusteringMetric,
}
_DIRECTED: dict[str, Callable[[], ev.EvaluationMetric]] = {
    "gscc": ev.GSCCSizeMetric,
    "gwcc": ev.GWCCSizeMetric,
    "strong_pairs": ev.StronglyConnectedPairsMetric,
}


def _metrics(
    directed: bool, metrics: Iterable[str | ev.EvaluationMetric] | None
) -> dict[str, ev.EvaluationMetric]:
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
        elif isinstance(item, ev.EvaluationMetric):
            name, metric = item.name, item
        else:
            raise TypeError("Expected a metric name or EvaluationMetric instance")
        if name in selected:
            raise ValueError(f"Duplicate metric {name!r}")
        selected[name] = metric
    return selected


class DismantlingStrategy(ABC):
    """Return a residual graph and the selected elements in removal order."""

    @abstractmethod
    @renamed_keywords(num_nodes="budget")
    def dismantle(self, G: nx.Graph, budget: int) -> tuple[nx.Graph, list[Any]]:
        """Apply at most budget removals to a copy of G."""


class NetworkDismantler(DismantlingStrategy):
    """Pair a selector with the matching removal operator.

    Node and edge selectors declare their element kind. Other selectors can
    supply an explicit operator. A custom operator can declare element_kind
    to opt into compatibility checks.
    """

    def __init__(
        self, selector: ElementSelector, operator: DismantlingOperator | None = None
    ):
        kind = getattr(selector, "element_kind", None)
        if operator is None:
            if kind == "node":
                operator = NodeRemovalOperator()
            elif kind == "edge":
                operator = EdgeRemovalOperator()
            else:
                raise TypeError(
                    "Provide an operator for a selector without an element kind"
                )
        expected = getattr(operator, "element_kind", None)
        if kind is not None and expected is not None and kind != expected:
            raise TypeError(
                f"{type(selector).__name__} selects {kind} elements, "
                f"but {type(operator).__name__} expects {expected} elements"
            )
        self.selector = selector
        self.operator = operator

    @renamed_keywords(num_elements="budget")
    def dismantle(self, G: nx.Graph, budget: int) -> tuple[nx.Graph, list[Any]]:
        """Apply at most budget removals to a copy of G and return it with the cut."""
        budget = validate_budget(budget)
        # Positional forwarding supports third-party selectors with older signatures.
        selected = self.selector.select(G, budget) if budget else []
        return self.operator.operate(G, selected), selected

    def run(
        self,
        G: nx.Graph,
        budget: int,
        *,
        metrics: Iterable[str | ev.EvaluationMetric] | None = None,
        record_curve: bool = False,
    ) -> DismantlingResult:
        """Select once and measure the residual graph.

        Supply metric names or EvaluationMetric instances. The default measures
        LCC size on undirected graphs and GSCC size on directed graphs. Pass
        an empty list to skip final metrics. The optional curve always tracks
        connectivity and pairs, using strong connectivity for directed graphs.
        Edge loss includes edges incident to removed nodes.
        """
        requested = _metrics(G.is_directed(), metrics)
        if record_curve:
            if type(self.operator) not in (NodeRemovalOperator, EdgeRemovalOperator):
                raise TypeError(
                    "Curves require a standard node or edge removal operator"
                )
            if G.is_multigraph():
                raise nx.NetworkXNotImplemented("Removal curves require a simple graph")
        residual, removed = self.dismantle(G, budget)
        curve = None
        if record_curve:
            curve = ev.removal_curve(
                G,
                removed,
                element=(
                    "node" if isinstance(self.operator, NodeRemovalOperator) else "edge"
                ),
            )
        return DismantlingResult(
            residual=residual,
            removed=removed,
            metrics={
                name: metric.compute(residual) for name, metric in requested.items()
            },
            curve=curve,
            removed_nodes=len(G) - len(residual),
            removed_edges=G.number_of_edges() - residual.number_of_edges(),
        )
