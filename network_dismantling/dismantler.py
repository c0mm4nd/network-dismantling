"""Combine selection and removal without depending on a learning framework."""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

import networkx as nx

from . import evaluators as ev
from ._api import renamed_keywords, validate_budget
from .evaluators.curves import _CurvePlan
from .evaluators.metrics import _resolve_metrics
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
        connectivity: Literal["connected", "strong", "weak"] | None = None,
        cost_attr: str | None = None,
        curve_metrics: Iterable[str | ev.EvaluationMetric] | None = None,
        sample_every: int | None = None,
    ) -> DismantlingResult:
        """Select once and measure the residual graph.

        Supply metric names or EvaluationMetric instances. The default measures
        LCC size on undirected graphs and GSCC size on directed graphs. Pass
        an empty list to skip final metrics. The optional curve always tracks
        connectivity and pairs, defaulting to strong connectivity for directed graphs.
        Any curve option enables recording. Additional curve metrics are
        measured at zero, every sample_every cuts and the final cut.
        Edge loss includes edges incident to removed nodes.
        """
        requested = _resolve_metrics(G.is_directed(), metrics)
        plan = None
        if (
            record_curve
            or connectivity is not None
            or cost_attr is not None
            or curve_metrics is not None
            or sample_every is not None
        ):
            if type(self.operator) not in (NodeRemovalOperator, EdgeRemovalOperator):
                raise TypeError(
                    "Curves require a standard node or edge removal operator"
                )
            plan = _CurvePlan(
                G,
                "node" if isinstance(self.operator, NodeRemovalOperator) else "edge",
                connectivity,
                cost_attr,
                () if curve_metrics is None else curve_metrics,
                1 if sample_every is None else sample_every,
            )
        residual, removed = self.dismantle(G, budget)
        curve = plan.evaluate(removed) if plan is not None else None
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
