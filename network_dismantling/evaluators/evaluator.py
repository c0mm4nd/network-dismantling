from abc import ABC, abstractmethod
from collections import Counter
from math import nan
from typing import TYPE_CHECKING

import networkx as nx

from .._api import renamed_keywords, validate_budget
from ..selector import selector_id

if TYPE_CHECKING:
    from ..dismantler import NetworkDismantler


class EvaluationMetric(ABC):
    """
    Abstract base class for evaluation metrics.

    Evaluation metrics are used to evaluate the performance of a dismantling strategy by computing a metric on the
    dismantled graph.
    """

    @abstractmethod
    def compute(self, G: nx.Graph) -> float:
        """
        Compute the evaluation metric on the graph.

        :param G: The graph.
        :return: The value of the evaluation metric.
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Return the name of the evaluation metric.

        :return: The name of the evaluation metric.
        """
        pass


class EvaluationStrategy(ABC):
    """
    Abstract base class for evaluation strategies.

    Evaluation strategies are used to evaluate the performance of a dismantling strategy by comparing the values of
    evaluation metrics on the original and dismantled graphs.
    """

    @abstractmethod
    def evaluate(
        self,
        original_graph: nx.Graph,
        dismantled_graph: nx.Graph,
        metrics: list[EvaluationMetric],
    ) -> dict[str, float]:
        """
        Evaluate the performance of a dismantling strategy.

        :param original_graph: The original graph.
        :param dismantled_graph: The dismantled graph.
        :param metrics: The evaluation metrics to compute.
        :return: A dictionary mapping evaluation metric names to their values.
        """
        pass


class RelativeChangeStrategy(EvaluationStrategy):
    """Report fractional changes and the fraction of nodes removed.

    An unchanged zero is reported as 0.0. A change from zero to a nonzero
    value has no defined relative size and is reported as NaN.
    """

    def evaluate(
        self,
        original_graph: nx.Graph,
        dismantled_graph: nx.Graph,
        metrics: list[EvaluationMetric],
    ) -> dict[str, float]:
        """
        Evaluate the performance of a dismantling strategy by computing the relative change in evaluation metrics between
        the original and dismantled graphs.

        :param original_graph: The original graph.
        :param dismantled_graph: The dismantled graph.
        :param metrics: The evaluation metrics to compute.
        :return: A dictionary mapping evaluation metric names to their relative changes.
        """
        results = {}
        for metric in metrics:
            original_value = metric.compute(original_graph)
            dismantled_value = metric.compute(dismantled_graph)
            if original_value == 0:
                results[metric.name] = 0.0 if dismantled_value == 0 else nan
            else:
                results[metric.name] = (dismantled_value - original_value) / original_value
        results["Removed Nodes"] = (
            1 - len(dismantled_graph) / len(original_graph) if original_graph else 0.0
        )
        return results


class AbsoluteValueStrategy(EvaluationStrategy):
    """
    Evaluation strategy that computes the absolute values of evaluation metrics on the dismantled graph.
    """

    def evaluate(
        self,
        original_graph: nx.Graph,
        dismantled_graph: nx.Graph,
        metrics: list[EvaluationMetric],
    ) -> dict[str, float]:
        """
        Evaluate the performance of a dismantling strategy by computing the absolute values of evaluation metrics on the
        dismantled graph.

        :param original_graph: The original graph.
        :param dismantled_graph: The dismantled graph.
        :param metrics: The evaluation metrics to compute.
        :return: A dictionary mapping evaluation metric names to their values.
        """
        results = {}
        for metric in metrics:
            results[metric.name] = metric.compute(dismantled_graph)
        results["Removed Nodes"] = (
            original_graph.number_of_nodes() - dismantled_graph.number_of_nodes()
        )
        return results


class DismantlingEvaluator:
    """
    Class for evaluating dismantling strategies.

    The DismantlingEvaluator class is used to evaluate the performance of dismantling strategies by comparing the values
    of evaluation metrics on the original and dismantled graphs.
    """

    def __init__(self, metrics: list[EvaluationMetric], strategy: EvaluationStrategy):
        """
        Initialize the dismantling evaluator.

        :param metrics: The evaluation metrics to compute.
        :param strategy: The evaluation strategy to use.
        """
        self.metrics = metrics
        self.strategy = strategy

    def evaluate(
        self, original_graph: nx.Graph, dismantled_graph: nx.Graph
    ) -> dict[str, float]:
        """
        Evaluate the performance of a dismantling strategy.

        :param original_graph: The original graph.
        :param dismantled_graph: The dismantled graph.
        :return: A dictionary mapping evaluation metric names to their values.
        """
        return self.strategy.evaluate(original_graph, dismantled_graph, self.metrics)

    @staticmethod
    @renamed_keywords(original_graph="G", num_nodes_to_remove="budget")
    def compare_strategies(
        G: nx.Graph,
        dismantlers: list["NetworkDismantler"],
        budget: int,
        evaluator: "DismantlingEvaluator",
    ) -> dict[str, dict[str, float]]:
        """Compare each strategy in input order.

        Unique dismantler classes keep their original keys. Shared classes
        include the selector name and a sequence number for repeated selectors.
        """
        budget = validate_budget(budget)
        classes = Counter(type(d).__name__ for d in dismantlers)
        counts: Counter[str] = Counter()
        results = {}
        for dismantler in dismantlers:
            label = type(dismantler).__name__
            if classes[label] > 1:
                label += f"/{selector_id(type(dismantler.selector))}"
            counts[label] += 1
            key = label if counts[label] == 1 else f"{label} #{counts[label]}"

            dismantled_graph, _ = dismantler.dismantle(G, budget)
            evaluation = evaluator.evaluate(G, dismantled_graph)
            results[key] = evaluation

        return results
