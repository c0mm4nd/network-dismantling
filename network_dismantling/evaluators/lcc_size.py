import networkx as nx

from network_dismantling.evaluators.evaluator import EvaluationMetric


class LCCSizeMetric(EvaluationMetric):
    """
    Evaluation metric that computes the size of the largest connected component of a graph.

    The size of the largest connected component is a measure of the size of the largest connected subgraph of the graph.
    """

    def compute(self, G: nx.Graph) -> float:
        """
        Compute the size of the largest connected component of the graph.

        :param G: The graph.
        :return: The size of the largest connected component of the graph.
        """
        return max(map(len, nx.connected_components(G)), default=0)

    @property
    def name(self) -> str:
        """
        Return the name of the evaluation metric.

        :return: The name of the evaluation metric.
        """
        return "LCC Size"
