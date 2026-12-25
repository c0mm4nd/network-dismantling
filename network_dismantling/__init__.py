"""Select, remove and evaluate nodes or edges in NetworkX graphs.

A :class:`NetworkDismantler` takes a selector and a compatible operator.
Its ``dismantle`` method returns the residual graph and the selected elements.
For example, remove the two highest-degree nodes from the karate club graph.

.. code-block:: python

    import networkx as nx
    from network_dismantling import NetworkDismantler
    from network_dismantling.node_selectors import Degree
    from network_dismantling.operators import NodeRemovalOperator

    graph = nx.karate_club_graph()
    model = NetworkDismantler(Degree(), NodeRemovalOperator())
    residual, removed = model.dismantle(graph, budget=2)

See :mod:`network_dismantling.evaluators` for metrics and comparison strategies.
The base classes ``EvaluationMetric`` and ``EvaluationStrategy`` are also
available directly from this package.
"""

from . import registry
from .dismantler import DismantlingResult, DismantlingStrategy, NetworkDismantler

# Import key evaluator components for convenience
from .evaluators.evaluator import EvaluationMetric, EvaluationStrategy
from .operators.operator import DismantlingOperator
from .selector import ElementSelector

__version__ = "0.2.0.dev0"
__author__ = "Command"
__email__ = "me@c0mm4nd.com"

__all__ = [
    "registry",
    "DismantlingResult",
    "DismantlingStrategy",
    "NetworkDismantler",
    "DismantlingOperator",
    "ElementSelector",
    "EvaluationMetric",
    "EvaluationStrategy",
]
