"""Measure the effect of a removal sequence on a graph.

Use ``available_metrics(scope="nd")`` to list observables used in
network dismantling studies. Call ``metric_evidence(name)`` for the
source and definition. Use ``directed=True`` for directed graphs.

Pass metrics and a strategy to ``DismantlingEvaluator``. The evaluator returns
one entry per metric and a ``Removed Nodes`` entry.

* ``AbsoluteValueStrategy`` reports the values on the residual graph and
  the number of removed nodes.
* ``RelativeChangeStrategy`` reports ``(after - before) / before`` and the
  fraction of nodes removed. A negative change in largest component size
  indicates fragmentation. A zero baseline gives zero for no change
  and NaN for a nonzero result.

All built-in metrics return zero for an empty graph. The fraction removed
from an initially empty graph is zero.

.. code-block:: python

    import networkx as nx
    from network_dismantling.evaluators import (
        DismantlingEvaluator, LCCSizeMetric, RelativeChangeStrategy,
    )

    graph = nx.path_graph(5)
    residual = graph.copy()
    residual.remove_node(2)
    evaluator = DismantlingEvaluator([LCCSizeMetric()], RelativeChangeStrategy())
    result = evaluator.evaluate(graph, residual)
    assert result["LCC Size"] == -0.6
"""

from .avg_clustering import AvgClusteringMetric
from .avg_path_length import AvgPathLengthMetric
from .curves import RemovalCurve, removal_curve
from .evaluator import (
    AbsoluteValueStrategy,
    DismantlingEvaluator,
    EvaluationMetric,
    EvaluationStrategy,
    RelativeChangeStrategy,
)
from .global_efficiency import GlobalEfficiencyMetric
from .lcc_size import LCCSizeMetric
from .metrics import (
    MetricEvidence,
    available_metrics,
    evaluate_metrics,
    metric_evidence,
)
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
from .num_components import NumComponentsMetric

from .structure import (
    CycleRankMetric,
    GSCCSizeMetric,
    GWCCSizeMetric,
    KCoreSizeMetric,
    KTrussSizeMetric,
    SLCCSizeMetric,
    StronglyConnectedPairsMetric,
)

__all__ = [
    "MetricEvidence",
    "metric_evidence",
    "PairConnectivityMetric",
    "available_metrics",
    "evaluate_metrics",
    "NodeCountMetric",
    "EdgeCountMetric",
    "NonisolatedNodesMetric",
    "ConnectedPairsMetric",
    "DistancePairsMetric",
    "SpectralRadiusMetric",
    "NumSCCMetric",
    "NumWCCMetric",
    "ReachablePairsMetric",
    "DirectedEfficiencyMetric",
    "RemovalCurve",
    "removal_curve",
    "CycleRankMetric",
    "GSCCSizeMetric",
    "GWCCSizeMetric",
    "KCoreSizeMetric",
    "KTrussSizeMetric",
    "SLCCSizeMetric",
    "StronglyConnectedPairsMetric",
    "AvgClusteringMetric",
    "AvgPathLengthMetric",
    "GlobalEfficiencyMetric",
    "EvaluationMetric",
    "EvaluationStrategy",
    "RelativeChangeStrategy",
    "AbsoluteValueStrategy",
    "DismantlingEvaluator",
    "LCCSizeMetric",
    "NumComponentsMetric",
]
