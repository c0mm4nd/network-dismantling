"""Choose nodes to remove from a graph.

Call ``select(graph, budget=k)`` to get node identifiers. For a residual
graph as well, pair the selector with a ``NodeRemovalOperator``.

* ``Degree`` and ``Betweenness`` rank once. Their adaptive variants recompute
  scores after each removal.
* ``CoreHD`` and ``MinSum`` decycle the graph and split the remaining trees.
  ``GND`` supports custom node costs and optional reinsertion.
* ``MIND`` loads its policy from package data. ``NIRM``, ``FINDER`` and
  ``GDM`` support external checkpoints. See each selector for input formats.

Compare static and adaptive rankings on the same graph.

.. code-block:: python

    import networkx as nx
    from network_dismantling.node_selectors import AdaptiveDegree, Degree

    graph = nx.karate_club_graph()
    for selector in (Degree(), AdaptiveDegree()):
        print(selector.select(graph, budget=5))
"""

from .. import registry as _registry
from .node_selector import NodeSelector

__all__ = ["NodeSelector"] + _registry._names("node_selectors")


def __getattr__(name: str):
    value = _registry._export("node_selectors", name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(__all__))
