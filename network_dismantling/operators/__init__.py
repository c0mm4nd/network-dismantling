"""Apply a selection to a copy of a NetworkX graph.

``NodeRemovalOperator`` removes the selected nodes and their incident edges.
``EdgeRemovalOperator`` removes only the specified edges and keeps isolated
nodes. Custom operators implement ``DismantlingOperator.operate``.

.. code-block:: python

    import networkx as nx
    from network_dismantling.operators import EdgeRemovalOperator, NodeRemovalOperator

    graph = nx.path_graph(3)
    with_node_cut = NodeRemovalOperator().operate(graph, [1])
    with_edge_cut = EdgeRemovalOperator().operate(graph, [(0, 1)])
    assert len(with_node_cut) == 2
    assert len(with_edge_cut) == len(graph) == 3
"""

from .operator import DismantlingOperator
from .basic import NodeRemovalOperator, EdgeRemovalOperator

__all__ = ["DismantlingOperator", "NodeRemovalOperator", "EdgeRemovalOperator"]
