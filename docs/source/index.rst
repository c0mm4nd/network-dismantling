Network Dismantling
===================

Network Dismantling combines a selector, a removal operator and an optional
evaluator. The selector chooses nodes or edges, the operator removes them
from a copy of the graph, and the evaluator measures how the graph changed.

Installation
------------

The examples require Python 3.10–3.13 and the development checkout.
On PyPI 0.1.0, pass positive budgets positionally, as in ``model.dismantle(graph, 1)``.
Install the package from `PyPI <https://pypi.org/project/network-dismantling/>`_
in a virtual environment.

.. code-block:: console

   $ python -m pip install "network-dismantling>=0.1.0"

To run these examples, install the development branch in a fresh environment.

.. code-block:: console

   $ python -m pip install git+https://github.com/c0mm4nd/network-dismantling.git@dev

Remove a node
-------------

A star graph has one central node and four leaves. Removing the highest-degree
node leaves four isolated nodes. The original graph keeps all five nodes.

.. doctest::

   >>> import networkx as nx
   >>> from network_dismantling import NetworkDismantler
   >>> from network_dismantling.node_selectors import Degree
   >>> from network_dismantling.operators import NodeRemovalOperator
   >>> graph = nx.star_graph(4)
   >>> model = NetworkDismantler(Degree(), NodeRemovalOperator())
   >>> residual, removed = model.dismantle(graph, budget=1)
   >>> removed
   [0]
   >>> len(graph), len(residual), nx.number_connected_components(residual)
   (5, 4, 4)

Compare node removals
---------------------

When two strategies share a dismantler class, the result keys also identify
the selector. Repeated selectors get a sequence number starting at 2.

.. doctest::

   >>> from network_dismantling.node_selectors import Betweenness
   >>> from network_dismantling.evaluators import AbsoluteValueStrategy, DismantlingEvaluator, LCCSizeMetric
   >>> evaluator = DismantlingEvaluator([LCCSizeMetric()], AbsoluteValueStrategy())
   >>> bridge = NetworkDismantler(Betweenness(), NodeRemovalOperator())
   >>> comparison = evaluator.compare_strategies(nx.barbell_graph(4, 3), [model, bridge], 1, evaluator)
   >>> [result["LCC Size"] for result in comparison.values()]
   [7, 5]

Choose a method
---------------

* Browse the `algorithm catalog <https://github.com/c0mm4nd/network-dismantling#algorithm-catalog>`_
  for node, edge, spatial and directed selectors.
* For offline inference, the package includes a pretrained MIND policy
  and six locally trained SHEAR checkpoints. The
  `method guide <https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/methods.md>`_
  explains when you need external weights.
* To run the `14 tutorials <https://github.com/c0mm4nd/network-dismantling/blob/dev/examples/README.md>`_
  or reproduce the `published comparisons <https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/validation.md#running-the-checks>`_,
  use a Git checkout. The PyPI distributions omit those scripts and datasets.

.. toctree::
   :maxdepth: 2

   references/index

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
