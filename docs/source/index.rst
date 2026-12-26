Network Dismantling
===================

Network Dismantling combines a selector, a removal operator and an optional
evaluator. The selector chooses nodes or edges, the operator removes them
from a copy of the graph, and the evaluator measures how the graph changed.

Installation
------------

The examples require Python 3.10–3.13 and version 0.2.0b1 or the development checkout.
On PyPI 0.1.0, pass positive budgets positionally, as in ``model.dismantle(graph, 1)``.
Install the package from `PyPI <https://pypi.org/project/network-dismantling/>`_
in a virtual environment.

.. code-block:: console

   $ python -m pip install "network-dismantling==0.2.0b1"

To work from source, install the development branch in a fresh environment.

.. code-block:: console

   $ python -m pip install git+https://github.com/c0mm4nd/network-dismantling.git@dev

The beta provides 47 selectors in the base installation.
For all 57, install the ``ml`` extra with
``python -m pip install "network-dismantling[ml]==0.2.0b1" "torch>=2.13,<2.16"``.
The development checkout already specifies this PyTorch range for PyG compatibility.
The ``benchmark`` extra adds igraph
to ML. The ``all`` extra also includes the OpenAI integration.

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

Discover and evaluate a selector
--------------------------------

The :mod:`network_dismantling.registry` lists canonical names without
loading weights. You can filter by element, objective, directed graph
support, training or checkpoint requirements.

.. doctest::

   >>> from network_dismantling import registry
   >>> "SHEAR" in registry.list(element="edge", supports_checkpoint=True)
   True
   >>> registry.describe("MIND").dependencies
   ('ml',)
   >>> edge_model = NetworkDismantler(registry.create("GirvanNewman"))
   >>> run = edge_model.run(nx.path_graph(4), budget=1, metrics=["lcc", "components"], record_curve=True)
   >>> run.removed, run.metrics
   ([(1, 2)], {'lcc': 2, 'components': 2})
   >>> run.curve.sizes, run.curve.target_count(0.5)
   ((4, 2), 1)

The standard operator is inferred from the selector. The curve starts
with the intact graph and follows the selected order. The final metrics
describe the residual graph. See the
`curve definitions <https://github.com/c0mm4nd/network-dismantling/blob/dev/ARCHITECTURE.md#removal-curves>`_
for partial orders, areas and directed connectivity.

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

Check a metric against its source
---------------------------------

Use the `metric guide <https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/evaluation.md>`_
to match the graph type, objective and curve integration rule to a paper.

.. doctest::

   >>> from network_dismantling.evaluators import available_metrics, metric_evidence
   >>> available_metrics(scope="nd", directed=True)
   ('gscc', 'gwcc')
   >>> metric_evidence("slcc").locator
   'Grassia et al., Fig. 8'
   >>> metric_evidence("spectral_radius").scope
   'related'

Sample costs and compare trials
-------------------------------

Use :mod:`network_dismantling.evaluators` to replay an existing order. Costs
are fixed attributes on the original graph.

.. doctest::

   >>> from network_dismantling.evaluators import evaluate_metrics, removal_curve
   >>> path = nx.path_graph(4)
   >>> nx.set_node_attributes(path, {0: 2, 1: 6, 2: 1, 3: 1}, "cost")
   >>> evaluate_metrics(path, ["pair_connectivity"])
   {'pair_connectivity': 1.0}
   >>> trace = removal_curve(path, [1, 2], metrics=["components"], sample_every=2, cost_attr="cost")
   >>> trace.steps, trace.metrics["components"], trace.target_cost(0.5)
   ((0, 2), (1, 2), 6.0)
   >>> trace.critical_fraction(0.5, strict=True)
   0.5

Use :mod:`network_dismantling.experiments` to run a fresh model per budget
and seed. Each factory controls how the seed is used.

.. doctest::

   >>> from network_dismantling.experiments import compare
   >>> from network_dismantling.node_selectors import AcquaintanceImmunization
   >>> def factory(seed):
   ...     return NetworkDismantler(AcquaintanceImmunization(seed=seed))
   >>> report = compare({"path": path}, {"sample": factory}, budgets=[1, 2], seeds=[0, 1])
   >>> len(report.records())
   4

Choose a method
---------------

* Browse the `algorithm catalog <https://github.com/c0mm4nd/network-dismantling#algorithm-catalog>`_
  for node, edge, spatial and directed selectors.
* For offline inference, the package includes a pretrained MIND policy
  and six locally trained SHEAR checkpoints. The
  `method guide <https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/methods.md>`_
  explains when you need external weights.
* To run the `15 tutorials <https://github.com/c0mm4nd/network-dismantling/blob/dev/examples/README.md>`_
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
