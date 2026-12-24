"""Choose edges to cut while retaining the vertices.

Call ``select(graph, budget)`` for a sequence of endpoint pairs. Use
``EdgeRemovalOperator`` to apply the cuts to a copy of the input graph.

* ``GirvanNewman`` recomputes edge betweenness after each cut.
  ``CEP`` starts with edges between communities.
* ``BPDH`` targets a k-core. ``GreedyCoreCut`` and ``ShapleyCoreCut``
  rank edges by the resulting loss of core vertices.
* ``PathAttackLP`` and ``PathAttackGreedy`` protect a given
  path and cut competing routes. A short budget can leave competing paths.
* ``SHEARSelector.from_pretrained(seed=0)`` loads a bundled model. Seeds
  0, 1 and 2 each have a validation-selected and a final checkpoint.

.. code-block:: python

    import networkx as nx
    from network_dismantling import NetworkDismantler
    from network_dismantling.edge_selectors import GirvanNewman
    from network_dismantling.operators import EdgeRemovalOperator

    graph = nx.barbell_graph(5, 0)
    model = NetworkDismantler(GirvanNewman(), EdgeRemovalOperator())
    residual, cuts = model.dismantle(graph, budget=1)
    assert nx.number_connected_components(residual) == 2
"""

from .edge_selector import EdgeSelector
from .girvan_newman import GirvanNewman
from .shear import SHEARSelector
from .pathattack import PathAttackLP, PathAttackGreedy
from .eigen_score import EigenScoreCut
from .naive import NaiveEdgeCut
from .bpdh import BPDH, BPDHAccurate, HigherOrderMetrics
from .cep import CEP
from .laplacian_edge import LaplacianEdgeDismantling
from .tile_damage import TileDamage
from .greedy_core_cut import GreedyCoreCut
from .shapley_core_cut import ShapleyCoreCut

from .bpdh import BPDH_Accurate as BPDH_Accurate

from .eigen_score import EigenScoreCutSelector as EigenScoreCutSelector

from .naive import NaiveEdgeCutSelector as NaiveEdgeCutSelector

from .pathattack import PathAttackLPSelector as PathAttackLPSelector

from .pathattack import PathAttackGreedySelector as PathAttackGreedySelector

__all__ = [
    "ShapleyCoreCut",
    "GreedyCoreCut",
    "TileDamage",
    "LaplacianEdgeDismantling",
    "EdgeSelector",
    "GirvanNewman",
    "SHEARSelector",
    "PathAttackLP",
    "PathAttackGreedy",
    "NaiveEdgeCut",
    "EigenScoreCut",
    "BPDH",
    "BPDHAccurate",
    "HigherOrderMetrics",
    "CEP",
]
