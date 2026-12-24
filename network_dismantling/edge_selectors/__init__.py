"""Choose edges to cut while retaining the vertices.

Call ``select(graph, budget=k)`` for a sequence of endpoint pairs. Use
``EdgeRemovalOperator`` to apply the cuts to a copy of the input graph.

* ``GirvanNewman`` recomputes edge betweenness after each cut.
  ``CEP`` starts with edges between communities.
* ``BPDH`` targets a k-core. ``GreedyCoreCut`` and ``ShapleyCoreCut``
  rank edges by the resulting loss of core vertices.
* ``PathAttackLP`` and ``PathAttackGreedy`` protect a given
  path and cut competing routes. A short budget can leave competing paths.
* ``SHEAR.from_pretrained(seed=0)`` loads a bundled model. Seeds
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

from .bpdh import BPDH, BPDHAccurate, HigherOrderMetrics
from .cep import CEP
from .edge_selector import EdgeSelector
from .eigen_score import EigenScoreCut
from .girvan_newman import GirvanNewman
from .greedy_core_cut import GreedyCoreCut
from .laplacian_edge import LaplacianEdgeDismantling
from .naive import NaiveEdgeCut
from .pathattack import PathAttackGreedy, PathAttackLP
from .shapley_core_cut import ShapleyCoreCut
from .shear import SHEAR
from .tile_damage import TileDamage

# v0.1.0 aliases stay importable without duplicating catalog entries.
BPDH_Accurate = BPDHAccurate
EigenScoreCutSelector = EigenScoreCut
NaiveEdgeCutSelector = NaiveEdgeCut
PathAttackLPSelector = PathAttackLP
PathAttackGreedySelector = PathAttackGreedy
SHEARSelector = SHEAR

__all__ = [
    "ShapleyCoreCut",
    "GreedyCoreCut",
    "TileDamage",
    "LaplacianEdgeDismantling",
    "EdgeSelector",
    "GirvanNewman",
    "SHEAR",
    "PathAttackLP",
    "PathAttackGreedy",
    "NaiveEdgeCut",
    "EigenScoreCut",
    "BPDH",
    "BPDHAccurate",
    "HigherOrderMetrics",
    "CEP",
]
