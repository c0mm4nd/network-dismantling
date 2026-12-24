"""Choose nodes to remove from a graph.

Call ``select(graph, budget)`` to get node identifiers. For a residual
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

from .node_selector import NodeSelector
from .acquaintance import AcquaintanceImmunization
from .adaptive import AdaptiveDegree, AdaptiveBetweenness
from .apta import APTA
from .netshield import NetShield
from .lgdna import LGDNA
from .mind import MIND
from .basic import BruteForce
from .centrality import Betweenness, Degree
from .gdm import GDM, CoreGDM
from .gnd import GND, CoreHD
from .influence import CollectiveInfluence, ExplosiveImmunization
from .finder import FINDER
from .min_sum import MinSum
from .dcrs import DCRSSelector
from .gasc import GASC_BA, GASC_CM
from .entanglement import EntanglementCentrality, MultiscaleEntanglementCentrality
from .mhrl import MHRL, AMH
from .collapsed_core import CollapsedCore
from .cidr import CIDR
from .weak_neighbor import WeakNeighbor
from .multiplex_hda import MultiplexHDA
from .collapsed_truss import CollapsedTruss
from .nirm import NIRM
from .domirank import DomiRank
from .fitness_centrality import FitnessCentrality
from .community_bridge import CommunityBridge
from .distance_critical import DistanceCriticalNodes
from .spr import SPR

DCRS = DCRSSelector

__all__ = [
    "SPR",
    "DistanceCriticalNodes",
    "CommunityBridge",
    "FitnessCentrality",
    "DomiRank",
    "NIRM",
    "CollapsedTruss",
    "MultiplexHDA",
    "WeakNeighbor",
    "CIDR",
    "CollapsedCore",
    "NodeSelector",
    "AcquaintanceImmunization",
    "AdaptiveDegree",
    "AdaptiveBetweenness",
    "APTA",
    "NetShield",
    "LGDNA",
    "MIND",
    "BruteForce",
    "Betweenness",
    "Degree",
    "GDM",
    "CoreGDM",
    "GND",
    "CoreHD",
    "CollectiveInfluence",
    "ExplosiveImmunization",
    "FINDER",
    "MinSum",
    "DCRS",
    "GASC_BA",
    "GASC_CM",
    "EntanglementCentrality",
    "MultiscaleEntanglementCentrality",
    "MHRL",
    "AMH",
]
