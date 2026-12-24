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

from .acquaintance import AcquaintanceImmunization
from .adaptive import AdaptiveBetweenness, AdaptiveDegree
from .apta import APTA
from .basic import BruteForce
from .centrality import Betweenness, Degree
from .cidr import CIDR
from .collapsed_core import CollapsedCore
from .collapsed_truss import CollapsedTruss
from .community_bridge import CommunityBridge
from .dcrs import DCRSSelector as DCRS
from .distance_critical import DistanceCriticalNodes
from .domirank import DomiRank
from .entanglement import EntanglementCentrality, MultiscaleEntanglementCentrality
from .finder import FINDER
from .fitness_centrality import FitnessCentrality
from .gasc import GASC_BA, GASC_CM
from .gdm import GDM, CoreGDM
from .gnd import GND, CoreHD
from .influence import CollectiveInfluence, ExplosiveImmunization
from .lgd_na import LGD_NA
from .mhrl import AMH, MHRL
from .min_sum import MinSum
from .mind import MIND
from .multiplex_hda import MultiplexHDA
from .netshield import NetShield
from .nirm import NIRM
from .node_selector import NodeSelector
from .spr import SPR
from .weak_neighbor import WeakNeighbor

# v0.1.0 aliases stay importable without duplicating catalog entries.
DCRSSelector = DCRS
LGDNA = LGD_NA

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
    "LGD_NA",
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
