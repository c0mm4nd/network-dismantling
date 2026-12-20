"""Node Selectors Module.

This module provides various node selection algorithms for intelligently choosing 
nodes to remove during network dismantling processes. Different selectors are based 
on different theories and heuristic methods to identify critical nodes in networks.

Algorithm Categories
-------------------

1. **Basic Selectors** (`basic.py`)
   - `BruteForce`: Brute force search for optimal node combinations (suitable for small networks)

2. **Centrality Selectors** (`centrality.py`)
   - `Degree`: Select high-degree nodes based on degree centrality
   - `Betweenness`: Select bridge nodes based on betweenness centrality

3. **Advanced Algorithm Selectors**
   - `GDM`: Graph neural network dismantling (`gdm.py`)
   - `CoreGDM`: Improved GDM algorithm combined with k-core decomposition
   - `GND`: Generalized network dismantling (`gnd.py`)
   - `CoreHD`: High-degree prioritized algorithm combined with k-core decomposition

4. **Influence Selectors** (`influence.py`)
   - `CollectiveInfluence`: Collective influence algorithm
   - `ExplosiveImmunization`: Explosive immunization algorithm

5. **Reinforcement Learning Selectors** (`finder.py`)
   - `FINDER`: Deep reinforcement learning approach using DQN for network dismantling

6. **Min-Sum Selectors** (`min_sum.py`)
   - `MinSum`: Three-stage min-sum algorithm for network dismantling based on Braunstein et al. (2016)

7. **Adaptive and immunization selectors**
   - `AdaptiveDegree`, `AdaptiveBetweenness`: recompute after each removal
   - `APTA`: split a largest component at a cut vertex
   - `AcquaintanceImmunization`: sample distinct neighbor nominations
   - `NetShield`: approximate spectral radius reduction

Usage Recommendations
---------------------

- **Small networks** (< 100 nodes): Use `BruteForce` for optimal solutions
- **Medium networks** (100-10000 nodes): Recommend `GND` or `CoreHD`
- **Large networks** (> 10000 nodes): Recommend `Degree` or `CollectiveInfluence`
- **High-quality solutions needed**: Recommend `GDM` or `CoreGDM` (longer computation time)
- **Balanced performance and quality**: Recommend `MinSum` (computational complexity depends on parameters)
- **Deep learning approach**: Use `FINDER` with pre-trained models or custom training

Performance Characteristics
---------------------------

Algorithms sorted by computational complexity (low to high):
1. `Degree` - O(n)
2. `Betweenness` - O(n³)
3. `CollectiveInfluence` - O(n²)
4. `GND` - O(n²)
5. `CoreHD` - O(n²)
6. `GDM` - O(n³)
7. `CoreGDM` - O(n³)
8. `MinSum` - O(varies, depends on convergence and parameters)
9. `FINDER` - O(depends on training time and model complexity)
10. `BruteForce` - O(C(n,k))

Example Code
------------

```python
from network_dismantling.node_selectors import GND, CoreHD, Degree, FINDER, MinSum
import networkx as nx

# Create test network
G = nx.karate_club_graph()

# Different selector usage
selectors = {
    'GND': GND(),
    'CoreHD': CoreHD(), 
    'Degree': Degree(),
    'MinSum': MinSum(),  # Note: computationally intensive
    'FINDER': FINDER()   # Note: requires PyTorch, may need training
}

for name, selector in selectors.items():
    if name == 'MinSum':
        # MinSum can determine optimal number automatically
        selected_nodes = selector.select(G, num_nodes=0)  # Let algorithm decide
        print(f"{name} selected nodes (auto): {selected_nodes}")
        # Or specify a fixed number
        selected_nodes = selector.select(G, num_nodes=5)
        print(f"{name} selected nodes (fixed): {selected_nodes}")
    else:
        selected_nodes = selector.select(G, num_nodes=5)
        print(f"{name} selected nodes: {selected_nodes}")
```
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
    "DCRSSelector",
    "GASC_BA",
    "GASC_CM",
    "EntanglementCentrality",
    "MultiscaleEntanglementCentrality",
    "MHRL",
    "AMH",
]
