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
   - `GDM`: Greedy algorithm based on collective influence (`gdm.py`)
   - `CoreGDM`: Improved GDM algorithm combined with k-core decomposition
   - `GND`: Greedy algorithm based on network density (`gnd.py`) 
   - `CoreHD`: High-degree prioritized algorithm combined with k-core decomposition

4. **Influence Selectors** (`influence.py`)
   - `CollectiveInfluence`: Collective influence algorithm
   - `ExplosiveImmunization`: Explosive immunization algorithm

Usage Recommendations
---------------------

- **Small networks** (< 100 nodes): Use `BruteForce` for optimal solutions
- **Medium networks** (100-10000 nodes): Recommend `GND` or `CoreHD`
- **Large networks** (> 10000 nodes): Recommend `Degree` or `CollectiveInfluence`
- **High-quality solutions needed**: Recommend `GDM` or `CoreGDM` (longer computation time)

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
8. `BruteForce` - O(C(n,k))

Example Code
------------

```python
from network_dismantling.node_selectors import GND, CoreHD, Degree
import networkx as nx

# Create test network
G = nx.karate_club_graph()

# Different selector usage
selectors = {
    'GND': GND(),
    'CoreHD': CoreHD(), 
    'Degree': Degree()
}

for name, selector in selectors.items():
    selected_nodes = selector.select(G, num_elements=5)
    print(f"{name} selected nodes: {selected_nodes}")
```
"""

from .basic import BruteForce
from .centrality import Betweenness, Degree
from .gdm import GDM, CoreGDM
from .gnd import GND, CoreHD
from .influence import CollectiveInfluence, ExplosiveImmunization

__all__ = [
    "BruteForce",
    "Betweenness",
    "Degree",
    "GDM",
    "CoreGDM",
    "GND",
    "CoreHD",
    "CollectiveInfluence",
    "ExplosiveImmunization",
]
