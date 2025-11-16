"""
Spatial Network Analysis Module

This module provides tools and algorithms for analyzing and dismantling
spatial networks (networks embedded in geographic/physical space).

Spatial networks are characterized by:
- Nodes with geographic coordinates (x, y) or (lat, lon)
- Physical distance relationships
- Spatial clustering and regions
- Geographic constraints

Key Components:
-----------------

**Spatial Utilities:**
- `SpatialUtils`: Tools for coordinate handling, distance computation, grid partitioning
- `Circle`: Disintegration circle representation
- `Region`: Spatial region representation

**Spatial Node Selectors:**
- `DisintegrationCircleModel`: Tabu Search-based circle placement (Deng 2019)
- `RegionCentralityRSD`: Region-based disintegration with degree sum (Wang 2021)
- `RegionCentralityRSE`: Region-based disintegration with edge sum (Wang 2021)
- `GA_SNDHC`: Genetic algorithm for spatial network disintegration (Shen 2026)
- `KRIG`: Graph neural network for key region identification (Tan 2025)

Usage Example:
--------------

```python
import networkx as nx
from network_dismantling.spatial import SpatialUtils, DisintegrationCircleModel
from network_dismantling import NetworkDismantler
from network_dismantling.operators import NodeRemovalOperator

# Create spatial network with coordinates
G = nx.Graph()
G.add_node(0, pos=(0.1, 0.2))
G.add_node(1, pos=(0.3, 0.4))
G.add_node(2, pos=(0.5, 0.6))
G.add_edges_from([(0, 1), (1, 2)])

# Normalize coordinates
G_normalized = SpatialUtils.normalize_coordinates(G)

# Use spatial dismantling algorithm
selector = DisintegrationCircleModel(num_circles=3, radius=0.1)
dismantler = NetworkDismantler(selector, NodeRemovalOperator())

result_graph, removed_nodes = dismantler.dismantle(G_normalized, num_elements=5)
```

Coordinate Systems:
-------------------

Spatial algorithms expect node coordinates stored in the 'pos' attribute:
- `G.nodes[node]['pos'] = (x, y)` for 2D coordinates
- Coordinates should typically be normalized to [0, 1] × [0, 1]
- Use `SpatialUtils.normalize_coordinates(G)` for automatic normalization

Reference Papers:
-----------------

1. Deng et al. (2019) - Disintegration circle model with Tabu Search
2. Wang et al. (2021) - Region centrality-based disintegration
3. Shen et al. (2024) - Heterogeneous cost strategies
4. Shen et al. (2026) - Genetic algorithm approach
5. Tan et al. (2025) - Graph neural networks for regions
"""

from .utils import SpatialUtils, Circle, Region
from .circle_model import DisintegrationCircleModel
from .region_centrality import RegionCentralityRSD, RegionCentralityRSE
from .ga_sndhc import GA_SNDHC

__all__ = [
    "SpatialUtils",
    "Circle",
    "Region",
    "DisintegrationCircleModel",
    "RegionCentralityRSD",
    "RegionCentralityRSE",
    "GA_SNDHC",
]
