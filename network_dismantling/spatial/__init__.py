"""Select regions in graphs with two-dimensional node coordinates.

Store coordinates as ``graph.nodes[node]["pos"] = (x, y)``. Use
``SpatialUtils.normalize_coordinates`` to scale each axis to the unit
interval. Set radii in the same units as the resulting coordinates.

* ``DisintegrationCircleModel`` uses tabu search to place circles.
* ``RegionCentralityRSD`` scores regions by degree sum. Its
  ``select_circles`` method returns the vertices covered by the chosen circles.
* ``RegionCentralityRSE`` scores intersecting edges. Use ``select_edges``
  to obtain the cuts.
* ``GA_SNDHC`` uses a genetic algorithm under a cost constraint.

.. code-block:: python

    import networkx as nx
    from network_dismantling.spatial import SpatialUtils

    graph = nx.random_geometric_graph(50, 0.2, seed=42)
    normalized = SpatialUtils.normalize_coordinates(graph)
    nodes = SpatialUtils.get_nodes_in_circle(normalized, (0.5, 0.5), 0.2)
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
