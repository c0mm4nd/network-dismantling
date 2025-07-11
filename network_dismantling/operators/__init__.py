"""Operators Module.

This module provides concrete implementations of network dismantling operations, 
responsible for executing element removal operations determined by selectors. 
Operators define how to modify network structure to achieve dismantling effects.

Design Principles
----------------

The operators module adopts the command pattern design, separating the "selection" 
and "execution" of dismantling operations:
- Selectors are responsible for deciding "what to remove"
- Operators are responsible for deciding "how to remove"

This design allows:
1. Flexible combination of different selection strategies and operation methods
2. Easy extension of new operation types
3. Maintaining code modularity and testability

Core Components
---------------

**Abstract Base Class:**
- `DismantlingOperator`: Abstract base class for all operators
  - Defines the `operate(G, elements)` interface
  - Receives network and list of elements to operate on
  - Returns modified network

**Concrete Operators:**
- `NodeRemovalOperator`: Node removal operator
  - Completely removes specified nodes from network
  - Also removes all edges associated with those nodes
  - Most commonly used network dismantling operation

- `EdgeRemovalOperator`: Edge removal operator  
  - Removes specified edges from network
  - Preserves all nodes, only disconnects connections
  - Suitable for studying the impact of connection structures

Operation Characteristics
------------------------

**Node Removal:**
- Impact scope: Nodes and all their adjacent edges
- Use cases: 
  - Study impact of key individuals on networks
  - Simulate node failure or attacks
  - Network immunization strategy design
- Effect: May cause network segmentation and sharp decline in connectivity

**Edge Removal:**
- Impact scope: Only specified edge connections
- Use cases:
  - Study importance of connection strength
  - Simulate communication link failures
  - Network topology optimization
- Effect: Gradually weakens network connectivity with relatively mild impact

Usage Examples
--------------

**Basic Usage:**
```python
from network_dismantling.operators import NodeRemovalOperator, EdgeRemovalOperator
import networkx as nx

G = nx.karate_club_graph()

# Node removal operation
node_operator = NodeRemovalOperator()
nodes_to_remove = [0, 1, 2]  # Remove nodes 0, 1, 2
G_after_nodes = node_operator.operate(G.copy(), nodes_to_remove)

# Edge removal operation  
edge_operator = EdgeRemovalOperator()
edges_to_remove = [(0, 1), (1, 2)]  # Remove edges (0,1) and (1,2)
G_after_edges = edge_operator.operate(G.copy(), edges_to_remove)
```

**Combined with Selectors:**
```python
from network_dismantling import NetworkDismantler
from network_dismantling.node_selectors import Degree
from network_dismantling.operators import NodeRemovalOperator

# Create dismantler: use degree centrality selection + node removal operation
dismantler = NetworkDismantler(
    selector=Degree(),
    operator=NodeRemovalOperator()
)

# Execute dismantling
result_graph, removed_elements = dismantler.dismantle(G, num_elements=5)
```

Extension Guide
---------------

Creating custom operators only requires inheriting from `DismantlingOperator` 
and implementing the `operate` method:

```python
from network_dismantling.operators import DismantlingOperator
import networkx as nx

class WeightedEdgeRemovalOperator(DismantlingOperator):
    \"\"\"Operator that removes edges and adjusts weights\"\"\"
    
    def operate(self, G: nx.Graph, edges: List[tuple]) -> nx.Graph:
        G_copy = G.copy()
        
        # Remove specified edges
        G_copy.remove_edges_from(edges)
        
        # Adjust weights of remaining edges
        for u, v in G_copy.edges():
            if G_copy.has_edge(u, v):
                current_weight = G_copy[u][v].get('weight', 1.0)
                G_copy[u][v]['weight'] = current_weight * 1.1
                
        return G_copy
```

Performance Considerations
-------------------------

**Operation Complexity:**
- `NodeRemovalOperator`: O(d) per node, where d is node degree
- `EdgeRemovalOperator`: O(1) per edge

**Memory Usage:**
- Operators create copies of networks to avoid modifying original data
- For large-scale networks, pay attention to memory usage
- Can optimize memory usage through in-place operations (handle with care)

**Concurrency Safety:**
- All operators are stateless and support concurrent use
- Each operation is performed on network copies, ensuring thread safety
"""

from .operator import DismantlingOperator
from .basic import NodeRemovalOperator, EdgeRemovalOperator

__all__ = ["DismantlingOperator", "NodeRemovalOperator", "EdgeRemovalOperator"]
