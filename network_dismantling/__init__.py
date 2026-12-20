"""Network Dismantling Framework.

A comprehensive Python framework for network dismantling tasks, providing multiple 
network dismantling strategies, evaluation methods, and extensible architecture design.

Core Architecture
-----------------

This framework adopts a modular design with the following core components:

1. **Selectors**: Select nodes or edges to remove from networks
   - Centrality-based selectors (degree centrality, betweenness centrality, etc.)
   - Influence-based selectors (collective influence, explosive immunization, etc.)  
   - Advanced algorithm selectors (GDM, GND, CoreHD, etc.)
   - Deep learning selectors (FINDER - reinforcement learning approach)
   - Min-sum selectors (MinSum - three-stage message passing algorithm)

2. **Operators**: Execute specific dismantling operations
   - Node removal operators
   - Edge removal operators
   - Extensible custom operators

3. **Evaluators**: Evaluate dismantling effectiveness
   - Multiple network metrics (LCC size, number of components, global efficiency, etc.)
   - Flexible evaluation strategies (relative change, absolute values, etc.)
   - Strategy comparison and performance analysis

4. **Utils**: Provide auxiliary functions
   - Early stopping mechanisms
   - Data processing tools
   - Performance optimization tools

Design Patterns
---------------

The framework employs the following design patterns:

- **Strategy Pattern**: Different selectors and operators can be freely combined
- **Template Method Pattern**: Abstract base classes define common interfaces
- **Composite Pattern**: Complex dismantling strategies can be composed from simple components
- **Observer Pattern**: Evaluators can monitor dismantling processes and collect data

Usage Example
-------------

```python
import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.node_selectors import GND, CoreHD
from network_dismantling.operators import NodeRemovalOperator
from network_dismantling.evaluators import DismantlingEvaluator, LCCSizeMetric, RelativeChangeStrategy

# Create test network
G = nx.karate_club_graph()

# Create dismantler
dismantler = NetworkDismantler(
    selector=GND(),  # Use GND algorithm to select nodes
    operator=NodeRemovalOperator()  # Use node removal operation
)

# Execute dismantling
dismantled_graph, removed_nodes = dismantler.dismantle(G, num_elements=5)

# Evaluate dismantling effectiveness
evaluator = DismantlingEvaluator([LCCSizeMetric()], strategy=RelativeChangeStrategy())
results = evaluator.evaluate(G, dismantled_graph)
```

Extensibility
-------------

The framework is designed to be highly extensible:

1. **Custom Selectors**: Inherit from `ElementSelector` to implement new selection algorithms
2. **Custom Operators**: Inherit from `DismantlingOperator` to implement new dismantling operations
3. **Custom Evaluation Metrics**: Inherit from `EvaluationMetric` to implement new evaluation methods
4. **Custom Evaluation Strategies**: Inherit from `EvaluationStrategy` to implement new evaluation logic

Supported Algorithms
--------------------

- **Basic Algorithms**: Random selection, degree centrality, betweenness centrality
- **Advanced Algorithms**: GND, GDM, CoreHD, CoreGDM  
- **Influence Algorithms**: Collective influence, explosive immunization
- **Deep Learning**: FINDER (Deep Q-Network based reinforcement learning)
- **Message Passing**: MinSum (Three-stage algorithm with min-sum belief propagation)
- **Machine Learning**: Support for PyTorch-integrated neural network methods

Application Scenarios
---------------------

- Network robustness analysis
- Critical node identification
- Network security assessment
- Social network analysis
- Infrastructure network optimization
- Biological network research

"""

from .dismantler import DismantlingStrategy, NetworkDismantler
from .operators.operator import DismantlingOperator
from .selector import ElementSelector

# Import key evaluator components for convenience
from .evaluators.evaluator import EvaluationMetric, EvaluationStrategy

__version__ = "0.0.1"
__author__ = "Command"
__email__ = "me@c0mm4nd.com"

__all__ = [
    "DismantlingStrategy",
    "NetworkDismantler", 
    "DismantlingOperator",
    "ElementSelector",
    "EvaluationMetric",
    "EvaluationStrategy",
]
