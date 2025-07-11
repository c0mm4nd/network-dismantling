"""Evaluators Module.

This module provides a comprehensive network dismantling effectiveness evaluation 
framework, including multiple network metrics and evaluation strategies. Used for 
quantitative analysis of the impact of different dismantling strategies on network 
structure and functionality.

Core Components
---------------

1. **Evaluation Metrics**
   - Each metric inherits from the `EvaluationMetric` base class
   - Provides `compute(G)` method to calculate specific network property values
   - Supports chained combination using multiple metrics

2. **Evaluation Strategies**
   - Define how to compare metric differences between original and dismantled networks
   - `RelativeChangeStrategy`: Calculate relative change percentages
   - `AbsoluteValueStrategy`: Calculate absolute numerical differences

3. **Dismantling Evaluator**
   - Unified evaluation interface and strategy comparison functionality
   - Supports batch strategy comparison and performance analysis

Available Metrics
-----------------

**Structural Connectivity Metrics:**
- `LCCSizeMetric`: Largest connected component size - measures main structure integrity
- `NumComponentsMetric`: Number of connected components - measures network fragmentation

**Path and Efficiency Metrics:**
- `AvgPathLengthMetric`: Average path length - measures information transmission efficiency
- `GlobalEfficiencyMetric`: Global efficiency - measures overall network communication capability

**Clustering Metrics:**
- `AvgClusteringMetric`: Average clustering coefficient - measures local connection density

Evaluation Strategies Detail
---------------------------

**Relative Change Strategy (RelativeChangeStrategy)**
- Formula: (original_value - dismantled_value) / original_value * 100%
- Suitable for comparing dismantling effects across different network scales
- Results in percentages, convenient for cross-network comparison

**Absolute Value Strategy (AbsoluteValueStrategy)**  
- Formula: |original_value - dismantled_value|
- Suitable for scenarios focusing on absolute numerical changes
- Maintains original metric units

Usage Patterns
--------------

**Single Metric Evaluation:**
```python
from network_dismantling.evaluators import LCCSizeMetric, RelativeChangeStrategy

metric = LCCSizeMetric()
strategy = RelativeChangeStrategy()

# Calculate relative change in LCC size
original_lcc = metric.compute(original_graph)
dismantled_lcc = metric.compute(dismantled_graph)
change = strategy.evaluate(original_graph, dismantled_graph, [metric])
```

**Multi-Metric Comprehensive Evaluation:**
```python
from network_dismantling.evaluators import (
    DismantlingEvaluator, LCCSizeMetric, GlobalEfficiencyMetric, 
    AvgPathLengthMetric, RelativeChangeStrategy
)

# Define evaluation metric combination
metrics = [
    LCCSizeMetric(),           # Connectivity
    GlobalEfficiencyMetric(),  # Efficiency  
    AvgPathLengthMetric()      # Path length
]

# Create evaluator
evaluator = DismantlingEvaluator(metrics, RelativeChangeStrategy())

# Execute evaluation
results = evaluator.evaluate(original_graph, dismantled_graph)
for metric_name, value in results.items():
    print(f"{metric_name}: {value:.2f}%")
```

**Strategy Comparison:**
```python
# Compare effects of multiple dismantling strategies
comparison_results = DismantlingEvaluator.compare_strategies(
    G, dismantlers, num_nodes_to_remove, evaluator
)

# Analyze results
for strategy_name, metrics in comparison_results.items():
    print(f"\n{strategy_name}:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
```

Performance Considerations
-------------------------

Computational complexity of each metric:
- `LCCSizeMetric`: O(n + m) - Connected component detection
- `NumComponentsMetric`: O(n + m) - Connected component counting  
- `AvgPathLengthMetric`: O(n³) - Shortest path calculation
- `GlobalEfficiencyMetric`: O(n³) - Global efficiency calculation
- `AvgClusteringMetric`: O(n·d²) - Clustering coefficient calculation

Recommendations:
- For large-scale networks, prioritize metrics with lower complexity
- Use sampling methods to approximate high-complexity metrics
- Reasonably select evaluation metric combinations to balance accuracy and efficiency
"""

from .avg_clustering import AvgClusteringMetric
from .avg_path_length import AvgPathLengthMetric
from .global_effiency import GlobalEfficiencyMetric
from .evaluator import (
    EvaluationMetric,
    EvaluationStrategy,
    RelativeChangeStrategy,
    AbsoluteValueStrategy,
    DismantlingEvaluator,
)
from .lcc_size import LCCSizeMetric
from .num_components import NumComponentsMetric

__all__ = [
    "AvgClusteringMetric",
    "AvgPathLengthMetric",
    "GlobalEfficiencyMetric",
    "EvaluationMetric",
    "EvaluationStrategy",
    "RelativeChangeStrategy",
    "AbsoluteValueStrategy", 
    "DismantlingEvaluator",
    "LCCSizeMetric",
    "NumComponentsMetric",
]
