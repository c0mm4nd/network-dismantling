# Network Dismantling Framework

[![Python Version](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive Python framework for network dismantling tasks, providing multiple network dismantling strategies, evaluation methods, and extensible architecture design.

NOTICE: All implementations are based on the paper's description and publicly available code, and there may be minor differences. If you have any corrections, optimizations, or improvements, please feel free to submit a PR.

## Features

- **Modular Design**: Flexible combination of selectors, operators, and evaluators
- **Multiple Algorithms**: Support for various dismantling strategies from basic centrality to advanced algorithms
- **Comprehensive Evaluation**: Built-in metrics and strategies for performance assessment
- **Extensible Architecture**: Easy to add custom algorithms and evaluation methods
- **Performance Optimized**: Suitable for networks of different scales
- **PyTorch Integration**: Support for neural network-based dismantling strategies

## Installation

### From PyPI (Recommended)

```bash
pip install network-dismantling
```

### From Source

```bash
git clone https://github.com/your-username/network-dismantling.git
cd network-dismantling
pip install -e .
```

### Development Installation

```bash
git clone https://github.com/your-username/network-dismantling.git
cd network-dismantling
pip install -e .[dev]
```

## Quick Start

### Basic Usage

```python
import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.node_selectors import GND
from network_dismantling.operators import NodeRemovalOperator
from network_dismantling.evaluators import DismantlingEvaluator, LCCSizeMetric

# Create a test network
G = nx.karate_club_graph()

# Create dismantler with GND selector and node removal operator
dismantler = NetworkDismantler(
    selector=GND(),
    operator=NodeRemovalOperator()
)

# Execute dismantling (remove 5 nodes)
dismantled_graph, removed_nodes = dismantler.dismantle(G, num_elements=5)

# Evaluate the result
evaluator = DismantlingEvaluator([LCCSizeMetric()])
results = evaluator.evaluate(G, dismantled_graph)
print(f"LCC size reduction: {results['LCCSizeMetric']:.2f}%")
```

### Strategy Comparison

```python
from network_dismantling.node_selectors import GND, CoreHD, Degree
from network_dismantling.evaluators import (
    DismantlingEvaluator, LCCSizeMetric, GlobalEfficiencyMetric,
    RelativeChangeStrategy
)

# Create multiple dismantling strategies
dismantlers = [
    NetworkDismantler(GND(), NodeRemovalOperator()),
    NetworkDismantler(CoreHD(), NodeRemovalOperator()),
    NetworkDismantler(Degree(), NodeRemovalOperator()),
]

# Set up evaluation
metrics = [LCCSizeMetric(), GlobalEfficiencyMetric()]
evaluator = DismantlingEvaluator(metrics, RelativeChangeStrategy())

# Compare strategies
results = DismantlingEvaluator.compare_strategies(
    G, dismantlers, num_nodes_to_remove=5, evaluator=evaluator
)

# Print results
for strategy, metrics in results.items():
    print(f"\n{strategy}:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.2f}%")
```

## Available Algorithms

### Node Selectors

- **Basic Selectors**: `BruteForce` (optimal for small networks)
- **Centrality-based**: `Degree`, `Betweenness`
- **Advanced Algorithms**: `GND`, `GDM`, `CoreHD`, `CoreGDM`
- **Influence-based**: `CollectiveInfluence`, `ExplosiveImmunization`
- **Deep Learning**: `FINDER` (Deep Q-Network based reinforcement learning)
- **Min-Sum Algorithm**: `MinSum` (Three-stage algorithm based on Braunstein et al. 2016)

### Operators

- **Node Removal**: Remove selected nodes and their connections
- **Edge Removal**: Remove selected edges while preserving nodes

### Evaluation Metrics

- **Connectivity**: `LCCSizeMetric`, `NumComponentsMetric`
- **Efficiency**: `GlobalEfficiencyMetric`, `AvgPathLengthMetric`
- **Structure**: `AvgClusteringMetric`

## Architecture

The framework follows a modular design with four main layers:

1. **Core Framework**: Base classes and interfaces
2. **Selectors**: Algorithms for choosing elements to remove
3. **Operators**: Methods for executing removal operations  
4. **Evaluators**: Tools for measuring dismantling effectiveness
5. **Utils**: Auxiliary tools and optimizations

For detailed architecture information, see [ARCHITECTURE.md](ARCHITECTURE.md).

## Performance Guidelines

| Network Size | Recommended Selectors | Notes |
|--------------|----------------------|-------|
| < 100 nodes | `BruteForce` | Optimal solutions |
| 100-10k nodes | `GND`, `CoreHD`, `MinSum` | Good balance of quality/speed |
| > 10k nodes | `Degree`, `CollectiveInfluence` | Fast execution |
| High quality needed | `GDM`, `CoreGDM`, `MinSum` | Slower but better results |
| Deep learning applications | `FINDER` | Requires PyTorch and training |

## Examples

See the `examples/` directory for comprehensive usage examples:

- `examples/nn.py`: Basic usage and strategy comparison
- `examples/heuristic.py`: Advanced algorithm demonstrations
- `examples/finder_demo.py`: FINDER algorithm comprehensive demonstration
- `examples/min_sum_demo.py`: MinSum algorithm usage and examples
- `examples/finder_vs_minsum_comparison.py`: Head-to-head comparison of FINDER and MinSum
- `examples/langchain_llm.ipynb`: Integration with machine learning

For detailed algorithm documentation, see:
- `docs/FINDER_MINSUM_GUIDE.md`: Comprehensive guide to FINDER and MinSum algorithms

## API Reference

### Core Classes

```python
# Main dismantling interface
NetworkDismantler(selector, operator)

# Strategy comparison
DismantlingEvaluator.compare_strategies(graph, dismantlers, num_elements, evaluator)
```

### Extension Points

```python
# Custom selector
class MySelector(ElementSelector):
    def select(self, G, num_elements):
        # Your algorithm here
        return selected_elements

# Custom metric  
class MyMetric(EvaluationMetric):
    def compute(self, G):
        # Your metric calculation
        return metric_value
```

## Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

### Development Setup

```bash
git clone https://github.com/your-username/network-dismantling.git
cd network-dismantling
pip install -e .[dev]
```

### Running Tests

```bash
pytest tests/
```

### Code Style

We use Black for code formatting:

```bash
black network_dismantling/
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{network_dismantling_framework,
  title={Network Dismantling Framework},
  author={Command},
  year={2025},
  url={https://github.com/your-username/network-dismantling}
}
```

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for version history and updates.

## Support

- **Documentation**: [Full documentation](https://network-dismantling.readthedocs.io/)
- **Issues**: [GitHub Issues](https://github.com/your-username/network-dismantling/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-username/network-dismantling/discussions)
