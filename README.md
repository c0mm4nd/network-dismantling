# Network Dismantling Framework

[![Python Version](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive Python framework for network dismantling with state-of-the-art algorithms from basic centrality to deep learning methods.

> **Note**: All implementations are based on published papers and publicly available code. Contributions and corrections are welcome via PR.

## Features

- **24+ Algorithms**: From basic centrality to state-of-the-art deep learning (GASC, CEP, DNE, etc.)
- **Spatial Network Support**: Geographic/coordinate-based algorithms (GA-SNDHC, Circle Model, Region Centrality)
- **Modular Design**: Mix and match selectors, operators, and evaluators
- **Production Ready**: Optimized for networks from 10s to 100k+ nodes
- **PyTorch Integration**: Neural network-based strategies (GAT, GNN, DQN)

## Installation

```bash
pip install network-dismantling
```

Or from source:
```bash
git clone https://github.com/c0mm4nd/network-dismantling.git
cd network-dismantling
pip install -e .
```

## Quick Start

```python
import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.node_selectors import GASC_BA, GND, Degree
from network_dismantling.operators import NodeRemovalOperator

# Create network
G = nx.karate_club_graph()

# Option 1: State-of-the-art deep learning (best quality)
dismantler = NetworkDismantler(
    selector=GASC_BA(),              # or GASC_CM(G) for better accuracy
    operator=NodeRemovalOperator()
)

# Option 2: Fast spectral method (good quality)
dismantler = NetworkDismantler(
    selector=GND(use_reinsertion=True),
    operator=NodeRemovalOperator()
)

# Option 3: Fastest baseline
dismantler = NetworkDismantler(
    selector=Degree(),
    operator=NodeRemovalOperator()
)

# Execute dismantling
G_dismantled, removed_nodes = dismantler.dismantle(G, num_elements=5)
print(f"Removed nodes: {removed_nodes}")
```

## Algorithm Catalog

### Node Selection Algorithms

#### State-of-the-Art (2023-2025)
- **GASC-BA / GASC-CM** (2025): Graph Attention with shortcut connections - **Best quality**
- **GDM** (2021): First ML approach using Graph Attention Networks
- **EntanglementCentrality** (2023): Physics-based functional dismantling
- **BPDH** (2024): Higher-order structure dismantling (edge-based)
- **MHRL / AMH** (2025): Reinforcement learning-enhanced meta-heuristic - **Novel approach**

#### Classical & Spectral
- **GND / GNDR** (2019): Spectral bisection with cost support
- **CoreHD** (2016): Fast 2-core based heuristic
- **MinSum** (2016): Three-stage belief propagation
- **CollectiveInfluence**: Non-local influence measure
- **Degree / Betweenness**: Fast centrality baselines

#### Deep Learning
- **FINDER**: DQN-based reinforcement learning
- **GASC_BA**: Fast, pre-trained on BA networks
- **GASC_CM**: Network-tailored, best accuracy

### Spatial Network Algorithms

For networks with geographic coordinates (`pos` attribute):

- **GA-SNDHC** (2026): Genetic algorithm with cost constraints
- **RegionCentralityRSD/RSE** (2021): Adaptive region selection
- **DisintegrationCircleModel** (2019): Tabu search optimization

### Edge Selection

- **CEP** (2026): Community-based edge percolation - **State-of-the-art edge dismantling**
- **BPDH / BPDH_Accurate** (2024): k-core and higher-order structure elimination
- **SHEAR**: Deep learning edge selector
- **PathAttack**: Optimal path-based cutting

### Directed Network Algorithms

For directed networks (use `nx.DiGraph`):

- **DNE / DNE_MF** (2025): Directed node entanglement with random walk dynamics - **First directed network algorithm**

## Examples

The `examples/` directory contains 11 comprehensive tutorials:

```bash
python examples/01_basic_node_selection.py      # Degree, Betweenness, CoreHD
python examples/02_advanced_gnd.py              # GND with custom costs
python examples/03_entanglement_centrality.py   # Physics-based methods
python examples/04_edge_selection_bpdh.py       # Higher-order structures
python examples/05_spatial_networks.py          # Geographic networks
python examples/06_machine_learning_methods.py  # GDM, GASC
python examples/07_advanced_heuristics.py       # CI, EI, MinSum
python examples/08_edge_selection_methods.py    # Edge removal strategies
python examples/09_edge_selection_cep.py        # CEP community-based edge percolation
python examples/10_directed_networks_dne.py     # DNE for directed networks
python examples/11_meta_heuristic_mhrl.py       # MHRL reinforcement learning
```

See [`examples/README.md`](examples/README.md) for detailed algorithm selection guide.

## Performance Guide

| Network Size | Best Choice | Alternative | Speed |
|--------------|-------------|-------------|-------|
| < 100 nodes | GASC-CM | GND + reinsertion | Seconds |
| 100-1K nodes | GASC-BA, GDM | CoreHD | Fast |
| 1K-10K nodes | GND, CoreHD | CollectiveInfluence | Fast |
| > 10K nodes | Degree, CoreHD | CollectiveInfluence | Very fast |

**Special Cases**:
- **Cost constraints**: GND with custom `node_costs`, GA-SNDHC (spatial)
- **Information flow disruption**: EntanglementCentrality
- **Higher-order structures (cliques)**: BPDH, BPDH_Accurate
- **Spatial networks**: GA-SNDHC, RegionCentralityRSD

## Spatial Networks Example

```python
from network_dismantling.spatial import GA_SNDHC

# Network with coordinates (e.g., nx.random_geometric_graph)
G = nx.random_geometric_graph(200, 0.125)

# Genetic algorithm with cost constraints
selector = GA_SNDHC(
    num_circles=10,
    radius=0.02,
    cost_parameter_p=1.0,      # c_i = degree^p
    cost_constraint_alpha=0.5   # Budget: 50% of total cost
)

nodes_to_remove = selector.select(G, num_nodes=50)
```

## Custom Algorithms

```python
from network_dismantling.node_selectors import NodeSelector

class MySelector(NodeSelector):
    def select(self, G, num_nodes):
        # Your algorithm here
        scores = {node: custom_score(G, node) for node in G.nodes()}
        return sorted(scores, key=scores.get, reverse=True)[:num_nodes]

# Use it
dismantler = NetworkDismantler(MySelector(), NodeRemovalOperator())
```

## Evaluation

```python
from network_dismantling.evaluators import (
    DismantlingEvaluator, LCCSizeMetric, GlobalEfficiencyMetric
)

# Set up metrics
evaluator = DismantlingEvaluator([
    LCCSizeMetric(),
    GlobalEfficiencyMetric()
])

# Compare strategies
from network_dismantling.node_selectors import GASC_BA, GND, Degree

dismantlers = {
    'GASC-BA': NetworkDismantler(GASC_BA(), NodeRemovalOperator()),
    'GND': NetworkDismantler(GND(), NodeRemovalOperator()),
    'Degree': NetworkDismantler(Degree(), NodeRemovalOperator()),
}

results = DismantlingEvaluator.compare_strategies(
    G, list(dismantlers.values()), num_nodes_to_remove=5, evaluator=evaluator
)

for strategy, metrics in results.items():
    print(f"{strategy}: {metrics}")
```

## Architecture

```
network_dismantling/
├── node_selectors/     # Node selection algorithms
├── edge_selectors/     # Edge selection algorithms
├── spatial/            # Spatial network algorithms
├── operators/          # Removal operations
├── evaluators/         # Metrics and evaluation
└── utils/              # Common utilities
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for details.

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new algorithms
4. Submit a PR

```bash
# Development setup
pip install -e .[dev]
pytest tests/
black network_dismantling/
```

## Citation

```bibtex
@software{network_dismantling_framework,
  title={Network Dismantling Framework},
  author={Command Mao},
  year={2025},
  url={https://github.com/c0mm4nd/network-dismantling}
}
```

## References

Key papers implemented:
- **GASC** (Hong et al. 2025): GAT with shortcut connections
- **EntanglementCentrality** (Ghavasieh et al. 2023): von Neumann entropy
- **GDM** (Grassia et al. 2021): Graph Attention Networks
- **GND** (Ren et al. 2019): Spectral bisection
- **CoreHD** (Zdeborová et al. 2016): 2-core decomposition
- **MinSum** (Braunstein et al. 2016): Belief propagation
- **BPDH** (Peng et al. 2024): Higher-order structure dismantling
- **Spatial algorithms** (Deng, Wu et al. 2019-2026): Geographic networks

Full references in individual algorithm docstrings.

## License

MIT License - see [LICENSE](LICENSE) file.

## Maintainers

[![c0mm4nd](https://img.shields.io/badge/c0mm4nd-blue?style=for-the-badge&logo=github&logoColor=white)](https://github.com/c0mm4nd)

## Support

- **Documentation**: [Full docs](https://network-dismantling.readthedocs.io/)
- **Issues**: [GitHub Issues](https://github.com/c0mm4nd/network-dismantling/issues)
- **Examples**: See `examples/README.md` for comprehensive tutorials
