# Network Dismantling Framework

[![PyPI](https://img.shields.io/pypi/v/network-dismantling.svg)](https://pypi.org/project/network-dismantling/)
[![Python Version](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive Python framework for network dismantling with state-of-the-art algorithms from basic centrality to deep learning methods.

> From the repository root, run `python -m benchmarks.check --literature` to compare with published results. The [validation report](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/validation.md#published-results) lists where a method follows the paper or author code but falls short of the reported performance.

## Features

- **57 selectors** span centrality, network automata, spectral methods and deep learning
- **Spatial Network Support**: Geographic/coordinate-based algorithms (GA-SNDHC, Circle Model, Region Centrality)
- **Modular Design**: Mix and match selectors, operators, and evaluators
- **Offline inference** with the bundled MIND policy and six locally trained SHEAR checkpoints
- **PyTorch Integration**: Neural network-based strategies (GAT, GNN, DQN)

## Installation

The examples below use `network-dismantling` 0.1.0 or later. The package requires Python 3.10 or newer. Release checks run on Python 3.10 and 3.12.

```bash
python -m pip install "network-dismantling>=0.1.0"
python -c "import network_dismantling as nd; print(nd.__version__)"
```

For the optional OpenAI selectors, use `python -m pip install "network-dismantling[llm]>=0.1.0"`. If your package index still lists only 0.0.1, use the source installation below.

To run the tutorials or reproduce the benchmarks, install from a Git checkout. The wheel and source archive contain the library and its bundled weights. The examples, datasets and benchmark scripts live in the repository.

```bash
git clone https://github.com/c0mm4nd/network-dismantling.git
cd network-dismantling
python -m pip install -e .
```

## Quick Start

```python
import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.node_selectors import Degree
from network_dismantling.operators import NodeRemovalOperator
from network_dismantling.evaluators import DismantlingEvaluator, LCCSizeMetric, RelativeChangeStrategy

G = nx.karate_club_graph()
dismantler = NetworkDismantler(Degree(), NodeRemovalOperator())
dismantled_graph, removed_nodes = dismantler.dismantle(G, num_elements=5)
print(f"Removed nodes: {removed_nodes}")

# Evaluate the result
evaluator = DismantlingEvaluator([LCCSizeMetric()], strategy=RelativeChangeStrategy())
results = evaluator.evaluate(G, dismantled_graph)
print(f"LCC size change: {results['LCC Size']:+.2%}")
print(f"Removed nodes: {results['Removed Nodes']:.2%}")
```

## Algorithm Catalog

[Browse papers by year (2017–2026), venue and implementation status](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/coverage.md)

### Node Selection Algorithms

#### State-of-the-Art (2023-2026)
- **LGD-NA** (ICLR 2026) ranks nodes using local edge distances. `LGDNA` supports RA2, CND and RA2num.
- **MIND** (AAAI 2026) learns node removal sequences from graph structure without handcrafted features.
- **SPR** (Communications Physics 2026) combines structural roles with learned scores from vertices, edges and triangles. This [CPU implementation](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/methods.md#spr) trains on the input graph and ranks nodes by their learned scores.
- **DomiRank** (2024) models competition between neighbors. **FitnessCentrality** (2025) gives more weight to low-fitness neighbors.
- **CommunityBridge** (2023) recomputes communities and ranks external links globally or within the largest community.
- **GASC-BA / GASC-CM** (2025): Graph attention with shortcut connections
- **EntanglementCentrality** (2023) ranks nodes by the change in diffusion entropy. The [multiscale extension](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/experiments.md#multiscale-entropy-and-information-flow) sums gains across diffusion times.
- **MHRL / AMH** (2025) optimize a complete removal order using Schneider robustness. MHRL supports the [seven operator combinations](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/experiments.md#wu-empirical-networks) from Table 6.

#### Classical & Spectral
- **BruteForce** finds a [minimum vertex cut](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/experiments.md#bruteforce-component-size-target) for a component size limit on small graphs. If the search depth or budget is insufficient, it falls back to adaptive degree.
- **GND / GNDR** (2019): Spectral bisection with cost support
- **CoreHD** (2016) decycles the 2-core and splits the remaining trees.
- **MinSum** (2016) combines min-sum messages, tree splitting and optional reinsertion.
- **ExplosiveImmunization** (2016) uses inverse cluster growth with `strategy="reverse"`.
- **CollectiveInfluence**: Non-local influence measure
- **Degree / Betweenness** rank nodes once. **AdaptiveDegree / AdaptiveBetweenness** recompute after each removal.
- **CIDR** refines collective influence by reinsertion. Use [`paper=True`](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/experiments.md#cidr) for the 1% stopping rule and batched reinsertion. **MultiplexHDA** uses degree products across two layers.
- **CollapsedCore** and **WeakNeighbor** target the k-core. **CollapsedTruss** targets the k-truss.
- **DistanceCriticalNodes** minimizes surviving pairs within a hop limit on small graphs.
- **APTA** splits a largest component at its most disruptive articulation point.
- **NetShield** targets the adjacency spectral radius. **AcquaintanceImmunization** samples neighbor nominations.

#### Deep Learning
- **MIND** runs the pretrained policy offline. Use `MIND(target_fraction=0.1)` for the paper’s stopping rule.
- **DCRSSelector** (WWW 2023) learns diffusion and role scores. **NIRM** (CIKM 2022) ranks nodes in one pass with [external weights](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/methods.md#nirm).
- **GDM** (2021) ranks nodes with graph attention. **CoreGDM** (2023) focuses on the residual 2-core. With [published weights](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/validation.md#gdm-and-explosive-immunization), use `GDM(checkpoint=path)` or `CoreGDM(checkpoint=path)` for the authors’ attention direction.
- **FINDER** supports the authors’ 78,000-step checkpoint and a local feature-based DQN. See [benchmark results](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/validation.md#finder).
- **GASC_BA** trains on synthetic Barabási–Albert graphs.
- **GASC_CM** trains on configuration models tailored to the input graph.

### Spatial Network Algorithms

For networks with geographic coordinates (`pos` attribute):

- **GA-SNDHC** (2026): Genetic algorithm with cost constraints
- **RegionCentralityRSD/RSE** (2021) score regions by degree or intersecting edges. Use `select_circles` for RSD and `select_edges` for RSE.
- **DisintegrationCircleModel** (2019) places circles by tabu search. Use `select_lcc` to minimize the largest component with a fixed circle budget.

### Edge Selection

- **CEP** (2026) merges communities under a size limit and reorders the edges between them.
- **TileDamage** (2025) groups spatial edges by the grid cells they cross.
- **LaplacianEdgeDismantling** (2023) cuts across spectral partitions.
- **GreedyCoreCut** (CIKM 2018) and **ShapleyCoreCut** (AAMAS 2020) rank cuts by their effect on the k-core. ShapleyCoreCut takes the [top edges from one sampled ranking](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/experiments.md#shapleycorecut-on-karate-club).
- **GirvanNewman** recalculates edge betweenness after each cut.
- **BPDH** (2024) uses belief propagation to remove edges. The local [BPDH_Accurate](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/experiments.md#bpdh_accurate-forest-target) variant removes the minimum number of edges needed to leave a forest.
- **SHEAR** learns edge removal orders with a graph encoder and deep Q-learning. Load [pretrained weights](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/experiments.md#full-shear-training) with `SHEARSelector.from_pretrained(seed=0)`.
- **PATHATTACK** uses LP rounding or greedy cuts to make a chosen path uniquely shortest. **EigenScoreCutSelector** and **NaiveEdgeCutSelector** provide alternative rankings.

### Directed Network Algorithms

For directed networks (use `nx.DiGraph`):

- **TAD** (Nature Communications 2026) ranks nodes by backward links across trophic levels to fragment the largest strongly connected component. See the [full removal curves](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/validation.md#tad).
- **StrongPairGreedy** minimizes mutually reachable pairs across all strongly connected components.
- **DNE / DNE_MF** (2025) rank nodes by their effect on directed information flow. Use [`DNE_MF()`](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/validation.md#dne) for the paper’s static mean-field ranking.

## Examples

Run these 14 tutorials from the repository root after the source installation above.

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
python examples/12_classical_selectors.py       # Adaptive rankings, APTA, NetShield, Girvan–Newman
python examples/13_recent_selectors.py          # LGD-NA, pretrained MIND, directed TAD
python examples/14_removal_objectives.py        # LCC, short paths, k-cores and spatial cells
```

See [`examples/README.md`](https://github.com/c0mm4nd/network-dismantling/blob/dev/examples/README.md) for detailed algorithm selection guide.

## Performance Guide

These are starting points for experiments. Runtime depends on graph density and the removal budget. The speed estimates exclude model training.

| Network Size | Suggested Methods | Alternative | Speed |
|--------------|-------------|-------------|-------|
| < 100 nodes | LGDNA, GASC-CM | GND + reinsertion | Fast |
| 100-1K nodes | MIND, GASC-BA, GDM | CoreHD | Fast |
| 1K-10K nodes | GND, CoreHD | CollectiveInfluence | Fast |
| > 10K nodes | Degree, CoreHD | CollectiveInfluence | Very fast |

**Special Cases**
- **Directed connectivity** — use TAD and measure the largest strongly connected component.
- **Cost constraints**: GND with custom `node_costs`, GA-SNDHC (spatial)
- **Information flow disruption**: EntanglementCentrality
- **Eliminating the 2-core** with edge removals uses BPDH or BPDH_Accurate.
- **Spatial networks**: GA-SNDHC, RegionCentralityRSD

## Spatial Networks Example

```python
import networkx as nx
from network_dismantling.spatial import GA_SNDHC

# Network with coordinates (e.g., nx.random_geometric_graph)
spatial_graph = nx.random_geometric_graph(200, 0.125, seed=42)

# Genetic algorithm with cost constraints
selector = GA_SNDHC(
    num_circles=10,
    radius=0.02,
    grid_size=20, num_generations=10,
    cost_parameter_p=1.0,      # c_i = degree^p
    cost_constraint_alpha=0.5   # Budget: 50% of total cost
)

nodes_to_remove = selector.select(spatial_graph, num_nodes=50)
```

## Custom Algorithms

```python
import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.node_selectors import NodeSelector
from network_dismantling.operators import NodeRemovalOperator

class MySelector(NodeSelector):
    def select(self, G, num_nodes):
        scores = nx.closeness_centrality(G)
        return sorted(scores, key=scores.get, reverse=True)[:num_nodes]

# Use it
dismantler = NetworkDismantler(MySelector(), NodeRemovalOperator())
```

## Evaluation

```python
from network_dismantling.evaluators import GlobalEfficiencyMetric
from network_dismantling.node_selectors import GND

# Continue from Quick Start. A negative relative change means a decrease.
evaluator = DismantlingEvaluator(
    [LCCSizeMetric(), GlobalEfficiencyMetric()], strategy=RelativeChangeStrategy()
)
for selector in (Degree(), GND()):
    dismantler = NetworkDismantler(selector, NodeRemovalOperator())
    after, _ = dismantler.dismantle(G, num_elements=5)
    metrics = evaluator.evaluate(G, after)
    print(type(selector).__name__, {name: f"{value:+.2%}" for name, value in metrics.items()})
```

## Architecture

```
network_dismantling/
├── node_selectors/     # Node selection algorithms
├── edge_selectors/     # Edge selection algorithms
├── directed/           # Directed network algorithms
├── spatial/            # Spatial network algorithms
├── operators/          # Removal operations
├── evaluators/         # Metrics and evaluation
└── utils/              # Common utilities
```

See [ARCHITECTURE.md](https://github.com/c0mm4nd/network-dismantling/blob/dev/ARCHITECTURE.md) for details.

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new algorithms
4. Submit a PR

```bash
# Development setup
python -m pip install -e ".[dev]"
python -m pytest tests/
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

[Papers by year](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/coverage.md) · [Validation and reproduction](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/validation.md) · [Results by method](https://github.com/c0mm4nd/network-dismantling/blob/dev/benchmarks/results/methods.csv) · [Method details and benchmark scope](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/methods.md) · [BibTeX](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/references.bib)

- **LGD-NA** (Adler et al., ICLR 2026) — [Latent Geometry-Driven Network Automata for Complex Network Dismantling](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ab9f9cfe97da3665e08f50ade9f8c4d6-Abstract-Conference.html)
- **MIND** (Tian et al., AAAI 2026) — [Learning Network Dismantling Without Handcrafted Inputs](https://doi.org/10.1609/aaai.v40i31.39790)
- **TAD** (Liu et al., Nature Communications 2026) — [Optimal dismantling of directed networks](https://doi.org/10.1038/s41467-026-74467-1)
- **GASC** (Hong et al. 2025): GAT with shortcut connections
- **EntanglementCentrality** (Ghavasieh et al. 2023): von Neumann entropy
- **GDM** (Grassia et al. 2021): Graph Attention Networks
- **GND** (Ren et al. 2019): Spectral bisection
- **CoreHD** (Zdeborová et al. 2016): 2-core decomposition
- **MinSum** (Braunstein et al. 2016) uses time-indexed min-sum messages.
- **BPDH** (Peng et al. 2024): Higher-order structure dismantling
- **Spatial algorithms** (Deng, Wu et al. 2019-2026): Geographic networks

See [classical methods](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/methods.md#classical-methods-and-their-objectives) for the papers behind the adaptive, immunization and edge removal baselines.

## License

MIT License. The MIND policy and adapted inference code include the [upstream MIT notice](https://github.com/c0mm4nd/network-dismantling/blob/dev/network_dismantling/node_selectors/weights/MIND-LICENSE.md).

## Maintainers

[![c0mm4nd](https://img.shields.io/badge/c0mm4nd-blue?style=for-the-badge&logo=github&logoColor=white)](https://github.com/c0mm4nd)

## Support

- **Documentation**: [Full docs](https://network-dismantling.readthedocs.io/)
- **Issues**: [GitHub Issues](https://github.com/c0mm4nd/network-dismantling/issues)
- [Example guide](https://github.com/c0mm4nd/network-dismantling/blob/dev/examples/README.md)
- [Release instructions](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/releasing.md)
