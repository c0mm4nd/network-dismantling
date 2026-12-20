# Network Dismantling Framework

[![Python Version](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Use NetworkX graphs to study how removing nodes or edges changes connectivity. A **selector** chooses what to remove, an **operator** applies the changes to a graph copy, and an **evaluator** measures the result.

Start with the [working example](#quick-start), browse the [papers and implementations](#algorithm-catalog), or run the [comparison on a barbell graph](examples/12_classical_selectors.py).

## Installation

Install from source to get the selectors documented here. Python 3.12 is a tested option.

```bash
git clone https://github.com/c0mm4nd/network-dismantling.git
cd network-dismantling
pip install -e .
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
print(f"Fraction removed: {results['Removed Nodes']:.2%}")
```

The largest connected component (LCC) shrinks from 34 to 8 nodes. The evaluator reports a signed change of `-76.47%` and a removed fraction of `14.71%`. The `.2%` format converts each fraction to a percentage once.

To cut an edge while preserving all nodes, pair an edge selector with `EdgeRemovalOperator`.

```python
import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.edge_selectors import GirvanNewman
from network_dismantling.operators import EdgeRemovalOperator

graph = nx.barbell_graph(5, 0)
dismantler = NetworkDismantler(GirvanNewman(), EdgeRemovalOperator())
after, cuts = dismantler.dismantle(graph, num_elements=1)
print(cuts, sorted(map(len, nx.connected_components(after))))  # [(4, 5)] [5, 5]
```

## Algorithm Catalog

[Download the BibTeX references](docs/references.bib). Each row links a paper to the relevant Python classes. The implementations adapt the methods to a removal budget, so check the objective and stopping rule before comparing scores.

### Classical methods and their objectives

The six selectors in this table work on simple undirected graphs without self-loops. They ignore edge weights and leave the input graph unchanged. The citation counts link to Crossref records and reflect `is-referenced-by-count` on 2026-12-20. Counts vary by index and date.

| Paper | Citations | Selector | What it selects |
|---|---:|---|---|
| Holme et al. (2002), [Attack vulnerability of complex networks](https://doi.org/10.1103/PhysRevE.65.056109) · [preprint](https://arxiv.org/abs/cond-mat/0202410) | [1,597](https://api.crossref.org/works/10.1103/PhysRevE.65.056109) | [`AdaptiveDegree`, `AdaptiveBetweenness`](network_dismantling/node_selectors/adaptive.py) | Recompute degree (RD) or shortest-path betweenness (RB) after each removal. Use `Degree` and `Betweenness` for a single initial ranking. |
| Girvan & Newman (2002), [Community structure in social and biological networks](https://doi.org/10.1073/pnas.122653799) · [preprint](https://arxiv.org/abs/cond-mat/0112110) | [12,627](https://api.crossref.org/works/10.1073/pnas.122653799) | [`GirvanNewman`](network_dismantling/edge_selectors/girvan_newman.py) | Cut the edge with the highest betweenness and recalculate. Each cut uses one unit of budget even if the component stays connected. |
| Cohen et al. (2003), [Efficient immunization strategies for computer networks and populations](https://doi.org/10.1103/PhysRevLett.91.247901) · [preprint](https://arxiv.org/abs/cond-mat/0207387) | [935](https://api.crossref.org/works/10.1103/PhysRevLett.91.247901) | [`AcquaintanceImmunization(seed=42)`](network_dismantling/node_selectors/acquaintance.py) | Sample distinct neighbors nominated by random respondents. This offline implementation scans the original graph to sample the order of first nominations. Isolates cannot be selected. |
| Tong et al. (2010), [On the vulnerability of large graphs](https://doi.org/10.1109/ICDM.2010.54) · [PDF](https://faculty.cc.gatech.edu/~badityap/papers/netshield-icdm10.pdf) | [100](https://api.crossref.org/works/10.1109/ICDM.2010.54) | [`NetShield`](network_dismantling/node_selectors/netshield.py) | Approximate the drop in adjacency spectral radius. A single leading eigenvector scores nodes, with a penalty for overlap between selected neighbors. On disconnected graphs the score may concentrate on one component. |
| Tian et al. (2017), [Articulation points in complex networks](https://doi.org/10.1038/ncomms14223) · [preprint](https://arxiv.org/abs/1609.00094) | [101](https://api.crossref.org/works/10.1038/ncomms14223) | [`APTA`](network_dismantling/node_selectors/apta.py) | Split a largest component at the cut vertex that minimizes its largest remaining fragment. Check all tied largest components and stop if none has a cut vertex. |

**Choosing a method.** For a quick adaptive baseline, try `AdaptiveDegree`. To study immediate fragmentation, try `APTA`. On a cycle it returns no nodes because any single deletion leaves a connected path. Use `NetShield` when the spectral radius matters. Both betweenness methods repeat a shortest-path computation after every removal, which can dominate runtime.

### Other node selectors

Import these classes from `network_dismantling.node_selectors`.

| Paper | Selector | Method in this repository |
|---|---|---|
| Morone & Makse (2015), [Optimal percolation](https://doi.org/10.1038/nature14604) | `CollectiveInfluence(l=2)` | Combine the node's excess degree with the excess degrees at distance `l`. Recompute after each removal. |
| Braunstein et al. (2016), [Network dismantling](https://doi.org/10.1073/pnas.1605083113) | `MinSum` | Use message passing to break cycles, split trees and optionally reinsert nodes. Set `num_nodes=0` to let the method choose the set size. |
| Zdeborová et al. (2016), [Fast and simple decycling and dismantling of networks](https://doi.org/10.1038/srep37954) | `CoreHD` | Prioritize high degree inside the current 2-core. Once only a forest remains, the implementation switches to degree. |
| Clusella et al. (2016), [Explosive percolation](https://doi.org/10.1103/PhysRevLett.117.208301) | `ExplosiveImmunization` | A simplified batch removal heuristic inspired by explosive immunization. |
| Ren et al. (2019), [Generalized network dismantling](https://doi.org/10.1073/pnas.1806108116) | `GND(node_costs=costs, use_reinsertion=True)` | Spectral partitioning with a node-to-cost mapping and optional reinsertion. |
| Fan et al. (2020), [Finding key players](https://doi.org/10.1038/s42256-020-0177-2) | `FINDER` | Learn a sequential node selection policy with a deep Q-network. |
| Grassia et al. (2021), [Machine learning dismantling](https://doi.org/10.1038/s41467-021-25485-8) | `GDM`, `CoreGDM` | Learn node scores with graph neural networks. CoreGDM adds a core-based variant. |
| Ghavasieh et al. (2023), [Dismantling information flow](https://doi.org/10.1103/PhysRevResearch.5.013084) | `EntanglementCentrality`, `MultiscaleEntanglementCentrality` | Assess changes in diffusion using network entropy at one or more time scales. |
| Hong et al. (2025), [Structural vulnerability](https://doi.org/10.1016/j.chaos.2025.116148) | `GASC_BA`, `GASC_CM` | Train attention networks with shortcut connections using synthetic graphs. Both constructors start training. |
| Wu et al. (2025), [Reinforcement learning and meta-heuristics](https://doi.org/10.1088/2632-072X/adfff1) | `AMH`, `MHRL` | Search over removal sequences using adaptive operator selection or Q-learning. |

### Edges, directed graphs and spatial networks

| Input and module | Selector | Paper and objective |
|---|---|---|
| Edges · `edge_selectors` | `BPDH`, `BPDH_Accurate` | [Peng et al. (2024)](https://doi.org/10.3390/e26030248) study higher-order dismantling. These implementations use k-cores as a proxy. |
| Edges · `edge_selectors` | `CEP` | [Wu et al. (2026)](https://doi.org/10.1016/j.ipm.2025.104295) use community structure to guide edge percolation. |
| `nx.DiGraph` · `directed` | `DNE`, `DNE_MF` | [Wu et al. (2025)](https://doi.org/10.1016/j.chaos.2025.116404) model directed information flow across time scales. |
| Node coordinates · `spatial` | `DisintegrationCircleModel` | [Deng et al. (2019)](https://doi.org/10.1063/1.5093201) place removal circles using tabu search. |
| Node coordinates · `spatial` | `RegionCentralityRSD`, `RegionCentralityRSE` | [Wang et al. (2021)](https://doi.org/10.1063/5.0046731) recalculate degree or edge sums in candidate regions. |
| Node coordinates · `spatial` | `GA_SNDHC` | [Shen et al. (2026)](https://doi.org/10.1016/j.ress.2025.111612) optimize removal regions under heterogeneous costs. |

Also available in [edge_selectors](network_dismantling/edge_selectors/) are `SHEARSelector`, `PathAttackLPSelector`, `PathAttackGreedySelector`, `NaiveEdgeCutSelector` and `EigenScoreCutSelector`.

## Examples

Run [the selector comparison](examples/12_classical_selectors.py) after installation.

```bash
python examples/12_classical_selectors.py
```

On two five-node cliques joined by a three-node path, static betweenness removes the three path nodes. Adaptive betweenness removes the middle node first, then one node from each side. The largest connected component (LCC) ends up with five nodes for the static ranking and four for the adaptive ranking. This example illustrates why recalculation can matter.

See the [examples directory](examples/README.md) for tutorials on learned methods, spatial networks and edge selection.

## Spatial Networks Example

```python
import networkx as nx
from network_dismantling.spatial import GA_SNDHC

spatial_graph = nx.random_geometric_graph(100, 0.15, seed=42)
selector = GA_SNDHC(
    num_circles=5, radius=0.05, grid_size=20, num_generations=10,
    cost_parameter_p=1.0, cost_constraint_alpha=0.5,
)
nodes_to_remove = selector.select(spatial_graph, num_nodes=15)
```

## Custom Algorithms

```python
import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.node_selectors import NodeSelector
from network_dismantling.operators import NodeRemovalOperator

class Closeness(NodeSelector):
    def select(self, G, num_nodes):
        scores = nx.closeness_centrality(G)
        return sorted(scores, key=scores.get, reverse=True)[:max(0, num_nodes)]

dismantler = NetworkDismantler(Closeness(), NodeRemovalOperator())
after, nodes = dismantler.dismantle(nx.path_graph(5), num_elements=1)
print(nodes)  # [2]
```

## Evaluation

Compare actual removals alongside the changes in both metrics. Relative change uses `(after - before) / before`. For metrics with a zero baseline, use `AbsoluteValueStrategy()` to report post-removal values.

```python
import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.evaluators import (
    DismantlingEvaluator, GlobalEfficiencyMetric, LCCSizeMetric, RelativeChangeStrategy,
)
from network_dismantling.node_selectors import APTA, AdaptiveDegree, Degree, NetShield
from network_dismantling.operators import NodeRemovalOperator

G = nx.karate_club_graph()
evaluator = DismantlingEvaluator(
    [LCCSizeMetric(), GlobalEfficiencyMetric()], strategy=RelativeChangeStrategy()
)
for selector in (Degree(), AdaptiveDegree(), APTA(), NetShield()):
    dismantler = NetworkDismantler(selector, NodeRemovalOperator())
    after, removed = dismantler.dismantle(G, num_elements=5)
    metrics = evaluator.evaluate(G, after)
    print(type(selector).__name__, removed, {k: f"{v:+.2%}" for k, v in metrics.items()})
```

## Architecture

```
network_dismantling/
├── node_selectors/     # Node selection algorithms
├── edge_selectors/     # Edge selection algorithms
├── directed/           # Directed networks
├── spatial/            # Spatial network algorithms
├── operators/          # Removal operations
├── evaluators/         # Metrics and evaluation
└── utils/              # Common utilities
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for details.

## Contributing

Contributions are welcome.

1. Fork the repository
2. Create a feature branch
3. Add tests for new algorithms
4. Submit a PR

```bash
# Development setup
pip install -e ".[dev]"
python -m pytest tests/test_classical_selectors.py
python -m pytest tests/
```

## Citation

Please cite the [original papers](docs/references.bib) for the methods used in your study.

```bibtex
@software{network_dismantling_framework,
  title={Network Dismantling Framework},
  author={Command Mao},
  year={2025},
  url={https://github.com/c0mm4nd/network-dismantling}
}
```

## License

[MIT](https://opensource.org/licenses/MIT)

## Maintainers

[![c0mm4nd](https://img.shields.io/badge/c0mm4nd-blue?style=for-the-badge&logo=github&logoColor=white)](https://github.com/c0mm4nd)

## Support

- **Documentation**: [Full docs](https://network-dismantling.readthedocs.io/)
- **Issues**: [GitHub Issues](https://github.com/c0mm4nd/network-dismantling/issues)
- **Examples**: See `examples/README.md` for comprehensive tutorials
