# Network Dismantling Framework

[![PyPI](https://img.shields.io/pypi/v/network-dismantling.svg)](https://pypi.org/project/network-dismantling/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.46288-b31b1b.svg)](https://arxiv.org/abs/2612.46288)
[![Python Version](https://img.shields.io/badge/python-3.10–3.13-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Choose nodes, edges or spatial regions to remove from a NetworkX graph, then measure the effect on connectivity, information flow or higher-order structure.

[![A selector and optional refinements produce a removal order. The removal operator applies it to the graph, and evaluators score the residual graph and the removal curve.](docs/assets/framework.png)](https://arxiv.org/pdf/2612.46288#page=3)

*Figure 1 from [A Unified Framework for Node, Edge, Directed and Spatial Network Dismantling](https://arxiv.org/abs/2612.46288).*

> All 57 selectors have [small-graph checks](https://github.com/c0mm4nd/network-dismantling/blob/dev/benchmarks/results/coverage.csv). For 49 selectors with literature comparisons, 324 of 336 measurements meet their targets. The [validation report](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/validation.md#reviewed-performance-gaps) explains the 12 shortfalls and the limits of each comparison.

## Features

- **57 selectors** for node, edge, directed and spatial dismantling, including methods from ICLR, AAAI and Nature Communications in 2026.
- **Modular evaluation** with interchangeable selectors, removal operators and metrics such as largest connected component size and global efficiency.
- **Offline inference** with the bundled MIND policy and six locally trained SHEAR checkpoints.
- **Reproducible comparisons** with [reference values and tolerances](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/validation.md#published-results) and [results for each selector](https://github.com/c0mm4nd/network-dismantling/blob/dev/benchmarks/results/methods.csv).

## Installation

The examples use **0.2.0b2** or the `dev` checkout. With PyPI 0.1.0, pass a positive budget positionally, as in `dismantler.dismantle(G, 5)`. See the [API migration table](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/conventions.md#migrating-existing-names) for earlier spellings. The package requires Python 3.10–3.13. Beta 2 supports NumPy 2 on all four versions and still accepts NumPy 1 on Python 3.10–3.12.

```bash
# Beta with all 57 selectors
python -m pip install "network-dismantling[ml]==0.2.0b2"
python -c "import network_dismantling as nd; print(nd.__version__)"
```

For the core beta use `python -m pip install network-dismantling==0.2.0b2`. For the optional OpenAI selectors add the `llm` extra. For the stable release use `python -m pip install network-dismantling==0.1.0`. See [PyPI](https://pypi.org/project/network-dismantling/) for available versions and [GitHub Releases](https://github.com/c0mm4nd/network-dismantling/releases) for release notes.

To run the tutorials or reproduce the benchmarks, install from a Git checkout. The wheel and source archive contain the library and its bundled weights. The examples, datasets and benchmark scripts live in the repository.

Beta 2 selects PyTorch 2.13–2.15 automatically for ML. PyG 2.8.1 calls `torch.jit.script`, which PyTorch 2.16 removed. We recommend Python 3.11 or later for ML because the Python 3.10 environment locks `filelock` to 4.1.0.

```bash
git clone --branch dev https://github.com/c0mm4nd/network-dismantling.git
cd network-dismantling
python -m pip install -e ".[ml]"
```

In the checkout, `python -m pip install -e .` gives you 47 selectors without PyTorch. The `ml` extra adds the other 10, including MIND, SHEAR and SPR. Use `.[benchmark]` for ML and the igraph backend, `.[llm]` for OpenAI selectors or `.[all]` for both sets of extras.

For [exact benchmark replay](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/validation.md#running-the-checks), use `uv sync --locked --python 3.12 --extra all`. This selects PyTorch 2.14.1. The [documentation build](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/releasing.md#api-documentation) uses Python 3.13.

## Quick Start

```python
import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.node_selectors import Degree
from network_dismantling.operators import NodeRemovalOperator
from network_dismantling.evaluators import DismantlingEvaluator, LCCSizeMetric, RelativeChangeStrategy

G = nx.karate_club_graph()
dismantler = NetworkDismantler(Degree(), NodeRemovalOperator())
dismantled_graph, removed_nodes = dismantler.dismantle(G, 5)
print(f"Removed nodes: {removed_nodes}")

# Evaluate the result
evaluator = DismantlingEvaluator([LCCSizeMetric()], strategy=RelativeChangeStrategy())
results = evaluator.evaluate(G, dismantled_graph)
print(f"LCC size change: {results['LCC Size']:+.2%}")
print(f"Removed nodes: {results['Removed Nodes']:.2%}")
```

On `dev`, `NetworkDismantler(Degree())` infers the removal operator. Use `from network_dismantling import registry` to browse `registry.list(element="edge")` or inspect `registry.describe("MIND")` without loading models.

## Algorithm Catalog

[Browse papers by year (2017–2026), venue and implementation status](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/coverage.md)

### Node Selection Algorithms

#### State-of-the-Art (2023-2026)
- **LGD-NA** (ICLR 2026) ranks nodes using local edge distances. `LGD_NA` supports RA2, CND and RA2num.
- **MIND** (AAAI 2026) learns node removal sequences from graph structure without handcrafted features.
- **SPR** (Communications Physics 2026) combines structural roles with learned scores from vertices, edges and triangles. This [CPU implementation](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/methods.md#spr) trains on the input graph and ranks nodes by their learned scores.
- **DomiRank** (2024) models competition between neighbors. **FitnessCentrality** (2025) gives more weight to low-fitness neighbors.
- **CommunityBridge** (2023) recomputes communities and ranks external links globally or within the largest community.
- **GASC-BA / GASC-CM** (2025) combine graph attention with shortcut connections.
- **EntanglementCentrality** (2023) ranks nodes by the change in diffusion entropy. The local `MultiscaleEntanglementCentrality` [extension](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/experiments.md#multiscale-entropy-and-information-flow) sums gains across diffusion times.
- **MHRL / AMH** (2025) optimize a complete removal order using Schneider robustness. MHRL supports the [seven operator combinations](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/experiments.md#wu-empirical-networks) from Table 6.

#### Classical & Spectral
- **BruteForce** finds a [minimum vertex cut](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/experiments.md#bruteforce-component-size-target) for a component size limit on small graphs. If the search depth or budget is insufficient, it falls back to adaptive degree.
- **GND** (2019) uses spectral bisection with optional node costs. Set `use_reinsertion=True` for GNDR.
- **CoreHD** (2016) decycles the 2-core and splits the remaining trees.
- **MinSum** (2016) combines min-sum messages, tree splitting and optional reinsertion. Use `MinSum().dismantling_set(G)` for its variable-size result.
- **ExplosiveImmunization** (2016) uses inverse cluster growth with `strategy="reverse"`.
- **CollectiveInfluence** (2015) recomputes scores from excess degrees at a chosen radius after each removal.
- **Degree / Betweenness** rank nodes once. **AdaptiveDegree / AdaptiveBetweenness** recompute after each removal.
- **CIDR** refines collective influence by reinsertion. Use [`paper=True`](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/experiments.md#cidr) for the 1% stopping rule and batched reinsertion. **MultiplexHDA** uses degree products across two layers.
- **CollapsedCore** and **WeakNeighbor** target the k-core. **CollapsedTruss** targets the k-truss.
- **DistanceCriticalNodes** minimizes surviving pairs within a hop limit on small graphs.
- **APTA** splits a largest component at its most disruptive articulation point.
- **NetShield** targets the adjacency spectral radius. **AcquaintanceImmunization** samples neighbor nominations.

#### Deep Learning
- **MIND** runs the pretrained policy offline. Use `MIND(target_fraction=0.1)` for the paper’s stopping rule.
- **DCRS** (WWW 2023) learns diffusion and role scores. **NIRM** (CIKM 2022) ranks nodes in one pass with [external weights](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/methods.md#nirm).
- **GDM** (2021) ranks nodes with graph attention. **CoreGDM** (2023) focuses on the residual 2-core. With [published weights](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/validation.md#gdm-and-explosive-immunization), use `GDM(checkpoint=path)` or `CoreGDM(checkpoint=path)` for the authors’ attention direction.
- **FINDER** supports the authors’ 78,000-step checkpoint and a local feature-based DQN. See [benchmark results](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/validation.md#finder).
- `GASC_BA()` trains on Barabási–Albert graphs. `GASC_CM(target_graph=G)` trains on configuration models tailored to the input graph. See the [training budgets](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/validation.md#gasc).

### Spatial Network Algorithms

For networks with geographic coordinates (`pos` attribute):

- **GA_SNDHC** (2026) uses `optimize_regions` to choose a variable number of circles under a cost budget. Each circle incurs the cost of every node it covers.
- **RegionCentralityRSD** and **RegionCentralityRSE** (2021) score regions by degree or intersecting edges. Use `select_circles` for RSD and `select_edges` for RSE.
- **DisintegrationCircleModel** (2019) places circles by tabu search. Use `select_lcc` to minimize the largest component with a fixed circle budget.

### Edge Selection

- **CEP** (2026) cuts between communities, then uses a size limit to select cuts within communities. It can reorder the resulting sequence.
- **TileDamage** (2025) groups spatial edges by the grid cells they cross.
- **LaplacianEdgeDismantling** (2023) cuts across spectral partitions.
- **GreedyCoreCut** (CIKM 2018) and **ShapleyCoreCut** (AAMAS 2020) rank cuts by their effect on the k-core. ShapleyCoreCut takes the [top edges from one sampled ranking](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/experiments.md#shapleycorecut-on-karate-club).
- **GirvanNewman** recalculates edge betweenness after each cut.
- **BPDH** (2024) uses belief propagation to remove edges. The local [BPDHAccurate](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/experiments.md#bpdhaccurate-forest-target) variant removes the minimum number of edges needed to leave a forest.
- **SHEAR** (2023) learns edge removal orders with a graph encoder and deep Q-learning. Load [pretrained weights](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/experiments.md#full-shear-training) with `SHEAR.from_pretrained(seed=0)`.
- **PATHATTACK** protects a chosen path and cuts competing routes with `PathAttackLP` or `PathAttackGreedy`. **EigenScoreCut** and **NaiveEdgeCut** provide alternative rankings.

### Directed Network Algorithms

For directed networks (use `nx.DiGraph`):

- **TAD** (Nature Communications 2026) ranks nodes by backward links across trophic levels to fragment the largest strongly connected component. See the [full removal curves](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/validation.md#tad).
- **StrongPairGreedy** minimizes mutually reachable pairs across all strongly connected components.
- **DNE / DNE_MF** (2025) rank nodes by their effect on directed information flow. Use [`DNE_MF()`](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/validation.md#dne) for the paper’s static mean-field ranking.

## Examples

Run these 15 tutorials from the repository root after the source installation above.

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
python examples/15_evaluation.py                # Repeated trials, costs and curve sampling
```

See [`examples/README.md`](https://github.com/c0mm4nd/network-dismantling/blob/dev/examples/README.md) for detailed algorithm selection guide.

## Performance Guide

For a fixed node budget, start with `Degree` as a baseline. Try `AdaptiveDegree` to recompute after every cut, `LGD_NA` to update local edge scores, or `MIND` for pretrained inference. For a specific component size limit, use `CoreHD().dismantling_set(G, target_fraction=0.01)` and compare the number of removals needed to reach it.

When measuring many budgets for the same order, `run(..., record_curve=True)` evaluates every prefix in one run. Undirected graphs use reverse union-find. Directed graphs recompute strong components after each cut. The timings below cover selection alone.

**CPU time to select five nodes (milliseconds)**

| Nodes | Degree | AdaptiveDegree | CoreHD | LGD_NA (RA2) | MIND |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.010 | 0.179 | 0.701 | 0.191 | 3.851 |
| 1,000 | 0.101 | 1.913 | 7.445 | 2.100 | 26.352 |
| 10,000 | 1.249 | 23.086 | 80.427 | 21.241 | 284.092 |
| 20,000 | 2.833 | 54.096 | 240.721 | 49.111 | 597.052 |

Each cell is the median of five timed `select` calls after one warm-up on a Barabási–Albert graph (`m=2`, seed 42). The run used an Apple M3, Python 3.12.9, NetworkX 3.7 and PyTorch 2.7.1 with one CPU thread. Graph generation, selector initialization and model loading are excluded. Run `python -m benchmarks.selection_time` from a checkout to [repeat the measurement](https://github.com/c0mm4nd/network-dismantling/blob/dev/benchmarks/selection_time.py).

**How much did the network fragment?** On the 100-node graph, the largest connected component (LCC) had 84 nodes after `Degree` and 77 after `LGD_NA`. At 10,000 nodes both left 9,988. Five cuts represent a much smaller fraction of the larger graph. See the [timings and residual sizes](https://github.com/c0mm4nd/network-dismantling/blob/dev/benchmarks/results/selection_time.csv) before extrapolating to a different budget or graph family.

**Match the method to the objective**

Check the [metric sources and curve protocols](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/evaluation.md) before comparing areas. Schneider R averages post-cut sizes over a full node order. TAD averages pre-cut GSCC sizes. The LGD-NA benchmark uses Simpson integration through the first LCC below 10% of the original vertex count.

| Goal | Starting point | Measure |
|---|---|---|
| Fragment a directed network | `TAD` or `StrongPairGreedy` | Largest strongly connected component for TAD, mutually reachable pairs for StrongPairGreedy |
| Remove nodes with unequal costs | `GND(node_costs=costs)` | Total removal cost at a fixed LCC limit |
| Break cycles by cutting edges | `BPDH(target_k=2)` or the local `BPDHAccurate` variant | Edges removed until the 2-core is empty |
| Weaken a core or truss | `CollapsedCore`, `WeakNeighbor`, `CollapsedTruss` | Vertices left in the target core or truss at a fixed budget |
| Disrupt information flow | `EntanglementCentrality` or directed `DNE_MF` | Diffusion or random-walk metrics at the same time scale |
| Remove spatial regions | `RegionCentralityRSD`, `GA_SNDHC`, `TileDamage` | Residual connectivity or surviving edges at equal radius, cost or tile budget |

**Training and inference.** `GDM()` and both GASC constructors train models. Pass an external checkpoint to `GDM`, `CoreGDM` or `FINDER` to use the published weights. `NIRM` requires its own checkpoint. The [method guide](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/methods.md) lists checkpoint sources. Report training time separately from inference.

Run `python -m benchmarks.check --literature` from the checkout to check paper and author results. Of the 49 selectors with these comparisons, 41 meet every applicable target. The [method table](https://github.com/c0mm4nd/network-dismantling/blob/dev/benchmarks/results/methods.csv) separates these comparisons from other evidence such as small-graph optima.

## Spatial Networks Example

```python
import networkx as nx
from network_dismantling.spatial import GA_SNDHC

# Network with coordinates (e.g., nx.random_geometric_graph)
spatial_graph = nx.random_geometric_graph(200, 0.125, seed=42)

# Genetic algorithm with cost constraints
selector = GA_SNDHC(
    radius=0.02,
    grid_size=20, num_generations=10,
    cost_parameter_p=1.0,      # c_i = degree^p
    cost_constraint_alpha=0.5   # Budget: 50% of total cost
)

cells, nodes_to_remove = selector.optimize_regions(spatial_graph, seed=42)
residual = spatial_graph.copy()
residual.remove_nodes_from(nodes_to_remove)
print(f"{len(cells)} circles cover {len(nodes_to_remove)} distinct nodes")
```

## Custom Algorithms

```python
import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.node_selectors import NodeSelector
from network_dismantling.selector import validate_budget
from network_dismantling.operators import NodeRemovalOperator

class Closeness(NodeSelector):
    def select(self, G, budget):
        budget = validate_budget(budget)
        scores = nx.closeness_centrality(G)
        return sorted(scores, key=scores.get, reverse=True)[:budget]

# Use it
dismantler = NetworkDismantler(Closeness(), NodeRemovalOperator())
```

## Evaluation

Built-in metrics return zero on an empty graph. For a zero baseline, relative change is zero if the value stays zero and NaN otherwise. The [comparison example](https://github.com/c0mm4nd/network-dismantling/blob/dev/ARCHITECTURE.md#strategy-comparison) shows how to retain results from multiple selectors.

```python
from network_dismantling.evaluators import GlobalEfficiencyMetric
from network_dismantling.node_selectors import GND

# Continue from Quick Start. A negative relative change means a decrease.
evaluator = DismantlingEvaluator(
    [LCCSizeMetric(), GlobalEfficiencyMetric()], strategy=RelativeChangeStrategy()
)
for selector in (Degree(), GND()):
    dismantler = NetworkDismantler(selector, NodeRemovalOperator())
    after, _ = dismantler.dismantle(G, budget=5)
    metrics = evaluator.evaluate(G, after)
    print(type(selector).__name__, {name: f"{value:+.2%}" for name, value in metrics.items()})
```

For a single run on `dev`, request final metrics and a connectivity curve. Index zero is the original graph. `target_count` returns `None` if the observed removals never reach the threshold.

```python
from network_dismantling import evaluators, registry

model = NetworkDismantler(registry.create("GirvanNewman"))
run = model.run(G, budget=5, metrics=["lcc", "components"],
                curve_metrics=["efficiency"], sample_every=2)
print(run.removed, run.metrics, run.curve.target_count(0.5))
print(run.curve.steps, run.curve.metrics["efficiency"])
print(evaluators.evaluate_metrics(run.residual, ["pair_connectivity"]))
print(evaluators.available_metrics(scope="nd"))
print(evaluators.metric_evidence("slcc").source)
```

See [curve definitions](https://github.com/c0mm4nd/network-dismantling/blob/dev/ARCHITECTURE.md#removal-curves) for normalization, complete orders and directed connectivity.

Use `scope="nd"` for observables used in dismantling papers, `"related"` for adjacent tasks or `"diagnostic"` for other checks. Add `directed=True` for directed graphs. For independent budgets and repeated seeds, [example 15](https://github.com/c0mm4nd/network-dismantling/blob/dev/examples/15_evaluation.py) uses `network_dismantling.experiments.compare` and exports CSV and JSON tables.

## Architecture

The [framework paper](https://arxiv.org/abs/2612.46288) covers 57 methods from 44 papers across 14 objective families. Separating selection from evaluation lets you score the same removal order in several ways. For example, after each removal you can measure both the size of the largest connected component and the number of node pairs that remain connected.

```
network_dismantling/
├── experiments.py      # Independent trials and reports
├── registry.py         # Selector metadata and construction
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

Follow the [naming and public API conventions](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/conventions.md) when adding or updating a method.

1. Fork the repository
2. Create a feature branch
3. Add tests for new algorithms
4. Submit a PR

```bash
# Development setup
python -m pip install -e ".[dev]"
python -m pytest tests/
python -m benchmarks.check --literature
```

## Citation

If you use the framework in your research, please cite the [paper](https://arxiv.org/abs/2612.46288) and the original papers for the methods you use.

```bibtex
@misc{mao2026unifiedframeworknodeedge,
  title={A Unified Framework for Node, Edge, Directed and Spatial Network Dismantling},
  author={Qian'ang Mao},
  year={2026},
  eprint={2612.46288},
  archivePrefix={arXiv},
  primaryClass={cs.SI},
  url={https://arxiv.org/abs/2612.46288}
}
```

For reproducibility, also cite the [software version](https://github.com/c0mm4nd/network-dismantling/blob/dev/CITATION.cff) you ran.

```bibtex
@software{network_dismantling_framework,
  title={Network Dismantling Framework},
  author={Command Mao},
  year={2026},
  version={0.2.0b2},
  url={https://github.com/c0mm4nd/network-dismantling}
}
```

## References

[Results by method](https://github.com/c0mm4nd/network-dismantling/blob/dev/benchmarks/results/methods.csv) · [Method details and benchmark scope](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/methods.md) · [BibTeX](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/references.bib)

The [2017–2026 index](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/coverage.md) covers 84 publications. The tables below link to all 38 papers with a local implementation, variant or baseline in that index, plus eight earlier papers. A citation identifies the source of a method. See the [validation report](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/validation.md#published-results) for the measured results.

| 2026 method | Paper | Venue |
|---|---|---|
| LGD-NA | Adler et al. · [Latent Geometry-Driven Network Automata for Complex Network Dismantling](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ab9f9cfe97da3665e08f50ade9f8c4d6-Abstract-Conference.html) | ICLR |
| MIND | Tian et al. · [Learning Network Dismantling Without Handcrafted Inputs](https://doi.org/10.1609/aaai.v40i31.39790) | AAAI |
| TAD | Liu et al. · [Optimal dismantling of directed networks](https://doi.org/10.1038/s41467-026-74467-1) | Nature Communications |
| SPR | Zhou et al. · [Dismantling complex networks based on higher-order graph neural network](https://doi.org/10.1038/s42005-026-02601-y) | Communications Physics |
| CEP | Wu et al. · [Network dismantling with community-based edge percolation](https://doi.org/10.1016/j.ipm.2025.104295) | Information Processing & Management |
| GA-SNDHC | Shen et al. · [Spatial network disintegration with heterogeneous cost: Revealing the marginal yet critical regions through genetic algorithms](https://doi.org/10.1016/j.ress.2025.111612) | Reliability Engineering & System Safety |

| Objective or approach | Earlier papers by method, venue and year |
|---|---|
| Learning from graph structure | [GASC-BA / GASC-CM (Chaos, Solitons & Fractals 2025)](https://doi.org/10.1016/j.chaos.2025.116148) · [DCRS (WWW 2023)](https://doi.org/10.1145/3543507.3583233) · [NIRM (CIKM 2022)](https://doi.org/10.1145/3511808.3557290) |
| Learned removal orders | [CoreGDM (Complex Networks XIV 2023)](https://doi.org/10.1007/978-3-031-28276-8_8) · [GDM (Nature Communications 2021)](https://doi.org/10.1038/s41467-021-25485-8) · [FINDER (Nature Machine Intelligence 2020)](https://doi.org/10.1038/s42256-020-0177-2) |
| Search and spectral partitioning | [MHRL / AMH (J. Phys. Complexity 2025)](https://doi.org/10.1088/2632-072X/adfff1) · [GND / GNDR (PNAS 2019)](https://doi.org/10.1073/pnas.1806108116) · [MinSum (PNAS 2016)](https://doi.org/10.1073/pnas.1605083113) |
| Centrality and communities | [FitnessCentrality (J. Phys. Complexity 2025)](https://doi.org/10.1088/2632-072x/ada845) · [DomiRank (Nature Communications 2024)](https://doi.org/10.1038/s41467-023-44257-0) · [CommunityBridge (Scientific Reports 2023)](https://doi.org/10.1038/s41598-023-40867-2) |
| Connectivity and short paths | [DistanceCriticalNodes (INFORMS J. Computing 2022)](https://doi.org/10.1287/ijoc.2021.1136) · [APTA (Nature Communications 2017)](https://doi.org/10.1038/ncomms14223) · [Static and adaptive centralities (Physical Review E 2002)](https://doi.org/10.1103/PhysRevE.65.056109) |
| Influence and immunization | [CIDR (Scientific Reports 2018)](https://doi.org/10.1038/s41598-018-32874-5) · [ExplosiveImmunization (PRL 2016)](https://doi.org/10.1103/PhysRevLett.117.208301) · [CollectiveInfluence (Nature 2015)](https://doi.org/10.1038/nature14604) · [AcquaintanceImmunization (PRL 2003)](https://doi.org/10.1103/PhysRevLett.91.247901) |
| Diffusion and spectral radius | [EntanglementCentrality (Physical Review Research 2023)](https://doi.org/10.1103/PhysRevResearch.5.013084) · [NetShield (ICDM 2010)](https://doi.org/10.1109/ICDM.2010.54) |
| Decycling and core collapse | [WeakNeighbor (Physical Review E 2019)](https://doi.org/10.1103/physreve.99.022310) · [CollapsedCore (AAAI 2017)](https://doi.org/10.1609/aaai.v31i1.10482) · [CoreHD (Scientific Reports 2016)](https://doi.org/10.1038/srep37954) |
| Core and truss reduction | [BPDH (Entropy 2024)](https://doi.org/10.3390/e26030248) · [ShapleyCoreCut (AAMAS extended abstract 2020)](https://doi.org/10.65109/cryt3038) · [CollapsedTruss (IEEE TKDE 2020)](https://doi.org/10.1109/tkde.2018.2880976) · [GreedyCoreCut (CIKM 2018)](https://doi.org/10.1145/3269206.3269254) |
| Edge ranking | [SHEAR (Knowledge-Based Systems 2023)](https://doi.org/10.1016/j.knosys.2023.110562) · [LaplacianEdgeDismantling (Physical Review Research 2023)](https://doi.org/10.1103/physrevresearch.5.013076) · [Girvan–Newman (PNAS 2002)](https://doi.org/10.1073/pnas.122653799) |
| Protected paths | [PATHATTACK (ACM TKDD 2023)](https://doi.org/10.1145/3622941) · [PATHATTACK (ECML PKDD 2021)](https://doi.org/10.1007/978-3-030-86520-7_33) |
| Directed networks | [DNE / DNE_MF (Chaos, Solitons & Fractals 2025)](https://doi.org/10.1016/j.chaos.2025.116404) · [StrongPairGreedy (ACM JEA 2018)](https://doi.org/10.1145/3228332) · [StrongPairGreedy (ALENEX 2017)](https://doi.org/10.1137/1.9781611974768.4) |
| Spatial networks | [TileDamage (Communications Physics 2025)](https://doi.org/10.1038/s42005-025-02228-5) · [Region centrality (Chaos 2021)](https://doi.org/10.1063/5.0046731) · [Disintegration circle model (Chaos 2019)](https://doi.org/10.1063/1.5093201) |
| Multiplex networks | [MultiplexHDA (Nature Communications 2017)](https://doi.org/10.1038/s41467-017-01442-2) |

`MultiscaleEntanglementCentrality` and `BPDHAccurate` are local extensions. The [experiment notes](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/experiments.md#additional-performance-comparisons) distinguish them from the original methods and describe the independent checks for `BruteForce`.

## License

[MIT License](https://github.com/c0mm4nd/network-dismantling/blob/dev/LICENSE). The MIND policy and adapted inference code include the [upstream MIT notice](https://github.com/c0mm4nd/network-dismantling/blob/dev/network_dismantling/node_selectors/weights/MIND-LICENSE.md).

## Maintainers

[![c0mm4nd](https://img.shields.io/badge/c0mm4nd-blue?style=for-the-badge&logo=github&logoColor=white)](https://github.com/c0mm4nd)

## Support

- [API guide for the current branch](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/source/index.rst)
- [Changes since 0.0.1](https://github.com/c0mm4nd/network-dismantling/blob/dev/CHANGELOG.md)
- **Issues**: [GitHub Issues](https://github.com/c0mm4nd/network-dismantling/issues)
- [Example guide](https://github.com/c0mm4nd/network-dismantling/blob/dev/examples/README.md)
- [Release instructions](https://github.com/c0mm4nd/network-dismantling/blob/dev/docs/releasing.md)
