# Network Dismantling Examples

These 15 tutorials use the API in the `dev` checkout. The scripts live in the Git repository. For a short example that runs with the PyPI package alone, see the [Quick Start](../README.md#quick-start).

## Quick Start

Use Python 3.10–3.13. Run the scripts from the repository root.

```bash
git clone --branch dev https://github.com/c0mm4nd/network-dismantling.git
cd network-dismantling
python -m pip install -e ".[ml]"
python examples/01_basic_node_selection.py
python examples/13_recent_selectors.py
```

Examples 06, 13 and 14 require `ml`. For the other examples, `python -m pip install -e .` suffices. Example 13 loads the bundled MIND policy without downloading weights. See the [method guide](../docs/methods.md) for selectors that use external checkpoints.

## Example Files

### 1. Basic Node Selection (`01_basic_node_selection.py`)
**Algorithms**: Degree, Betweenness, CoreHD

Simple centrality-based node selection methods:
- **Degree Centrality**: Rank nodes once by degree
- **Betweenness Centrality**: Target bridge nodes
- **CoreHD** removes high-degree vertices from the residual 2-core, then splits trees.

**Best for**: Quick results, baseline comparisons, understanding basic concepts

---

### 2. Advanced GND (`02_advanced_gnd.py`)
**Algorithm**: GND (Generalized Network Dismantling)

Spectral bisection with node cost support:
- Basic GND (spectral bisection)
- GND with reinsertion (GNDR variant)
- Custom node costs (heterogeneous removal costs)

**Best for**: Networks with heterogeneous node removal costs, high-quality results

---

### 3. Entanglement Centrality (`03_entanglement_centrality.py`)
**Algorithms**: EntanglementCentrality, MultiscaleEntanglementCentrality

Physics-based functional dismantling using von Neumann entropy:
- Single-scale entanglement (τ = 1.0)
- Short-range effects (τ = 0.5)
- Multi-scale analysis (combining multiple τ values)

**Best for**: Disrupting information flow, functional dismantling

---

### 4. Edge Selection - BPDH (`04_edge_selection_bpdh.py`)
**Algorithms**: BPDH, BPDHAccurate

Compare the 2-core size and triangle count after edge cuts. `BPDH` uses belief propagation. For a zero 2-core target, the local `BPDHAccurate` variant removes non-bridge edges until the graph is a forest or the budget runs out.

---

### 5. Spatial Networks (`05_spatial_networks.py`)
**Algorithms**: RegionCentralityRSD, RegionCentralityRSE, DisintegrationCircleModel, GA_SNDHC

Algorithms for networks with geographic coordinates:
- RSD returns covered vertices with `select_circles`.
- The circle model uses `select_lcc` for tabu search.
- GA-SNDHC uses `optimize_regions` and counts the cost of each circle separately.
- RSE uses `select_edges` to cut intersecting edges while keeping all vertices.

**Best for**: Spatial networks (transportation, infrastructure) with node coordinates

---

### 6. Machine Learning Methods (`06_machine_learning_methods.py`)
**Algorithms**: GDM, GASC-BA, GASC-CM

Example 06 trains models during construction. The defaults for each GASC model use 10,000 synthetic graphs and up to 300 epochs. For a quick inference example, run [example 13](13_recent_selectors.py) with the bundled MIND weights.

- `GDM()` trains locally. Pass `GDM(checkpoint=path)` to use the [published weights](../docs/validation.md#gdm-and-explosive-immunization).
- `GASC_BA()` uses Barabási–Albert training graphs.
- `GASC_CM(target_graph=G)` samples configuration models using the target degree distribution.

---

### 7. Advanced Heuristics (`07_advanced_heuristics.py`)
**Algorithms**: CollectiveInfluence, ExplosiveImmunization, MinSum

Sophisticated optimization methods:
- **Collective Influence**: Non-local influence at distance ℓ
- **Explosive Immunization**: Percolation-based method
- **MinSum**: Belief propagation (computationally intensive)

**Best for**: Scale-free networks, percolation analysis

---

### 8. Edge Selection Methods (`08_edge_selection_methods.py`)
**Methods**: Edge Betweenness, Random, High-Degree Edge Removal

Edge-based dismantling strategies:
- Edge betweenness centrality
- Random edge removal (baseline)
- High-degree edge removal (heuristic)

**Best for**: Infrastructure networks where nodes cannot be removed
Compare edge methods using the same edge budget.

---

### 9–11. Community, directed and search methods

- [Community edge percolation](09_edge_selection_cep.py) explores cuts between communities.
- [Directed networks](10_directed_networks_dne.py) compares DNE and its mean-field approximation.
- [Meta-heuristics](11_meta_heuristic_mhrl.py) compares MHRL and AMH.

### 12. [Classical selectors](12_classical_selectors.py)

Compare static and adaptive centralities, APTA, NetShield and seeded acquaintance immunization on a barbell graph. The final example cuts one edge with Girvan–Newman. Read the lists of removals alongside the signed change in largest component size.

### 13. [Recent methods](13_recent_selectors.py)

Compare three LGD-NA rules and pretrained MIND against adaptive degree on the karate club graph. The directed example then uses TAD to break the cycles in a five-node graph.

### 14. [Removal objectives](14_removal_objectives.py)

Compare DomiRank, FitnessCentrality and SPR by largest component size. Then count surviving pairs within two hops, measure the residual 4-core and inspect a whole-tile budget. The example uses a short training run for SPR.

### 15. [Evaluation and repeated trials](15_evaluation.py)

Compare Degree with seeded acquaintance immunization on two graphs at two budgets. The [ND measures](../docs/evaluation.md#direct-nd-evidence) are LCC, SLCC, pair connectivity, component count and efficiency. The original degree plus one is an illustrative fixed cost for each node. It prints the mean LCC reduction and how many trials reach half the original node count. Save the three tables and a combined JSON file with `python examples/15_evaluation.py --output results`. See [independent trials](../ARCHITECTURE.md#independent-trials) for the aggregation rules.

## Algorithm Selection Guide

### By Network Size

Use the [CPU measurements](../README.md#performance-guide) for a five-node budget on graphs from 100 to 20,000 nodes. Run `python -m benchmarks.selection_time` to repeat the measurements. For your own graph, record node and edge counts, the removal budget and whether you include initialization.

### By Objective

| Question | Example | What to compare |
|---|---|---|
| Which ranking fragments an undirected graph sooner? | [01](01_basic_node_selection.py), [13](13_recent_selectors.py) | Largest component after each removal |
| What if nodes have different costs? | [02](02_advanced_gnd.py), [05](05_spatial_networks.py) | Cost at the same fragmentation threshold |
| Which edge cuts break cycles? | [04](04_edge_selection_bpdh.py) | Residual 2-core size and cuts used |
| Does direction matter? | [10](10_directed_networks_dne.py), [13](13_recent_selectors.py) | Information flow for DNE or largest strongly connected component for TAD |
| What survives at a fixed budget? | [14](14_removal_objectives.py) | Short paths, core vertices or edges after tile removal |
| How stable is a method across seeds? | [15](15_evaluation.py) | Sample standard deviation, valid counts and target success rate |

### By Complexity

- `Degree` sorts one ranking. `AdaptiveDegree` scans the remaining degrees for every cut.
- `Betweenness` computes shortest paths across the graph. `AdaptiveBetweenness` repeats that work after each removal.
- `LGD_NA` updates the scores of affected neighbors. `MIND` runs the policy on the residual graph for each action.
- `EntanglementCentrality` evaluates spectra for candidate detachments. The multiscale variant reuses the spectra across diffusion times.

## Testing Examples

After installing from the checkout, try these examples.

```bash
# Test basic examples
python examples/01_basic_node_selection.py
python examples/02_advanced_gnd.py

# Test spatial networks (requires node coordinates)
python examples/05_spatial_networks.py

# Train GDM and GASC models from scratch
python examples/06_machine_learning_methods.py

# Test advanced heuristics (MinSum is very slow)
python examples/07_advanced_heuristics.py
```

## Network Requirements

Examples 01 and 13 use simple undirected graphs for node rankings. The TAD example uses `nx.DiGraph`. In example 05, each node needs a two-dimensional `pos` attribute. Check the [method guide](../docs/methods.md) for assumptions about weights, self-loops and multiple layers.

## Performance Notes

The [recorded measurements](../benchmarks/results/selection_time.csv) include residual component sizes. A fast ranking can leave a larger component. For paper comparisons, use the [published evaluation protocols](../docs/validation.md#published-results), which may require a full removal curve, a particular checkpoint or multiple seeds.

## References

See the [paper index](../docs/coverage.md) for original publications and the [validation report](../docs/validation.md) for comparisons with published results.

## Contributing Examples

To add new examples:
1. Follow the naming convention: `##_descriptive_name.py`
2. Include docstring with algorithm description
3. Assume package installation via pip
4. Use small networks for quick demonstration
5. Print clear results with reduction percentages
