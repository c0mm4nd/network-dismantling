# Network Dismantling Examples

These 14 tutorials use the API in version 0.1.0 and later. The scripts live in the Git repository. For a short example that runs with the PyPI package alone, see the [Quick Start](../README.md#quick-start).

## Quick Start

Use Python 3.10 or newer. Run the scripts from the repository root.

```bash
git clone https://github.com/c0mm4nd/network-dismantling.git
cd network-dismantling
python -m pip install -e .
python examples/01_basic_node_selection.py
python examples/13_recent_selectors.py
```

Example 13 loads the bundled MIND policy without downloading weights. See the [method guide](../docs/methods.md) for selectors that use external checkpoints.

## Example Files

### 1. Basic Node Selection (`01_basic_node_selection.py`)
**Algorithms**: Degree, Betweenness, CoreHD

Simple centrality-based node selection methods:
- **Degree Centrality**: Remove highest-degree nodes (simplest & fastest)
- **Betweenness Centrality**: Target bridge nodes
- **CoreHD**: k-core based heuristic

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
**Algorithms**: BPDH, BPDH_Accurate

Higher-order structure dismantling (k-cores, triangles):
- Fast BPDH for k-core targeting
- BPDH_Accurate for complete elimination
- Triangle elimination strategies

**Best for**: Eliminating cliques and higher-order structures

---

### 5. Spatial Networks (`05_spatial_networks.py`)
**Algorithms**: RegionCentralityRSD, RegionCentralityRSE, DisintegrationCircleModel, GA_SNDHC

Algorithms for networks with geographic coordinates:
- Region Centrality RSD (adaptive greedy)
- Circle Model with Tabu Search
- GA-SNDHC (genetic algorithm with cost constraints)
- Region Centrality RSE (edge-based)

**Best for**: Spatial networks (transportation, infrastructure) with node coordinates

---

### 6. Machine Learning Methods (`06_machine_learning_methods.py`)
**Algorithms**: GDM, GASC-BA, GASC-CM

Deep learning approaches:
- **GDM** (2021): Graph Attention Networks, first ML approach
- **GASC-BA** (2025): State-of-the-art, fast, trained on BA networks
- **GASC-CM** (2025): State-of-the-art, best quality, network-tailored

**Best for**: High-quality results, learning-based optimization
**Note**: Requires PyTorch, may need training time on first use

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
**Note**: Generally less effective than node removal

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

## Algorithm Selection Guide

### By Network Size

- **Small** (< 100 nodes): Any algorithm works; try GND or GASC-CM for best quality
- **Medium** (100-10K nodes): Degree, CoreHD, CollectiveInfluence, or GDM
- **Large** (> 10K nodes): Degree, CoreHD (fastest)

### By Objective

- **Maximum fragmentation**: GASC-CM, GDM, GND with reinsertion
- **Speed**: Degree, CoreHD
- **Information flow disruption**: EntanglementCentrality
- **Higher-order structures**: BPDH, BPDH_Accurate
- **Cost constraints**: GND with custom costs, GA-SNDHC (spatial)
- **Spatial networks**: RegionCentralityRSD, GA-SNDHC, DisintegrationCircleModel

### By Complexity

| Algorithm | Time Complexity | Space | Quality |
|-----------|----------------|-------|---------|
| Degree | O(n) | Low | Low |
| Betweenness | O(n³) | Medium | Medium |
| CoreHD | O(n²) | Low | Medium |
| CollectiveInfluence | O(n²) | Medium | Medium-High |
| GND | O(n²) | Medium | High |
| EntanglementCentrality | O(m×n³) | High | High |
| BPDH | O(M ln M) | Medium | High |
| GDM | O(N + E) inference | High | Very High |
| GASC | O(N + E) inference | High | Very High |
| MinSum | Varies | High | Very High |

## Testing Examples

After installing from the checkout, try these examples.

```bash
# Test basic examples
python examples/01_basic_node_selection.py
python examples/02_advanced_gnd.py

# Test spatial networks (requires node coordinates)
python examples/05_spatial_networks.py

# Test ML methods (requires PyTorch, first run may be slow)
python examples/06_machine_learning_methods.py

# Test advanced heuristics (MinSum is very slow)
python examples/07_advanced_heuristics.py
```

## Network Requirements

Most algorithms work with any NetworkX graph. Special requirements:

- **Spatial algorithms** (example 05): Nodes must have `pos` attribute with (x, y) coordinates
- **Edge selection** (examples 04, 08): Works on any graph
- **ML methods** (example 06): Requires PyTorch installation

## Performance Notes

- **Fast algorithms** (< 1 second for 100 nodes): Degree, CoreHD, Betweenness
- **Medium speed** (seconds): CollectiveInfluence, GND, EntanglementCentrality
- **Slow algorithms** (minutes+): MinSum, BPDH_Accurate on large networks
- **ML methods**: Fast inference after first training (training takes minutes)

## References

See the [paper index](../docs/coverage.md) for original publications and the [validation report](../docs/validation.md) for comparisons with published results.

## Contributing Examples

To add new examples:
1. Follow the naming convention: `##_descriptive_name.py`
2. Include docstring with algorithm description
3. Assume package installation via pip
4. Use small networks for quick demonstration
5. Print clear results with reduction percentages
