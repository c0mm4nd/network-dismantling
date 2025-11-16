# Network Dismantling Framework Architecture Overview

## Framework Introduction

The Network Dismantling Framework is a comprehensive Python framework specifically designed for network dismantling tasks. It provides a modular, extensible architecture supporting multiple network dismantling strategies, evaluation methods, and custom extensions.

## Core Design Principles

1. **Modular Design**: Components are functionally independent and can be freely combined
2. **Strategy Pattern**: Support flexible switching between multiple algorithmic strategies
3. **Extensibility**: Easy to add new algorithms and evaluation methods
4. **Performance Optimization**: Considers computational efficiency for large-scale networks
5. **Usability**: Provides clean APIs and rich examples

## Architecture Layers

```
network_dismantling/
├── Core Framework Layer
│   ├── dismantler.py          # Dismantling strategy abstraction and network dismantler
│   ├── selector.py            # Element selector base class
│   └── __init__.py           # Framework main entry and overview
│
├── Selector Layer
│   ├── node_selectors/        # Node selection algorithms
│   │   ├── basic.py          # Basic algorithms like brute force
│   │   ├── centrality.py     # Centrality algorithms
│   │   ├── gdm.py           # GDM algorithm series (machine learning)
│   │   ├── gnd.py           # GND algorithm series (spectral methods)
│   │   ├── gasc.py          # GASC (state-of-the-art GAT with shortcuts)
│   │   ├── entanglement.py  # Entanglement centrality (physics-based)
│   │   ├── influence.py     # Influence algorithms
│   │   ├── finder.py       # FINDER (Deep Q-Network) algorithm
│   │   ├── min_sum.py      # MinSum algorithm implementation
│   │   ├── llm.py          # LLM-based node selector
│   │   └── __init__.py      # Node selectors module introduction
│   │
│   ├── edge_selectors/        # Edge selection algorithms
│   │   ├── edge_selector.py  # Edge selector base class
│   │   ├── bpdh.py          # BPDH (higher-order structure dismantling)
│   │   ├── shear.py         # SHEAR (Deep Q-Network) edge selector
│   │   ├── pathattack_lp.py # PATHATTACK Linear Programming selector
│   │   ├── pathattack_greedy.py # PATHATTACK Greedy selector
│   │   ├── pathattack_baselines.py # PATHATTACK baseline selectors
│   │   ├── pathattack_utils.py # PATHATTACK utility functions
│   │   ├── llm.py          # LLM-based edge selector
│   │   └── __init__.py      # Edge selectors module introduction
│   │
│   └── spatial/               # Spatial network algorithms
│       ├── utils.py          # Spatial utilities and helper classes
│       ├── circle_model.py   # Disintegration Circle Model (Tabu Search)
│       ├── region_centrality.py # Region Centrality (RSD/RSE)
│       ├── ga_sndhc.py      # Genetic Algorithm with heterogeneous costs
│       └── __init__.py      # Spatial selectors module introduction
│
├── Operator Layer
│   ├── operator.py           # Operator abstract base class
│   ├── basic.py             # Basic operator implementations
│   └── __init__.py          # Operators module introduction
│
├── Evaluator Layer
│   ├── evaluator.py         # Evaluation framework core
│   ├── lcc_size.py         # Largest connected component metric
│   ├── num_components.py   # Number of components metric
│   ├── avg_path_length.py  # Average path length metric
│   ├── global_efficiency.py # Global efficiency metric
│   ├── avg_clustering.py   # Average clustering coefficient metric
│   └── __init__.py         # Evaluators module introduction
│
└── Utils Layer
    ├── early_stopper.py     # Early stopping mechanisms
    └── __init__.py         # Utils module introduction
```

## Module Function Details

### 1. Core Framework Layer

**Primary Responsibility**: Provide unified dismantling interface and abstract definitions

- `NetworkDismantler`: Network dismantler that combines selectors and operators
- `DismantlingStrategy`: Abstract dismantling strategy (supports PyTorch integration)
- `ElementSelector`: Element selector abstract base class

### 2. Selector Layer

**Primary Responsibility**: Intelligently select network elements to remove

#### Node Selectors
- **Basic Algorithms**: Brute force search, random selection
- **Centrality Algorithms**: Degree centrality, betweenness centrality, closeness centrality
- **Advanced Algorithms**:
  - **CoreHD**: Core highest degree (2-core based)
  - **GND/GNDR**: Generalized network dismantling with spectral bisection
  - **GDM/CoreGDM**: Machine learning dismantling with Graph Attention Networks
  - **GASC-BA/GASC-CM**: State-of-the-art GAT with shortcut connections (2025)
  - **Entanglement Centrality**: Physics-based functional dismantling via von Neumann entropy
- **Influence Algorithms**: Collective influence, explosive immunization
- **Deep Learning Algorithms**:
  - **FINDER**: Deep Q-Network based reinforcement learning
  - **GASC**: GAT with shortcut connections and cascade-aware loss
- **Min-Sum Algorithms**: MinSum (Three-stage algorithm based on message passing)

#### Edge Selectors
- **Path Attack Algorithms**: PATHATTACK series for shortest path manipulation
  - **PathAttackLP**: Linear Programming-based optimal edge cutting
  - **PathAttackGreedy**: Greedy-based efficient edge cutting
  - **NaiveEdgeCut**: Baseline naive edge cutting algorithm
  - **EigenScoreCut**: Eigen score-based edge cutting algorithm
- **Higher-Order Structure Dismantling**:
  - **BPDH**: Belief propagation-guided higher-order dismantling (targets k-cores)
  - **BPDH_Accurate**: More accurate variant with actual k-core testing
- **Deep Learning Algorithms**: SHEAR (Deep reinforcement learning)
- **Basic Framework**: Edge selector abstraction and extension interface
- **Extensible**: Supports custom edge selection algorithms

#### Spatial Network Selectors
- **Disintegration Circle Model**: Tabu Search optimization for circle placement
- **Region Centrality**:
  - **RSD**: Recalculated Sum of Degrees (adaptive greedy)
  - **RSE**: Recalculated Sum of Edges (adaptive greedy)
- **GA-SNDHC**: Genetic Algorithm with heterogeneous cost constraints
- **Utilities**: Coordinate normalization, circle/region operations, spatial metrics

### 3. Operator Layer

**Primary Responsibility**: Execute specific network modification operations

- `NodeRemovalOperator`: Node removal operations
- `EdgeRemovalOperator`: Edge removal operations
- **Extensibility**: Supports custom operation types

### 4. Evaluator Layer

**Primary Responsibility**: Quantitative evaluation of dismantling effectiveness

#### Network Metrics
- **Connectivity Metrics**: LCC size, number of connected components
- **Efficiency Metrics**: Global efficiency, average path length  
- **Structural Metrics**: Average clustering coefficient

#### Evaluation Strategies
- **Relative Change Strategy**: Calculate percentage changes
- **Absolute Value Strategy**: Calculate absolute numerical differences

### 5. Utils Layer

**Primary Responsibility**: Provide auxiliary functions and performance optimization

- **Early Stopping Mechanisms**: Optimize algorithm convergence control
- **Performance Tools**: Monitoring and optimization support
- **Extension Space**: Reserved for additional tool functionality

## Data Flow Architecture

```
Input Network (NetworkX Graph)
    ↓
Selector
    ↓ 
Selected Elements (Nodes/Edges)
    ↓
Operator
    ↓
Dismantled Network (Modified Graph)
    ↓
Evaluator
    ↓
Evaluation Results (Metrics)
```

## Usage Patterns

### 1. Basic Usage Pattern
```python
# Create dismantler
dismantler = NetworkDismantler(selector=selector, operator=operator)

# Execute dismantling
result_graph, removed_elements = dismantler.dismantle(G, num_elements)

# Evaluate effectiveness
evaluator = DismantlingEvaluator(metrics, strategy)
results = evaluator.evaluate(original_graph, result_graph)
```

### 2. Strategy Comparison Pattern
```python
# Compare multiple strategies
dismantlers = [dismantler1, dismantler2, dismantler3]
comparison = DismantlingEvaluator.compare_strategies(G, dismantlers, num_elements, evaluator)
```

### 3. Custom Extension Pattern
```python
# Custom selector
class MySelector(ElementSelector):
    def select(self, G, num_elements):
        # Implement custom selection logic
        pass

# Custom evaluation metric
class MyMetric(EvaluationMetric):
    def compute(self, G):
        # Implement custom metric calculation
        pass
```

## Performance Characteristics

### Algorithm Complexity Comparison
| Selector Type | Time Complexity | Space Complexity | Suitable Scale | Notes |
|---------------|-----------------|------------------|----------------|-------|
| Degree | O(n) | O(n) | Large-scale | Fastest |
| CollectiveInfluence | O(n²) | O(n) | Medium-large | Good balance |
| GND | O(n²) | O(n) | Medium | Quality focused |
| Betweenness | O(n³) | O(n²) | Small-medium | Accurate but slow |
| GDM | O(n³) | O(n²) | Small | High quality |
| MinSum | O(varies) | O(n²) | Medium | Parameter dependent |
| FINDER | O(varies) | O(model size) | Any | Requires training |
| BruteForce | O(C(n,k)) | O(n) | Very small | Optimal but exponential |
| **PathAttackLP** | **O(m³)** | **O(m²)** | **Small-medium** | **Optimal but LP-based** |
| **PathAttackGreedy** | **O(m²)** | **O(m)** | **Medium-large** | **Efficient greedy** |
| **NaiveEdgeCut** | **O(m²)** | **O(m)** | **Medium** | **Simple baseline** |
| **EigenScoreCut** | **O(m²)** | **O(m)** | **Medium** | **SVD-based** |
| **SHEAR** | **O(varies)** | **O(model size)** | **Any** | **Deep RL-based** |

### Scalability Considerations
- **Horizontal Scaling**: Support parallel computing and distributed processing
- **Vertical Scaling**: Optimize algorithm implementation and memory usage
- **Functional Scaling**: Modular design facilitates adding new functionality

## Application Domains

1. **Network Science Research**: Network robustness and vulnerability analysis
2. **Network Security**: Critical node protection and attack strategy analysis  
3. **Infrastructure**: Transportation and power network optimization
4. **Social Networks**: Influence analysis and information propagation control
5. **Bioinformatics**: Protein networks and gene regulatory network analysis

## Future Development Directions

1. **Algorithm Enrichment**: Add more advanced selection algorithms
2. **Performance Optimization**: GPU acceleration and parallel computing support
3. **Visualization**: Integrate network visualization and result presentation
4. **Machine Learning**: Deep learning method integration
5. **Big Data Support**: Ultra-large-scale network processing capabilities
