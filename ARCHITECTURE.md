# Network Dismantling Framework Architecture Overview

## Framework Introduction

The library operates on NetworkX graphs. A selector chooses elements, an operator applies the removal to a copy, and an evaluator compares the residual graph with the original. For the full list of methods and their objectives, see the [algorithm catalog](README.md#algorithm-catalog) and [method guide](docs/methods.md).

## Architecture Layers

| Layer | Public entry point | Contract |
|---|---|---|
| Composition | [NetworkDismantler](network_dismantling/dismantler.py) | Call `selector.select(graph, budget=k)`, pass its output to `operator.operate`, then return the residual graph and selected elements. |
| Selection | [ElementSelector](network_dismantling/selector.py) | Return node identifiers or endpoint pairs for a compatible operator. Some paper protocols use a separate entry point. |
| Removal | [operators](network_dismantling/operators/) | `NodeRemovalOperator` removes vertices and incident edges. `EdgeRemovalOperator` keeps isolated vertices. |
| Evaluation | [evaluators](network_dismantling/evaluators/) | Compute named metrics with an absolute or relative strategy. |
| Experiments | [benchmarks](benchmarks/) | Reproduce paper-specific inputs, budgets and measurements from a source checkout. |

## Module Function Details

### Node and edge selection

[Node selectors](network_dismantling/node_selectors/) include static rankings, adaptive heuristics, exact search and learned policies. A fixed number of cuts and a target component size answer different questions. For example, use `CoreHD().dismantling_set(graph, target_fraction=0.01)` to ask how many vertices need to be removed.

[Edge selectors](network_dismantling/edge_selectors/) return endpoint pairs. Compare methods using the intended objective. A fragmented graph can still contain cycles, and a forest can have a large connected component. For PATHATTACK, check that the protected path is the unique shortest path after the cuts.

### Directed and spatial networks

[Directed selectors](network_dismantling/directed/) preserve arc orientation. For TAD, measure the largest strongly connected component. StrongPairGreedy targets mutually reachable pairs. DNE and DNE_MF use random walks. The built-in undirected component metrics assume an undirected graph.

[Spatial selectors](network_dismantling/spatial/) read normalized two-dimensional coordinates from the `pos` node attribute by default. The [spatial tutorial](examples/05_spatial_networks.py) uses the following paper-specific interfaces.

| Method | Call | Output |
|---|---|---|
| RegionCentralityRSD | `select_circles(graph)` | Vertices in the selected circles |
| RegionCentralityRSE | `select_edges(graph)` | Edges intersecting the circles |
| DisintegrationCircleModel | `select_lcc(graph)` | Vertices covered by the tabu search placement |
| GA_SNDHC | `optimize_regions(graph)` | Grid indices and covered vertices. Overlapping circles are charged separately. |

### Evaluation

`AbsoluteValueStrategy` reports residual values and the node count removed. `RelativeChangeStrategy` reports `(after - before) / before` and the fraction of nodes removed. An unchanged zero gives zero. A nonzero value reached from zero gives NaN. Built-in metrics return zero on an empty graph.

`AvgPathLengthMetric` measures paths inside the largest connected component. The other built-in metrics report its size, the number of components, mean clustering and global efficiency. The `Removed Nodes` entry is zero for edge cuts. Use the length of the returned cut list to measure the edge budget.

## Usage Patterns

### Strategy comparison

The following example compares two selectors on the same graph. When dismantlers share a class, the result keys include the selector name. Repeated selectors get suffixes such as `#2`. A unique dismantler class retains its class name as the key.

```python
import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.evaluators import (
    AbsoluteValueStrategy, DismantlingEvaluator, LCCSizeMetric,
)
from network_dismantling.node_selectors import Betweenness, Degree
from network_dismantling.operators import NodeRemovalOperator

graph = nx.barbell_graph(4, 3)
strategies = [
    NetworkDismantler(selector, NodeRemovalOperator())
    for selector in (Degree(), Betweenness())
]
evaluator = DismantlingEvaluator([LCCSizeMetric()], AbsoluteValueStrategy())
results = evaluator.compare_strategies(graph, strategies, budget=1, evaluator=evaluator)
assert results["NetworkDismantler/Degree"]["LCC Size"] == 7
assert results["NetworkDismantler/Betweenness"]["LCC Size"] == 5
```

### Custom extensions

A selector implements `select`. An evaluation metric supplies both `name` and `compute`.

```python
import networkx as nx
from network_dismantling import ElementSelector, EvaluationMetric

class IsolatesFirst(ElementSelector):
    def select(self, G, budget):
        if isinstance(budget, bool) or not isinstance(budget, int):
            raise TypeError("budget must be an integer")
        if budget < 0:
            raise ValueError("budget must be non-negative")
        return list(nx.isolates(G))[:budget]

class EdgeCountMetric(EvaluationMetric):
    @property
    def name(self):
        return "Remaining edges"

    def compute(self, G):
        return G.number_of_edges()

graph = nx.path_graph(3)
graph.add_node(3)
assert IsolatesFirst().select(graph, 1) == [3]
assert EdgeCountMetric().compute(graph) == 2
```

## Performance Characteristics

The [Performance Guide](README.md#performance-guide) reports measured times, graph sizes and the removal budget. Use the same objective, input graph and stopping rule when comparing methods.

- Static Degree ranks once. AdaptiveDegree updates after each cut. Increasing the budget changes their relative cost.
- BruteForce searches up to its depth and budget limits, then falls back to adaptive degree if it finds no feasible cut. PATHATTACK LP uses rounding. Check feasibility before interpreting either result.
- MIND and SHEAR have [bundled weights](docs/methods.md). FINDER, GDM and CoreGDM can use external checkpoints. Report training and checkpoint loading separately from selection time.

See [validation](docs/validation.md) for small-graph optima, literature comparisons and known shortfalls.
