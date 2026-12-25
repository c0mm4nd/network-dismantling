# Network Dismantling Framework Architecture Overview

## Framework Introduction

The library operates on NetworkX graphs. A selector chooses elements, an operator applies the removal to a copy, and an evaluator compares the residual graph with the original. For the full list of methods and their objectives, see the [algorithm catalog](README.md#algorithm-catalog) and [method guide](docs/methods.md).

## Architecture Layers

| Layer | Public entry point | Contract |
|---|---|---|
| Discovery | [registry](network_dismantling/registry.py) | Find selectors by element, objective, graph type and training or checkpoint requirements. |
| Composition | [NetworkDismantler](network_dismantling/dismantler.py) | Call `selector.select(graph, budget=k)`, pass its output to `operator.operate`, then return the residual graph and selected elements. |
| Selection | [ElementSelector](network_dismantling/selector.py) | Return node identifiers or endpoint pairs for a compatible operator. Some paper protocols use a separate entry point. |
| Removal | [operators](network_dismantling/operators/) | `NodeRemovalOperator` removes vertices and incident edges. `EdgeRemovalOperator` keeps isolated vertices. |
| Evaluation | [evaluators](network_dismantling/evaluators/) | Compute named metrics with an absolute or relative strategy. |
| Experiments | [benchmarks](benchmarks/) | Reproduce paper-specific inputs, budgets and measurements from a source checkout. |

## Module Function Details

### Selector discovery

`registry.list()` and `registry.describe(name)` read metadata without importing model code. `registry.resolve(name)` loads the class. `registry.create(name, **kwargs)` calls its constructor, which may start training. The catalog includes optional methods even when their dependencies are absent. The `directed` filter identifies specialized directed methods. The `weighted` filter identifies explicit edge length or cost support. Check the method guide for parameter-dependent behavior.

```python
from network_dismantling import NetworkDismantler, registry

assert "SHEAR" in registry.list(element="edge", supports_checkpoint=True)
assert registry.describe("SHEAR").dependencies == ("ml",)
model = NetworkDismantler(registry.create("GirvanNewman"))
```

The dismantler infers standard removal from `element_kind`. A conflicting operator raises `TypeError` before selection. For custom behavior, pass an explicit operator. A custom selector can join the process-local catalog with `registry.register(MySelector, objective="connectivity")` and leave with `registry.unregister("MySelector")`. Built-in names and aliases are reserved.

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

`AvgPathLengthMetric` measures paths inside the largest connected component. Use `SLCCSizeMetric` for the second-largest component, `GSCCSizeMetric` or `GWCCSizeMetric` for directed components and `StronglyConnectedPairsMetric` for unordered mutually reachable pairs. `KCoreSizeMetric(k)` and `KTrussSizeMetric(k)` count surviving vertices. `CycleRankMetric` measures independent cycles. The `Removed Nodes` entry is zero for edge cuts. Use the length of the returned cut list to measure the edge budget.

### Removal curves

`model.run(G, budget, metrics=..., record_curve=True)` selects once. Its `DismantlingResult` contains `residual`, `removed`, `metrics`, `curve`, `removed_nodes` and `removed_edges`. Counts measure graph differences, so node removals also count incident edge losses. `metrics` holds final absolute values. Supply metric instances or names from this table. The first name in each row is the default.

| Graph | Metric names |
|---|---|
| Undirected | `lcc`, `slcc`, `components`, `efficiency`, `cycle_rank`, `avg_path_length`, `avg_clustering` |
| Directed | `gscc`, `gwcc`, `strong_pairs` |

Curves require standard removal on simple graphs. To reuse a saved order, pass it to `removal_curve`. Index zero describes the original graph. Index i describes the graph after i unit-cost cuts. Some algorithms optimize a set jointly, so a prefix can differ from a fresh run at that budget.

```python
import networkx as nx
from network_dismantling.evaluators import removal_curve

graph = nx.path_graph(4)
curve = removal_curve(graph, [1, 2])
assert curve.sizes == (4, 2, 1)
assert curve.target_count(0.5) == 1
assert curve.target_count(0.5, strict=True) == 2
assert curve.auc() == 3 / 16
```

- `sizes` records the largest component and `pairs` counts unordered pairs within components. Directed curves default to strong connectivity. Pass `connectivity="weak"` for weak components.
- `lcc_ratio` divides sizes by the original node count. `target_count` returns the first prefix at or below a fraction, or `None` if unreached. The strict option excludes equality.
- `auc()` sums post-cut ratios divided by the original number of removable elements. Choose `rule="left"` or `rule="trapezoid"` for other integration rules. `aoc()` is the area above the curve through the observed removal fraction. Both areas stop at the actual last cut.
- `schneider_r()` requires a full undirected node order and equals the sum of post-cut sizes divided by N². `anc()` requires a full undirected edge order (`element="edge"`) and averages post-cut pair counts relative to the initial count. Empty orders and zero initial pair counts give zero for the corresponding complete-order metric.

Paper-specific benchmarks retain their stopping rules, cost models and integration conventions, including Simpson integration where applicable. See the [validation report](docs/validation.md).

## Usage Patterns

### Strategy comparison

The following example compares two selectors on the same graph. When dismantlers share a class, the result keys include the stable selector ID used in benchmark results. Repeated selectors get suffixes such as `#2`. A unique dismantler class retains its class name as the key.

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
from network_dismantling import EvaluationMetric
from network_dismantling.node_selectors import NodeSelector
from network_dismantling.selector import validate_budget

class IsolatesFirst(NodeSelector):
    def select(self, G, budget):
        budget = validate_budget(budget)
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
