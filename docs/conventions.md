# Naming and public API conventions

Use these rules for new code and for reviewing changes to the framework.
The [quick start](../README.md#quick-start) and [architecture guide](../ARCHITECTURE.md)
use the development checkout. The [changelog](../CHANGELOG.md#unreleased)
summarizes the changes since **v0.1.0**.

## Naming an algorithm

Use the paper's spelling in prose. In Python, preserve the boundaries between
independent abbreviations. A hyphen between two uppercase abbreviations becomes
an underscore. Keep a single established acronym intact.

| Kind | Python spelling | Examples |
|---|---|---|
| Single acronym | Retain the published capitalization | `MIND`, `FINDER`, `GND` |
| Independent uppercase abbreviations | Separate them with `_` | `GASC_BA`, `GASC_CM`, `GA_SNDHC`, `DNE_MF` |
| Acronym and ordinary word | Join the parts directly | `CoreGDM`, `MultiplexHDA`, `BPDHAccurate` |
| Ordinary words | Use PascalCase | `AdaptiveDegree`, `CommunityBridge` |
| Established mixed case | Preserve recognizable word boundaries | `DomiRank`, `NetShield`, `CoreHD` |

For example, write **GASC-BA** in a paper summary, `GASC_BA` in a Python
example and `gasc.py` for the module shared with `GASC_CM`. Avoid `GASCBA`
and `GASCCM`. Use the [method guide](methods.md) to distinguish a paper's
method from a local variant or baseline.

### Framework names

| Object | Convention | Example |
|---|---|---|
| Distribution and Python package | Hyphen on PyPI, underscore in imports | `network-dismantling`, `network_dismantling` |
| Modules, functions, methods and variables | `snake_case`, leading underscore for private helpers | `greedy_core_cut.py`, `select_edges`, `_grid.py` |
| Selector bases | End in `Selector` | `ElementSelector`, `NodeSelector`, `EdgeSelector` |
| Concrete algorithm | Use the algorithm name without a redundant `Selector` suffix | `Degree`, `GirvanNewman` |
| Removal operator | End in `RemovalOperator` | `EdgeRemovalOperator` |
| Metric and evaluation strategy | End in `Metric` and `Strategy` respectively | `LCCSizeMetric`, `RelativeChangeStrategy` |
| Module constants | `UPPER_SNAKE_CASE` | `DEFAULT_SEED` |

Use the shared selector bases for node and edge selection, including directed
and spatial implementations. Choose the base by what the standard `select`
method returns. Keep optional integrations importable without loading their
dependencies during a normal package import.

## Calling a selector

### Released API in v0.1.0

Across the 57 selectors in the [catalog](../README.md#algorithm-catalog), the
portable form for a **positive** budget is `selector.select(G, k)`. The keyword
depends on the implementation.

| Entry point | Budget keyword in v0.1.0 |
|---|---|
| 43 node, directed and spatial selectors | `num_nodes` |
| 13 edge selectors | `num_edges` |
| `DCRSSelector` and the generic `ElementSelector` interface | `num_elements` |
| `NetworkDismantler.dismantle` | `num_elements` |
| `DismantlingEvaluator.compare_strategies` | `num_nodes_to_remove` |

### Development API

Use `G` for the input graph and `budget` for the maximum number of elements
to select. Support both positional and keyword calls. Preserve positional
order when migrating the following interfaces.

| Call | Result |
|---|---|
| `selector.select(G, budget=k)` | Ordered list of node IDs or edge pairs |
| `operator.operate(G, elements)` | Residual graph copied from the input |
| `dismantler.dismantle(G, budget=k)` | `(residual_graph, selected_elements)` |
| `dismantler.run(G, budget=k, metrics=names, record_curve=True)` | `DismantlingResult` with residual graph, cuts, metrics, counts and optional curve |
| `available_metrics(scope="nd")` | Named metrics with a matching dismantling study. Use `directed=True` for directed graphs. |
| `metric_evidence(name)` | Research context, source link, location and interpretation |
| `evaluate_metrics(G, metrics)` | Absolute values keyed by built-in names or metric instance names |
| `removal_curve(G, removed, metrics=names, sample_every=k)` | Full connectivity series and sampled additional metrics |
| `evaluator.evaluate(original_graph, dismantled_graph)` | Mapping from metric names to values |
| `DismantlingEvaluator.compare_strategies(G, dismantlers, budget=k, evaluator=evaluator)` | One result per strategy in input order |

- Accept an integer budget. Raise `ValueError` for a negative value. Return
  an empty selection for zero or an empty candidate set.
- Return at most `budget` distinct eligible elements. Document early stopping
  and any restrictions on graph type, labels, weights or coordinates.
- Leave the input graph unchanged. Preserve node IDs and directed edge
  orientation. Use built-in generics such as `list[Hashable]` and
  `list[tuple[Hashable, Hashable]]` for general labels. Annotate narrower
  types only when the implementation requires them.
- Keep paper-specific stopping rules and cost units explicit. For example,
  `CoreHD.dismantling_set` targets a component size, `RegionCentralityRSE.select_edges`
  returns intersecting edges, and `GA_SNDHC.optimize_regions` returns grid
  indices and covered vertices. A circle budget can cover many vertices.

**Compatibility case.** In v0.1.0, `MinSum.select(G, 0)` and `MinSum.select(G)`
request the full dismantling order. Use `MinSum.dismantling_set(G)` to request
that order explicitly. Both older calls and `num_nodes=0` still work.
The explicit `budget=0` and the dismantler's zero budget select nothing.

### Parameters and documentation

| Meaning | Preferred name | Boundary |
|---|---|---|
| Random seed | `seed` | Preserve the existing generator and default when migrating `random_state`. |
| Iteration limit | `max_iterations` | Keep epochs, generations and training steps distinct. |
| Relative component size | `target_fraction` | Document the denominator and whether the cutoff is strict. Use a separate name for an absolute count. |
| Published checkpoint | `checkpoint` | Describe the expected format. FINDER's local `model_path` and author `checkpoint` load different models. |

Write public docstrings in English. State the objective, budget unit, return
order, stopping condition and side effects such as training or downloading
weights. Map paper symbols to parameters and cite the paper or author code.
Preserve the equations, defaults, preprocessing assumptions and weights during
a naming change.

## Migrating existing names

The development checkout exports the names in the right column. Earlier
spellings remain available through explicit imports. Benchmark rows and
evaluator result keys retain their original identifiers.

| v0.1.0 | Development checkout |
|---|---|
| `GASC_BA`, `GASC_CM`, `GA_SNDHC`, `DNE_MF` | Unchanged |
| `LGDNA` (LGD-NA) | `LGD_NA` |
| `node_selectors.lgdna` | `node_selectors.lgd_na` |
| `BPDH_Accurate` | `BPDHAccurate` |
| `DCRSSelector`, `SHEARSelector` | `DCRS`, `SHEAR` |
| `PathAttackLPSelector`, `PathAttackGreedySelector` | `PathAttackLP`, `PathAttackGreedy` |
| `NaiveEdgeCutSelector`, `EigenScoreCutSelector` | `NaiveEdgeCut`, `EigenScoreCut` |
| Optional `LLMNodeSelector`, `LLMEdgeSelector` | `LLMNode`, `LLMEdge` in the corresponding `llm` modules |
| `evaluators.global_effiency` | `evaluators.global_efficiency` |
| `TemporalNodeNeighborEgdesRemovalOperator` | `TemporalNodeNeighborEdgesRemovalOperator` |

| Entry point | Earlier parameter | Current parameter |
|---|---|---|
| `MHRL`, `AMH`, `CEP` | `random_state` | `seed` |
| `FitnessCentrality`, `MinSum` | `max_iter` | `max_iterations` |
| `ExplosiveImmunization` | `num_iterations` | `max_iterations` (legacy deterministic trial count) |
| `MinSum` | `T`, `tree_break_threshold_C`, `rg_target_C` | `time_horizon`, `tree_break_size`, `reinsertion_size` |
| `CoreHD.dismantling_set`, `target_count`, `reinsert` | `fraction` | `target_fraction` |
| `BruteForce`, `CEP`, FINDER's `NetworkEnvironment` | `target_size_ratio`, `dismantling_threshold`, `target_lcc_ratio` respectively | `target_fraction` |
| `TileDamage.select_tiles` | `num_tiles` | `budget` in whole tiles |
| `AcquaintanceImmunization.select_sparse`, `BruteForce.greedy_fallback` | `num_nodes` | `budget` in vertices |

For CoreHD, BruteForce and the removal-curve helpers, the maximum component
size is inclusive and relative to the original node count. CEP splits groups
above that fraction of the original graph. FINDER's environment uses an
inclusive fraction of the initial largest component. MIND uses a strict
cutoff relative to the original node count when the fraction is positive.

### Evidence for new metrics

Record the observable, graph type, denominator, and a primary source with a figure, equation or code location in the [metric guide](evaluation.md). Use `nd` only for a matching dismantling evaluation. Keep related tasks and diagnostics discoverable under their own scopes. Test threshold equality and endpoints for each curve protocol. A related paper, an input feature or a similarly named statistic alone does not establish an ND evaluation.

### Migration checklist

1. **Check for collisions.** The [DCRS module](../network_dismantling/node_selectors/dcrs.py)
   already defines a neural network called `DCRS`. A package-level selector
   alias can coexist with that module-level model. Preserve the model's import
   path and checkpoint compatibility.
2. **Keep existing callers working.** Preserve positional calls, explicit
   imports, old module paths and keyword aliases. Raise `TypeError` when a
   caller supplies both an old and a new name for the same argument. Announce
   deprecations and migration examples in the [changelog](../CHANGELOG.md)
   before removing any public spelling.
3. **Count each algorithm once.** The [coverage runner](../benchmarks/coverage.py)
   uses `registry.list(builtins_only=True)`. Add one `SelectorInfo` per
   implementation to the [registry](../network_dismantling/registry.py).
   Run `python -m scripts.generate_exports` and commit the updated type stubs.
   Keep legacy names in `aliases`. Preserve benchmark IDs, historical CSV keys and
   evaluator result labels when introducing aliases.
4. **Verify each migration.** Test old and new imports and calls, boundary
   budgets, return types and input preservation. Compare outputs on the same
   graphs with the same seeds and weights. Run the [quality checks](validation.md#running-the-checks)
   without relaxing existing thresholds.
5. **Commit one method at a time.** Include its aliases, tests, examples,
   catalog and API documentation in the same commit. Keep shared framework
   changes separate from method changes.
