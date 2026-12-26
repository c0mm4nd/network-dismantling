# Changelog

## [0.2.0b2](https://github.com/c0mm4nd/network-dismantling/releases/tag/v0.2.0b2) · Beta 2

[PyPI beta](https://pypi.org/project/network-dismantling/0.2.0b2/) · [Source code](https://github.com/c0mm4nd/network-dismantling/tree/v0.2.0b2)

- Fix the pinned BG graph download for the DNE benchmark.

- Support NumPy 2 across Python 3.10–3.13 and igraph 1.0 in the
  benchmark extra. Keep NumPy 1 support on Python 3.10–3.12.
- Use PyTorch 2.14.1 in the benchmark lock to reproduce the archived
  CoreGDM and SHEAR removal orders. The wheel also supports PyTorch 2.15.
- Refresh the dependency lock for Python 3.10–3.13. The `ml` extra now
  requires PyTorch 2.13–2.15. PyTorch 2.16 removed `torch.jit.script`,
  which PyG 2.8.1 calls at import time. Use Python 3.11 or later for ML
  to get the newer `filelock` releases.
- Build the API guide with Python 3.13, Sphinx 9.2 and Docutils 0.23.
  The [build instructions](docs/releasing.md#api-documentation) cover
  the separate documentation environment.

## [0.2.0b1](https://github.com/c0mm4nd/network-dismantling/releases/tag/v0.2.0b1) · Beta 1

[PyPI beta](https://pypi.org/project/network-dismantling/0.2.0b1/) · [Source code](https://github.com/c0mm4nd/network-dismantling/tree/v0.2.0b1)

### Installation

- Install `network-dismantling[ml]==0.2.0b1` for
  the ten learning selectors. The base package drops PyTorch, PyG, scikit-learn,
  Matplotlib and Gurobi. Use `.[benchmark]` for ML plus igraph or `.[all]`
  for benchmarks and the optional OpenAI integrations.

### Python API

- Filter metrics by research context with `available_metrics(scope="nd")`
  and inspect primary sources with `metric_evidence`. The [protocol guide](docs/evaluation.md)
  distinguishes raw connected pairs from pair connectivity and documents
  `critical_fraction`, `simpson_auc`, `tad_auc` and strict targets in `compare`.

- Discover built-in objectives with `available_metrics` and measure graphs
  with `evaluate_metrics`. New objectives cover hop limits, spectral radius,
  residual counts, directed efficiency and reachability.
- Record sampled `curve_metrics` in `run` or replay a saved order with
  `removal_curve`. Support fixed node or edge costs, weak connectivity and
  thresholds relative to the initial largest component.
- Run [independent trials](ARCHITECTURE.md#independent-trials) with
  `experiments.compare` and export trial, summary and curve tables to CSV or JSON.

- `registry` lists and describes selectors without loading their implementations.
  Explicit imports retain legacy names. Wildcard imports omit unavailable ML methods.
- `NetworkDismantler(selector)` infers the removal operator. Conflicting declared
  element types fail early. `DismantlingStrategy` is now a plain abstract base.
  Custom strategies relying on PyTorch module methods must inherit from and
  initialize `torch.nn.Module` explicitly.
- `run` returns a `DismantlingResult` with final metrics and an optional curve.
  `dismantle` keeps its tuple return. New metrics cover directed connectivity,
  second-largest components, cycles, cores and trusses. See the
  [curve definitions](ARCHITECTURE.md#removal-curves) for areas, R and ANC.

- Call `selector.select(G, budget=5)`, `dismantler.dismantle(G, budget=5)` or
  `DismantlingEvaluator.compare_strategies(G, models, budget=5, evaluator=ev)`.
  Positional calls and the former keywords still work. Supplying both names
  for one argument raises `TypeError`. Negative budgets now raise `ValueError`.
  Zero returns an empty selection.
- Use `MinSum().dismantling_set(G)` for the variable-size order. Direct
  `select(G)`, `select(G, 0)` and `select(G, num_nodes=0)` retain that behavior.
  Use `select(G, budget=0)` for an empty list.
- Import `LGD_NA`, `BPDHAccurate`, `DCRS`, `SHEAR`, `PathAttackLP`,
  `PathAttackGreedy`, `EigenScoreCut` and `NaiveEdgeCut` from the appropriate
  selector packages. The DCRS network remains at `node_selectors.dcrs.DCRS`.
  Optional integrations use `LLMNode` and `LLMEdge` in their respective modules.
- Prefer `seed`, `max_iterations` and `target_fraction` for the corresponding
  options. The [migration tables](docs/conventions.md#migrating-existing-names)
  list the old spellings, including the corrected global efficiency module
  and temporal removal operator. Previous imports and keywords are deprecated
  aliases with no scheduled removal. Wildcard imports expose one spelling per
  algorithm. Existing CSV identifiers and evaluation labels remain stable.

## [0.1.0](https://github.com/c0mm4nd/network-dismantling/releases/tag/v0.1.0) · 2026-12-23

[PyPI distribution](https://pypi.org/project/network-dismantling/0.1.0/) · [Source code](https://github.com/c0mm4nd/network-dismantling/tree/v0.1.0)

### Upgrading from 0.0.1

- Use Python 3.10–3.13. Python 3.13 requires NumPy 2.1 or later in the 2.x series. The other supported interpreters use NumPy 1.x.
- Use `pip install "network-dismantling[llm]"` for the optional OpenAI selectors. Invalid selections emit a warning and fall back to degree or edge betweenness. The node selector sends node and edge attributes to the provider.
- When comparing multiple instances of the same dismantler class, read keys such as `NetworkDismantler/Degree` and `NetworkDismantler/Degree #2`. A single instance retains the original class key.
- Empty graphs yield zero for the built-in metrics. A relative change from zero to a nonzero value yields NaN. Handle it before exporting strict JSON.

### Methods and validation

- The [catalog](README.md#algorithm-catalog) covers 57 selectors across undirected, directed, spatial and edge removal tasks. See the [architecture guide](ARCHITECTURE.md) for the budget and output of each spatial interface.
- The wheel includes the MIND policy and six locally trained SHEAR checkpoints. See the [method guide](docs/methods.md) for external weights and training requirements.
- [Validation](docs/validation.md) includes small-graph checks for all 57 selectors and literature comparisons for 49. The report identifies missed targets, local variants and differences in training or input preparation.
- Run the [examples](examples/README.md) and benchmarks from a source checkout. The distributions contain the library, bundled weights and license notices.

## 0.0.1

Initial [PyPI release](https://pypi.org/project/network-dismantling/0.0.1/).
