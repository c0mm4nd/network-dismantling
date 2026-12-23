# Changelog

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
