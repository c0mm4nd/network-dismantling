# Evidence for dismantling metrics

A residual graph statistic, the stopping rule and the way a curve is integrated are separate choices. Record all three when comparing results with a paper. The labels below refer to the **observable**. A paper may normalize that observable or use it only as a secondary check.

- `nd` identifies a matching statistic used in a network dismantling study.
- `related` identifies an adjacent problem, such as critical node detection or network vulnerability, or an intermediate quantity in its evaluation.
- `diagnostic` identifies a utility without a matching ND evaluation verified here. This label makes no claim about all published work.

```python
from network_dismantling.evaluators import available_metrics, metric_evidence

assert available_metrics(directed=True, scope="nd") == ("gscc", "gwcc")
assert metric_evidence("efficiency").scope == "nd"
assert metric_evidence("efficiency", directed=True).scope == "related"
```

Omit `scope` to see every named key. For a parameterized metric, call `metric_evidence` with an instance. Automatic attribution covers the exact built-in classes only.

## Direct ND evidence

| Observable | Study and location | Interpretation |
|---|---|---|
| `lcc`, `slcc` | [Grassia et al., Fig. 8](https://doi.org/10.1038/s41467-021-25485-8) | Largest and second-largest undirected component sizes. The SLCC peak marks a transition. Use the entire trajectory to locate the peak. |
| `components` | [Wu et al., CEP, Fig. 5B](https://doi.org/10.1016/j.ipm.2025.104295) | Remaining component count after edge cuts, including isolates. A secondary check alongside largest component size. |
| Undirected `efficiency` | [Wandelt et al., Fig. 17](https://doi.org/10.1038/s41598-018-31902-8) | Mean inverse hop distance over distinct remaining vertex pairs, with zero contribution from unreachable pairs. The paper compares trajectories with GCC size. |
| `pair_connectivity` | [Mu et al., pairwise connectivity (PC)](https://doi.org/10.1016/j.physa.2026.132261) | Probability that two distinct remaining vertices belong to the same component. Divide the sum of binomial(component size, 2) by binomial(remaining vertices, 2). We return zero when fewer than two vertices remain. The article is available online for the January 2027 issue. |
| `gscc` | [Liu et al., TAD, Fig. 2a](https://doi.org/10.1038/s41467-026-74467-1) | Largest strongly connected component size. Each pair of vertices in the component is mutually reachable. |
| `gwcc` | [Wu et al., DNE, connectivity criterion after Eq. 9](https://doi.org/10.1016/j.chaos.2025.116404) | Largest weakly connected component size, ignoring arc direction. The paper also measures information flow separately. |
| `KCoreSizeMetric(k)` | [Peng et al., text preceding Eq. 2](https://arxiv.org/abs/2401.10028) | Count surviving k-core vertices across all components. For the paper's edge-cut fraction divide this count by the original vertex count. The full criterion also constrains the GCC and other orders. |

For example, removing the second vertex on a four-vertex path leaves three vertices with one connected pair. The raw count is 1 and PC is 1/3. Removing the isolated vertex next raises PC to 1 even though no new connection was formed. PC alone cannot establish that one ranking fragments a graph sooner.

## Curve protocols

Let N and M denote original vertex and edge counts. Let S(i) be the selected component size after i removals. Index 0 denotes the intact graph. Smaller areas under the component curve favor faster fragmentation, provided the compared runs use the same denominator, axis and horizon.

| Protocol | Calculation in this package | Evidence and limits |
|---|---|---|
| Node robustness R | `curve.schneider_r()` uses sum of S(i) for i from 1 to N, divided by N². | [Huang et al., Eq. 5](https://doi.org/10.1038/s42005-023-01483-8) and [Wandelt et al., Eq. 1](https://doi.org/10.1038/s41598-018-31902-8). Requires a complete undirected node order. |
| Edge critical fraction and R | `curve.critical_fraction(gamma, strict=True)` gives the first i/M with S(i) < gamma N. `curve.auc()` on a complete edge order gives the sum of post-cut sizes divided by MN. | [Wu et al., CEP, Eqs. 1–2](https://doi.org/10.1016/j.ipm.2025.104295). The separate [Grid benchmark](../benchmarks/cep.py) stops at the inclusive threshold and reports a partial area. |
| Strict 10% Simpson AUC | `curve.simpson_auc()` integrates post-cut LCC/N at spacing 1/N up to and including the first sample strictly below 0.1. It returns `None` if unreached. | [Adler et al., Section 4.1 and Table 17](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ab9f9cfe97da3665e08f50ade9f8c4d6-Abstract-Conference.html). The [College Messages replay](../benchmarks/geometry.py) fixes the horizontal scale. [MIND comparisons](../benchmarks/mind.py) instead use unit spacing and report ratios. |
| TAD AUC | `curve.tad_auc()` sums GSCC sizes at indices 0 through N−1 and divides by N². | [Liu et al., author code](https://github.com/GavinHust/TAD/blob/b1e2ebb49012d2bfed45912801df9914a9b22499/Code/draw_real.py#L446). Requires a complete directed node order with strong connectivity. |
| DNE connectivity R | `removal_curve(G, order, connectivity="weak").auc()` on a complete node order averages post-cut GWCC/N. | [Wu et al., connectivity after Eq. 9](https://doi.org/10.1016/j.chaos.2025.116404). A final `gwcc` metric alone does not select the curve's connectivity. |
| Heterogeneous costs | `curve.target_cost(gamma)` gives the sum spent at the first inclusive crossing. `curve.auc(axis="cost")` weights each post-cut LCC/N by the cut cost divided by all original costs. | [Ren et al., Fig. 5](https://doi.org/10.1073/pnas.1806108116) evaluates cost at a target. [FINDER_ND_cost, author code](https://github.com/fanchangjun/FINDER/blob/dde6f724abca765a2b8eba418cb7f40ccefb4629/code/FINDER_ND_cost/src/lib/utils.cpp#L107-L145) supports the weighted area for complete undirected node orders. Edge costs and partial areas are framework extensions. |

`experiments.compare` records the observed post-cut area in `auc` even if a method stops early. Its `target_rule` column records the inequality. Choose `strict=True` for a strict target. For a different integration protocol, call the named method on each `trial.curve`. Sample spacing for expensive additional metrics leaves the complete component trace intact.

The [protocol tests](../tests/test_nd_protocols.py) replay the three College Messages rules against Table 17 and compare six small TAD graphs with the released arrays when the benchmark cache is enabled. On `net_green_eggs` the saved local order differs from the reference at five prefixes. The same-order computation agrees with independent deletion. The two AUC values are 0.0464 locally and 0.0460 for the authors. See the [full validation report](validation.md#tad).

## Adjacent objectives and diagnostics

| Observable | Evidence and scope |
|---|---|
| `connected_pairs` | [FINDER_CN, author code](https://github.com/fanchangjun/FINDER/blob/dde6f724abca765a2b8eba418cb7f40ccefb4629/code/FINDER_CN/src/lib/utils.cpp#L106-L144) uses the raw count in the critical-node objective and normalizes by the original possible pairs. PC above uses surviving possible pairs. |
| `DistancePairsMetric(cutoff)` | [Salemi and Buchanan](https://doi.org/10.1287/ijoc.2021.1136) minimize surviving unordered pairs within an inclusive hop limit. |
| `strong_pairs` | [Paudel et al.](https://doi.org/10.1145/3228332) minimize mutually reachable pairs across all SCCs. A large GSCC and many smaller SCCs can yield different rankings. |
| `spectral_radius` | [Tong et al., Section 3](https://doi.org/10.1109/ICDM.2010.54) study graph vulnerability. Subtract the residual radius from the original to obtain the drop. The optional weighted variant is a diagnostic here. |
| Undirected `nonisolated_nodes` | [Servedio et al., Section 3.3 and Fig. 5](https://doi.org/10.1088/2632-072x/ada845) use a normalized isolation measure. This count is its numerator in the [local replay](../benchmarks/fitness.py). |
| Directed `efficiency`, `scc_count` | [Directed Criminal Networks, Eq. 15 and Fig. 4](https://doi.org/10.3390/info15020084) study directed disruption. The library uses hop distances over ordered pairs. The study also uses weighted graphs. |
| `KTrussSizeMetric(k)` | [Zhang et al.](https://doi.org/10.1109/TKDE.2018.2880976) measure collapsed followers. Residual truss size is an intermediate count. To count followers exclude vertices selected for removal. |

Budget and graph diagnostics include `nodes`, `edges`, `avg_path_length` on one LCC, `avg_clustering`, `cycle_rank`, `wcc_count`, `reachable_pairs` and directed `nonisolated_nodes`. Selection and runtime statistics describe the experiment.

Two other summaries need special care. `curve.anc()` follows the [SHEAR patent comparison](experiments.md#shear), averaging post-cut pair counts relative to the initial connected pairs over a full edge order. Its numerical reference is [CN115169555A, Table 4](https://patents.google.com/patent/CN115169555A/zh). `curve.aoc()` is a generic complement over the observed span. Reproducing Servedio et al. requires the [separate normalization and integration for each observable](../benchmarks/fitness.py).
