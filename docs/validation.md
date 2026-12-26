# Validation and reproduction

See the [metric evidence guide](evaluation.md) for source locations, denominators, integration rules and the distinction between ND and related objectives.

All **57 public selectors** have a [fixed small-graph quality check](../benchmarks/results/coverage.csv) with an independent minimum and a no-regression bound. The [method table](../benchmarks/results/methods.csv) lists each selector, objective and missed targets. CSV files and parametrized test IDs retain the [v0.1.0 names](conventions.md#migrating-existing-names). The [paper index](coverage.md) also lists papers without implementations.

| Strongest comparison per selector | Selectors | Passing points of this type |
| --- | ---: | ---: |
| Numerical targets from tables or released results | 28 | 206/214 |
| Cost measured by running the authors’ implementation | 5 | 46/46 |
| Estimates read from figures | 16 | 72/76 |
| Inventors’ published patent results | 1 | 4/6 |
| Independent implementation of the same method | 1 | 20/20 |
| Optima certified using a published lower bound | 2 | 15/15 |
| Independent integer optimization | 1 | 14/14 |
| Published vertex labels | 0 | 2/2 |
| Author modules with local driver | 1 | 10/10 |
| Author code for one stage | 0 | 20/20 |
| Worked examples | 0 | 6/6 |
| Independent numerical replay of a local extension | 1 | 36/36 |
| Target borrowed from another method | 1 | 23/24 |

All **57 selectors** have an objective check. **49** have performance targets from a paper table, a released result, author code or a figure estimate. Another eight use different evidence. Only DNE_MF has a matching [BG paper column](#dne). Exact DNE is compared to the mean-field result as a proxy. SHEAR uses a patent, NetShield uses TIGER and CoreGDM runs the authors’ modules under a local driver. StrongPairGreedy and BPDHAccurate use proven bounds. BruteForce uses an independent integer program. MultiscaleEntanglementCentrality is a local extension checked by a second numerical implementation. The [experiment notes](experiments.md#additional-performance-comparisons) describe the limits of each comparison.

Selectors with multiple sources count once under their strongest evidence. For example, GirvanNewman contributes a label check and 15 figure estimates. A method can miss targets even when it has an external reference.

## Published results

Run `python -m benchmarks.check --literature` to check table and release values, whole-method author runs and figure estimates. **324 of 336** points pass the existing tolerances. **41 of 49** selectors meet all their targets in this subset. The [method table](../benchmarks/results/methods.csv) provides `literature_points` and `literature_met`. A blank pass count means no matching reference. The [source classification](../benchmarks/evidence.py) is independent of scores. This filter identifies the source of the target. Differences in data, compute budgets and implementation details can remain.

### Reviewed performance gaps

The following 12 measurements fall short of the published results with the existing inputs and settings. We checked the algorithmic steps listed below against the paper or released code. The checks cover those steps only. We kept the datasets, training runs, parameters and thresholds unchanged. A reported value can be an experimental observation or an estimate read from a figure. Only the two Karate Club minima below have independent optimality certificates.

| Method and experiment | Measured vs reference | Implementation check and limits |
| --- | --- | --- |
| GDM on C. elegans, London, FilmTrust and Figeys | Relative AUC, MIND = 100. In order, 122.23 vs 113.8, 121.79 vs 105.4, 121.50 vs 109.8 and 109.89 vs 103.0 | [Scores and removal orders](../tests/test_grassia.py) match the [released GAT](#gdm-and-explosive-immunization) with the same fixed weights and largest-component rule. This checks inference only. |
| ShapleyCoreCut on Karate Club | Median surviving vertices after 5 and 10 cuts, 16 vs 12 and 15 vs 6 | [Marginal contributions](../tests/test_shapley_core_cut.py) match full core recomputation. [Algorithm 2](https://arxiv.org/pdf/1901.02166#page=4) takes a single top-b set. It misses the [certified optima](experiments.md#shapleycorecut-on-karate-club). |
| TAD on Language at 10% removal | 4 vs 2 vertices in the largest strongly connected component | The [dense ranking replay](../tests/test_tad_replay.py) and the sparse reference solver agree on the full order. Both leave four vertices. The [released curve](#tad) records two. |
| MHRL on Jazz | Schneider R of 0.26783 vs 0.246 | The [forward-deletion test](../tests/test_wu_paper.py) checks operator selection, reward, state transitions, Q updates and acceptance against [Wu et al., Algorithm 2](https://doi.org/10.1088/2632-072X/adfff1). |
| AMH on Fat200 | Schneider R of 0.18613 vs 0.161 | The [same independent test](../tests/test_wu_paper.py) checks success counts, move selection and acceptance against Algorithm 1. The [benchmark](experiments.md#wu-empirical-networks) fixes the number of proposals. The paper matches runtime. |
| BPDH on Email, largest component at most 11 | Edge fraction 0.83122 vs 0.80 | [Scalar cavity messages, greedy cuts and forest splitting](../tests/test_bpdh.py) follow [Peng et al., Eqs. 4–7](https://arxiv.org/pdf/2401.10028#page=5) and the joint stopping rule. The input has 1,133 vertices against 1,134 listed. The two published stopping fractions are inconsistent for a single sequence. |
| AcquaintanceImmunization at exponent 2.2 | Critical fraction 0.29011 vs about 0.25 | [Enumerated respondent and neighbor choices](../tests/test_acquaintance_sparse.py) verify the nomination rates in [Cohen et al.](https://arxiv.org/abs/cond-mat/0207387). Graph size and the degree cutoff differ in the [main experiment](experiments.md#acquaintance-immunization). |
| GirvanNewman at 7.5 external neighbors | Accuracy 28.62% vs about 32.5% | Both backends [remove an edge of maximum betweenness at every step](../tests/test_girvan_benchmark.py) on small graphs, as specified by [Girvan and Newman](https://arxiv.org/pdf/cond-mat/0112110#page=3). The [benchmark](experiments.md#girvannewman) makes local choices for graph generation and label assignment. |

The [review list](../benchmarks/reviewed_gaps.py) records the specific datasets, metrics, reference values and observed results. A `NOTE` leaves `meets_target=False` and the original numerical totals intact. Review the implementation again if the corresponding algorithm or experiment changes. The full suite also has three misses outside this list. BPDHAccurate uses another method’s reference and SHEAR has two patent comparisons without the original model. These have no whole-method confirmation against the cited authors’ implementation.

The repository applies one-sided tolerances. Smaller areas, residuals and removal sets always pass when better. For LCC loss, core loss, follower fraction, accuracy and area over the curve (AOC), larger values pass. For AD/MIND a lower MIND area increases the ratio, so the minimum acceptable ratio is the published ratio divided by 1.03. Label sets and known optima require equality. The papers use different objectives. Each comparison counts one dataset and method at one operating point. TAD contributes 71 comparisons across 56 fixed budgets and 15 full curves.

| Experiment | Measure | Tolerance | Met target |
| --- | --- | --- | ---: |
| [MIND](../benchmarks/results/mind.csv) on 14 undirected graphs | Adaptive degree AUC divided by MIND AUC | 3% relative | 14/14 |
| [SPR reinsertion](../benchmarks/results/spr_replay.csv) | Cuts for 1% LCC against the authors’ optional routine on eight saved rankings | No excess | 8/8 |
| [Seven rankings](../benchmarks/results/tas.csv) on FilmTrust and Figeys | Fraction of vertices removed to reach a 1% largest component | 2 percentage points | 14/14 |
| [TAD full curves](../benchmarks/results/tad_curves.csv) | Normalized GSCC area across every removal budget | 3% relative | 15/15 |
| [TAD](../benchmarks/results/tad.csv) on 14 directed graphs | Largest strongly connected component divided by original size | 2 percentage points | 55/56 |
| [EI and GDM](../benchmarks/results/baselines.csv) on the eight loop-free graphs | AUC divided by MIND AUC, using one fixed GDM checkpoint | 3% relative | 12/16 |
| [CoreHD and CI4](../benchmarks/results/corehd.csv) on Grid | Fraction removed to decycle or reach a 1% largest component | 2 percentage points | 3/3 |
| [MinSum](../benchmarks/results/minsum.csv) on Grid | Fraction removed for the same 1% target | 2 percentage points | 1/1 |
| [CEP](../benchmarks/results/cep.csv) on Grid | Edge fraction and robustness | 0.02 absolute | 2/2 |
| [AMH on five further networks](../benchmarks/results/wu_amh.csv) | Schneider robustness after 4,000 proposals | 0.02 absolute | 4/5 |
| [MHRL on five further networks](../benchmarks/results/wu_mhrl.csv) | Schneider robustness after 4,000 proposals | 0.02 absolute | 5/5 |
| [AMH, MHRL, Betweenness and DomiRank](../benchmarks/results/schneider.csv) | Schneider robustness on three networks | 0.02 absolute | 11/12 |
| [DistanceCriticalNodes](../benchmarks/distance.py) | Reachable pairs within a hop limit on Karate Club | Exact | 9/9 |
| [FitnessCentrality](../benchmarks/results/fitness.csv) | AOC for non-isolated fraction, LCC and efficiency on five graphs | 0.02 absolute | 15/15 |
| [GirvanNewman](../benchmarks/results/girvan.csv) | Mean fraction correctly assigned over 100 graphs per mixing level | 2 percentage points | 14/15 |
| [FitnessCentrality and GirvanNewman](../benchmarks/figures.py) | Vertex labels on a chain and Karate Club | Exact | 2/2 |
| [LGD-NA](../benchmarks/results/geometry.csv) on College Messages | Normalized area for CND, RA2 and RA2num | 3% relative | 3/3 |
| [GASC and four controls](../benchmarks/results/transport.csv) | Short-prefix ANC from two figures | 3% relative | 12/12 |
| [FINDER](../benchmarks/results/finder_nd.csv) | Released step-78,000 checkpoint AUC divided by MIND AUC on four graphs | 3% relative | 4/4 |
| [DNE_MF information flow](../benchmarks/results/blog_absorbing.csv) | Mean normalized received information at three diffusion times | 0.02 absolute | 3/3 |
| [DNE and DNE_MF](../benchmarks/results/blogs.csv) | Weak-component robustness on BG against the DNE reference | 0.02 absolute | 2/2 |
| [WeakNeighbor](../benchmarks/results/regular.csv) | Mean fraction to empty each regular graph’s k-core | 0.02 absolute | 15/15 |
| [CommunityBridge](../benchmarks/results/communities.csv) | Peak of the second component across 100 Leiden trials per graph | 0.02 absolute | 5/5 |
| [Four PATHATTACK selectors](../benchmarks/results/routes.csv) | Cost for the same unique shortest path as the authors’ code | No excess | 40/40 |
| [RSD and RSE](../benchmarks/results/roads.csv) | Residual LCC fraction on Minnesota | 0.02 absolute | 2/2 |
| [APTA and Laplacian](../benchmarks/results/grid_curves.csv) | Grid LCC fractions at fixed budgets | 0.02 absolute | 12/12 |
| [MultiplexHDA](../benchmarks/results/duplex.csv) | Fraction removed on independent ER layers | 0.02 absolute | 1/1 |
| [TileDamage full sequences](../benchmarks/results/tile_orders.csv) | Sum of post-removal LCC sizes against the authors’ greedy implementation | Same batches | 6/6 |
| [TileDamage](../benchmarks/results/tiles.csv) | Remaining edges after a single tile using author traversal | No excess | 6/6 |
| [AcquaintanceImmunization](../benchmarks/results/acquaintance.csv) | Mean critical fraction at five exponents | 0.02 absolute | 4/5 |
| [GA_SNDHC on Minnesota](../benchmarks/results/sndhc.csv) | Relative reduction in LCC under a 20% cost limit | 2 percentage points | 1/1 |
| [GA_SNDHC](../benchmarks/results/sioux.csv) | LCC under the illustrated Sioux Falls budget | No excess | 1/1 |
| [ShapleyCoreCut](../benchmarks/results/shapley.csv) | Remaining 3-core vertices on Karate Club | No excess | 0/2 |
| [CoreGDM on ten cyclic networks](../benchmarks/results/core_gdm.csv) | Complete removal sequence to at most ⌈0.1N⌉ vertices in the LCC | Same sequence | 10/10 |
| [CoreGDM tree stage and BruteForce](../benchmarks/results/forests.csv) | Cuts before the tree threshold | No excess | 9/9 |
| [DisintegrationCircleModel](../benchmarks/results/chicago.csv) | LCC fractions on Chicago Sketch | 0.02 absolute | 4/4 |
| [BruteForce](../benchmarks/component_order.py) | Minimum vertex cuts under a component size limit | Exact | 14/14 |
| [BPDHAccurate](../benchmarks/cycle_rank.py) | Minimum edge cuts for a forest on 12 graphs | Exact | 12/12 |
| [BPDH and its local variant](../benchmarks/results/email_cores.csv) | Fractions to reach a forest and the final size bound | 0.02 absolute | 2/4 |
| [GreedyCoreCut](../benchmarks/results/enron.csv) | Percentage of Enron 5-core vertices lost at four budgets | No shortfall | 4/4 |
| [CollapsedCore and CollapsedTruss](../benchmarks/results/facebook.csv) | Fraction of the initial core or truss lost as followers on Facebook | 2 percentage points | 2/2 |
| [CIDR on four ER graphs](../benchmarks/results/cidr.csv) | Robustness after each vertex removal for radii 0–2 | 0.02 absolute | 12/12 |
| [CollapsedCore, CollapsedTruss, CIDR and GreedyCoreCut](../benchmarks/examples.py) | Decisions and survivors in worked examples | Exact labels or no excess | 5/5 |
| [NetShield](../benchmarks/results/shield.csv) | Spectral radius after 1, 2, 5 and 10 cuts against TIGER | No excess | 20/20 |
| [StrongPairGreedy](../benchmarks/strong_pairs.py) | Certified pair minima on bidirected Karate | Exact | 3/3 |
| [SHEAR](../benchmarks/results/shear.csv) | Full pair ANC, median and validation-selected model | 3% relative | 4/6 |
| [EntanglementCentrality](../benchmarks/results/flow.csv) | Mean ARI on BA and ER graphs | 0.02 absolute | 18/18 |
| [MultiscaleEntanglementCentrality](../benchmarks/multiscale.py) | ARI at six prefixes and each scale, static and adaptive | 1e-9 absolute | 36/36 |
| [MultiscaleEntanglementCentrality](../benchmarks/results/flow.csv) | Mean ARI against the single-scale figure as a proxy | 0.02 absolute | 18/18 |

The [comparison table](../benchmarks/results/published.csv) gives the measured value, reference, unit, signed difference, direction and acceptance bound for each case. **474/489** meet the selected targets, including **423/437** performance points. This subtotal excludes stage-only checks, worked examples, labels and targets borrowed from other methods. Each row includes an `evidence` field. The `published` column is the comparison value, which can also come from code, a bound, an independent calculation, an illustration or a proxy. See [experiment settings, discrepancies and author replay instructions](experiments.md). These results include reduced training budgets and graphs used to refine implementations. They do not estimate generalization to unseen networks.

**47 of 57** selectors meet every main target assigned to them. These are numerical comparisons across different kinds of evidence. A passing score alone cannot establish that a selector follows the paper. Read the [method-specific limitations](experiments.md) before interpreting a result.

The [supplementary diagnostics](../benchmarks/results/variants.csv) include local postprocessing, changed budgets and different graph populations. They are excluded from coverage. The diagnostics command checks file reproducibility only. The main check reports every missed target even if a diagnostic run reaches it.

### Changes to selector options

To run the published ranking, omit `beam_width` and `adaptive` from ShapleyCoreCut, `refine` from SPR, MHRL and AMH, and `refine_window` from MIND. The selectors no longer accept those arguments. DNE and DNE_MF rank once by default. Loading a GDM checkpoint uses the released attention direction. Older calls with `release_flow=False` now raise an error.

Local comparisons live in the benchmark scripts for [TAD](../benchmarks/tad_refined.py), [BPDH](../benchmarks/forest_diagnostic.py), [Girvan–Newman](../benchmarks/girvan_refined.py), [SHEAR](../benchmarks/shear_splits.py), [MIND](../benchmarks/mind_refined.py) and [Wu et al.](../benchmarks/wu_refinement.py). They operate on saved orders or predictions independently of selection. Previous best-of-configuration results for FINDER and GDM are not comparable to a single checkpoint. The [FINDER](#finder) and [GDM](#gdm-and-explosive-immunization) sections describe the change.

### LGD-NA

[Adler et al., Table 17](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ab9f9cfe97da3665e08f50ade9f8c4d6-Abstract-Conference.html) gives 0.1426, 0.1427 and 0.1431 for CND, RA2 and RA2num. The [runner](../benchmarks/geometry.py) matches all three to four decimal places on the undirected College Messages projection (1,899 vertices and 13,838 edges). It uses Simpson integration over post-removal component sizes through the first sample below 10% and divides by N². Pytest reruns the three rankings and checks both the saved areas and the paper targets.

### GASC

The [transport experiment](../benchmarks/transport.py) compares [Hong et al., Fig. 3(e,f)](https://doi.org/10.1016/j.chaos.2025.116148) with [Eastern Massachusetts](https://github.com/bstabler/TransportationNetworks/tree/master/Eastern-Massachusetts) and [Contiguous USA](https://networks.skewed.de/net/contiguous_usa). We estimated the bar heights and inferred prefixes of two and three removals respectively using degree and betweenness controls, both fixed and adaptive. ANC integrates largest-component size by trapezoids including the initial state and divides by N². Both learned methods tie adaptive degree on these short prefixes. This comparison cannot distinguish their full removal curves. We report medians over seeds 0–2 with 64 training graphs, 60 epochs, batches of 16 and learning rate 0.001. The default budget is 10,000 graphs and 300 epochs.

### FINDER

The [checkpoint runner](../benchmarks/finder_nd.py) uses [Fan et al.’s FINDER_ND release](https://github.com/fanchangjun/FINDER/tree/dde6f724abca765a2b8eba418cb7f40ccefb4629/code/FINDER_ND). Pass its verified step-78,000 data shard to `FINDER(checkpoint=path)`. CPU inference reads the seven online tensors directly, performs three message-passing rounds and ranks batches of max(1, floor(0.01 N)) nodes without reinsertion, following `testReal.py`. The [orders](../benchmarks/results/finder_nd.csv) include trailing isolates to give full permutations. The [local DQN](../benchmarks/finder.py) uses the median of three 20-episode runs with seeds 0–2.

| Graph | Local DQN | Released weights | Table 5 |
| --- | ---: | ---: | ---: |
| Baydry | 133.77 | 107.63 | 107.7 |
| Baywet | 135.21 | 106.36 | 106.4 |
| C. elegans | 203.88 | 115.49 | 115.5 |
| London | 76.68 | 127.86 | 129.0 |

All four checkpoint results independently meet the references (MIND = 100). The main comparison uses the same released weights on all graphs. Local training appears in the diagnostics only. The checkpoint comparison tests inference only.

### DNE

[Wu et al., §3.2, Fig. 3 and Tables 2–3](https://doi.org/10.1016/j.chaos.2025.116404) specify that the dismantling experiments use the mean-field approximation. The [BG runner](../benchmarks/blogs.py) ranks all 1,224 vertices once at τ = 0.001 on 19,022 arcs after removing three self-loops. The default `DNE_MF()` uses this static order. The older `adaptive=True` option recomputes scores and is excluded from the comparison. Matching the two score vectors by vertex gives Pearson r = 0.999999985, consistent with Fig. 3. Mean-field weak-component robustness is 0.22838 against 0.228. The existing exact-entropy comparison (0.22818) uses the same method-family target. The paper reports a single DNE column and does not publish a separate exact-entropy run.

For Table 2 we recalculate the propagation operator after **every** removal and normalize by the intact graph (Eqs. 3, 4 and 9). For zero out-degree the transition rule is unspecified. We chose absorbing sinks to conserve probability after observing that zero rows give much lower values at longer times. This choice is informed by the benchmark. The [runner](../benchmarks/blog_flow.py) saves all 1,225 samples per curve, including the baseline. The [tests](../tests/test_blog_flow.py) verify the sink convention analytically and replay selected ranks on the unpruned graphs.

| Time | Table 2 | [Absorbing sinks](../benchmarks/results/blog_absorbing.csv) | [Default zero rows](../benchmarks/results/blog_flow.csv) |
| ---: | ---: | ---: | ---: |
| 0.1 | .249 | .24769 | .24473 |
| 3 | .244 | .24283 | .16774 |
| 30 | .246 | .24500 | .17378 |

### MIND

[Tian et al., Table 5](https://arxiv.org/abs/2508.00706) reports relative AUC with MIND set to 100. The [runner](../benchmarks/mind.py) independently recomputes adaptive degree after each deletion. It uses the original graph size as denominator, integrates the post-removal largest-component curve with Simpson's rule and stops below 10%. The policy retains input self-loops for this experiment. Ten of the 14 ratios agree to the displayed decimal place. The CSV includes both absolute AUCs, node and edge counts and loop counts. Only the ratios have a published target here.

The [benchmark-only refinement](../benchmarks/mind_refined.py) divides the actor's choices into blocks of eight and scans each block backwards. Swapping adjacent choices changes only the intermediate cut. We accept a swap if the largest component there becomes smaller. Reverse insertion evaluates both choices from the same remaining graph. This can require up to seven additional actor decisions for a partial block. All 14 [replayed orders](../benchmarks/results/mind_refined.csv) reduce the post-removal area and preserve or improve every prefix. The original areas remain the denominators for all published comparisons.

### GDM and explosive immunization

[Tian et al., Table 5](https://arxiv.org/abs/2508.00706) also provides EI and GDM baselines. On the eight loop-free graphs, the public `AdaptiveDegree` selector agrees with the independent implementation used above. We count those ratios only once. `ExplosiveImmunization(strategy="reverse")` uses up to 1,000 candidates, seed 0 and a switch at √N. Its AUC ratio is within tolerance on London and lower on the other seven graphs. For example, Figeys gives 97.41 versus 160.5. This unresolved difference could reflect the ordering protocol or implementation.

The [GDM grid](../benchmarks/grid.py) evaluates all 70 [pinned checkpoints](../benchmarks/weights.sha256) in the [published model directory](https://github.com/hallofstairs/network-dismantling/tree/e5b351dfd9a0fcc1baf75125298a5ac1d178c1a8/network_dismantling/GDM/out/models_newpg/synth_train_NEW/t_0.18/GAT_Model). The comparison fixes the [four-layer checkpoint](../network_dismantling/node_selectors/grassia.py) before evaluation. The default checkpoint loader follows the authors’ target-to-source attention convention. The [fixed-checkpoint test](../tests/test_grassia.py) compares node scores and complete removal orders with the released GAT on all eight graphs. Static scores are restricted to the current largest component. This tests inference only.

With a single set of weights, four of eight GDM ratios meet the Table 5 limit. C. elegans, London, FilmTrust and Figeys miss. The [full grid](../benchmarks/results/grid_release.csv) and [legacy attention comparison](../benchmarks/results/grid.csv) are sensitivity checks. Taking a separate minimum over the 70 checkpoints for each evaluation graph would reach 8/8 and would use the test outcomes for model selection. We exclude these minima.

Download the fixed weights once from the repository root with the following code.

```python
from pathlib import Path
from benchmarks.baselines import checkpoint
from network_dismantling.node_selectors import GDM, CoreGDM

weights = checkpoint(Path(".cache/gdm"))
model = GDM(checkpoint=weights)
core_model = CoreGDM(checkpoint=weights)
```

### Grid and Schneider robustness

The bundled Grid network has 4,941 vertices and 6,594 edges. [Zdeborová et al., Table 1](https://doi.org/10.1038/srep37954) gives 519 vertices for CoreHD decycling and 327 after tree breaking and reinsertion. Our medians over seeds 0–2 are 521 and 312. CI at radius four removes 554 versus 476. The 78-vertex gap is 1.58% of the network and 16.4% of the reference count. The tolerance uses network size.

[Huang et al., Table 1](https://doi.org/10.1038/s42005-023-01483-8) gives 7.4% for MinSum. The three runs remove 323, 320 and 321 vertices, with largest component size 49. We use [Appendix C](https://arxiv.org/abs/1603.08883), T = 35, a 500-iteration limit, damping 0.5 and reinforcement 0.001. The implementation uses CoreHD to finish unresolved cycles. [Cavity tests](../tests/test_min_sum.py) enumerate neighbor times independently.

For [CEP, Tables 2–3](https://doi.org/10.1016/j.ipm.2025.104295), each run ends at the first prefix reaching the 1% limit. Taking separate minima over 300 Louvain runs gives edge fraction 0.10995 versus 0.103 and robustness 0.01927 versus 0.022. The minima occur at seeds 139 and 71 respectively.

[Wu et al., Table 5](https://doi.org/10.1088/2632-072X/adfff1) uses the sum of post-removal largest-component sizes divided by N². AMH and MHRL search the full permutation with 4,000 iterations each and seeds 0–2. We use an iteration budget for AMH where the paper matches runtime. AMH gives 0.223 versus 0.243 on C. elegans and 0.310 versus 0.340 on Jazz. MHRL gives 0.268 versus 0.246 on Jazz. All four methods fall within tolerance on David Copperfield.

The [sensitivity run](../benchmarks/results/mhrl.csv) increases MHRL to 30 seeds at 4,000 iterations. Median R is 0.22252 on C. elegans, 0.27838 on Jazz and 0.22122 on David Copperfield. Doubling the search to 8,000 iterations for the original seeds gives 0.20983, 0.25268 and 0.21883. Each of these nine runs improves or preserves its own 4,000-step score. The higher budget meets the Jazz target within tolerance and is excluded from the main comparison.

The [Table 3 synthetic check](experiments.md#wu-synthetic-networks) on newly generated graphs meets 30 of 45 targets. All 15 ER cases miss. This diagnostic and the operator ablations below are outside the main and alternate totals.

The [expanded Table 5 experiment](experiments.md#wu-empirical-networks) covers eight of nine empirical graphs. We also replay all seven Table 6 operator combinations. The [ablation traces](../benchmarks/results/mhrl_operators.csv) cover 168 complete orders. Their 56 medians are reported separately because the full operator set overlaps Table 5.

### Exact values and labels

[Salemi and Buchanan](https://doi.org/10.1287/ijoc.2021.1136) report optimal pair counts for Karate Club. The live check crosses hop limits 3, 4 and 5 with budgets 5, 10 and 15. It counts surviving unordered pairs by shortest path after deletion. For the 100-node chain in [Servedio et al., Fig. 3](https://doi.org/10.1088/2632-072x/ada845), the maximum fitness labels are exactly 2 and 99. [Girvan and Newman, Fig. 4](https://doi.org/10.1073/pnas.122653799) identify only member 3 as misclassified. The computed first split matches both branches in panel (b). In panel (a), member 9 appears as a circle, whereas NetworkX assigns that member to the instructor. The [test](../tests/test_classical_selectors.py) preserves both checks. Comparing against the NetworkX labels yields disagreements on members 3 and 9. The score compares against panel (a) only. Both comparisons use one-based numbering.

### Target set size

Each cell gives **measured / published** percent. A smaller target set is better. The references come from [Zhang et al., Table 2](https://doi.org/10.1145/3543507.3583233) and [Zhou et al., Table 1](https://doi.org/10.1038/s42005-026-02601-y).

| Method | FilmTrust (874 vertices) | Figeys (2,239 vertices) |
| --- | ---: | ---: |
| Degree | 23.91 / 22.77 | 17.78 / 18.89 |
| Betweenness | 33.87 / 33.75 | 18.94 / 18.89 |
| DomiRank | 20.25 / 22.08 | 10.59 / 10.50 |
| NIRM | 44.51 / 44.39 | 39.57 / 39.53 |
| DCRS | 20.37 / 19.11 | 9.74 / 8.93 |
| SPR | 15.90 / 14.30 | 9.96 / 8.71 |
| GND | 12.59 / 13.42 | **9.20 / 11.30** |

The [runner](../benchmarks/tas.py) counts the deletion that first brings every component to at most 1% of the original size. The released DCRS evaluation counts deletions before crossing, which can differ by one vertex. The [connectivity tests](../tests/test_removal_curve.py) compare reverse union-find against forward deletion. The seven raw rankings keep their original targets. The optional SPR reinsertion stage has separate checks.

DCRS and SPR retain the best ranking observed during fitting on the input graph. The table reports medians over seeds 0, 1 and 2 on CPU. All six runs per model appear in the TAS CSV. The [SPR implementation notes](methods.md#spr) distinguish the paper equations from the [released hyperparameters](https://github.com/zhouwn/spr/blob/104e2b7aed0a787ec426d968deb79d4769f87a4e/config_realworld.yaml). We keep the role limits, polynomial orders and initializers, hidden widths, dropout and weight decay. We use the paper’s γ = 1 and a learning rate of 0.01 on both graphs, the upper end of Supplementary Note 3.3. Both released rates exceed that range. We use Adam for up to 500 epochs. The authors’ [training loop](https://github.com/zhouwn/spr/blob/104e2b7aed0a787ec426d968deb79d4769f87a4e/train_realworld_big.py#L424-L470) ranks the training scores with torch.topk and stops after 24 consecutive epochs without improvement. The first best feasible ranking is retained. On graphs too small for any proper prefix to reach 1%, the framework returns the last training order.

FilmTrust runs required 16.36%, 15.90% and 14.87%. Figeys runs required 9.51%, 9.96% and 10.00%. Both medians satisfy the two-percentage-point allowance. The previous CPU adaptation gave 18.19% and 9.16% respectively. The authors’ configuration seed 40233139 gives 21.51% and 9.02% on the new implementation. Its FilmTrust run misses the bound. These results do not reproduce every training run or establish equivalence with the released model.

The [SPR replay](../benchmarks/spr_replay.py) stores the full orders for seeds 0–2 and 40233139 on both graphs. For each raw order, we run the [authors’ optional reinsertion functions](https://github.com/zhouwn/spr/blob/104e2b7aed0a787ec426d968deb79d4769f87a4e/train_realworld_big.py#L220-L256) on the prefix that first meets the threshold. Their training script leaves this stage disabled. With graph-order ties we reproduce every resulting cut set. Both 1% limits are nonintegral, so strict and inclusive comparisons give the same answer here.

The eight replay checks measure only agreement with the optional function on identical inputs. No reinsertion or other reordering is used in the two SPR performance comparisons.

### TAD

The [runner](../benchmarks/tad.py) reads the [authors' graphs and curves](https://github.com/GavinHust/TAD/tree/b1e2ebb49012d2bfed45912801df9914a9b22499/Data) for [Liu et al.](https://doi.org/10.1038/s41467-026-74467-1). It removes self-loops, checks the initial component size, then compares the static ranking with the `_back` column at 5%, 10%, 18% and 25% removal, rounding to a whole vertex. It uses `TAD(reference_solver=True)` to select LSMR and NumPy tie handling. At 18%, the residual sizes on the reef and neural networks are 4/50 and 64/297. On `net_green_eggs`, after five removals, the residual size is **4/50 versus 2/50**. The other 55 sizes match exactly. A [dense replay](../tests/test_tad_replay.py) of the [authors’ ranking](https://github.com/GavinHust/TAD/blob/b1e2ebb49012d2bfed45912801df9914a9b22499/Code/TAD_analysis.py#L330-L344) on all ten networks up to 1,250 vertices agrees with our sparse evaluation at 40/40 budgets. Both calculations leave four vertices in the disputed case. The published target remains two.

The [full-curve runner](../benchmarks/tad_curves.py) includes all 14 graphs in Table 1 and the additional `ia-crime-moreno` graph in the release. It verifies the CSV against the authors’ NumPy arrays. Following [the authors’ AUC calculation](https://github.com/GavinHust/TAD/blob/b1e2ebb49012d2bfed45912801df9914a9b22499/Code/draw_real.py#L446), we sum GSCC sizes before cuts 1 through N and divide by N². Vertex deletion cannot increase GSCC size, so equal endpoints determine every intervening value. The [traces](../benchmarks/results/tad_curves.csv) record changes as `number_removed:size` and rank vertices by zero-based GraphML position.

All 15 areas meet the 3% relative limit. **48,334 of 48,646** sizes agree exactly. Of the 312 differences, 308 are smaller and four are larger. Cora accounts for 306 differences, Wiki-Vote for one and Language for five. On Language the AUC is 0.0464 versus 0.0460. The full curve retains the discrepancy at five removals. The [tests](../tests/test_tad_curves.py) check every trace against the graph with the recorded order and cross-check the original 56 budgets.

The [adjacent-swap experiment](../benchmarks/results/tad_refined.csv) uses a single prefix through 25% removal on each graph. All 56 sizes meet the original bounds. The GSCC on `net_green_eggs` has two vertices at 10%. Both static and refined orders are recorded for replay. Only the static ranking contributes to the main table.

## Running the checks

Start with a [Git checkout](../README.md#installation). The PyPI distributions omit the benchmark scripts, tests and datasets. From the repository root, use Python 3.12 with the locked dependencies. Ordinary tests run offline. They recompute all 14 MIND ratios and check that Degree, Betweenness, DomiRank, DCRS and GND require at most two percentage points more removals than published on both graphs. The comparison command reads the recorded CSVs, reruns exact and label comparisons and rejects missing measurements. The method checks linked above run under pytest.

```sh
# Include the learning stack, igraph backend and optional OpenAI selectors.
uv sync --locked --python 3.12 --extra all
source .venv/bin/activate
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q -rx
# Include all 57 selectors. First use downloads the verified checkpoints, Email, Jazz, Dolphins, Train, Minnesota, Facebook and Enron graphs and all 15 TAD release networks.
ND_BENCHMARK_CACHE=.cache/nd python -m pytest -q -rx
# Recompute all 18 full-budget SHEAR orders from the bundled weights.
ND_BENCHMARK_CACHE=.cache/nd ND_REPLAY_SHEAR=1 python -m pytest -q tests/test_shear_full.py
python -m benchmarks.variants benchmarks/results .cache/nd --check
# Reviewed performance gaps appear as notes. New or worse misses fail.
python -m benchmarks.check --literature
# Require every literature value to meet its original numerical bound.
python -m benchmarks.check --literature --strict
# Include indirect comparisons, which currently have three unreviewed misses.
python -m benchmarks.check
```

To regenerate all measurements in a separate directory, use the [authors' NIRM checkpoint](methods.md#nirm). The TAS runner verifies its SHA-256 digest. The TAD runner downloads the pinned graphs and reference traces on first use. The undirected runners verify the bundled datasets before loading them.

```sh
out=$(mktemp -d)
curl -fL https://raw.githubusercontent.com/JiazhengZhang/NIRM/d6ce63fe5e1cedf50a0baebecc6b2ac3647a70cb/checkpoints/NIRM_onepass.pkl -o "$out/NIRM_onepass.pkl"
python -m benchmarks.mind > "$out/mind.csv"
python -m benchmarks.mind_refined > "$out/mind_refined.csv"
python -m benchmarks.tas --nirm "$out/NIRM_onepass.pkl" > "$out/tas.csv"
python -m benchmarks.spr_replay "$out/cache" > "$out/spr_replay.csv"
python -m benchmarks.tad --cache "$out/cache" > "$out/tad.csv"
python -m benchmarks.tad_curves "$out/cache" > "$out/tad_curves.csv"
python -m benchmarks.tad_refined "$out/cache" > "$out/tad_refined.csv"
python -m benchmarks.schneider "$out/cache" > "$out/schneider.csv"
python -m benchmarks.mhrl "$out/cache" > "$out/mhrl.csv"
python -m benchmarks.wu "$out/cache" MHRL > "$out/wu_mhrl.csv"
python -m benchmarks.wu "$out/cache" AMH > "$out/wu_amh.csv"
python -m benchmarks.wu_refinement "$out/cache" AMH > "$out/wu_amh_refined.csv"
python -m benchmarks.mhrl_operators "$out/cache" > "$out/mhrl_operators.csv"
python -m benchmarks.mhrl_operators --summarize "$out" > "$out/wu_table6.csv"
python -m benchmarks.wu_synthetic > "$out/wu_synthetic.csv"
python -m benchmarks.wu_synthetic --summarize "$out/wu_synthetic.csv" > "$out/wu_table3.csv"
python -m benchmarks.wu_refinement "$out/cache" MHRL > "$out/wu_mhrl_refined.csv"
python -m benchmarks.corehd > "$out/corehd.csv"
python -m benchmarks.minsum > "$out/minsum.csv"
python -m benchmarks.cep > "$out/cep.csv"
python -m benchmarks.baselines "$out/cache" > "$out/baselines.csv"
python -m benchmarks.grid "$out/cache" > "$out/grid.csv"
python -m benchmarks.grid "$out/cache" --release-flow > "$out/grid_release.csv"
python -m benchmarks.geometry > "$out/geometry.csv"
python -m benchmarks.transport "$out/cache" > "$out/transport.csv"
python -m benchmarks.finder > "$out/finder.csv"
python -m benchmarks.finder_nd "$out/cache" > "$out/finder_nd.csv"
python -m benchmarks.blogs "$out/cache" --workers 4 > "$out/blogs.csv"
python -m benchmarks.blog_flow "$out/cache" "$out" > "$out/blog_flow.csv"
python -m benchmarks.blog_flow "$out/cache" "$out" --absorbing > "$out/blog_absorbing.csv"
python -m benchmarks.coverage "$out/cache" --nirm "$out/NIRM_onepass.pkl" --check benchmarks/results/coverage.csv > "$out/coverage.csv"
for module in regular grid_curves duplex acquaintance shapley shapley_seeds diffusion optima flow
do
    python -m "benchmarks.$module" > "$out/$module.csv"
done
python -m benchmarks.cidr 0 > "$out/cidr.csv"
python -m benchmarks.acquaintance_full 2 > "$out/acquaintance_full.csv"
python -m benchmarks.shear --validate > "$out/shear_validation.csv"
for module in sndhc enron facebook fitness roads sioux chicago shear shear_anc shear_dqn
do
    python -m "benchmarks.$module" "$out/cache" > "$out/$module.csv"
done
# Separate full-budget study. Save final and validation-selected weights.
for seed in 0 1 2
do
    python -m benchmarks.shear_full "$out/cache" "$out/runs" "$seed"
done
python -m benchmarks.shear_archive "$out/runs" "$out"
python -m benchmarks.shear_archive --summary "$out" "$out/cache"
echo 'method,forest,largest,cuts' > "$out/email_cores.csv"
for method in BPDH BPDHAccurate
do
    python -m benchmarks.email_cores "$out/cache" "$method" >> "$out/email_cores.csv"
done
# Recreate the original community experiments with their historical tie handling.
uv pip install --target "$out/extra" igraph==0.11.9 texttable==1.7.6 leidenalg==0.10.2
PYTHONPATH="$PWD:$out/extra" python -m benchmarks.girvan 3 > "$out/girvan.csv"
python -m benchmarks.girvan_refined "$out" > "$out/girvan_refined.csv"
PYTHONPATH="$PWD:$out/extra" python -m benchmarks.communities > "$out/communities.csv"
# Frozen implementation outputs. The report reruns local implementations against these.
for module in routes tiles tile_orders forests shield core_gdm
do
    cp "benchmarks/results/$module.csv" "$out/"
done
python -m benchmarks.report "$out" > "$out/published.csv"
python -m benchmarks.report --methods "$out" > "$out/methods.csv"
python -m benchmarks.variants "$out" "$out/cache" > "$out/variants.csv"
python -m benchmarks.regression "$out"
python -m benchmarks.variants "$out" "$out/cache" --check
python -m benchmarks.check "$out"
```

The [regression check](../benchmarks/regression.py) compares fresh results with the committed baseline. Any worsening beyond floating-point roundoff fails even inside the publication allowance. For relative AUCs it compares raw areas, so improving MIND does not penalize another method. Keep baseline files separate from new output. The [comparison command](../benchmarks/check.py) reports every miss. It exits with status 1 for a miss on a new dataset, metric or reference, or a worse result than the reviewed measurement. With `--strict` it exits with status 1 for any miss.

## Small-graph audit

The [runner](../benchmarks/coverage.py) measures one objective for every public selector. Each [row](../benchmarks/results/coverage.csv) includes the graph, objective, fixed action count where applicable, achieved value, minimum and gap. Variable-size sets are measured by the number of cuts. For example, an independent search checks every pair of Karate Club vertices. Other objectives include residual cores, strong pairs, spectral radius, mutually connected subsets and feasible spatial cells. Forest and tile cases use exact counting bounds. The CLI checks each result against the recorded minimum and achieved value. Offline pytest reruns 54 cases including short training for GASC and FINDER. SHEAR uses the [recorded ten-episode model](../benchmarks/results/shear-10-episodes.npz) for the small-graph and budget checks. Setting `ND_BENCHMARK_CACHE` adds NIRM, GDM and CoreGDM. Unavailable or invalid checkpoints then fail the run.

**18 of 57** reach the exact minimum on their respective small problems. A short fixed-budget objective can differ from the training or publication objective. These gaps measure performance on the stated examples only and do not contribute to the publication count.

### SHEAR training and replay

The Python 3.12 lock uses PyTorch 2.14.1 with PyG 2.8.1. On macOS arm64
this combination reproduced all 18 archived SHEAR orders and all ten CoreGDM
orders. PyTorch 2.15.0 also ran the models, but changed one CoreGDM tie on
Karate and 15 SHEAR orders. Sixteen of the 18 raw SHEAR ANC scores stayed
the same. On Jazz the seed 1 validation checkpoint went from 0.460966 to
0.460972 and the seed 2 final checkpoint from 0.778362 to 0.769243.
Lower ANC is better. The checks retain the original orders and tolerances.

The small-graph checks use the original GraphSAGE baseline with seed 42 and ten training episodes. A fresh Linux CPU run gave a one-cut Florentine ANC of 1.0 against the recorded 0.75238. A fresh GitHub macOS run gave 0.74603 at three cuts against 0.68254 on the original Apple M3. Lower ANC is better. The same seed does not guarantee the same learned policy across machines.

Linux and macOS check the original thresholds with the same weights. Separately, a fresh run verifies all ten episodes, optimizer steps, finite parameters and every ANC against independent pair counts. The Actions summary reports all nine fresh scores and their differences from the recorded run. Those differences are diagnostic. Set `ND_RETRAIN_SHEAR=1` to apply the same numerical limits to a freshly trained policy. The benchmark CLIs still train by default. These test weights stay outside the wheel and are separate from the six bundled paper-mode policies.

```sh
# Reproduce the reference training on Apple silicon with the locked dependencies.
ND_RETRAIN_SHEAR=1 python -m pytest -q tests/test_optima.py 'tests/test_coverage_report.py::test_live_small_graph_quality[SHEARSelector]'
# Export a fresh run to a new file for inspection.
python -m benchmarks.shear_fixture /tmp/shear-10-episodes.npz
```

## Other evidence and limits

- For the small Table 5 graphs, [MIND replay](../tests/test_mind_refined.py) checks the exact live policy argmax at every step. CPU kernels can reverse near ties in float32, as observed on `maayan-foodweb` and `econ-wm1`. If the order changes, every recorded choice must still match the maximum score within PyTorch’s float32 comparison tolerance on its own residual graph. The first three choices, selected vertex set and every residual component size before and after refinement must agree exactly.
- Eighteen selectors must beat the mean of 100 random deletion sequences on each of Karate Club, Les Misérables and Florentine families. The test sums the largest component after each removal through a quarter of the graph, matching the actual number of deletions if APTA stops early.
- Small graphs exercise bridge optima, cycle and core collapse, directed reachability, budgeted path cuts and spatial coverage. The MIND checkpoint misses the single-deletion optimum on two joined eight-node cliques. The test records this expected failure explicitly. Its residual size is 15 versus the optimum of 8. A separate eight-action postprocessing experiment gives 8. The [refinement tests](../tests/test_mind_refined.py) check all clique sizes from 3 to 16.
- Formula tests cover examples such as [LGD-NA](../tests/test_recent_selectors.py), [BPDH](../tests/test_bpdh.py), [GND](../tests/test_gnd.py) and [SPR](../tests/test_spr.py). These comparisons do not establish published performance on larger graphs.
- The default [GASC fixtures](../tests/conftest.py) use 16 training graphs and 40 epochs per variant. Set `ND_FULL_GASC=1` to request the model defaults. The full training budget has not been validated here. The audit uses ten training episodes each for FINDER and SHEAR. CoreGDM uses the same fixed attention checkpoint as GDM. Only the CoreGDM tree stage has a separate author comparison.

## Evidence by selector

The [reference tests](../tests/test_method_references.py) preserve independent checks for 29 selectors. The suite also requires a named comparison for every exported selector.

| Selectors | Additional evidence |
| --- | --- |
| APTA, CIDR, CommunityBridge | Exhaustive tree splits, component sizes after each reinsertion, and boundary counts on successive partitions. |
| EntanglementCentrality, MultiscaleEntanglementCentrality | Entropies from singular values of a matrix exponential. |
| BruteForce, AcquaintanceImmunization, NetShield, MultiplexHDA | Cycle optimum, 4,096 nominations against the sampling law, dense shield values and enumeration of mutually connected subsets. |
| CollapsedCore, WeakNeighbor, CollapsedTruss, GreedyCoreCut, ShapleyCoreCut | Independent peeling, exhaustive cut scores, degree surplus and exact Shapley sums on a house graph. |
| BPDH, BPDHAccurate, LaplacianEdgeDismantling | Cycle-rank bounds and dense Fiedler bisections. |
| StrongPairGreedy | Transitive closure after each candidate deletion. |
| DisintegrationCircleModel, GA_SNDHC, RegionCentralityRSD, RegionCentralityRSE, TileDamage | Exhaustive two-circle placements, residual incident edges or degrees and interior crossings in two and three dimensions. |
| PathAttackGreedy, PathAttackLP, EigenScoreCut, NaiveEdgeCut | Minimum deletions for parallel routes with shorter and equal-length alternatives. |
| CoreGDM, SHEAR | Exhaustive forest centroids and per-step reward and ANC from independent path queries. These checks cover individual stages of the learned methods. |
