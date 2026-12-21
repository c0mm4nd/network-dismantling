# Validation and reproduction

The [selector tests](../tests/test_selector_objectives.py) cover all 57 public selectors. The [small-graph audit](../benchmarks/results/coverage.csv) compares each selector with an independent optimum. **21 selectors also have comparisons against published numbers, trajectories or labels.** The other 36 have no direct paper benchmark here. The [paper index](coverage.md) also includes references without implementations.

## Published results

These are repository tolerances for checking agreement. The papers use different objectives. Each comparison counts one dataset and method at one operating point. A total of 56 points come from one method, TAD.

| Experiment | Measure | Tolerance | Within tolerance |
| --- | --- | --- | ---: |
| [MIND](../benchmarks/results/mind.csv) on 14 undirected graphs | Adaptive degree AUC divided by MIND AUC | 3% relative | 14/14 |
| [Seven rankings](../benchmarks/results/tas.csv) on FilmTrust and Figeys | Fraction of vertices removed to reach a 1% largest component | 2 percentage points | 12/14 |
| [TAD](../benchmarks/results/tad.csv) on 14 directed graphs | Largest strongly connected component divided by original size | 2 percentage points | 55/56 |
| [EI and GDM](../benchmarks/results/baselines.csv) on the eight loop-free graphs | AUC divided by MIND AUC, using the best GDM model per graph | 3% relative | 8/16 |
| [CoreHD and CI4](../benchmarks/results/corehd.csv) on Grid | Fraction removed to decycle or reach a 1% largest component | 2 percentage points | 3/3 |
| [MinSum](../benchmarks/results/minsum.csv) on Grid | Fraction removed for the same 1% target | 2 percentage points | 1/1 |
| [CEP](../benchmarks/results/cep.csv) on Grid | Edge fraction and robustness | 0.02 absolute | 2/2 |
| [AMH, MHRL, Betweenness and DomiRank](../benchmarks/results/schneider.csv) | Schneider robustness on three networks | 0.02 absolute | 9/12 |
| [DistanceCriticalNodes](../benchmarks/distance.py) | Reachable pairs within a hop limit on Karate Club | Exact | 9/9 |
| [FitnessCentrality and GirvanNewman](../benchmarks/figures.py) | Vertex labels on a chain and Karate Club | Exact | 1/2 |

The [comparison table](../benchmarks/results/published.csv) gives the measured value, reference, unit, signed difference and tolerance for each case. The strict check reports **114/129**. Eleven results were lower than published by more than the tolerance, three were higher and one label set differed. Lower is better for all eleven of those discrepancies. These checks use the same graphs that informed implementation corrections, so they give no estimate of generalization to unseen networks.

### MIND

[Tian et al., Table 5](https://arxiv.org/abs/2508.00706) reports relative AUC with MIND set to 100. The [runner](../benchmarks/mind.py) independently recomputes adaptive degree after each deletion. It uses the original graph size as denominator, integrates the post-removal largest-component curve with Simpson's rule and stops below 10%. The policy retains input self-loops for this experiment. Ten of the 14 ratios agree to the displayed decimal place. The CSV includes both absolute AUCs, node and edge counts and loop counts. Only the ratios have a published target here.

### GDM and explosive immunization

[Tian et al., Table 5](https://arxiv.org/abs/2508.00706) also provides EI and GDM baselines. On the eight loop-free graphs, the public `AdaptiveDegree` selector agrees with the independent implementation used above. We count those ratios only once. `ExplosiveImmunization(strategy="reverse")` uses up to 1,000 candidates, seed 0 and a switch at √N. Its AUC ratio is within tolerance on London and lower on the other seven graphs. For example, Figeys gives 97.41 versus 160.5. This unresolved difference could reflect the ordering protocol or implementation.

The [GDM grid](../benchmarks/grid.py) evaluates all 70 [pinned checkpoints](../benchmarks/weights.sha256) in the [published model directory](https://github.com/hallofstairs/network-dismantling/tree/e5b351dfd9a0fcc1baf75125298a5ac1d178c1a8/network_dismantling/GDM/out/models_newpg/synth_train_NEW/t_0.18/GAT_Model). Attention normalizes over outgoing arcs. Static scores are restricted to the current largest component. The check takes the lowest AUC for each graph from [560 measurements](../benchmarks/results/grid.csv), with 7/8 within tolerance. London gives 95.26 versus 105.4. **This uses the evaluation graphs for model selection.** The same fixed four-layer checkpoint on every graph gives 3/8. The comparison concerns inference and excludes retraining. Download the fixed weights once from the repository root with the following code.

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

### Exact values and labels

[Salemi and Buchanan](https://doi.org/10.1287/ijoc.2021.1136) report optimal pair counts for Karate Club. The live check crosses hop limits 3, 4 and 5 with budgets 5, 10 and 15. It counts surviving unordered pairs by shortest path after deletion. For the 100-node chain in [Servedio et al., Fig. 3](https://doi.org/10.1088/2632-072x/ada845), the maximum fitness labels are exactly 2 and 99. [Girvan and Newman, Fig. 4](https://doi.org/10.1073/pnas.122653799) identify only member 3 as misclassified. With NetworkX club labels and edge-order tie breaking the first split disagrees on members 3 and 9. Both comparisons use one-based numbering.

### Target set size

Each cell gives **measured / published** percent. A smaller target set is better. The references come from [Zhang et al., Table 2](https://doi.org/10.1145/3543507.3583233) and [Zhou et al., Table 1](https://doi.org/10.1038/s42005-026-02601-y).

| Method | FilmTrust (874 vertices) | Figeys (2,239 vertices) |
| --- | ---: | ---: |
| Degree | 23.91 / 22.77 | 17.78 / 18.89 |
| Betweenness | 33.87 / 33.75 | 18.94 / 18.89 |
| DomiRank | 20.25 / 22.08 | 10.59 / 10.50 |
| NIRM | 44.51 / 44.39 | 39.57 / 39.53 |
| DCRS | 20.37 / 19.11 | 9.74 / 8.93 |
| SPR | **18.19 / 14.30** | 9.16 / 8.71 |
| GND | 12.59 / 13.42 | **9.20 / 11.30** |

The [runner](../benchmarks/tas.py) counts the deletion that first brings every component to at most 1% of the original size. The released DCRS evaluation counts deletions before crossing, which can differ by one vertex. The [connectivity tests](../tests/test_removal_curve.py) compare reverse union-find against forward deletion. Greedy reinsertion appears separately in the CSV and never contributes to the pass count.

DCRS and SPR retain the best ranking observed during fitting on the input graph. The table reports medians over seeds 0, 1 and 2 on CPU. All six runs per model appear in the TAS CSV. SPR uses the [released per-network hyperparameters](https://github.com/zhouwn/spr/blob/104e2b7aed0a787ec426d968deb79d4769f87a4e/config_realworld.yaml) for the filters, dropout, role cap, learning rate, weight decay and loss coefficient. The paper describes eight inputs, while the released large-network loader generates four. We use eight, a local two-step NMF feature expansion, up to 500 epochs, and dropout-free ranking at each epoch. Early stopping uses patience 24 after a minimum of 100 epochs. On FilmTrust the three runs required 22.20%, 18.19% and 15.10%, giving a median of 18.19% compared with the previous 23.57%. The gap to 14.30% is still 3.89 percentage points. A separate check using the authors’ seed 40233139 gives 19.11% on FilmTrust and 9.07% on Figeys. GND uses the same convergence tolerance and iteration cap on both graphs. Its Figeys result improves on the reference by 2.10 percentage points.

### TAD

The [runner](../benchmarks/tad.py) reads the [authors' graphs and curves](https://github.com/GavinHust/TAD/tree/b1e2ebb49012d2bfed45912801df9914a9b22499/Data) for [Liu et al.](https://doi.org/10.1038/s41467-026-74467-1). It removes self-loops, checks the initial component size, then compares the static ranking with the `_back` column at 5%, 10%, 18% and 25% removal, rounding to a whole vertex. It uses `TAD(reference_solver=True)` to select LSMR and NumPy tie handling. At 18%, the residual sizes on the reef and neural networks are 4/50 and 64/297. On `net_green_eggs`, after five removals, the residual size is **4/50 versus 2/50**. The other 55 sizes match exactly.

## Running the checks

From the repository root, use Python 3.12 with the locked dependencies. Ordinary tests run offline. They recompute all 14 MIND ratios and check that Degree, Betweenness, DomiRank, DCRS and GND require at most two percentage points more removals than published on both graphs. The strict check reads the recorded CSVs, reruns the exact and label comparisons, rejects missing measurements and exits with status 1 on the discrepancies above.

```sh
uv sync --frozen
source .venv/bin/activate
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q -rx
python -m benchmarks.check
```

To regenerate all measurements in a separate directory, use the [authors' NIRM checkpoint](methods.md#nirm). The TAS runner verifies its SHA-256 digest. The TAD runner downloads the pinned graphs and reference traces on first use. The undirected runners verify the bundled datasets before loading them.

```sh
out=$(mktemp -d)
curl -fL https://raw.githubusercontent.com/JiazhengZhang/NIRM/d6ce63fe5e1cedf50a0baebecc6b2ac3647a70cb/checkpoints/NIRM_onepass.pkl -o "$out/NIRM_onepass.pkl"
python -m benchmarks.mind > "$out/mind.csv"
python -m benchmarks.tas --nirm "$out/NIRM_onepass.pkl" > "$out/tas.csv"
python -m benchmarks.tad --cache "$out/cache" > "$out/tad.csv"
python -m benchmarks.schneider "$out/cache" > "$out/schneider.csv"
python -m benchmarks.corehd > "$out/corehd.csv"
python -m benchmarks.minsum > "$out/minsum.csv"
python -m benchmarks.cep > "$out/cep.csv"
python -m benchmarks.baselines "$out/cache" > "$out/baselines.csv"
python -m benchmarks.grid "$out/cache" > "$out/grid.csv"
python -m benchmarks.coverage "$out/cache" --nirm "$out/NIRM_onepass.pkl" --check benchmarks/results/coverage.csv > "$out/coverage.csv"
python -m benchmarks.report "$out" > "$out/published.csv"
python -m benchmarks.check "$out"
```

## Small-graph audit

The [runner](../benchmarks/coverage.py) measures one objective for every public selector. Each [row](../benchmarks/results/coverage.csv) includes the graph, objective, fixed action count where applicable, achieved value, minimum and gap. Variable-size sets are measured by the number of cuts. For example, an independent search checks every pair of Karate Club vertices. Other objectives include residual cores, strong pairs, spectral radius, mutually connected subsets and feasible spatial cells. Forest and tile cases use exact counting bounds. The CLI checks each result against the recorded minimum and achieved value. The offline tests rerun 50 cases. The full runner also loads the NIRM and GDM weights and trains GASC, FINDER and SHEAR.

**18 of 57** reach the exact minimum on their respective small problems. A short fixed-budget objective can differ from the training or publication objective. These gaps measure performance on the stated examples only and do not contribute to the publication count.

## Other evidence and limits

- Eighteen selectors must beat the mean of 100 random deletion sequences on each of Karate Club, Les Misérables and Florentine families. The test sums the largest component after each removal through a quarter of the graph, matching the actual number of deletions if APTA stops early.
- Small graphs exercise bridge optima, cycle and core collapse, directed reachability, budgeted path cuts and spatial coverage. The MIND checkpoint misses the single-deletion optimum on two joined eight-node cliques. The test records this expected failure explicitly. Its residual size is 15 versus the optimum of 8.
- Formula tests cover examples such as [LGD-NA](../tests/test_recent_selectors.py), [BPDH](../tests/test_bpdh.py), [GND](../tests/test_gnd.py) and [SPR](../tests/test_spr.py). These comparisons do not establish published performance on larger graphs.
- The default [GASC fixtures](../tests/conftest.py) use 16 training graphs and 40 epochs per variant. Set `ND_FULL_GASC=1` to request the model defaults. The full training budget has not been validated here. The audit uses ten training episodes each for FINDER and SHEAR. CoreGDM uses the same fixed attention checkpoint as GDM. CoreGDM has no independent published performance comparison here.

## Evidence by selector

The table lists the 36 selectors without published targets in the current check. Within a row, a check named for a single method applies only to that method.

| Selectors | What the tests establish |
| --- | --- |
| AdaptiveBetweenness, APTA, CIDR, LGDNA, CommunityBridge, EntanglementCentrality, MultiscaleEntanglementCentrality | [Single-cut optima and removal curves](../tests/test_selector_objectives.py). [APTA](../tests/test_classical_selectors.py) also has exhaustive small-graph checks. [CIDR](../tests/test_cidr.py) and [LGDNA](../tests/test_recent_selectors.py) have independent score calculations. |
| BruteForce | [Path optimum](../tests/test_brute_force.py) and enumeration of the minimum set on the Florentine graph. |
| AcquaintanceImmunization, NetShield, MultiplexHDA | [Nominations and dense shield values](../tests/test_classical_selectors.py) and [mutual connectivity](../tests/test_multiplex_hda.py). |
| CollapsedCore, WeakNeighbor, CollapsedTruss, GreedyCoreCut, ShapleyCoreCut, BPDH, BPDH_Accurate | [Core or truss collapse](../tests/test_selector_objectives.py), [Shapley allocation](../tests/test_shapley_core_cut.py) and [edge messages and feasible forest budgets](../tests/test_bpdh.py). |
| LaplacianEdgeDismantling | [Bridge-edge removal](../tests/test_selector_objectives.py) and [component splitting](../tests/test_laplacian_edge.py). |
| StrongPairGreedy, DNE, DNE_MF | [Strongly connected pairs](../tests/test_strong_pair_greedy.py) and [directed return-arc examples](../tests/test_selector_objectives.py). |
| DisintegrationCircleModel, GA_SNDHC, RegionCentralityRSD, RegionCentralityRSE, TileDamage | [Spatial coverage, cost and overlap](../tests/test_spatial.py), [star fragmentation](../tests/test_selector_objectives.py) and [tile crossings](../tests/test_tile_damage.py). |
| PathAttackGreedySelector, PathAttackLPSelector, EigenScoreCutSelector, NaiveEdgeCutSelector | [Protected path and cut budget](../tests/test_pathattack.py), plus weighted cost and ties for the LP. |
| GASC_BA, GASC_CM | [Loss gradients and Karate Club fragmentation](../tests/test_gasc.py), plus three seeded synthetic network curves for GASC_BA. |
| CoreGDM, FINDER, SHEARSelector | [Disconnected cores](../tests/test_coregdm.py) and [policy updates and valid actions](../tests/test_selector_objectives.py). |
