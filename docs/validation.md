# Validation and reproduction

The [selector tests](../tests/test_selector_objectives.py) cover all 57 public selectors. **Nine methods have direct numerical comparisons with papers or released trajectories.** The remaining 48 have varying levels of evidence from formulas, exact solutions, training or behavior on small graphs. The [paper index](coverage.md) also includes references without implementations.

## Published results

These are repository tolerances for checking agreement. The papers use different objectives. Each comparison counts one dataset and method at one operating point. A total of 56 points come from one method, TAD.

| Experiment | Measure | Tolerance | Within tolerance |
| --- | --- | --- | ---: |
| [MIND](../benchmarks/results/mind.csv) on 14 undirected graphs | Adaptive degree AUC divided by MIND AUC | 3% relative | 14/14 |
| [Seven rankings](../benchmarks/results/tas.csv) on FilmTrust and Figeys | Fraction of vertices removed to reach a 1% largest component | 2 percentage points | 12/14 |
| [TAD](../benchmarks/results/tad.csv) on 14 directed graphs | Largest strongly connected component divided by original size | 2 percentage points | 55/56 |

The strict check reports **81/84**. Two measurements were worse than published, and one was better by more than the tolerance. These checks use the same graphs that informed implementation corrections, so they give no estimate of generalization to unseen networks.

### MIND

[Tian et al., Table 5](https://arxiv.org/abs/2508.00706) reports relative AUC with MIND set to 100. The [runner](../benchmarks/mind.py) independently recomputes adaptive degree after each deletion. It uses the original graph size as denominator, integrates the post-removal largest-component curve with Simpson's rule and stops below 10%. The policy retains input self-loops for this experiment. Ten of the 14 ratios agree to the displayed decimal place. The CSV includes both absolute AUCs, node and edge counts and loop counts. Only the ratios have a published target here.

### Target set size

Each cell gives **measured / published** percent. A smaller target set is better. The references come from [Zhang et al., Table 2](https://doi.org/10.1145/3543507.3583233) and [Zhou et al., Table 1](https://doi.org/10.1038/s42005-026-02601-y).

| Method | FilmTrust (874 vertices) | Figeys (2,239 vertices) |
| --- | ---: | ---: |
| Degree | 23.91 / 22.77 | 17.78 / 18.89 |
| Betweenness | 33.87 / 33.75 | 18.94 / 18.89 |
| DomiRank | 20.25 / 22.08 | 10.59 / 10.50 |
| NIRM | 44.51 / 44.39 | 39.57 / 39.53 |
| DCRS | 20.37 / 19.11 | 9.74 / 8.93 |
| SPR | **23.57 / 14.30** | 9.42 / 8.71 |
| GND | 12.59 / 13.42 | **9.20 / 11.30** |

The [runner](../benchmarks/tas.py) counts the deletion that first brings every component to at most 1% of the original size. The released DCRS evaluation counts deletions before crossing, which can differ by one vertex. The [connectivity tests](../tests/test_removal_curve.py) compare reverse union-find against forward deletion. Greedy reinsertion appears separately in the CSV and never contributes to the pass count.

DCRS and SPR retain the best ranking observed during fitting on the input graph. The table reports medians over seeds 0, 1 and 2 on CPU. All runs appear in the CSV. SPR uses the [released per-network hyperparameters](https://github.com/zhouwn/spr/blob/104e2b7aed0a787ec426d968deb79d4769f87a4e/config_realworld.yaml) for the filters, dropout, role cap, learning rate, weight decay and loss coefficient. The local feature, role and attention implementations and training budget still differ. On FilmTrust even the best seed required 18.19%. GND uses the same convergence tolerance and iteration cap on both graphs. Its Figeys result improves on the reference by 2.10 percentage points.

### TAD

The [runner](../benchmarks/tad.py) reads the [authors' graphs and curves](https://github.com/GavinHust/TAD/tree/b1e2ebb49012d2bfed45912801df9914a9b22499/Data) for [Liu et al.](https://doi.org/10.1038/s41467-026-74467-1). It removes self-loops, checks the initial component size, then compares the static ranking with the `_back` column at 5%, 10%, 18% and 25% removal, rounding to a whole vertex. It uses `TAD(reference_solver=True)` to select LSMR and NumPy tie handling. At 18%, the residual sizes on the reef and neural networks are 4/50 and 64/297. On `net_green_eggs`, after five removals, the residual size is **4/50 versus 2/50**. The other 55 sizes match exactly.

## Running the checks

From the repository root, use Python 3.12 with the locked dependencies. Ordinary tests run offline. They recompute all 14 MIND ratios and check that Degree, Betweenness, DomiRank, DCRS and GND require at most two percentage points more removals than published on both graphs. The separate strict check reads the recorded CSVs, recomputes agreement in both directions, rejects missing measurements and exits with status 1 on the discrepancies above.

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
python -m benchmarks.check "$out"
```

## Other evidence and limits

- Eighteen selectors must beat the mean of 100 random deletion sequences on each of Karate Club, Les Misérables and Florentine families. The test sums the largest component after each removal through a quarter of the graph, matching the actual number of deletions if APTA stops early.
- Small graphs exercise bridge optima, cycle and core collapse, directed reachability, budgeted path cuts and spatial coverage. The MIND checkpoint misses the single-deletion optimum on two joined eight-node cliques. The test records this expected failure explicitly. Its residual size is 15 versus the optimum of 8.
- Formula tests cover examples such as [LGD-NA](../tests/test_recent_selectors.py), [BPDH](../tests/test_bpdh.py), [GND](../tests/test_gnd.py) and [SPR](../tests/test_spr.py). These comparisons do not establish published performance on larger graphs.
- The default [GASC fixtures](../tests/conftest.py) use 16 training graphs and 40 epochs per variant. Set `ND_FULL_GASC=1` to request the model defaults. The full training budget has not been validated here. FINDER and SHEAR tests cover short training runs. GDM and CoreGDM use degree-based supervision. Their original training pipelines and performance remain unverified.

## Evidence by selector

The nine methods above have published targets. The table lists the other 48 and the strongest type of check performed here. Within a row, a check named for a single method applies only to that method.

| Selectors | What the tests establish |
| --- | --- |
| AdaptiveDegree, AdaptiveBetweenness, APTA, CollectiveInfluence, CIDR, CoreHD, LGDNA, CommunityBridge, ExplosiveImmunization, EntanglementCentrality, MultiscaleEntanglementCentrality, MHRL, AMH | [Single-cut optima and removal curves](../tests/test_selector_objectives.py). [APTA](../tests/test_classical_selectors.py) also has exhaustive small-graph checks. [CIDR](../tests/test_cidr.py) and [LGDNA](../tests/test_recent_selectors.py) have independent score calculations. ExplosiveImmunization uses a local pair-loss heuristic. |
| BruteForce, DistanceCriticalNodes, MinSum | [Path optimum](../tests/test_brute_force.py), [exhaustive comparison](../tests/test_distance_critical.py) and [component size after reinsertion](../tests/test_selector_objectives.py), respectively. |
| AcquaintanceImmunization, NetShield, FitnessCentrality, MultiplexHDA | [Nominations and dense shield values](../tests/test_classical_selectors.py), [fitness updates](../tests/test_fitness_centrality.py) and [mutual connectivity](../tests/test_multiplex_hda.py). |
| CollapsedCore, WeakNeighbor, CollapsedTruss, GreedyCoreCut, ShapleyCoreCut, BPDH, BPDH_Accurate | [Core or truss collapse](../tests/test_selector_objectives.py), [Shapley allocation](../tests/test_shapley_core_cut.py) and [edge messages and feasible forest budgets](../tests/test_bpdh.py). |
| GirvanNewman, LaplacianEdgeDismantling, CEP | [Bridge-edge removal](../tests/test_selector_objectives.py) and [component splitting](../tests/test_laplacian_edge.py). |
| StrongPairGreedy, DNE, DNE_MF | [Strongly connected pairs](../tests/test_strong_pair_greedy.py) and [directed return-arc examples](../tests/test_selector_objectives.py). |
| DisintegrationCircleModel, GA_SNDHC, RegionCentralityRSD, RegionCentralityRSE, TileDamage | [Spatial coverage, cost and overlap](../tests/test_spatial.py), [star fragmentation](../tests/test_selector_objectives.py) and [tile crossings](../tests/test_tile_damage.py). |
| PathAttackGreedySelector, PathAttackLPSelector, EigenScoreCutSelector, NaiveEdgeCutSelector | [Protected path and cut budget](../tests/test_pathattack.py), plus weighted cost and ties for the LP. |
| GASC_BA, GASC_CM | [Loss gradients and Karate Club fragmentation](../tests/test_gasc.py), plus three seeded synthetic network curves for GASC_BA. |
| GDM, CoreGDM, FINDER, SHEARSelector | [Label invariance](../tests/test_gdm.py), [disconnected cores](../tests/test_coregdm.py) and [policy updates and valid actions](../tests/test_selector_objectives.py). |
