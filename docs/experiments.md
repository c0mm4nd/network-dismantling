# Experiment settings and limits

The [validation summary](validation.md) distinguishes performance measurements from labels, examples, stage checks and proxies. The [comparison CSV](../benchmarks/results/published.csv) reports every missed target. A one-sided pass can include a small deterioration within the stated tolerance. The separate regression check rejects any deterioration from the saved run beyond floating-point roundoff.

## Table and figure comparisons

- **WeakNeighbor.** [Schmidt et al., Table III](https://doi.org/10.1103/PhysRevE.99.022310) gives critical fractions for regular graphs. For each degree 3 through 7 and each core order from 2 through degree minus one, we average three 16,384-node graphs. The runner verifies that the residual core is empty.
- **CommunityBridge.** For [Musciotto and Miccichè, Table II](https://doi.org/10.1038/s41598-023-40867-2) we use one 500-node Barabási–Albert graph with seed 0 per attachment parameter. We follow the [authors’ published implementation](https://github.com/musci8/DismantlingCommunity/blob/331d698e43e78ed514666d36f063f419e7167c71/dismantle.py) with modularity Leiden and global ranking. Each of 100 seeds drives a fresh partition after every cut down to three vertices. We average the first removal fraction maximizing the second component. Means at 2, 4, 6, 8 and 10 links are 0.10870, 0.26872, 0.38812, 0.46650 and 0.52824. The targets are 0.134, 0.292, 0.402, 0.472 and 0.527. This measures detector variability on fixed graphs.
- **BPDH.** The [Email data](https://deim.urv.cat/~alexandre.arenas/data/xarxes/email.zip) give 1,133 vertices and 5,451 edges after loop removal. [Peng et al.](https://doi.org/10.3390/e26030248) list 1,134 vertices. Table 2 gives 0.82 for eliminating the 2-core and Table 1 gives 0.80 for the combined objective. That ordering is inconsistent for a single deletion sequence. We keep both targets. With ten BP iterations per edge, BPDH reaches both conditions at 4,531 cuts. The local BPDH_Accurate variant uses the same targets as proxies and takes 4,319 then 4,649 cuts. Both use the same forest splitter with maximum size 11. The [replay test](../tests/test_email_replay.py) checks the graph immediately before and after the last cycle disappears. Optional `BPDH.refine_forest_cut(g, cuts, max_component=11)` restores edges in reverse order if they join separate trees without exceeding the size bound. This local refinement reduces the counts to 4,447 (81.58%) and 4,458 (81.78%). The table keeps the unrefined results.
- **APTA and LaplacianEdgeDismantling.** We read [Tian et al., Fig. 6 B-3](https://doi.org/10.1038/ncomms14223) and [Osat et al., Fig. 2c](https://doi.org/10.1103/PhysRevResearch.5.013076) on the US power grid. We round each percentage to the nearest removal count. The budgets span 1–7% of 4,941 nodes and 1–5% of 6,594 edges respectively.
- **MultiplexHDA.** [Osat et al., Fig. 1](https://doi.org/10.1038/s41467-017-01442-2) gives approximately 0.244 before reinsertion. Three independent pairs of 10,000-node layers with 25,000 links each give a mean of 0.24533. We rank by degree product and remove ten shared nodes per round until the largest mutually connected component has at most 100 nodes.
- **AcquaintanceImmunization.** For [Cohen et al., Fig. 1](https://doi.org/10.1103/PhysRevLett.91.247901), the main table keeps the original 50,000-vertex runs. We also ran the one-million-vertex setting in the paper (see below). Degrees follow a rounded continuous power law between one and the square root of graph size. We simplify the configuration graph. We locate the peak of the sum of squared component sizes excluding the largest, divided by the remaining population. Each exponent has three seeds and a random control. At exponent 2.2 the mean threshold is 0.2901 versus approximately 0.25.
- **ShapleyCoreCut.** [Medya et al., Fig. 7](https://arxiv.org/abs/1901.02166) illustrates roughly 12 and 6 surviving Karate Club 3-core vertices after 5 and 10 edge cuts. We sample 1,603 permutations per seed using the ceiling of ln(number of candidate edges) divided by 0.05². Seeds 0–2 give medians of 16 and 15. Both miss. In the [additional adaptive run](../benchmarks/results/shapley.csv) we resample 1,603 permutations after each cut, giving medians of 12 and 6. Only the original static ranking counts in the main comparison. The reference is a count of blue circles in one illustration, with no published variance.

### ShapleyCoreCut on Karate Club

The [30-seed experiment](../benchmarks/results/shapley_seeds.csv) extends the first three runs without changing their scores. All three modes use 1,603 permutations per score estimate. Only the static mode implements [Medya et al., Algorithm 2](https://arxiv.org/pdf/1901.02166#page=4). We chose beam width 16 after trying widths 1, 4, 16 and 64 on seeds 0–3. The following medians use the fifth and tenth cuts of each ten-edge run. The [tests](../tests/test_shapley_search.py) also check separate five-edge requests for the beam search.

| Method | Median survivors after 5 | After 10 | Both optima in one run |
| --- | ---: | ---: | ---: |
| Static Shapley ranking | 16 | 16 | 0/30 |
| Resampling after each cut | 13 | 6 | 7/30 |
| Static ranking with beam search | 12 | 6 | 30/30 |

The [independent integer program](../benchmarks/shapley_seeds.py) maximizes the number of vertices peeled from the initial 3-core. Each incident edge can either be cut or transmit a loss from an earlier peeled neighbor. A vertex of degree d may peel after losing at least d − 2 neighbors. Strictly increasing times along dependencies exclude circular justifications. An actual peeling sequence assigns feasible times, and processing a feasible assignment in time order realizes its claimed losses. We require zero optimality gap and check the resulting graph with NetworkX. Both optima agree with the counts read from Figure 7. The tests also compare this formulation with exhaustive enumeration on smaller graphs.

The main comparison retains the original static estimates. The alternate report keeps its three-seed adaptive results, which are more favorable at five cuts than the expanded sample. The widths and seed study are supplementary.

## Spatial objectives

Coordinates are normalized independently along each axis. Each reported largest connected component (LCC) is the median over seeds 0–2.

- **RegionCentrality.** [Wang et al., Table II](https://doi.org/10.1063/5.0046731) report LCC sizes 1,469 and 1,620 on Minnesota. The reductions match the endpoints at radius 0.04 in Fig. 6b. We use ten circles and 1,000 grid divisions on the 2,642-node, 3,303-edge graph. RSD removes covered vertices, yielding 1,401. RSE removes intersecting segments, yielding 1,394. RSE keeps isolated endpoints and counts 1,189 components versus three in the table. Only the LCC is scored. The [raw data](../benchmarks/results/roads.csv) preserve all four radii and the component counts.
- **DisintegrationCircleModel.** For [Deng et al., Fig. 5d](https://doi.org/10.1063/1.5093201) we use the undirected projection of Chicago Sketch with 933 vertices. Ten circles use a 1,000 by 1,000 search grid with 100 proposals per iteration. We stop after 150 non-improving iterations, below the paper’s 20,000. The four LCC fractions use the complement of the plotted reductions.
- **GA_SNDHC.** [Shen et al., Fig. 1c](https://doi.org/10.1016/j.ress.2025.111612) show an OS6 layout reducing the 24-node Sioux Falls LCC by 20 vertices. With ten circles, grid size 10, radius 0.1, α = 0.5 and p = 1, the three solutions cost 38, 37 and 38. All leave four vertices in the LCC. This compares a feasible illustrated solution with a degree budget of 38. It supplies no estimate of average published GA performance.

## Author code and examples

[Miller et al.](https://arxiv.org/abs/2211.11141) supply four route-cut algorithms. We use Fig. 2 and three Karate Club endpoint pairs with paths ranked fifth, tenth and twentieth by length. Each cut costs one. The [runner](../benchmarks/routes.py) verifies that the prescribed path is uniquely shortest after both the reference and local cuts. Equal costs can correspond to different edge sets.

[PhysNetRobustness](https://github.com/posfaim/PhysNetRobustness) supplies the intersected cells for 1,500 segments in six seeded 2D and 3D layouts. We check each traversal and the optimum first tile. A [second runner](../benchmarks/tile_orders.py) calls the authors’ [C++ greedy implementation](https://github.com/posfaim/PhysNetRobustness/blob/d2581843194260f720d46bc9a0f48b9b338ef274/pnr/PhysNetRobCPP.cpp#L175) through the final edge. Tile indices follow lexicographic coordinate order for both implementations to resolve ties consistently. The [131 batches](../benchmarks/results/tile_orders.csv) agree edge for edge. We also compare the sums of post-removal LCC sizes over the six complete sequences. These are local layouts using the authors’ code. The [CoreGDM release](https://github.com/NetworkScienceLab/CoreGDM) tree stage is exercised on three trees of size 18 with threshold 6 and three of size 127 with threshold 15. All have empty 2-cores. These runs omit learned rankings. BruteForce shares the three smaller targets as a proxy.

The [worked examples](../benchmarks/examples.py) check seven surviving 3-core vertices in Zhang (2017) Example 2, the exact collapser and surviving 4-truss in Zhang (2020) Fig. 5, the two reinsertion choices in Zhu Fig. 1 with the candidate pool fixed, and both deletion budgets on Medya Fig. 3. These examples cover specific decisions.

## Additional performance comparisons

### Wu empirical networks

[Wu et al., Tables 2 and 5](https://doi.org/10.1088/2632-072X/adfff1) report nine empirical networks. The [additional graphs](../benchmarks/wu.py) come from [struc2vec](https://github.com/leoribeiro/struc2vec/tree/77b4cc63e79a37b1496f340c7772d932038417ec/graph), [DIMACS](https://networkrepository.com/c_fat200_1.php), [Ce-Gt](https://networkrepository.com/bio-CE-GT.php), [Email](https://deim.urv.cat/~alexandre.arenas/data/xarxes/email.zip) and the bundled USAir97 dataset. We remove 71 loops from Airports-Brazil and retain the largest component of Ce-Gt. The [tests](../tests/test_wu.py) check all five graphs against Table 2 for vertex count, edge count, diameter, mean clustering and mean path length. We could not verify a copy of the 154-vertex, 206-edge Fiber network.

We take the median Schneider R over seeds 0–2 after 4,000 proposals. The optional [refinement](../benchmarks/results/wu_mhrl_refined.csv) sweeps backward until no adjacent exchange strictly improves the one affected prefix. Every accepted exchange strictly decreases the integer sum of component sizes. Search and refinement use the whole permutation even when the caller requests a short prefix. Refinement adds work after the 4,000 proposals and is disabled by default.

| Network | MHRL Table 5 | MHRL | With refinement | AMH Table 5 | AMH | With refinement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C. elegans | .224 | .22664 | .22336 | .243 | .22257 | .21882 |
| Jazz | .246 | .26783 | .26482 | .340 | .30994 | .30540 |
| David Copperfield | .210 | .22082 | .22003 | .221 | .22202 | .22058 |
| Airports-Brazil | .170 | .17219 | .17004 | .179 | .17318 | .17109 |
| Fat200 | .138 | .14483 | .14397 | .161 | .18613 | .18085 |
| Ce-Gt | .074 | .07095 | .06630 | .073 | .07133 | .06576 |
| Email-univ | .210 | .20843 | .20351 | .222 | .20949 | .20252 |
| USAir97 | .085 | .09228 | .08309 | .094 | .08891 | .07913 |

AMH uses an equal proposal count as a reproducible substitute for the paper’s matched runtime. [Its refinement](../benchmarks/results/wu_amh_refined.csv) brings Fat200 just inside the .181 limit. On Jazz, refined MHRL reaches .26482 against the .266 limit. All 48 searches preserve or improve the largest component size at every budget with refinement. The main report retains the raw results. The alternate report keeps the original three MHRL comparisons at 8,000 proposals and uses the 4,000-proposal refinement for the remaining 13 cases.

[Table 6 ablations](../benchmarks/mhrl_operators.py) restrict both exploration and the Q-learning update to enabled operators. For example, `MHRL(operators=("shift", "reverse"))` applies Rule 6. We use the same seeds for all seven rules and retain the targets as printed even where Tables 5 and 6 differ. [**53 of 56** medians](../benchmarks/results/wu_table6.csv) meet the 0.02 limit. Jazz misses for Rule 6 (.31772 vs .277) and Rule 7 (.26783 vs .246). Fat200 misses for Rule 4 (.20613 vs .166). The full policy reproduces the scores of all 24 Table 5 runs.

### Wu synthetic networks

[Wu et al., Tables 1 and 3](https://doi.org/10.1088/2632-072X/adfff1) report 15 synthetic settings with 300 vertices. The paper says the data are available on request. We generated new graphs with NetworkX 3.3 and seeds 0–2, using the same seed for the search. BA attaches 4 through 8 edges per new vertex. ER uses uniform simple graphs conditioned on the five reported edge counts. WS uses degrees 8 through 16 in steps of two and assumes rewiring probability 0.5. The [runner](../benchmarks/wu_synthetic.py) uses 4,000 proposals for both searches without refinement. Static betweenness serves as a control that does not depend on either search policy.

The [135 orders and curves](../benchmarks/results/wu_synthetic.csv) yield [45 medians](../benchmarks/results/wu_table3.csv). Under the printed labels, **30/45** satisfy the one-sided limit. All 15 ER comparisons miss. BA results are substantially lower than printed. As a diagnostic after inspecting the curves, we also compared BA to ER references and vice versa at matching degrees. The table below gives mean absolute differences over ten settings per method, excluding WS.

| Method | Printed labels | Exchanged BA and ER references |
| --- | ---: | ---: |
| Betweenness | .10567 | .00532 |
| AMH | .09102 | .00936 |
| MHRL | .09156 | .00432 |

The control shows the same reversal as the two searches. Without the original graphs and seeds, this pattern cannot establish a labeling error. Only printed labels determine the pass flags. We report these independently generated networks separately from the empirical benchmarks.

### Multiscale entropy and information flow

[Ghavasieh et al.](https://doi.org/10.1103/PhysRevResearch.5.013084) evaluate individual diffusion times. Our local extension sums the signed entropy gains over several times. The [independent calculation](../benchmarks/multiscale.py) forms the dense heat kernel with a matrix exponential and computes entropy from the singular values of the trace-normalized kernel. The selector uses Laplacian eigenvalues instead. Ranking retains detached vertices. Equation 2 measures off-diagonal flow per surviving vertex after deletion.

We tested static and adaptive selection with times (1, 3, 5) and (1, 3, 10, 30) on Karate, Davis, Florentine and six seeded BA and ER graphs. Each of the 36 runs checks all six removal prefixes at every scale within 1e-9 before reporting the mean. These 756 values check the implementation of the extension. The 18 single-scale figure estimates remain separate proxy targets.

### BruteForce component size target

The [integer program](https://drops.dagstuhl.de/storage/00lipics/lipics-vol063-ipec2016/LIPIcs.IPEC.2016.20/LIPIcs.IPEC.2016.20.pdf#page=11) requires every connected set of ℓ + 1 vertices to contain a deletion. The [benchmark](../benchmarks/component_order.py) enumerates all such sets, minimizes the number of cuts with HiGHS, requires zero optimality gap and checks both residual graphs. The selector searches one oversized connected set at a time and preserves input order among minimum solutions. The [tests](../tests/test_brute_force.py) check tie breaking against exhaustive enumeration. All 14 graph and threshold combinations agree, including 11 and 10 cuts on Karate for limits 2 and 3. These are locally solved instances of a published formulation. The certificate assumes enough search depth and budget to avoid the greedy fallback.

### BPDH_Accurate forest target

For an undirected graph with n vertices, m edges and c components, the [cyclomatic number](https://eprints.whiterose.ac.uk/id/eprint/204184/1/Distance_based_graph_covering_problems_and_cyclomatic_number.pdf#page=4) is m − n + c. Every forest on the surviving vertices has at most n − c edges. Removing non-bridges until no cycle remains attains that lower bound and empties the 2-core. The [live comparison](../benchmarks/cycle_rank.py) checks feasibility and equality on four real graphs, a grid, a disconnected graph with isolates and six seeded synthetic graphs. The [tests](../tests/test_cycle_rank.py) also replay all 4,319 forest cuts on Email in the original order. This certificate covers the local selector’s zero 2-core objective. The separate Email component-size target still uses BPDH as a proxy.

### CoreGDM on cyclic graphs

The [runner](../benchmarks/core_gdm.py) uses three pinned files from the [authors’ release](https://github.com/NetworkDismantling/review/tree/e5b351dfd9a0fcc1baf75125298a5ac1d178c1a8/network_dismantling/CoreGDM). It runs their GAT, attention layer and tree breaker, adapting imports for dense edge indices and inference only. We use one released checkpoint. A local NetworkX driver replaces graph-tool and the training grid. It computes features, peels the 2-core and restricts static rankings to its largest component. We stop at an LCC of at most ⌈0.1N⌉.

The [orders](../benchmarks/results/core_gdm.csv) match on Karate, Florentine families, Les Misérables, Southern Women and six seeded ER and BA graphs. Eight reach tree splitting. The [checkpoint test](../tests/test_core_gdm_release.py) compares all initial 2-core predictions and every deletion. PyG's reverse message direction puts the right attention vector on the sender. Following that convention saved one cut on seven graphs and preserved the count on three. At a tie between centroids we select the one closer to the pending tree root.

### CIDR

[Zhu, Tables 5 and 6](https://doi.org/10.1038/s41598-018-32874-5) reports robustness on four Erdős–Rényi networks. The [runner](../benchmarks/cidr.py) uses NetworkX fast G(n, p), seed 0 and p = d/(n−1) for expected degree d. Each ranking updates collective influence locally, checks the LCC every 1% of N cuts and stops building the pool when the LCC is at most 1% of N. Radius zero uses adaptive degree. We restore the candidates that would rejoin the fewest vertices, computing scores before each batch. We use 0.1% of the initial pool per batch, as stated in Methods. The paper’s example of 20 out of 2,000 would imply 1%. We break ties in CI order and append vertices outside the pool in input order.

| Vertices | Expected degree | Measured R at radii 0 / 1 / 2 | Table 6 |
| ---: | ---: | --- | --- |
| 100,000 | 2 | .0366 / .0353 / .0351 | .0492 / .0489 / .0484 |
| 100,000 | 3 | .1109 / .1098 / .1099 | .1234 / .1218 / .1214 |
| 1,000,000 | 2 | .0361 / .0349 / .0351 | .0480 / .0490 / .0480 |
| 1,000,000 | 3 | .1102 / .1099 / .1099 | .1237 / .1224 / .1251 |

The [recordings](../benchmarks/results/cidr.csv) store 100 consecutive sums of post-removal LCC sizes per graph and radius, the CI pool size and a SHA-256 digest of the full order encoded as little-endian 32-bit integers. Summing the blocks and dividing by N² gives Eq. 2. All 12 values are lower than Table 6. The original random draws and ranking tail are unknown, and one graph per setting cannot establish a systematic improvement.

### GA_SNDHC on Minnesota

[Shen et al., Fig. 12(c)](https://doi.org/10.1016/j.ress.2025.111612) gives a reduction of 0.74 at radius 0.005, α = 0.2 and p = 2. The [runner](../benchmarks/sndhc.py) uses the 2,642-node Minnesota network, a 100 × 100 grid, ten individuals, 20 roulette draws, crossover probability 0.4, mutation probability 0.1 and 1,000 generations. The cost limit is 3,599.6 out of 17,998. The [three solutions](../benchmarks/results/sndhc.csv) cost 3,517, 3,594 and 3,599 and reduce the LCC from 2,640 to 302, 407 and 334 respectively. The median reduction is 0.8735.

The separate `optimize_regions` interface follows Algorithms 1–5 with variable circle counts. We normalize each coordinate independently, center circles on cells, filter empty circles, charge each circle separately and stop before exceeding budget in grid order. We retain distinct elites. Mutation swaps an active and an inactive circle as in Algorithm 5. Section 3.1 also describes an add-only mutation. These choices can affect the gap to the published bar. The [independent replay](../tests/test_sndhc_paper.py) checks every center, radius, vertex, cost and component size. The fixed-count Sioux Falls example still uses `select`.

### GreedyCoreCut

[Medya et al., Algorithm 1 and Fig. 5(c)](https://arxiv.org/pdf/1901.02166#page=7) use greedy cuts as a baseline. The [runner](../benchmarks/enron.py) measures the percentage of the 11,648 initial 5-core vertices lost on [SNAP Enron](https://snap.stanford.edu/data/email-Enron.html). At 100, 200, 300 and 400 cuts, the red diamonds suggest roughly 1.3%, 2.8%, 4.3% and 6.4%. The [saved prefixes](../benchmarks/results/enron.csv) give 4.19%, 6.76%, 8.55% and 10.19% when the entire residual core is recomputed independently.

The gaps are large. The public undirected graph has 36,692 vertices and 183,831 edges, with maximum core number 43 versus 42 in Table 2. We use all current core edges and resolve ties in graph order. The original preprocessing and tie order are uncertain, so these scores cannot establish superiority over the published implementation.

### CollapsedCore and CollapsedTruss

[Zhang et al., Figs. 6(a) and 8(a)](https://doi.org/10.1109/TKDE.2018.2880976) compare follower counts for 20 explicit removals. The [runner](../benchmarks/facebook.py) uses the [SNAP Facebook graph](https://snap.stanford.edu/data/ego-Facebook.html) with 4,039 vertices and 88,234 edges. With `paper_order=True`, Algorithms 3 and 6 prioritize candidates touching more degree-k vertices or opposite more edges of support k−2. Follower counts exclude all 20 explicit removals. The [replay](../tests/test_facebook.py) recomputes both residuals with NetworkX.

| Structure | Initial | Remaining | Followers | Figure estimate | Difference as fraction of initial size |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20-core | 1,854 | 1,522 | 312 | ~320 | −0.0043 |
| 15-truss | 1,707 | 1,410 | 277 | ~295 | −0.0105 |

Both counts fall below the estimated bars. We use the same two percentage point tolerance as for other graph fractions. Ties in initial graph order give 309 and 275 followers respectively.

### GirvanNewman

[Girvan and Newman, Fig. 3](https://arxiv.org/pdf/cond-mat/0112110#page=4) reports community recovery for four groups of 32 vertices. The [runner](../benchmarks/girvan.py) fixes every degree at 16 and averages over seeds 0–99 per point. For half-integer external degree we give half of each group the next higher degree. We randomize Havel–Hakimi realizations with 12 attempted switches per edge within or across groups. These generation details and the maximum one-to-one matching between the first four components and the planted groups are local choices. We recompute edge betweenness after each cut using igraph 0.11.9. Floating-point ties can differ from NetworkX.

At 7.5 external neighbors the [raw partitions](../benchmarks/results/girvan.csv) score 28.62% against approximately 32.5% read from the figure. The other 14 points meet the two percentage point tolerance. An optional [local search](../benchmarks/girvan_refined.py) moves one vertex at a time to increase unweighted modularity on the original graph, keeping four nonempty groups. It uses no planted labels. The [refined partitions](../benchmarks/results/girvan_refined.csv) score 65.34% at 7.5 and preserve or improve the mean at each point. This extra step is outside the original algorithm.

### Fitness centrality

[Servedio et al., Fig. 5](https://doi.org/10.1088/2632-072X/ada845) prints areas over three curves for a fixed ranking. The [runner](../benchmarks/fitness.py) uses unweighted Karate, [Train](https://networks.skewed.de/net/train_terrorists), Jazz, [Dolphins](https://networks.skewed.de/net/dolphins) and C. elegans. We store every deletion, active vertex count, largest component size and global efficiency. For each surviving graph the active fraction excludes isolates from the numerator. The LCC denominator is the original vertex count. Efficiency is the mean reciprocal distance over ordered pairs of distinct survivors, with disconnected pairs contributing zero.

The following integration convention is inferred from the figure and the degree and betweenness controls. We scale efficiency by its first post-removal value, record zero on the empty graph and subtract the trapezoidal area across the N post-removal samples from one, with spacing 1/N. The [15 measured AOCs](../benchmarks/results/published.csv) differ from the printed fitness values by at most 0.0023. We retain the chain label check independently.

### NetShield

The [TIGER implementation](https://github.com/safreita1/TIGER/blob/60ebc3f77904d46691b5adf8b89b669203e8b74e/graph_tiger/attacks.py) is an independent implementation of Tong et al.’s algorithm. Both selectors compute a ten-vertex order on five unweighted graphs. The [runner](../benchmarks/shield.py) computes the largest adjacency eigenvalue of each induced residual graph with a dense symmetric eigensolver. All 20 values agree within floating-point roundoff. The graphs are Karate Club, Florentine families, Les Misérables, Florida Bay and C. elegans. This test does not compare the epidemic curves in the original paper.

### StrongPairGreedy

Replace each edge of Karate Club with two opposite arcs. Every pair within five hops after a given deletion is then mutually reachable. The [Salemi and Buchanan](https://doi.org/10.1287/ijoc.2021.1136) five-hop optimum lower-bounds the *minimum* total number of mutually reachable pairs. For budgets 5, 10 and 15, the [independent witnesses](../benchmarks/strong_pairs.py) attain the lower bounds 45, 6 and 0 even without a hop limit. That proves optimality on these instances. We count unordered pairs by transitive closure, allowing the selector to stop early at zero. This special case cannot establish general performance on asymmetric directed networks. The [asymmetric budget curves](../benchmarks/results/optima.csv) remain separate.

### Acquaintance immunization

The [sparse simulation](../benchmarks/acquaintance_full.py) crosses sample size with an optional degree cutoff. Each cell averages three seeds over independent configuration graphs. Within a seed, both cutoffs transform the same Pareto variates. We round to the nearest integer, cap at N−1, adjust parity, pair shuffled stubs, then remove loops and merge parallel edges. This generator uses NumPy, so the 50,000-vertex controls differ from the earlier NetworkX realizations. The [60 runs](../benchmarks/results/acquaintance_full.csv) include edge counts, maximum degree and random controls.

| Vertices | Additional cutoff | λ=2.2 | 2.5 | 2.8 | 3.1 | 3.4 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 50,000 | √N | .27675 | .27016 | .22663 | .18375 | .12219 |
| 50,000 | None | .22733 | .24335 | .22525 | .18216 | .11147 |
| 1,000,000 | √N | .27409 | .26112 | .23413 | .19277 | .13503 |
| 1,000,000 | None | .22955 | .25463 | .23581 | .19020 | .13009 |
| [Fig. 1](https://arxiv.org/abs/cond-mat/0207387) | Approximate targets | .25 | .265 | .245 | .20 | .14 |

At λ=2.2, increasing N alone leaves the mean above the .27 limit. Removing the extra cutoff has the larger effect. The alternate table uses all five million-vertex settings without that cutoff. Two means (λ=3.1 and 3.4) are higher than on the original smaller graphs. All five meet their bounds. The paper does not specify the exact graph generator or random seeds.

### SHEAR

[CN115169555A, Table 4](https://patents.google.com/patent/CN115169555A/zh) gives full edge-removal curves summarized as normalized pair connectivity. Jazz, Florida Bay (FWFB) and C. elegans have 2,742, 2,075 and 2,148 edges respectively. A static edge-betweenness control yields 0.541, 0.755 and 0.664 versus the reported 0.541, 0.755 and 0.655. A small difference remains on C. elegans. The [runner](../benchmarks/shear.py) verifies the complete edge set by digest and independently reconstructs the summed pair counts by reverse union-find.

Each local model trains on BA graphs for 50 episodes with the default relative connectivity reward. We report two summaries of the same three seeds. The [validation experiment](../benchmarks/results/shear_validation.csv) was added after seeing variability across seeds. It ranks the models by mean ANC on 15 separate BA graphs at sizes 30, 40, 50, 80 and 120. Seed 0 wins with 0.340 against 0.390 and 0.451. The same model is used on all three test graphs. This is a retrospective comparison and uses a reduced training schedule. No original checkpoint was available.

| Graph | Table 4 | Median of seeds 0–2 | Validation-selected |
| --- | ---: | ---: | ---: |
| Jazz | 0.575 | 0.617 | 0.249 |
| FWFB | 0.551 | 0.784 | 0.333 |
| C. elegans | 0.454 | 0.389 | 0.264 |

The [supplementary runs](../benchmarks/results/shear_anc.csv) use `train(anc_reward=True)` to reward negative normalized residual connectivity per cut. Undiscounted rewards sum to negative ANC. These runs use five ten-episode blocks with checkpoint selection on five other BA graphs. All three median ANCs are worse (0.722, 0.844 and 0.569). This protocol also changes the target-update schedule, so the difference cannot be attributed to reward alone. It stays outside the main scores and the default training behavior is unchanged.

#### Step-based training and split grouping

The [step-based runner](../benchmarks/shear_dqn.py) follows [CN115169555A, paragraphs 91–150 and Table 1](https://patentimages.storage.googleapis.com/45/05/87/e7ae46b9ee755b/CN115169555A.pdf). The encoder aggregates sums over three hops, concatenates self and neighbor projections and normalizes endpoint products. The decoder minimizes expected cost. Per-cut cost is residual pair connectivity divided by initial connectivity and original edge count. Training fills a 20,000-transition buffer, samples 32 transitions per update, and synchronizes both target networks every 1,000 updates. Learning rate is 0.00003 and discount is 0.99.

The reduced run uses 5,000 of the published 250,000 updates per seed. Local choices include the degree-plus-ones input, width 64, exploration probability 0.1, edge smoothness coefficient 0.001 and BA training graphs with two attachments. Each seed uses its lowest mean ANC checkpoint across five evaluations of the same 15 synthetic graphs. The selected steps are 3,000, 4,000 and 1,000. The [raw traces](../benchmarks/results/shear_dqn.csv) include all validation scores and nine full orders.

The optional `group_split_edges` pass preserves the sequence of component splits and groups the cuts needed for each split. Reverse insertion identifies the two children of every split. All edges crossing between these children were already cut by the original split time. Completing these groups in split order therefore cannot delay any split or raise pair connectivity at any prefix. This requires the complete order in advance.

| Network | Original median | Original grouped | Step-based median | Step-based grouped |
| --- | ---: | ---: | ---: | ---: |
| Jazz | .6171 | .3100 | .4658 | .3294 |
| FWFB | .7836 | .4103 | .6190 | .4327 |
| C. elegans | .3890 | .2862 | .4826 | .3522 |

The alternate comparison groups the original orders for all three graphs and retains the original validation-selected seed. Step-based results are a separate experiment. The raw C. elegans median increased, and the raw FWFB and C. elegans medians miss the patent targets. Both training configurations pass after grouping.

### Full SHEAR training

The [full run](../benchmarks/shear_full.py) performs 250,000 optimizer updates for **each** seed 0, 1 and 2. Every 5,000 steps we evaluate 15 fixed Barabási–Albert graphs, three at each size 30, 40, 50, 80 and 120. The [150 evaluations](../benchmarks/results/shear_full_validation.csv) select steps 80,000, 45,000 and 145,000 respectively by minimum mean ANC. The first evaluation agrees with the reduced run at step 5,000. We retain both the validation-selected and final models and their [18 complete orders](../benchmarks/results/shear_full.csv).

| Graph | Patent | 250k median | Validation checkpoint median | 250k grouped | Validation checkpoint grouped |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jazz | .575 | .46994 | .46097 | .33149 | .33817 |
| FWFB | .551 | .61774 | .56273 | .41462 | .44144 |
| C. elegans | .454 | .67167 | .70973 | .38571 | .40270 |

Lower is better. At 3% relative tolerance, the raw final medians pass on Jazz alone. Using synthetic validation for each seed also passes on FWFB. C. elegans deteriorates from .48263 in the reduced run. Selecting one seed by the same synthetic criterion picks seed 2 for both protocols. Its raw scores miss all three targets. The [replay](../tests/test_shear_full.py) verifies every recorded ANC independently. After offline grouping both the median and the selected seed pass on all three graphs. This extra computation needs the full sequence. These training results are reported separately from the original six main comparisons.

Use `SHEARSelector.from_pretrained(seed=0, checkpoint="best")` for inference or choose `"latest"` for the final step. The [six local weight files](../network_dismantling/edge_selectors/weights) store the online encoder and decoder as numeric arrays. They omit the optimizer, target history and replay buffer. Run `python -m benchmarks.shear_archive --summary benchmarks/results .cache/nd` to compare both rules with and without grouping.

### Entanglement

[Ghavasieh et al., Fig. 3](https://doi.org/10.1103/PhysRevResearch.5.013084) plots average received information (ARI) under node removal. We read the entanglement curves at 16, 32 and 64 removals out of 256 for diffusion times 1, 3 and 5. We average ten realizations each of BA with six attachments and ER with edge probability 12/255. We keep detached vertices while evaluating entropy in Appendix B. For ARI, Eq. 2 excludes the removed vertices and divides by the surviving population. The [runner](../benchmarks/flow.py) saves each removal order and independently recomputes ARI from the heat trace. Its optional worker count defaults to four.

The single-scale method recomputes all gains after each detachment. The local multiscale extension uses `adaptive=True` to recompute the sum of gains at all three times after every detachment. All 18 mean ARI values decrease compared with the previous static ranking. The published curves are single-scale, so only the single-scale comparisons count as performance results. The multiscale comparisons use them as proxies. Neither the real network in Fig. 5 nor the other two synthetic ensembles are part of this score.

## Independent measurements

The [budget curves](../benchmarks/results/optima.csv) compare budgets 1–3 on Florentine families and two seeded 12-vertex graphs. NetShield reaches the minimum residual spectral radius in 7/9 cases. StrongPairGreedy reaches the minimum count of mutually reachable pairs in 8/9 after dropping every fourth arc from bidirected inputs. SHEAR trains for ten episodes and attains the minimum prefix ANC in 4/9. Dynamic programming tries every possible final cut for each edge subset. These small-instance checks remain independent of the external comparisons.

The [diffusion traces](../benchmarks/results/diffusion.csv) use the bundled unweighted C. elegans graph with 297 vertices and 2,148 edges. We record ARI at times 1, 3, 10 and 30 after 0, 15 and 30 removals. Single-scale rankings recompute at each step. This separate diagnostic uses the default static multiscale order across all four times. An [independent test](../tests/test_diffusion_traces.py) replays each prefix and computes one minus the normalized heat trace. Before any removal, ARI ranges from 0.9723 to 0.9966, above the roughly 0.87–0.90 in [Ghavasieh et al., Fig. 5](https://doi.org/10.1103/PhysRevResearch.5.013084). Both series remain outside the comparison counts.

## Regenerating the author references

The normal [reproduction commands](validation.md#running-the-checks) reuse four frozen reference outputs. To recompute them, use the following commands from the repository root with the same temporary directory and Python environment. The route generator uses a working Gurobi license and restores NumPy’s former float alias within its process. The C++ build below uses macOS. On Linux, omit `-undefined dynamic_lookup` and use `-fPIC`.

```sh
git clone https://github.com/bamille1/PATHATTACK.git "$out/pathref"
git -C "$out/pathref" checkout --detach d6d5e216abe04fc1876897de5ad8642124676ada
uv pip install --target "$out/vendor" --no-deps gurobipy==14.0.0 pandas==2.2.3 python-dateutil six pytz tzdata
PYTHONPATH="$PWD:$out/vendor" python -m benchmarks.routes "$out/pathref" > "$out/routes.csv"

git clone https://github.com/safreita1/TIGER.git "$out/tiger"
git -C "$out/tiger" checkout --detach 60ebc3f77904d46691b5adf8b89b669203e8b74e
PYTHONPATH="$PWD:$out/vendor" python -m benchmarks.shield "$out/tiger" > "$out/shield.csv"

git clone https://github.com/posfaim/PhysNetRobustness.git "$out/tile"
git -C "$out/tile" checkout --detach d2581843194260f720d46bc9a0f48b9b338ef274
clang++ -std=c++17 -O2 -shared -undefined dynamic_lookup \
    -I"$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')" \
    "$out/tile/pnr/PhysNetRobCPP.cpp" -o "$out/PhysNetRobCPP.so"
PYTHONPATH="$PWD:$out" python -m benchmarks.tiles > "$out/tiles.csv"
PYTHONPATH="$PWD:$out" python -m benchmarks.tile_orders > "$out/tile_orders.csv"

curl -fsSL https://raw.githubusercontent.com/NetworkDismantling/review/e5b351dfd9a0fcc1baf75125298a5ac1d178c1a8/network_dismantling/CoreGDM/treebreaker.py -o "$out/ref.py"
python -m benchmarks.forests "$out/ref.py" > "$out/forests.csv"
python -m benchmarks.core_gdm "$out/cache" > "$out/core_gdm.csv"
```
