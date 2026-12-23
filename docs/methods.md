# Papers and implementations

[README](../README.md#algorithm-catalog) · [2017–2026 index](coverage.md) · [BibTeX](references.bib) · [Runnable example](../examples/13_recent_selectors.py)

## 2026 methods

LGD-NA, MIND and TAD accept a removal budget and leave the input graph intact. They use topology only and require simple, loop-free graphs by default. The comparisons below describe the authors' experiments. The papers use different networks, stopping rules and metrics, so their results do not give a shared ranking.

For higher-order networks, see the [SPR adaptation](#spr) below.

### LGD-NA · ICLR 2026

[Adler et al.](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ab9f9cfe97da3665e08f50ade9f8c4d6-Abstract-Conference.html) evaluated dynamic removal using the area under the largest connected component (LCC) curve. Their local rules ranked highly across domains, while recomputed node betweenness led overall. Figure 2 covers 1,296 networks without reinsertion and 1,237 with reinsertion.

[`LGDNA`](../network_dismantling/node_selectors/lgdna.py) implements the dynamic CPU variant without reinsertion. For adjacent nodes with degrees `d_i`, `d_j` and `c` shared neighbors, it scores each edge according to the selected rule.

| Rule | Edge weight |
|---|---|
| `RA2` (default) | `(d_i - c) * (d_j - c) / (1 + c)` |
| `CND` | `1 / (1 + c)` |
| `RA2num` | `(d_i - c) * (d_j - c)` |

Each round sums incident weights at each node, removes a maximum-strength node and updates affected edges on the residual graph. [College Messages](validation.md#lgd-na) covers all three rules. The budget controls the number of rounds. The authors' GPU timings do not apply to this NetworkX implementation.

### MIND · AAAI 2026

[Tian et al.](https://doi.org/10.1609/aaai.v40i31.39790) report the lowest overall normalized LCC area among the methods in their real-network comparison (Figure 2). [Full text](https://arxiv.org/abs/2508.00706).

[`MIND`](../network_dismantling/node_selectors/mind.py) runs the pretrained actor with six message-passing layers. Each node starts with an all-ones vector. A virtual node aggregates graph context, and the policy chooses the highest-scoring real node at each step. The default uses a fixed removal budget. With `target_fraction=0.1`, components below 10% of the original size leave the policy's observation. Those nodes remain in the returned graph. The [Table 5 comparison](validation.md#mind) sets `allow_self_loops=True` to retain the original loops. Selection stops when the LCC falls below that threshold or the budget runs out.

Inference follows the pretrained actor one action at a time. The [windowed comparison](../benchmarks/mind_refined.py) is a separate diagnostic.

The [upstream checkpoint](https://github.com/HaozheTian/MIND-ND/blob/80d5b3ce0fc1408b678b3684b1c753d3cbbdaf26/saved/mind.ckpt) is distributed under the [MIT license](../network_dismantling/node_selectors/weights/MIND-LICENSE.md). The package stores only the `policy_state_dict` tensors as a compressed NumPy archive. No download or training is required. To reproduce the archive from that checkpoint, run the following in a directory containing `mind.ckpt`.

```python
import numpy as np
import torch

checkpoint = torch.load("mind.ckpt", map_location="cpu", weights_only=True)
actor = checkpoint["policy_state_dict"]
np.savez_compressed("mind.npz", **{name: tensor.numpy() for name, tensor in actor.items()})
```

### TAD · Nature Communications 2026

[Liu et al.](https://doi.org/10.1038/s41467-026-74467-1) study the giant strongly connected component (GSCC) on synthetic and 14 real directed networks. Their reported gains depend on degree heterogeneity and directionality. Use `nx.strongly_connected_components` to measure this objective.

[`TAD`](../network_dismantling/directed/tad.py) solves the sparse trophic-level system in Equation 3, fixing one arbitrary height per weak component. For each edge from a higher level to a lower one, both endpoints receive `(1 + level_drop) ** 2`. The strict inequality follows the Results section and [authors' implementation](https://github.com/GavinHust/TAD/blob/main/Code/TAD_analysis.py). The method ranks nodes once. Equal heights make no contribution, so on balanced graphs all scores can tie. Ties follow the input node order by default. The [published curve comparison](validation.md#tad) uses `reference_solver=True` for LSMR and descending NumPy argsort.

The selector returns the trophic ranking directly. The [adjacent-swap experiment](../benchmarks/tad_refined.py) is a separate diagnostic.

## Classical methods and their objectives

The six selectors in this table work on simple undirected graphs without self-loops. They ignore edge weights and leave the input graph unchanged. The citation counts link to Crossref records and reflect `is-referenced-by-count` on 2026-12-20. Counts vary by index and date.

| Paper | Citations | Selector | What it selects |
|---|---:|---|---|
| Holme et al. (2002), [Attack vulnerability of complex networks](https://doi.org/10.1103/PhysRevE.65.056109) · [preprint](https://arxiv.org/abs/cond-mat/0202410) | [1,597](https://api.crossref.org/works/10.1103/PhysRevE.65.056109) | [`AdaptiveDegree`, `AdaptiveBetweenness`](../network_dismantling/node_selectors/adaptive.py) | Recompute degree (RD) or shortest-path betweenness (RB) after each removal. Use `Degree` and `Betweenness` for a single initial ranking. |
| Girvan & Newman (2002), [Community structure in social and biological networks](https://doi.org/10.1073/pnas.122653799) · [preprint](https://arxiv.org/abs/cond-mat/0112110) | [12,627](https://api.crossref.org/works/10.1073/pnas.122653799) | [`GirvanNewman`](../network_dismantling/edge_selectors/girvan_newman.py) | Cut the edge with the highest betweenness and recalculate. Each cut uses one unit of budget even if the component stays connected. |
| Cohen et al. (2003), [Efficient immunization strategies for computer networks and populations](https://doi.org/10.1103/PhysRevLett.91.247901) · [preprint](https://arxiv.org/abs/cond-mat/0207387) | [935](https://api.crossref.org/works/10.1103/PhysRevLett.91.247901) | [`AcquaintanceImmunization(seed=42)`](../network_dismantling/node_selectors/acquaintance.py) | Sample distinct neighbors nominated by random respondents. This offline implementation scans the original graph to sample the order of first nominations. Isolates cannot be selected. For large sparse graphs, `select_sparse(adjacency, budget)` returns the nominated row indices. |
| Tong et al. (2010), [On the vulnerability of large graphs](https://doi.org/10.1109/ICDM.2010.54) · [PDF](https://faculty.cc.gatech.edu/~badityap/papers/netshield-icdm10.pdf) | [100](https://api.crossref.org/works/10.1109/ICDM.2010.54) | [`NetShield`](../network_dismantling/node_selectors/netshield.py) | Approximate the drop in adjacency spectral radius. A single leading eigenvector scores nodes, with a penalty for overlap between selected neighbors. On disconnected graphs the score may concentrate on one component. |
| Tian et al. (2017), [Articulation points in complex networks](https://doi.org/10.1038/ncomms14223) · [preprint](https://arxiv.org/abs/1609.00094) | [101](https://api.crossref.org/works/10.1038/ncomms14223) | [`APTA`](../network_dismantling/node_selectors/apta.py) | Split a largest component at the cut vertex that minimizes its largest remaining fragment. Check all tied largest components and stop if none has a cut vertex. |

**Choosing a method.** For a quick adaptive baseline, try `AdaptiveDegree`. To study immediate fragmentation, try `APTA`. On a cycle it returns no nodes because any single deletion leaves a connected path. Use `NetShield` when the spectral radius matters. Both betweenness methods repeat a shortest-path computation after every removal, which can dominate runtime.

## Other node selectors

Import these classes from `network_dismantling.node_selectors`.

| Paper | Selector | Method in this repository |
|---|---|---|
| Morone & Makse (2015), [Optimal percolation](https://doi.org/10.1038/nature14604) | `CollectiveInfluence(l=2)` | Combine the node's excess degree with the excess degrees at distance `l`. Recompute after each removal. |
| Braunstein et al. (2016), [Network dismantling](https://doi.org/10.1073/pnas.1605083113) | `MinSum` | Use the time-indexed cavity messages in Appendix C. CoreHD completes any residual cycles after the iteration limit. Split at tree centroids, then optionally reinsert nodes. Use `num_nodes=0` for the variable-size set. |
| Zdeborová et al. (2016), [Fast and simple decycling and dismantling of networks](https://doi.org/10.1038/srep37954) | `CoreHD` | Peel the residual 2-core with seeded tie breaking. Use `decycle(g)` for a forest or `dismantling_set(g, fraction=0.01)` for centroid splitting and reinsertion. |
| Clusella et al. (2016), [Explosive percolation](https://doi.org/10.1103/PhysRevLett.117.208301) | `ExplosiveImmunization` | Use `strategy="reverse"` for the two cluster-growth scores in Eqs. 1–3. The default `"pairs"` preserves the earlier batch heuristic. |
| Ren et al. (2019), [Generalized network dismantling](https://doi.org/10.1073/pnas.1806108116) | `GND(node_costs=costs, use_reinsertion=True)` | Spectral partitioning with a node-to-cost mapping and optional reinsertion. |
| Fan et al. (2020), [Finding key players](https://doi.org/10.1038/s42256-020-0177-2) | `FINDER` | Use `FINDER(checkpoint=path)` for the authors’ FINDER_ND graph network. The default trains a smaller DQN on four features. See [both configurations](validation.md#finder). |
| Grassia et al. (2021), [Machine learning dismantling](https://doi.org/10.1038/s41467-021-25485-8) | `GDM` | Use `GDM(checkpoint=path)` for static residual attention restricted to the largest connected component. See the [weight and evaluation protocol](validation.md#gdm-and-explosive-immunization). Without weights, training uses degree labels. |
| Grassia et al. (2023), [CoreGDM](https://doi.org/10.1007/978-3-031-28276-8_8) | [`CoreGDM`](../network_dismantling/node_selectors/gdm.py) | Use `CoreGDM(checkpoint=path)` for published attention weights within the largest residual 2-core and [rooted tree-centroid splitting](experiments.md#coregdm-on-cyclic-graphs). Without weights, training uses core degrees. |
| Ghavasieh et al. (2023), [Dismantling information flow](https://doi.org/10.1103/PhysRevResearch.5.013084) | `EntanglementCentrality`, `MultiscaleEntanglementCentrality` | Compare signed diffusion entropy changes after detaching each vertex. Keep isolated vertices in both spectra. The [local multiscale extension](experiments.md#multiscale-entropy-and-information-flow) sums gains across diffusion times and optionally recomputes them with `adaptive=True`. |
| Hong et al. (2025), [Structural vulnerability](https://doi.org/10.1016/j.chaos.2025.116148) | `GASC_BA`, `GASC_CM` | Train attention networks with shortcut connections using synthetic graphs. CM samples 50 candidate sequences and matches mean degree among those with even sums. Both constructors start training. See the [transport comparison](validation.md#gasc). |
| Wu et al. (2025), [Reinforcement learning and meta-heuristics](https://doi.org/10.1088/2632-072X/adfff1) | `AMH`, `MHRL` | Minimize Schneider robustness over full permutations by adaptive operator selection or Q-learning. Return the requested prefix. [MHRL operator ablations](experiments.md#wu-empirical-networks) use `operators=`. |

## Edges, directed graphs and spatial networks

| Input and module | Selector | Paper and objective |
|---|---|---|
| Edges · `edge_selectors` | `BPDH`, `BPDH_Accurate` | [Peng et al. (2024)](https://doi.org/10.3390/e26030248) study higher-order dismantling. BPDH uses edge messages from Eqs. 4–7 with damping, a k-core stop and an optional absolute `max_component` limit. BPDH_Accurate is a separate greedy baseline. For a zero 2-core target it minimizes the number of forest cuts. |
| Edges · `edge_selectors` | `CEP` | [Wu et al. (2026)](https://doi.org/10.1016/j.ipm.2025.104295) merge adjacent Louvain communities below a component-size limit and reorder intercommunity cuts. |
| `nx.DiGraph` · `directed` | `DNE`, `DNE_MF` | [Wu et al. (2025)](https://doi.org/10.1016/j.chaos.2025.116404) model directed information flow across time scales. The [BG experiment](validation.md#dne) uses `DNE_MF(adaptive=False)` and `received_information(G, absorbing_sinks=True)`. Set `DNE(use_mean_field=False)` for the full entropy calculation. |
| Node coordinates · `spatial` | `DisintegrationCircleModel` | [Deng et al. (2019)](https://doi.org/10.1063/1.5093201) place removal circles using tabu search. |
| Node coordinates · `spatial` | `RegionCentralityRSD`, `RegionCentralityRSE` | [Wang et al. (2021)](https://doi.org/10.1063/5.0046731) recalculate degree or edge sums in candidate regions. |
| Node coordinates · `spatial` | `GA_SNDHC` | [Shen et al. (2026)](https://doi.org/10.1016/j.ress.2025.111612) optimize removal regions under heterogeneous costs. Use `optimize_regions(G, seed=0)` for the variable number of circles in the [Minnesota experiment](experiments.md#ga_sndhc-on-minnesota). |

[PATHATTACK](../network_dismantling/edge_selectors/pathattack.py) provides `PathAttackLPSelector` and `PathAttackGreedySelector`. The LP variant uses SciPy HiGHS. [Miller et al. (2021)](https://doi.org/10.1007/978-3-030-86520-7_33) target a specified shortest path by cutting alternative routes. The [2023 extension](https://doi.org/10.1145/3622941) also studies other objectives.

[`SHEARSelector`](../network_dismantling/edge_selectors/shear.py) learns an edge removal sequence using deep reinforcement learning ([Chen et al., 2023](https://doi.org/10.1016/j.knosys.2023.110562)). Train the default model with `train()` or use `SHEARSelector(paper=True)` with `train_steps()` for three-hop aggregation, batched replay and a cost-minimizing decoder. For inference see the [three full training runs and six saved models](experiments.md#full-shear-training). Split grouping is a [separate diagnostic](../benchmarks/shear_splits.py). See [settings and separate results](experiments.md#step-based-training-and-split-grouping). Other edge baselines include `NaiveEdgeCutSelector` and `EigenScoreCutSelector`.

## Additional methods

### CollapsedCore

[Zhang et al. (2017)](https://doi.org/10.1609/aaai.v31i1.10482) · [Implementation](../network_dismantling/node_selectors/collapsed_core.py) · [Tests](../tests/test_collapsed_core.py)

GreedyCKC maximizes the number of followers per removal. It simulates local degree losses only around neighbors of degree-k vertices and skips followers already covered by another cascade. Use `paper_order=True` to try candidates with more degree-k neighbors first. The default resolves ties in initial core order. Vertices peeled as a consequence stay in the graph returned by the removal operator.

### CIDR

[Zhu (2018)](https://doi.org/10.1038/s41598-018-32874-5) · [Implementation](../network_dismantling/node_selectors/cidr.py) · [Tests](../tests/test_cidr.py)

CIDR reorders a collective influence candidate set by the number of nodes reconnected at each insertion. Increasing pool_size above the removal budget also changes membership. Use `CIDR(radius=2, paper=True)` for the [paper’s collapse threshold and batched reinsertion](experiments.md#cidr).

### WeakNeighbor

[Schmidt et al. (2019)](https://doi.org/10.1103/physreve.99.022310) · [Implementation](../network_dismantling/node_selectors/weak_neighbor.py) · [Tests](../tests/test_weak_neighbor.py)

WeakNeighbor maximizes degree minus mean neighbor degree within the residual k-core. It stops when the core disappears. This targets core destruction and can return fewer nodes than requested.

### MultiplexHDA

[Osat et al. (2017)](https://doi.org/10.1038/s41467-017-01442-2) · [Implementation](../network_dismantling/node_selectors/multiplex_hda.py) · [Tests](../tests/test_multiplex_hda.py)

MultiplexHDA(second_layer) implements the adaptive degree-product variant in Supplementary Note 1, one removal per round by default. The [duplex benchmark](../benchmarks/duplex.py) uses `batch_size=10, stop_size=100` to stop when the largest mutually connected component has at most 100 nodes. Use the same labels on both layers. NodeRemovalOperator applies to the first layer. Apply the returned labels to a copy of the second layer to obtain its residual graph.

### CollapsedTruss

[Zhang et al. (2020)](https://doi.org/10.1109/tkde.2018.2880976) · [Implementation](../network_dismantling/node_selectors/collapsed_truss.py) · [Tests](../tests/test_collapsed_truss.py)

The selector tests vertices opposite minimum-support edges, updates triangle support locally and skips followers of earlier candidates. It counts vertices lost from the current k-truss, with only explicit cuts consuming budget. Set `paper_order=True` to visit vertices opposite more minimum-support edges first. The default resolves ties in initial truss order.

### NIRM

[Zhang et al. (2022)](https://doi.org/10.1145/3511808.3557290) · [Implementation](../network_dismantling/node_selectors/nirm.py) · [Tests](../tests/test_nirm.py)

Download the [authors’ one-pass checkpoint](https://raw.githubusercontent.com/JiazhengZhang/NIRM/d6ce63fe5e1cedf50a0baebecc6b2ac3647a70cb/checkpoints/NIRM_onepass.pkl) and pass its local path to `NIRM("NIRM_onepass.pkl")`. This CPU implementation follows the [released inference model](https://github.com/JiazhengZhang/NIRM/tree/d6ce63fe5e1cedf50a0baebecc6b2ac3647a70cb), including its linear feature projection and two-hop ball. It loads the legacy PyG attention weights, computes one ranking and omits training. Weights are external.

### DomiRank

[Engsig et al. (2024)](https://doi.org/10.1038/s41467-023-44257-0) · [Implementation](../network_dismantling/node_selectors/domirank.py) · [Tests](../tests/test_domirank.py)

DomiRank(competition=0.5) uses half the stability limit set by the smallest adjacency eigenvalue. The static ranking solves `(I + σA)x = σA1` on the unweighted graph. The paper also explores tuning competition against a removal curve. Here the caller chooses the fraction.

### FitnessCentrality

[Servedio et al. (2025)](https://doi.org/10.1088/2632-072x/ada845) · [Implementation](../network_dismantling/node_selectors/fitness_centrality.py) · [Tests](../tests/test_fitness_centrality.py)

Starting at one, each node updates its fitness to 0.01 plus the sum of reciprocal neighbor fitnesses until every relative change is below 1%. Set `adaptive=True` to refit after each removal. Nonconvergence raises a NetworkX exception.

### LaplacianEdgeDismantling

[Osat et al. (2023)](https://doi.org/10.1103/physrevresearch.5.013076) · [Implementation](../network_dismantling/edge_selectors/laplacian_edge.py) · [Tests](../tests/test_laplacian_edge.py)

This is the Laplacian eigenmap variant for bond percolation. Each split groups nodes by the sign of the Fiedler vector and shuffles the crossing edges. The budget may end partway through a split. The optional postprocessing step is omitted.

### CommunityBridge

[Musciotto et al. (2023)](https://doi.org/10.1038/s41598-023-40867-2) · [Implementation](../network_dismantling/node_selectors/community_bridge.py) · [Tests](../tests/test_community_bridge.py)

With `global_ranking=True` the published rule considers every vertex, breaking external degree ties by total degree and stopping at three remaining vertices. The benchmark supplies modularity Leiden. The default preserves the preprint rule within the largest community. In this default mode the detector runs again after each removal and stops below community size three or when no edges remain. The default is seeded Louvain. Pass a partition function to use another detector such as Leiden.

### DistanceCriticalNodes

[Salemi et al. (2022)](https://doi.org/10.1287/ijoc.2021.1136) · [Implementation](../network_dismantling/node_selectors/distance_critical.py) · [Tests](../tests/test_distance_critical.py)

This exact small-graph solver handles unit costs and unweighted distances. It minimizes the count of remaining pairs within `cutoff` hops. SciPy solves a sequence of mixed integer programs, adding violated path constraints from the residual graph. The output is an optimal set in input order. Solve again for another budget.

### StrongPairGreedy

[Paudel et al. (2018)](https://doi.org/10.1145/3228332) · [Implementation](../network_dismantling/directed/strong_pair_greedy.py) · [Tests](../tests/test_strong_pair_greedy.py)

This small-graph baseline uses the directed critical node objective. Each trial counts unordered pairs inside all remaining strongly connected components. The selector stops when that count reaches zero. It recomputes components for every candidate and omits the paper’s acceleration techniques.

### TileDamage

[Blagojević et al. (2025)](https://doi.org/10.1038/s42005-025-02228-5) · [Implementation](../network_dismantling/edge_selectors/tile_damage.py) · [Tests](../tests/test_tile_damage.py)

Give each node a 2D or 3D `pos` in the unit box. Straight segments intersect a regular grid with `divisions` cells per axis. Each round selects the cell intersecting the most remaining edges. Use `select_tiles(G, k)` to return all edges in k rounds. Standard `select(G, b)` caps the output at b edges. Cells own their lower boundary and the last cell includes 1. Isolated interior corner contacts are ignored.

### GreedyCoreCut

[Zhu et al. (2018)](https://doi.org/10.1145/3269206.3269254) · [Implementation](../network_dismantling/edge_selectors/greedy_core_cut.py) · [Tests](../tests/test_greedy_core_cut.py)

GreedyCoreCut computes the cascade from each degree-k endpoint. All edges incident to that endpoint produce the same cascade. This avoids rebuilding the entire core for each candidate. Each iteration can proceed even if the immediate gain is zero. The framework returns only explicitly chosen edges.

### ShapleyCoreCut

[Medya et al. (2020)](https://doi.org/10.65109/cryt3038) · [Implementation](../network_dismantling/edge_selectors/shapley_core_cut.py) · [Tests](../tests/test_shapley_core_cut.py)

The AAMAS extended abstract proposes a game-theoretic ranking. This implementation samples permutations of all edges in the initial k-core. An edge receives the number of vertices peeled when it is removed in each permutation. The ranking uses the mean over samples. It can select redundant edges. [Algorithm 2](https://arxiv.org/pdf/1901.02166#page=4) selects a single top-b set. For a restricted candidate game as in Table 3, pass the edges in `candidates`. Edges outside that set still contribute to degrees. See the [30-seed comparison](experiments.md#shapleycorecut-on-karate-club).

### DCRSSelector

[Zhang et al. (2023)](https://doi.org/10.1145/3543507.3583233) · [Implementation](../network_dismantling/node_selectors/dcrs.py) · [Tests](../tests/test_dcrs.py)

The WWW 2023 selector combines diffusion on the original graph with a second graph linking nodes with similar features. Diffusion starts with ones by default and normalizes attention over outgoing edges. Degree, egonet edges and their neighborhood aggregates define the role graph. The loss uses sparse edges, but the cosine similarity matrix is dense. The best observed ranking minimizes the removal count for a 1% largest-component target. Use `DCRSSelector(epochs=1, device="cpu")` for a smoke test.

### SPR

[Zhou et al. (2026)](https://doi.org/10.1038/s42005-026-02601-y) · [Implementation](../network_dismantling/node_selectors/spr.py) · [Tests](../tests/test_spr.py)

This CPU implementation follows the eight features in [Zhou et al.](https://www.nature.com/articles/s42005-026-02601-y) and aggregates degree and egonet edge counts twice by neighbor sums and means (Eqs. 1–2). It fits nonnegative factors by Frobenius loss and chooses the rank by [RolX description length](https://sites.cs.ucsb.edu/~lilei/pubs/henderson2012rolx.pdf#page=3) up to the configured role limit. Two aggregation rounds, max-normalization of the eight inputs and the search cap are implementation choices. The released large-network loader uses four features.

[Supplementary Notes 1–3](https://static-content.springer.com/esm/art%3A10.1038%2Fs42005-026-02601-y/MediaObjects/42005_2026_2601_MOESM2_ESM.pdf) define incidence, weighted vertex degrees, hyperedge sizes and the spectral filter. We use softmax attention over roles and separately over each simplex order. With a single hard role per vertex the weight cancels out of symmetric normalization. The implementation evaluates the normalized incidence factors directly in log space to avoid dividing by tiny weights. The [tests](../tests/test_spr.py) compare values and gradients with dense matrix products.

For Eqs. 5 and 8 we use a Chebyshev recurrence on 2L−I, taking 1 as the spectral upper bound for the normalized incidence Laplacian. The effective coefficients sum to one. Vertex, edge and triangle channels use the respective simplex incidence matrices. For Eq. 6 we use the release’s learned query and key projections and convolution. Order attention follows Eqs. 9–10. Fusion uses two linear layers with eight hidden units and ReLU as detailed in Supplementary Note 3.3. Eq. 12 uses the graph neighbors as in Eq. 1. The [training protocol and results](validation.md#target-set-size) document other differences from the release. The selector returns the unmodified score order.
