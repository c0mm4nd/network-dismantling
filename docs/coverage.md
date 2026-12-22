# Network dismantling literature, 2017–2026

[Algorithm catalog](../README.md#algorithm-catalog) · [Implementation notes](methods.md) · [BibTeX](references.bib)

This index covers 84 publications. 38 entries link to local code, including variants and baselines. Two versions of a paper may share a selector. The other 46 entries provide research context or links to external work.

## Reading the index

- Follow a paper title to its DOI or proceedings page. A selector link leads to local code or to notes with code and tests. An implementation link records scope, without claiming that the published experiments were reproduced.
- **Reference** means the paper has no local implementation in this mapping. Reviews, comparisons, applications, theory and external code are also identified separately.
- Compare methods on the same objective and budget. Largest component size, surviving short paths, k-core size and pairwise strong connectivity measure different properties. Node, edge and spatial budgets are also distinct.

## Search scope

The search covers ten publication years, from January 2017 through 20 December 2026. Crossref title searches used up to 300 hits per query. Search terms included network dismantling, network disintegration, optimal percolation, critical node detection, critical node problem, collapsed k-core and core minimization. We also checked proceedings, publisher pages and references from the papers. Years follow publication metadata, including early online records. Conference and journal versions have separate rows when both inform the implementation.

The selection includes major AI, data mining and web conferences, multidisciplinary and field journals, and related optimization work. It also includes specialist venues for edge, spatial, multilayer and higher-order methods. Short contributions are marked. The scope excludes unrelated industrial disassembly and most influence maximization work. Title searches can miss alternate terminology and recently indexed papers. This is a curated index without a universal venue or citation ranking.

## 2026

| Venue | Paper | Local selector or scope |
|---|---|---|
| AAAI | [Learning Network Dismantling Without Handcrafted Inputs](https://doi.org/10.1609/aaai.v40i31.39790) | [`MIND`](../network_dismantling/node_selectors/mind.py) |
| AAAI student abstract | [DDIN: Reinforcement Learning with Asymmetric GNNs for Dismantling Directed Interdependent Networks (Student Abstract)](https://doi.org/10.1609/aaai.v40i48.42209) | Reference |
| ICLR | [Latent Geometry-Driven Network Automata for Complex Network Dismantling](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ab9f9cfe97da3665e08f50ade9f8c4d6-Abstract-Conference.html) | [`LGDNA`](../network_dismantling/node_selectors/lgdna.py) |
| WWW | [Network Dismantling via Reverse Dismantling: Static and Dynamic Algorithms](https://doi.org/10.1145/3774904.3792316) | Reference |
| Communications Physics | [Dismantling complex networks based on higher-order graph neural network](https://doi.org/10.1038/s42005-026-02601-y) | CPU adaptation · [`SPR`](methods.md#spr) |
| EJOR | [An exact algorithm for network dismantling based on Logic-Based Benders Decomposition](https://doi.org/10.1016/j.ejor.2026.11.039) | Reference |
| IEEE TETCI | [Beyond Efficiency: Diverse Network Dismantling With Generative Flow Networks](https://doi.org/10.1109/tetci.2026.3752793) | Reference |
| IEEE TIFS | [Cost-Effective Vital Nodes Identification for Network Dismantling Based on Coarse-Grained Belief Propagation](https://doi.org/10.1109/tifs.2026.3709127) | Reference |
| IEEE Transactions on Networking | [Finding Critical Nodes in Complex Networks Through Graph Contrastive Reinforcement Learning Based on Adaptive Augmentation](https://doi.org/10.1109/ton.2025.3603598) | Reference |
| Information Processing & Management | [Network dismantling with community-based edge percolation](https://doi.org/10.1016/j.ipm.2025.104295) | [`CEP`](../network_dismantling/edge_selectors/cep.py) |
| Nature Communications | [Boosting reinforcement learning for critical node detection with multi-topology training strategies](https://doi.org/10.1038/s41467-026-78707-2) | [Author code](https://github.com/KBhandari11/CriticalNodeDetectionProblem) |
| Nature Communications | [Optimal dismantling of directed networks](https://doi.org/10.1038/s41467-026-74467-1) | [`TAD`](../network_dismantling/directed/tad.py) |
| RESS | [A deep-learning-based approach for temporal transportation network dismantling](https://doi.org/10.1016/j.ress.2026.112588) | Reference |
| RESS | [Multi-objective optimization of network disintegration via deep reinforcement learning](https://doi.org/10.1016/j.ress.2026.112495) | Reference |
| RESS | [Network dismantling based on subgraph growth](https://doi.org/10.1016/j.ress.2025.112033) | Reference |
| RESS | [Spatial network disintegration with heterogeneous cost: Revealing the marginal yet critical regions through genetic algorithms](https://doi.org/10.1016/j.ress.2025.111612) | [`GA_SNDHC`](../network_dismantling/spatial/ga_sndhc.py) |
| Science China Information Sciences | [Neural algorithmic approach to network dismantling](https://doi.org/10.1007/s11432-024-4546-0) | Reference |

## 2025

| Venue | Paper | Local selector or scope |
|---|---|---|
| CIKM | [GRLND: A Graph Reinforcement Learning Framework for Network Dismantling](https://doi.org/10.1145/3746252.3761371) | Reference |
| ICASSP | [Multi-layer Network Disintegration via Deep Reinforcement Learning](https://doi.org/10.1109/icassp49660.2025.10888653) | Reference |
| Chaos, Solitons & Fractals | [A deep learning dismantling approach for understanding the structural vulnerability of complex networks](https://doi.org/10.1016/j.chaos.2025.116148) | [`GASC`](../network_dismantling/node_selectors/gasc.py) |
| Chaos, Solitons & Fractals | [Dismantling directed networks: A multi-temporal information field approach](https://doi.org/10.1016/j.chaos.2025.116404) | [`DNE / DNE_MF`](../network_dismantling/directed/dne.py) |
| Communications Physics | [Network dismantling by physical damage](https://doi.org/10.1038/s42005-025-02228-5) | [`TileDamage`](methods.md#tiledamage) |
| IEEE TNSE | [Efficient Link-Based Spatial Network Disintegration Strategy](https://doi.org/10.1109/tnse.2024.3523952) | Reference |
| IEEE TSMC Systems | [Efficient Continuous Network Dismantling](https://doi.org/10.1109/tsmc.2024.3496694) | Reference |
| Journal of Physics: Complexity | [A reinforcement learning-enhanced meta-heuristic framework for network dismantling](https://doi.org/10.1088/2632-072X/adfff1) | [`MHRL / AMH`](../network_dismantling/node_selectors/mhrl.py) |
| Journal of Physics: Complexity | [Fitness centrality: a non-linear centrality measure for complex networks](https://doi.org/10.1088/2632-072x/ada845) | [`FitnessCentrality`](methods.md#fitnesscentrality) |
| Nature Machine Intelligence | [Deep-learning-aided dismantling of interdependent networks](https://doi.org/10.1038/s42256-025-01070-2) | Reference |
| RESS | [Spatial network disintegration based on spatial coverage](https://doi.org/10.1016/j.ress.2024.110525) | Reference |

## 2024

| Venue | Paper | Local selector or scope |
|---|---|---|
| WWW Companion | [Critical Nodes Detection: Node Merging Approach](https://doi.org/10.1145/3589335.3651485) | Reference |
| Communications Physics | [Identifying key players in complex networks via network entanglement](https://doi.org/10.1038/s42005-023-01483-8) | Reference |
| Entropy | [Network Higher-Order Structure Dismantling](https://doi.org/10.3390/e26030248) | Core stopping rule · [`BPDH`](../network_dismantling/edge_selectors/bpdh.py) |
| IEEE TSMC Systems | [Cost-Effective Network Disintegration Through Targeted Enumeration](https://doi.org/10.1109/tsmc.2024.3454780) | Reference |
| Information Sciences | [Dismantling complex networks with graph contrastive learning and multi-hop aggregation](https://doi.org/10.1016/j.ins.2024.120780) | Reference |
| Nature Communications | [DomiRank Centrality reveals structural fragility of complex networks via node dominance](https://doi.org/10.1038/s41467-023-44257-0) | [`DomiRank`](methods.md#domirank) |
| Nature Reviews Physics | [Robustness and resilience of complex networks](https://doi.org/10.1038/s42254-023-00676-y) | Review |
| RESS | [Spatial network disintegration based on kernel density estimation](https://doi.org/10.1016/j.ress.2024.110005) | Reference |

## 2023

| Venue | Paper | Local selector or scope |
|---|---|---|
| Complex Networks XIV | [CoreGDM: Geometric Deep Learning Network Decycling and Dismantling](https://doi.org/10.1007/978-3-031-28276-8_8) | Adaptation · [`CoreGDM`](../network_dismantling/node_selectors/gdm.py) |
| WWW | [Encoding Node Diffusion Competence and Role Significance for Network Dismantling](https://doi.org/10.1145/3543507.3583233) | [`DCRSSelector`](methods.md#dcrsselector) |
| ACM TKDD | [Attacking Shortest Paths by Cutting Edges](https://doi.org/10.1145/3622941) | Path objective · [`PATHATTACK`](../network_dismantling/edge_selectors/pathattack.py) |
| EJOR | [A fast tri-individual memetic search approach for the distance-based critical node problem](https://doi.org/10.1016/j.ejor.2022.11.039) | Reference |
| EJOR | [Mathematical programming formulations for the Collapsed k-Core Problem](https://doi.org/10.1016/j.ejor.2023.04.038) | Reference |
| Information Sciences | [Generalized network dismantling via a novel spectral partition algorithm](https://doi.org/10.1016/j.ins.2023.03.017) | Reference |
| Knowledge-Based Systems | [Searching High-value Edges Attack sequence through deep Reinforcement learning](https://doi.org/10.1016/j.knosys.2023.110562) | [`SHEARSelector`](../network_dismantling/edge_selectors/shear.py) |
| Physical Review Research | [Dismantling the information flow in complex interconnected systems](https://doi.org/10.1103/PhysRevResearch.5.013084) | [`EntanglementCentrality`](../network_dismantling/node_selectors/entanglement.py) |
| Physical Review Research | [Embedding-aided network dismantling](https://doi.org/10.1103/physrevresearch.5.013076) | Bond variant · [`LaplacianEdgeDismantling`](methods.md#laplacianedgedismantling) |
| Scientific Reports | [Exploring the landscape of dismantling strategies based on the community structure of networks](https://doi.org/10.1038/s41598-023-40867-2) | Leiden and Louvain · [`CommunityBridge`](methods.md#communitybridge) |

## 2022

| Venue | Paper | Local selector or scope |
|---|---|---|
| CIKM | [Dismantling Complex Networks by a Neural Model Trained from Tiny Networks](https://doi.org/10.1145/3511808.3557290) | External weights · [`NIRM`](methods.md#nirm) |
| IEEE TCAS II | [NSKSD: Interdependent Network Dismantling via Nonlinear-Metric](https://doi.org/10.1109/tcsii.2021.3108853) | Reference |
| IEEE TNSE | [Hypernetwork Dismantling via Deep Reinforcement Learning](https://doi.org/10.1109/tnse.2022.3174163) | Reference |
| INFORMS Journal on Computing | [Solving the Distance-Based Critical Node Problem](https://doi.org/10.1287/ijoc.2021.1136) | Unit costs · [`DistanceCriticalNodes`](methods.md#distancecriticalnodes) |
| Journal of Computer and System Sciences | [Complexity of the multilevel critical node problem](https://doi.org/10.1016/j.jcss.2022.02.004) | Complexity analysis |
| Knowledge-Based Systems | [An elitism-based multi-objective evolutionary algorithm for min-cost network disintegration](https://doi.org/10.1016/j.knosys.2021.107944) | Reference |
| Neural Networks | [Neural extraction of multiscale essential structure for network dismantling](https://doi.org/10.1016/j.neunet.2022.07.015) | Reference |
| RESS | [From random failures to targeted attacks in network dismantling](https://doi.org/10.1016/j.ress.2021.108146) | Reference |

## 2021

| Venue | Paper | Local selector or scope |
|---|---|---|
| ECML PKDD | [PATHATTACK: Attacking Shortest Paths in Complex Networks](https://doi.org/10.1007/978-3-030-86520-7_33) | [`PATHATTACK`](../network_dismantling/edge_selectors/pathattack.py) |
| Chaos | [Disintegrating spatial networks based on region centrality](https://doi.org/10.1063/5.0046731) | [`RegionCentrality`](../network_dismantling/spatial/region_centrality.py) |
| IEEE Access | [Dismantling Networks by Skeleton Extraction and Greedy Tree Breaking](https://doi.org/10.1109/access.2021.3086099) | Reference |
| IEEE TEVC | [Variable Population Memetic Search: A Case Study on the Critical Node Problem](https://doi.org/10.1109/tevc.2020.3011959) | Reference |
| IEEE TKDE | [Edge Manipulation Approaches for K-core Minimization: Metrics and Analytics](https://doi.org/10.1109/tkde.2021.3085570) | Reference |
| Nature Communications | [Machine learning dismantling and early-warning signals of disintegration in complex systems](https://doi.org/10.1038/s41467-021-25485-8) | [`GDM`](../network_dismantling/node_selectors/gdm.py) |
| New Journal of Physics | [Network dismantling on factor graphs: break long loops and spare local structures](https://doi.org/10.1088/1367-2630/ac28ca) | Reference |
| Operations Research | [Multilevel Approaches for the Critical Node Problem](https://doi.org/10.1287/opre.2020.2014) | Reference |

## 2020

| Venue | Paper | Local selector or scope |
|---|---|---|
| AAMAS extended abstract | [A Game Theoretic Approach For k-Core Minimization](https://doi.org/10.65109/cryt3038) | Sampling · [`ShapleyCoreCut`](methods.md#shapleycorecut) |
| IEEE Access | [Community Detection Boosts Network Dismantling on Real-World Networks](https://doi.org/10.1109/access.2020.3002807) | Reference |
| IEEE TCAS II | [Dismantling and Vertex Cover of Network Through Message Passing](https://doi.org/10.1109/tcsii.2020.2973414) | Reference |
| IEEE TKDE | [Finding Critical Users in Social Communities: The Collapsed Core and Truss Problems](https://doi.org/10.1109/tkde.2018.2880976) | [`CollapsedTruss`](methods.md#collapsedtruss) |
| Nature Machine Intelligence | [Finding key players in complex networks through deep reinforcement learning](https://doi.org/10.1038/s42256-020-0177-2) | [`FINDER`](../network_dismantling/node_selectors/finder.py) |
| Physical Review E | [Resilience centrality in complex networks](https://doi.org/10.1103/physreve.101.022304) | Reference |
| Physical Review Research | [Optimal percolation in correlated multilayer networks with overlap](https://doi.org/10.1103/physrevresearch.2.033122) | Reference |

## 2019

| Venue | Paper | Local selector or scope |
|---|---|---|
| Chaos | [Optimal disintegration strategy in spatial networks with disintegration circle model](https://doi.org/10.1063/1.5093201) | [`DisintegrationCircleModel`](../network_dismantling/spatial/circle_model.py) |
| IEEE TCYB | [Memetic Search for Identifying Critical Nodes in Sparse Graphs](https://doi.org/10.1109/tcyb.2018.2848116) | Reference |
| PNAS | [Generalized network dismantling](https://doi.org/10.1073/pnas.1806108116) | [`GND / GNDR`](../network_dismantling/node_selectors/gnd.py) |
| Physical Review E | [Minimal sets to destroy the k-core in random networks](https://doi.org/10.1103/physreve.99.022310) | [`WeakNeighbor`](methods.md#weakneighbor) |

## 2018

| Venue | Paper | Local selector or scope |
|---|---|---|
| CIKM | [K-core Minimization](https://doi.org/10.1145/3269206.3269254) | Greedy baseline · [`GreedyCoreCut`](methods.md#greedycorecut) |
| ACM JEA | [Computing Critical Nodes in Directed Graphs](https://doi.org/10.1145/3228332) | Greedy baseline · [`StrongPairGreedy`](methods.md#strongpairgreedy) |
| IEEE TCAS II | [Optimal Dismantling of Interdependent Networks Based on Inverse Explosive Percolation](https://doi.org/10.1109/tcsii.2018.2793257) | Reference |
| Nature Communications | [Finding influential nodes for integration in brain networks using optimal percolation theory](https://doi.org/10.1038/s41467-018-04718-3) | Application |
| Physical Review E | [Dismantling efficiency and network fractality](https://doi.org/10.1103/physreve.98.012316) | Reference |
| Scientific Reports | [A comparative analysis of approaches to network-dismantling](https://doi.org/10.1038/s41598-018-31902-8) | Comparison |
| Scientific Reports | [Improved collective influence of finding most influential nodes based on disjoint-set reinsertion](https://doi.org/10.1038/s41598-018-32874-5) | Budget variant · [`CIDR`](methods.md#cidr) |

## 2017

| Venue | Paper | Local selector or scope |
|---|---|---|
| AAAI | [Finding Critical Users for Social Network Engagement: The Collapsed k-Core Problem](https://doi.org/10.1609/aaai.v31i1.10482) | [`CollapsedCore`](methods.md#collapsedcore) |
| ALENEX | [Computing Critical Nodes in Directed Graphs](https://doi.org/10.1137/1.9781611974768.4) | Greedy baseline · [`StrongPairGreedy`](methods.md#strongpairgreedy) |
| Nature Communications | [Articulation points in complex networks](https://doi.org/10.1038/ncomms14223) | [`APTA`](../network_dismantling/node_selectors/apta.py) |
| Nature Communications | [Optimal percolation on multiplex networks](https://doi.org/10.1038/s41467-017-01442-2) | Adaptive baseline · [`MultiplexHDA`](methods.md#multiplexhda) |
