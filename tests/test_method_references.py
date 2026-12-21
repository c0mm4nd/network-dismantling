"""Independent formula and finite-instance checks beyond the fixed quality baseline."""

from collections import Counter
from itertools import combinations
from math import comb

import networkx as nx
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.stats import entropy

from benchmarks.coverage import largest, residual, selectors

CHECKS = {}


def reference(*names):
    def register(fn):
        for name in names:
            if name in CHECKS:
                raise ValueError(f"Duplicate check for {name}")
            CHECKS[name] = fn
        return fn

    return register


@reference("APTA")
def articulation_fragments(cls):
    for seed in range(5):
        g = nx.random_labeled_tree(19, seed=seed)
        cuts = cls().select(g, 3)
        assert len(cuts) == 3
        for cut in cuts:
            parts = list(nx.connected_components(g))
            size = max(map(len, parts))
            scores = {
                v: largest(residual(g.subgraph(c), [v]))
                for c in parts
                if len(c) == size
                for v in c
            }
            assert scores[cut] == min(scores.values())
            g.remove_node(cut)


@reference("CIDR")
def reinsertion(cls):
    for radius in [1, 2, 3]:
        g = nx.barabasi_albert_graph(22, 2, seed=24)
        h = g.copy()
        pool = []
        for _ in range(9):
            distances = dict(nx.all_pairs_shortest_path_length(h))
            scores = {
                v: (h.degree(v) - 1)
                * sum(h.degree(u) - 1 for u, d in distances[v].items() if d == radius)
                for v in h
            }
            pool.append(max(scores, key=scores.get))
            h.remove_node(pool[-1])
        restored = []
        active = set(h)
        while pool:
            v = min(
                pool,
                key=lambda x: len(
                    nx.node_connected_component(g.subgraph(active | {x}), x)
                ),
            )
            active.add(v)
            pool.remove(v)
            restored.append(v)
        assert cls(radius, 9).select(g, 5) == restored[::-1][:5]


@reference("CommunityBridge")
def intercommunity_links(cls):
    g = nx.barabasi_albert_graph(24, 3, seed=4)
    groups = [set(range(10)), set(range(10, 18)), set(range(18, 24))]

    def partition(h):
        return [c & set(h) for c in groups]

    cuts = cls(partition).select(g, 6)
    assert len(cuts) == 6
    for v in cuts:
        c = max(partition(g), key=len)
        counts = Counter(u for u, w in nx.edge_boundary(g, c))
        assert v in c and counts[v] == max(counts.values())
        g.remove_node(v)


@reference("EntanglementCentrality", "MultiscaleEntanglementCentrality")
def heat_kernel(cls):
    g = nx.barabasi_albert_graph(11, 2, seed=31)
    multi = cls.__name__.startswith("Multi")
    ts = [0.1, 0.7, 2.0] if multi else [0.7]

    def score(v):
        h = g.copy()
        h.remove_edges_from(list(h.edges(v)))
        lap = np.diag([d for _, d in h.degree]) - nx.to_numpy_array(h)
        return sum(
            entropy(np.linalg.svd(expm(-t * lap), compute_uv=False), base=2) for t in ts
        )

    model = cls(ts if multi else ts[0])
    cuts = model.select(g, 3)
    assert len(cuts) == 3
    for i, v in enumerate(cuts):
        best = max(score(u) for u in g if g.degree(u) and u not in cuts[:i])
        assert score(v) == pytest.approx(best)
        if not multi:
            g.remove_edges_from(list(g.edges(v)))


@reference("AcquaintanceImmunization")
def nomination_law(cls):
    g = nx.lollipop_graph(5, 4)
    samples = 4096
    counts = Counter(cls(seed=i).select(g, 1)[0] for i in range(samples))
    for v in g:
        probability = sum(1 / g.degree(u) for u in g[v]) / len(g)
        assert counts[v] / samples == pytest.approx(
            probability, abs=5 * (probability * (1 - probability) / samples) ** 0.5
        )


@reference("BruteForce")
def cycle_bound(cls):
    for n in range(6, 13):
        g = nx.cycle_graph(n)
        cuts = cls(target_size_ratio=0.35).select(g, n)
        # Each cut can separate one surviving run of at most floor(.35n) vertices.
        limit = int(0.35 * n)
        assert len(cuts) == (n + limit) // (limit + 1)
        assert largest(residual(g, cuts)) <= limit


@reference("NetShield")
def marginal_shield_value(cls):
    for seed in range(3):
        g = nx.barabasi_albert_graph(16, 3, seed=seed)
        a = nx.to_numpy_array(g)
        values, vectors = np.linalg.eigh(a)

        def shield(nodes):
            z = np.zeros(len(g))
            z[nodes] = vectors[nodes, -1]
            return 2 * values[-1] * (z @ z) - z @ a @ z

        cuts = cls().select(g, 6)
        assert len(cuts) == 6
        for i, v in enumerate(cuts):
            prev = cuts[:i]
            assert shield(prev + [v]) == pytest.approx(
                max(shield(prev + [w]) for w in g if w not in prev)
            )


@reference("MultiplexHDA")
def mutual_subsets(cls):
    for seed in range(5):
        a = nx.gnp_random_graph(9, 0.42, seed=seed)
        b = nx.gnp_random_graph(9, 0.42, seed=seed + 21)
        cuts = cls(b).select(a, 3)
        for step in range(3):
            for k in range(len(a), 1, -1):
                candidates = [
                    c
                    for c in combinations(a, k)
                    if nx.is_connected(a.subgraph(c)) and nx.is_connected(b.subgraph(c))
                ]
                if candidates:
                    break
            else:
                assert step == len(cuts)
                break

            def best(c):
                left, right = a.subgraph(c), b.subgraph(c)
                return max(c, key=lambda v: left.degree(v) * right.degree(v))

            v = cuts[step]
            assert v in {best(c) for c in candidates}
            a.remove_node(v)
            b.remove_node(v)


@reference("CollapsedCore", "CollapsedTruss", "GreedyCoreCut")
def greedy_peel(cls):
    truss = cls.__name__ == "CollapsedTruss"
    edges = cls.__name__ == "GreedyCoreCut"
    k = 4 if truss else 3
    for seed in range(3):
        g = nx.gnp_random_graph(13, 0.6, seed=seed)
        cuts = cls(k).select(g, 3)
        for i in range(3):
            if not peel(g, k, truss):
                assert len(cuts) == i
                break

            def score(c):
                return len(peel(residual(g, [c], edges), k, truss))

            assert score(cuts[i]) == min(map(score, g.edges if edges else g))
            g = residual(g, [cuts[i]], edges)


@reference("WeakNeighbor")
def surplus_degree(cls):
    for seed in range(3):
        g = nx.gnp_random_graph(18, 0.58, seed=seed)
        cuts = cls(3).select(g, 4)
        assert len(cuts) == 4
        for cut in cuts:
            h = peel(g, 3)
            surplus = {
                v: h.degree(v) - sum(h.degree(w) for w in h[v]) / h.degree(v) for v in h
            }
            assert surplus[cut] == pytest.approx(max(surplus.values()))
            g.remove_node(cut)


@reference("ShapleyCoreCut")
def exact_marginals(cls):
    g = nx.house_graph()
    m = g.size()

    def size(c):
        return len(peel(residual(g, c, True), 2))

    scores = cls(k=2, samples=1024, seed=12).scores(g)
    assert set(scores) == set(g.edges)
    for e, estimate in scores.items():
        others = set(g.edges) - {e}
        exact = sum(
            (size(c) - size(c + (e,))) / (m * comb(m - 1, k))
            for k in range(m)
            for c in combinations(others, k)
        )
        assert estimate == pytest.approx(exact, abs=0.18)
    assert sum(scores.values()) == pytest.approx(len(g))


@reference("StrongPairGreedy")
def mutual_reachability(cls):
    for seed in range(4):
        g = nx.gnp_random_graph(12, 0.34, seed=seed, directed=True)
        cuts = cls().select(g, 4)

        def count(h):
            tc = nx.transitive_closure(h)
            return sum(
                tc.has_edge(u, v) and tc.has_edge(v, u) for u, v in combinations(h, 2)
            )

        for i in range(4):
            if count(g) == 0:
                assert i == len(cuts)
                break
            scores = {v: count(residual(g, [v])) for v in g}
            assert scores[cuts[i]] == min(scores.values())
            g.remove_node(cuts[i])


@reference("BPDH", "BPDH_Accurate")
def cycle_rank(cls):
    for g in (
        nx.windmill_graph(4, 3),
        nx.complete_graph(5),
        nx.disjoint_union(nx.cycle_graph(5), nx.cycle_graph(7)),
    ):
        cuts = cls().select(g, g.size())
        assert len(cuts) == g.size() - len(g) + nx.number_connected_components(g)
        assert nx.is_forest(residual(g, cuts, True))


@reference("LaplacianEdgeDismantling")
def spectral_bisection(cls):
    for n in [4, 5, 7]:
        g = nx.barbell_graph(n, 0)
        g.add_edge(0, 2 * n - 1)
        _, vec = np.linalg.eigh(nx.laplacian_matrix(g).toarray())
        assert min(abs(vec[:, 1])) > 1e-6
        cross = {frozenset((u, v)) for u, v in g.edges if vec[u, 1] * vec[v, 1] < 0}
        cuts = cls().select(g, len(cross))
        assert set(map(frozenset, cuts)) == cross
        assert largest(residual(g, cuts, True)) == n


@reference("CoreGDM")
def forest_stage(cls):
    model = cls(num_training_networks=0, training_epochs=0)
    for g in (
        nx.path_graph(23),
        nx.balanced_tree(2, 4),
        nx.random_labeled_tree(19, seed=2),
    ):
        cuts = model.select(g, 3)
        assert len(cuts) == 3
        for cut in cuts:
            h = g.subgraph(max(nx.connected_components(g), key=len))
            assert cut in h
            assert largest(residual(h, [cut])) == min(
                largest(residual(h, [v])) for v in h
            )
            g.remove_node(cut)


@reference("SHEARSelector")
def pair_connectivity_reward(cls):
    model = cls()

    def connected(g):
        return sum(nx.has_path(g, u, v) for u, v in combinations(g, 2))

    for g in (nx.path_graph(9), nx.barbell_graph(4, 1)):
        cuts = model.select(g, g.size())
        assert len(cuts) == g.size()
        h = g.copy()
        trace = [connected(g)]
        for edge in cuts:
            before = h.copy()
            h.remove_edge(*edge)
            trace.append(connected(h))
            assert model.calculate_reward(before, h) == pytest.approx(
                1 - trace[-1] / trace[-2]
            )
        assert model.evaluate_attack_sequence(g, cuts) == pytest.approx(
            np.mean(trace[1:]) / trace[0]
        )


@reference("TileDamage")
def interior_intersections(cls):
    for dim in (2, 3):
        g = nx.Graph()
        for axis in range(dim):
            for end in (0, 1):
                p = [0.5] * dim
                p[axis] = 0.1 + 0.8 * end
                g.add_node(2 * axis + end, pos=p)
            g.add_edge(2 * axis, 2 * axis + 1)
        # Only the central tile intersects every segment, all endpoints are outside.
        assert set(cls(5).select_tiles(g, 1)) == set(g.edges)


@reference(
    "PathAttackGreedySelector",
    "PathAttackLPSelector",
    "NaiveEdgeCutSelector",
    "EigenScoreCutSelector",
)
def parallel_routes(cls):
    path = [0, 1, 2, 3]
    for count in (2, 4, 6):
        g = nx.path_graph(4)
        nx.set_edge_attributes(g, 1, "weight")
        for v in range(4, count + 4):
            g.add_edge(0, v, weight=1)
            g.add_edge(v, 3, weight=1 + v % 2)
        # Every independent shortcut or tie must lose at least one edge.
        cuts = cls(0, 3, path).select(g, g.size())
        assert len(cuts) == count
        assert list(
            nx.all_shortest_paths(residual(g, cuts, True), 0, 3, weight="weight")
        ) == [path]


@reference("RegionCentralityRSD", "RegionCentralityRSE")
def region_centrality(cls):
    for seed in range(4):
        g = nx.gnp_random_graph(16, 0.32, seed=seed)
        cells = layout(g)
        cuts = set(cls(num_circles=2, grid_size=2, radius=0.1).select(g, len(g)))

        def score(c, removed):
            incidences = [
                int(u in c) + int(v in c)
                for u, v in g.edges
                if u not in removed and v not in removed
            ]
            return (
                sum(incidences)
                if cls.__name__.endswith("RSD")
                else sum(map(bool, incidences))
            )

        def best(removed):
            scores = [score(c, removed) for c in cells]
            return [c for c, x in zip(cells, scores) if x == max(scores)]

        assert cuts in [a | b for a in best(set()) for b in best(a)]


@reference("DisintegrationCircleModel", "GA_SNDHC")
def circle_optimum(cls):
    for seed in range(3):
        g = nx.barabasi_albert_graph(16, 2, seed=seed)
        cells = layout(g)
        ga = cls.__name__ == "GA_SNDHC"
        kwargs = (
            dict(
                num_generations=6,
                population_size=20,
                node_cost_function=lambda graph, v: 1,
                cost_constraint_alpha=0.5,
            )
            if ga
            else dict(max_iterations=10, num_candidates=12)
        )
        cuts = set(
            cls(num_circles=2, grid_size=2, radius=0.1, **kwargs).select(g, len(g))
        )
        options = [a | b for a, b in combinations(cells, 2)]
        assert cuts in options
        assert largest(residual(g, cuts)) == min(
            largest(residual(g, c)) for c in options
        )


@pytest.mark.parametrize("name", sorted(CHECKS))
def test_independent_reference(name):
    CHECKS[name](selectors()[name])


def peel(g, k, truss=False):
    h = g.copy()
    while True:
        if truss:
            weak = [(u, v) for u, v in h.edges if len(set(h[u]) & set(h[v])) < k - 2]
            h.remove_edges_from(weak)
            h.remove_nodes_from(list(nx.isolates(h)))
        else:
            weak = [v for v, d in h.degree if d < k]
            h.remove_nodes_from(weak)
        if not weak:
            return h


def layout(g):
    cells = [set(range(i, len(g), 4)) for i in range(4)]
    nx.set_node_attributes(
        g,
        {
            v: (0.25 + 0.5 * (i % 2), 0.25 + 0.5 * (i // 2))
            for i, c in enumerate(cells)
            for v in c
        },
        "pos",
    )
    return cells


def test_every_selector_has_additional_evidence():
    from io import StringIO
    from pathlib import Path
    from benchmarks.report import by_selector, write_methods

    root = Path(__file__).parents[1] / "benchmarks" / "results"
    comparisons = set(by_selector(root))
    # Keep the independent test when an external reference becomes available.
    assert set(CHECKS) <= set(selectors())
    assert comparisons.union(CHECKS) == set(selectors())
    exported = StringIO()
    write_methods(exported, root)
    assert exported.getvalue() == (root / "methods.csv").read_text()
