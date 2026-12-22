"""Cost-constrained SNDHC with a variable number of circles (Shen et al.)."""

from bisect import bisect_right
from functools import lru_cache
from itertools import combinations
import random

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..utils.common import require_simple_undirected
from .utils import SpatialUtils


def optimize(model, graph, seed, draws):
    require_simple_undirected(graph)
    if model.performance_metric != "lcc":
        raise ValueError("The published SNDHC objective requires lcc")
    if (
        model.grid_size < 1
        or model.radius < 0
        or not 0 <= model.cost_constraint_alpha <= 1
        or model.population_size < 1
        or draws < 2
        or model.num_generations < 0
        or not 0 <= model.crossover_prob <= 1
        or not 0 <= model.mutation_prob <= 1
    ):
        raise ValueError("Invalid SNDHC settings")
    if not graph:
        return [], []
    labels = list(graph)
    points = np.array([graph.nodes[v][model.pos_attr] for v in labels])
    if points.shape != (len(labels), 2) or not np.all((0 <= points) & (points <= 1)):
        raise ValueError("Expected normalized 2D coordinates")
    centers = SpatialUtils.create_grid_partition(1, 1, model.grid_size)
    hits = cKDTree(points).query_ball_point(centers, model.radius)
    prices = model._compute_node_costs(graph)
    costs = np.array([prices[v] for v in labels], dtype=float)
    if not np.all(np.isfinite(costs) & (costs >= 0)):
        raise ValueError("Expected nonnegative finite costs")
    budget = model.cost_constraint_alpha * costs.sum()
    # Encode only nonempty circles. Keep original grid positions for crossover.
    ids = [i for i, h in enumerate(hits) if h]
    if not ids:
        return [], []
    price = np.array([costs[hits[i]].sum() for i in ids])
    n = len(ids)
    width = (n + 7) // 8
    rng = random.Random(seed)

    def loci(x):
        bits = np.frombuffer(x.to_bytes(width, "little"), dtype=np.uint8)
        return np.flatnonzero(np.unpackbits(bits, bitorder="little"))

    def nodes(indices):
        return [v for j in indices for v in hits[ids[j]]]

    a = nx.to_scipy_sparse_array(graph, nodelist=labels, weight=None, format="csr")
    indptr = a.indptr.astype(np.int32)
    cols = a.indices.astype(np.int32)
    rows = np.repeat(np.arange(len(labels), dtype=np.int32), np.diff(indptr))
    original = max(map(len, nx.connected_components(graph)))

    @lru_cache(maxsize=2048)
    def score(x):
        indices = loci(x)
        used = np.cumsum(price[indices]).searchsorted(budget, side="right")
        if used < len(indices):
            x &= (1 << int(indices[used])) - 1
            indices = indices[:used]
        removed = np.zeros(len(graph), dtype=bool)
        removed[nodes(indices)] = True
        # Turn incident arcs into loops. Exclude the deleted singletons below.
        residual = np.where(removed[rows] | removed[cols], rows, cols)
        matrix = csr_matrix((a.data, residual, indptr), shape=a.shape)
        _, part = connected_components(matrix, directed=False)
        largest = np.bincount(part[~removed]).max(initial=0)
        return int(original - largest), x

    population = {}
    for _ in range(model.population_size):
        order = list(range(n))
        rng.shuffle(order)
        x = 0
        remaining = budget
        for j in order:
            if price[j] > remaining:
                break
            x |= 1 << j
            remaining -= price[j]
        gain, x = score(x)
        population[x] = gain

    for _ in range(model.num_generations):
        weights = list(population.values())
        parents = rng.choices(
            list(population), weights=weights if any(weights) else None, k=draws
        )
        candidates = population.copy()
        for a1, a2 in combinations(parents, 2):
            if rng.random() >= model.crossover_prob:
                continue
            split = bisect_right(ids, rng.randrange(len(centers)))
            mask = (1 << split) - 1
            for child in ((a1 & mask) | (a2 & ~mask), (a2 & mask) | (a1 & ~mask)):
                if rng.random() < model.mutation_prob and 0 < child.bit_count() < n:
                    active = loci(child)
                    old = int(rng.choice(active))
                    new = rng.randrange(n)
                    while (child >> new) & 1:
                        new = rng.randrange(n)
                    child ^= (1 << old) | (1 << new)
                if child not in candidates:
                    gain, x = score(child)
                    candidates[x] = gain
        elite = sorted(candidates, key=candidates.get, reverse=True)[
            : model.population_size
        ]
        population = {x: candidates[x] for x in elite}
    winner = loci(max(population, key=population.get))
    return [ids[i] for i in winner], [labels[v] for v in sorted(set(nodes(winner)))]
