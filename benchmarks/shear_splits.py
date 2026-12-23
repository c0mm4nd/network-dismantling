"""Replay SHEAR full orders before and after grouping edges by split."""

from statistics import mean, median
import networkx as nx
from . import shear
from typing import Any, List, Tuple
from network_dismantling.utils.common import require_simple_undirected


def group_split_edges(
    G: nx.Graph, order: List[Tuple[Any, Any]]
) -> List[Tuple[Any, Any]]:
    """Move each edge to the first split separating its endpoints.

    A local postprocessing option for a complete order on a simple graph.
    Each split needs all edges between its two children removed. Moving
    internal cuts later cannot delay that split and preserves all earlier
    ones. Thus every prefix has at most the original connected pair count.
    """
    require_simple_undirected(G)
    edges = list(order)
    position = {frozenset(e): i for i, e in enumerate(edges)}
    if (
        len(edges) != G.size()
        or len(position) != len(edges)
        or any(frozenset(e) not in position for e in G.edges)
    ):
        raise ValueError("Expected a permutation of all graph edges")

    # Undo deletions. At each merge, collect all original edges across
    # the split. Each vertex moves to a larger tree at most log2(n) times.
    tree = {v: {v} for v in G}
    groups = []
    for u, v in reversed(edges):
        small, large = tree[u], tree[v]
        if small is large:
            continue
        if len(small) > len(large):
            small, large = large, small
        cross = sorted(
            position[frozenset((x, y))] for x in small for y in G[x] if y in large
        )
        groups.append(cross)
        large.update(small)
        for x in small:
            tree[x] = large
    return [edges[i] for group in reversed(groups) for i in group]


def scores(root, cache, read, expect, source, *, checkpoint=None):
    if checkpoint is None:
        rows = read(root / source, ["graph", "seed"])
    else:
        full = read(root / source, ["graph", "seed", "checkpoint"])
        rows = {(g, s): row for (g, s, c), row in full.items() if c == checkpoint}
    expect(rows, ((name, str(i)) for name in shear.TARGETS for i in range(3)))
    for name, g in shear.networks(cache):
        for seed in map(str, range(3)):
            row = rows[name, seed]
            raw = shear.area(name, row)
            order = [tuple(map(int, e.split("-"))) for e in row["cuts"].split()]
            grouped = group_split_edges(g, order)
            uf = nx.utils.UnionFind(g)
            total = pairs = 0
            for u, v in reversed(grouped):
                total += pairs
                a, b = uf[u], uf[v]
                if a != b:
                    pairs += uf.weights[a] * uf.weights[b]
                    uf.union(a, b)
            yield name, seed, raw, total / (pairs * g.size())


def comparisons(root, cache, read, expect):
    validation = read(root / "shear_validation.csv", ["seed"])
    expect(validation, ((str(i),) for i in range(3)))
    best = min(
        validation, key=lambda k: mean(map(float, validation[k]["values"].split()))
    )[0]
    values = {}
    for name, seed, raw, grouped in scores(root, cache, read, expect, "shear.csv"):
        if grouped > raw:
            raise ValueError("Grouping increased pair connectivity")
        values.setdefault(name, {})[seed] = grouped
    for name, by_seed in values.items():
        for suffix, value in [
            ("median", median(by_seed.values())),
            ("validation", by_seed[best]),
        ]:
            yield f"{name}-{suffix}", "SHEARSelector-ANC", "group edges by split", value
