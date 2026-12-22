"""Replay SHEAR full orders before and after grouping edges by split."""

from statistics import mean, median
import networkx as nx
from . import shear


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
            grouped = shear.SHEARSelector.group_split_edges(g, order)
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
