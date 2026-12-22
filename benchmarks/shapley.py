"""Medya et al., Fig. 7. Count blue vertices still in the Karate 3-core."""

from math import ceil, log
from statistics import median
import networkx as nx
from network_dismantling.edge_selectors import ShapleyCoreCut

def trace(g, seed, adaptive):
    samples = ceil(log(nx.k_core(g, 3).size()) / 0.05**2)
    model = ShapleyCoreCut(k=3, samples=samples, seed=seed, adaptive=adaptive)
    return " ".join(f"{u}-{v}" for u, v in model.select(g, 10))


if __name__ == "__main__":
    print("seed,cuts,adaptive")
    g = nx.karate_club_graph()
    for seed in range(3):
        print(seed, trace(g, seed, False), trace(g, seed, True), sep=",")


def survivors(trace, k):
    g = nx.karate_club_graph()
    cuts = [tuple(map(int, e.split("-"))) for e in trace.split()]
    if len(cuts) != 10:
        raise ValueError("Invalid Shapley budget")
    for i, (u, v) in enumerate(cuts, 1):
        if not g.has_edge(u, v):
            raise ValueError("Invalid Shapley edge")
        g.remove_edge(u, v)
        if i == k:
            size = len(nx.k_core(g, 3))
    return size


def comparisons(root, read, expect, *, adaptive=False):
    rows = read(root / "shapley.csv", ["seed"])
    expect(rows, ((str(i),) for i in range(3)))
    for k, ref in [(5, 12), (10, 6)]:
        values = []
        for row in rows.values():
            values.append(survivors(row["adaptive" if adaptive else "cuts"], k))
        yield f"Karate-b{k}", "ShapleyCoreCut-vertices", median(values), ref
