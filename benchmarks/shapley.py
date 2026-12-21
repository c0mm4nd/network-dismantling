"""Medya et al., Fig. 7. Count blue vertices still in the Karate 3-core."""

from math import ceil, log
from statistics import median
import networkx as nx
from network_dismantling.edge_selectors import ShapleyCoreCut

if __name__ == "__main__":
    print("seed,cuts")
    g = nx.karate_club_graph()
    samples = ceil(log(nx.k_core(g, 3).size()) / 0.05**2)
    for seed in range(3):
        cuts = ShapleyCoreCut(k=3, samples=samples, seed=seed).select(g, 10)
        print(seed, " ".join(f"{u}-{v}" for u, v in cuts), sep=",")


def comparisons(root, read, expect):
    rows = read(root / "shapley.csv", ["seed"])
    expect(rows, ((str(i),) for i in range(3)))
    for k, ref in [(5, 12), (10, 6)]:
        values = []
        for row in rows.values():
            g = nx.karate_club_graph()
            cuts = [tuple(map(int, e.split("-"))) for e in row["cuts"].split()]
            if len(cuts) != 10:
                raise ValueError("Invalid Shapley budget")
            for u, v in cuts[:k]:
                g.remove_edge(u, v)
            values.append(len(nx.k_core(g, 3)))
        yield f"Karate-b{k}", "ShapleyCoreCut-vertices", median(values), ref
