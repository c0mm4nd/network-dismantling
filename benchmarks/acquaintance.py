"""Cohen et al., Fig. 1. A finite-size estimate of the critical removal fraction."""

import networkx as nx
import numpy as np
from network_dismantling.node_selectors import AcquaintanceImmunization

N = 50000
SEEDS = range(3)
TARGETS = {2.2: 0.25, 2.5: 0.265, 2.8: 0.245, 3.1: 0.20, 3.4: 0.14}


def peak(g, order):
    # Replay backwards. The susceptibility excludes the largest cluster.
    uf = nx.utils.UnionFind()
    active = set()
    largest = total = 0
    best = 0
    at = len(order)
    for v in reversed(order):
        active.add(v)
        roots = {uf[w] for w in g[v] if w in active}
        total -= sum(uf.weights[r] ** 2 for r in roots)
        uf.union(v, *roots)
        size = uf.weights[uf[v]]
        largest = max(largest, size)
        total += size**2
        score = (total - largest**2) / len(active)
        if score > best:
            best = score
            at = len(g) - len(active)
    return at


if __name__ == "__main__":
    print("exponent,seed,removed,random", flush=True)
    for exponent in TARGETS:
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            # Continuous scale-free model with lower endpoint m=1 and structural cutoff.
            u = rng.uniform(N ** ((1 - exponent) / 2), 1, N)
            counts = np.rint(u ** (1 / (1 - exponent))).astype(int)
            counts[0] += counts.sum() % 2
            g = nx.Graph(nx.configuration_model(counts.tolist(), seed=seed))
            g.remove_edges_from(list(nx.selfloop_edges(g)))
            order = AcquaintanceImmunization(seed).select(g, N)
            order.extend(nx.isolates(g))
            print(
                exponent,
                seed,
                peak(g, order),
                peak(g, rng.permutation(N).tolist()),
                sep=",",
                flush=True,
            )


def comparisons(root, read, expect):
    from statistics import mean

    rows = read(root / "acquaintance.csv", ["exponent", "seed"])
    expect(rows, ((str(e), str(i)) for e in TARGETS for i in SEEDS))
    for e, ref in TARGETS.items():
        runs = [rows[str(e), str(i)] for i in SEEDS]
        if not all(0 < int(r["removed"]) < int(r["random"]) < N for r in runs):
            raise ValueError("Invalid or inferior nomination threshold")
        yield f"scale-free-{e}", "AcquaintanceImmunization-fraction", mean(
            int(r["removed"]) for r in runs
        ) / N, ref
