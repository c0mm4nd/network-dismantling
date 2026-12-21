"""Schmidt et al., Table III. Random regular graphs at each published (d, k)."""

import networkx as nx
from network_dismantling.node_selectors import WeakNeighbor

N = 16384
SEEDS = range(3)
TABLE = {
    3: (0.2500,),
    4: (0.3376, 0.0744),
    5: (0.3965, 0.1876, 0.0277),
    6: (0.4438, 0.2644, 0.1081, 0.0134),
    7: (0.4831, 0.3206, 0.1813, 0.0686, 0.0077),
}

if __name__ == "__main__":
    print("degree,k,seed,n,removed", flush=True)
    for d in TABLE:
        for seed in SEEDS:
            g = nx.random_regular_graph(d, N, seed=seed)
            for k in range(2, d):
                cuts = WeakNeighbor(k).select(g, N)
                h = g.copy()
                h.remove_nodes_from(cuts)
                if len(set(cuts)) != len(cuts) or nx.k_core(h, k):
                    raise ValueError("Core remains or duplicate action")
                print(d, k, seed, N, len(cuts), sep=",", flush=True)


def comparisons(root, read, expect):
    from statistics import mean

    rows = read(root / "regular.csv", ["degree", "k", "seed"])
    expect(
        rows,
        ((str(d), str(k), str(i)) for d in TABLE for k in range(2, d) for i in SEEDS),
    )
    for d, targets in TABLE.items():
        for k, ref in enumerate(targets, 2):
            runs = [rows[str(d), str(k), str(i)] for i in SEEDS]
            if not all(int(r["n"]) == N and 0 < int(r["removed"]) <= N for r in runs):
                raise ValueError("Invalid random regular trial")
            yield f"regular-d{d}-k{k}", "WeakNeighbor-fraction", mean(
                int(r["removed"]) for r in runs
            ) / N, ref
