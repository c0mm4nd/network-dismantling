"""Musciotto & Miccichè Table II. Recompute modularity Leiden after each cut."""

import random
from concurrent.futures import ProcessPoolExecutor
import networkx as nx
from network_dismantling.node_selectors import CommunityBridge

TABLE = {2: 0.134, 4: 0.292, 6: 0.402, 8: 0.472, 10: 0.527}
N = 500
RUNS = 100


def peak(g, order):
    h = g.copy()
    best = 0
    index = None
    for i, v in enumerate(order, 1):
        h.remove_node(v)
        sizes = sorted(map(len, nx.connected_components(h)), reverse=True)
        if len(sizes) > 1 and sizes[1] > best:
            best = sizes[1]
            index = i
    if not best:
        raise ValueError("No second component")
    return index, best


def run(case):
    import igraph as ig
    import leidenalg as la

    links, seed = case
    g = nx.barabasi_albert_graph(N, links, seed=0)
    rng = random.Random(seed)

    def leiden(h):
        names = list(h)
        ids = dict(zip(names, range(len(h))))
        z = ig.Graph(len(h), [(ids[u], ids[v]) for u, v in h.edges])
        parts = la.find_partition(
            z, la.ModularityVertexPartition, seed=rng.randrange(2**31)
        )
        return [{names[i] for i in c} for c in parts]

    order = CommunityBridge(leiden, global_ranking=True).select(g, len(g))
    return links, seed, len(order), *peak(g, order)


if __name__ == "__main__":
    print("links,seed,actions,peak,second", flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(run, ((d, i) for i in range(RUNS) for d in TABLE)):
            print(*row, sep=",", flush=True)


def comparisons(root, read, expect):
    from statistics import mean

    rows = read(root / "communities.csv", ["links", "seed"])
    expect(rows, ((str(d), str(i)) for d in TABLE for i in range(RUNS)))
    for d, ref in TABLE.items():
        samples = [rows[str(d), str(i)] for i in range(RUNS)]
        if not all(
            0 < int(r["peak"]) <= int(r["actions"]) == N - 3
            and 1 <= int(r["second"]) <= (N - int(r["peak"])) // 2
            for r in samples
        ):
            raise ValueError("Invalid community trace")
        yield f"BA500-m{d}", "CommunityBridge-fraction", mean(
            int(r["peak"]) for r in samples
        ) / N, ref
