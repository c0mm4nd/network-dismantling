"""Girvan & Newman Fig. 3. Four planted groups, degree 16 and 100 trials per point."""

from concurrent.futures import ProcessPoolExecutor
import random
import sys
import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment
from network_dismantling.edge_selectors import GirvanNewman

POINTS = {
    **{i / 2: 1.0 for i in range(2, 12)},
    6.0: 0.997,
    6.5: 0.87,
    7.0: 0.54,
    7.5: 0.325,
    8.0: 0.27,
}
SEEDS = range(100)


def mix(edges, rng, external):
    """Degree-preserving switches. Reject loops, parallel and out-of-class edges."""
    pool = list(edges)
    present = set(pool)
    for _ in range(12 * len(pool)):
        i = rng.randrange(len(pool))
        j = rng.randrange(len(pool))
        a, b = pool[i]
        c, d = pool[j]
        if a == c or a == d or b == c or b == d:
            continue
        if rng.getrandbits(1):
            c, d = d, c
        if external and (a // 32 == c // 32 or b // 32 == d // 32):
            continue
        first = (min(a, c), max(a, c))
        second = (min(b, d), max(b, d))
        if first in present or second in present:
            continue
        present.remove(pool[i])
        present.remove(pool[j])
        pool[i], pool[j] = first, second
        present.update((first, second))
    return pool


def graph(z, seed):
    rng = random.Random(seed)
    groups = []
    extra = 16 if z % 1 else 0
    outward = [int(z) + (v < extra) for v in range(32)]
    internal = nx.havel_hakimi_graph([16 - d for d in outward])
    edges = []
    for group in range(4):
        nodes = list(range(32 * group, 32 * (group + 1)))
        rng.shuffle(nodes)
        groups.append(nodes)
        edges.extend(
            mix(
                [tuple(sorted((nodes[u], nodes[v]))) for u, v in internal.edges],
                rng,
                False,
            )
        )
    external = []
    for pair in (0, 2):
        h = nx.bipartite.havel_hakimi_graph(outward, outward, create_using=nx.Graph)
        external.extend((groups[pair][u], groups[pair + 1][v - 32]) for u, v in h.edges)
    edges.extend(mix(external, rng, True))
    rng.shuffle(edges)
    g = nx.Graph(edges)
    if len(g) != 128 or g.size() != 1024 or any(g.degree[v] != 16 for v in g):
        raise ValueError("Invalid planted degree sequence")
    return g


def correct(labels):
    matrix = np.zeros((4, 4), dtype=int)
    if len(labels) != 128 or set(labels) != set("0123"):
        raise ValueError("Invalid four-way partition")
    for i, label in enumerate(labels):
        matrix[i // 32, int(label)] += 1
    return int(matrix[linear_sum_assignment(matrix, maximize=True)].sum())


def run(case):
    z, seed = case
    g = graph(z, seed)
    h = g.copy()
    for count, edge in enumerate(GirvanNewman(backend="igraph").iter_cuts(g), 1):
        h.remove_edge(*edge)
        parts = list(nx.connected_components(h))
        if len(parts) == 4:
            membership = {v: str(i) for i, part in enumerate(parts) for v in part}
            labels = "".join(membership[v] for v in range(128))
            return z, seed, count, correct(labels), labels
    raise ValueError("No four-way split")


if __name__ == "__main__":
    print("zout,seed,cuts,correct,labels", flush=True)
    with ProcessPoolExecutor(
        max_workers=int(sys.argv[1]) if sys.argv[1:] else 3
    ) as pool:
        for row in pool.map(run, ((z, i) for i in SEEDS for z in POINTS)):
            print(*row, sep=",", flush=True)


def comparisons(root, read, expect, *, refined=False):
    file = "girvan_refined.csv" if refined else "girvan.csv"
    rows = read(root / file, ["zout", "seed"])
    expect(rows, ((str(z), str(i)) for z in POINTS for i in SEEDS))
    for z, target in POINTS.items():
        total = 0
        for i in SEEDS:
            row = rows[str(z), str(i)]
            count = correct(row["labels"])
            if count != int(row["correct"]) or (
                not refined and not 3 <= int(row["cuts"]) <= 1024
            ):
                raise ValueError("Invalid Girvan-Newman measurement")
            total += count
        yield f"GN128-z{z}", "GirvanNewman-accuracy", total / (128 * len(SEEDS)), target
