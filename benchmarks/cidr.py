"""Zhu (2018), Tables 5 and 6. Random networks with fixed expected degree."""

import sys
from hashlib import sha256
import networkx as nx
import numpy as np

from network_dismantling.node_selectors import CIDR

TARGETS = {
    (100_000, 2): (0.0492, 0.0489, 0.0484),
    (100_000, 3): (0.1234, 0.1218, 0.1214),
    (1_000_000, 2): (0.0480, 0.0490, 0.0480),
    (1_000_000, 3): (0.1237, 0.1224, 0.1251),
}


def areas(g, order):
    n = len(g)
    parts = nx.utils.UnionFind()
    largest = 0
    blocks = [0] * 100
    for i in range(n - 1, -1, -1):
        blocks[i * 100 // n] += largest
        v = order[i]
        parts.union(v, *(u for u in g[v] if u in parts.parents))
        largest = max(largest, parts.weights[parts[v]])
    return blocks


def run(g, degree, radius, seed):
    order, count = CIDR(radius).paper_order(g)
    blocks = areas(g, order)
    return (
        len(g),
        degree,
        radius,
        seed,
        count,
        sha256(np.asarray(order, dtype="<i4").tobytes()).hexdigest(),
        sum(blocks) / len(g) ** 2,
        " ".join(map(str, blocks)),
    )


if __name__ == "__main__":
    seed = int(sys.argv[1])
    print("n,degree,radius,seed,pool,digest,robustness,blocks", flush=True)
    for n, d in TARGETS:
        g = nx.fast_gnp_random_graph(n, d / (n - 1), seed=seed)
        for radius in range(3):
            print(*run(g, d, radius, seed), sep=",", flush=True)
        del g


def comparisons(root, read, expect):
    import re
    from math import isclose

    rows = read(root / "cidr.csv", ["n", "degree", "radius", "seed"])
    expect(
        rows,
        ((str(n), str(d), str(radius), "0") for n, d in TARGETS for radius in range(3)),
    )
    for (n, d), targets in TARGETS.items():
        for radius, target in enumerate(targets):
            row = rows[str(n), str(d), str(radius), "0"]
            pool = int(row["pool"])
            blocks = list(map(int, row["blocks"].split()))
            score = sum(blocks) / n**2
            if (
                not 0 < pool <= n
                or pool % (n // 100)
                or not re.fullmatch("[0-9a-f]{64}", row["digest"])
                or len(blocks) != 100
                or blocks != sorted(blocks, reverse=True)
                or not 0 < blocks[-1] <= blocks[0] < n * n // 100
                or max(blocks[pool // (n // 100) :], default=0) > (n // 100) ** 2
                or not isclose(float(row["robustness"]), score, abs_tol=1e-12)
            ):
                raise ValueError("Invalid CIDR curve")
            yield f"ER{n}-d{d}-r{radius}", "CIDR-R", score, target
