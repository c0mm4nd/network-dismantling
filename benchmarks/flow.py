"""Ghavasieh et al. Fig. 3. Ten independent realizations per ensemble."""

from concurrent.futures import ProcessPoolExecutor
import sys
from functools import lru_cache
from statistics import mean
import numpy as np
import networkx as nx
from network_dismantling.node_selectors import (
    EntanglementCentrality,
    MultiscaleEntanglementCentrality,
)

N = 256
TIMES = (1, 3, 5)
BUDGETS = (16, 32, 64)


def graph(kind, seed):
    if kind == "BA":
        return nx.barabasi_albert_graph(N, 6, seed=seed)
    if kind == "ER":
        return nx.fast_gnp_random_graph(N, 12 / (N - 1), seed=seed)
    raise ValueError("Unknown ensemble")


def run(params):
    kind, seed, tau = params
    g = graph(kind, seed)
    model = (
        EntanglementCentrality(tau)
        if tau
        else MultiscaleEntanglementCentrality(TIMES, adaptive=True)
    )
    order = model.select(g, max(BUDGETS))
    return kind, seed, tau, " ".join(map(str, order))


def cases():
    for tau in (0, *TIMES):
        for kind in ("BA", "ER"):
            for seed in range(10):
                yield kind, seed, tau


if __name__ == "__main__":
    print("graph,seed,tau,cuts", flush=True)
    with ProcessPoolExecutor(
        max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 4
    ) as pool:
        for row in pool.map(run, cases()):
            print(*row, sep=",", flush=True)

# Red ARI curves in Fig. 3, digitized at 6.25%, 12.5% and 25%.
REFERENCES = {
    ("BA", 1): (0.985, 0.952, 0.831),
    ("BA", 3): (0.987, 0.963, 0.889),
    ("BA", 5): (0.989, 0.967, 0.891),
    ("ER", 1): (0.989, 0.974, 0.937),
    ("ER", 3): (0.987, 0.967, 0.926),
    ("ER", 5): (0.987, 0.967, 0.930),
}


@lru_cache(maxsize=128)
def traces(kind, seed, order):
    g = graph(kind, seed)
    if (
        len(order) != max(BUDGETS)
        or len(set(order)) != len(order)
        or not set(order) <= set(g)
    ):
        raise ValueError("Invalid diffusion order")
    result = {}
    for i, v in enumerate(order, 1):
        g.remove_node(v)
        if i in BUDGETS:
            # For Eq. 2 sum the non-diagonal mass and divide by N-i.
            spectrum = np.linalg.eigvalsh(nx.laplacian_matrix(g).toarray())
            for tau in TIMES:
                result[tau, i] = float(1 - np.exp(-tau * spectrum).mean())
    return result


def comparisons(root, read, expect):
    rows = read(root / "flow.csv", ["graph", "seed", "tau"])
    expect(rows, ((kind, str(seed), str(tau)) for kind, seed, tau in cases()))
    values = {}
    for kind, seed, tau in cases():
        order = tuple(map(int, rows[kind, str(seed), str(tau)]["cuts"].split()))
        values[kind, seed, tau] = traces(kind, seed, order)
    for (kind, tau), refs in REFERENCES.items():
        for scale, method in [
            (tau, "EntanglementCentrality"),
            (0, "MultiscaleEntanglementCentrality"),
        ]:
            for count, ref in zip(BUDGETS, refs, strict=True):
                score = mean(
                    values[kind, seed, scale][tau, count] for seed in range(10)
                )
                yield f"{kind}256-t{tau}-b{count}", method + "-ARI", round(
                    score, 10
                ), ref
