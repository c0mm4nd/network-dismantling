"""Osat et al., Fig. 1. Independent ER layers, before reinsertion."""

from network_dismantling.node_selectors import MultiplexHDA
import networkx as nx

N = 10000
SEEDS = range(3)

if __name__ == "__main__":
    print("seed,removed", flush=True)
    for seed in SEEDS:
        a, b = [nx.gnm_random_graph(N, 25000, seed=i) for i in (2 * seed, 2 * seed + 1)]
        cuts = MultiplexHDA(b, batch_size=10, stop_size=100).select(a, N)
        print(seed, len(cuts), sep=",", flush=True)


def comparisons(root, read, expect):
    from statistics import mean

    rows = read(root / "duplex.csv", ["seed"])
    expect(rows, ((str(i),) for i in SEEDS))
    counts = [int(row["removed"]) for row in rows.values()]
    if not all(0 < x < N and x % 10 == 0 for x in counts):
        raise ValueError("Invalid multiplex batch")
    yield "ER-duplex", "MultiplexHDA-fraction", mean(counts) / N, 0.244
