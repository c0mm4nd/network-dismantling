"""CoreGDM release tree stage on trees where the 2-core is empty."""

import sys
from hashlib import sha256
from pathlib import Path

import networkx as nx

from network_dismantling.node_selectors import BruteForce, CoreGDM


def cases():
    for n, limit in ((18, 6), (127, 15)):
        for seed in range(3):
            yield f"tree-{n}-{seed}", nx.random_labeled_tree(n, seed=seed), limit


def prefix(g, order, limit):
    h = g.copy()
    for i, v in enumerate(order, 1):
        h.remove_node(v)
        if max(map(len, nx.connected_components(h)), default=0) <= limit:
            return i
    raise ValueError("Missed forest threshold")


if __name__ == "__main__":
    import importlib.util

    path = Path(sys.argv[1])
    if (
        sha256(path.read_bytes()).hexdigest()
        != "3ce84fbe3750faa7bc568cbddab3b8fe637ca79e6966aa94a3e20998c3bd648b"
    ):
        raise ValueError("Unexpected CoreGDM tree breaker")
    spec = importlib.util.spec_from_file_location("author_tree", path)
    author = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    print("graph,cuts")
    for name, g, limit in cases():
        h = author.Graph()
        for v, w in g.edges:
            h.add_edge(v + 1, w + 1)
        order = [v - 1 for v in author.tree_breaker(h, limit)]
        count = prefix(g, order, limit)
        print(name, " ".join(map(str, order[:count])), sep=",")


def comparisons(root, read, expect):
    rows = read(root / "forests.csv", ["graph"])
    expect(rows, ((name,) for name, _, _ in cases()))
    model = CoreGDM(num_training_networks=0, training_epochs=0)
    for name, g, limit in cases():
        order = list(map(int, rows[name,]["cuts"].split()))
        ref = prefix(g, order, limit)
        if len(order) != ref:
            raise ValueError("Unexpected tree trace")
        yield name, "CoreGDM-cost", prefix(g, model.select(g, len(g)), limit), ref
        if len(g) == 18:
            # Cross-method comparison only. No separate paper for exhaustive search.
            exact = BruteForce(target_fraction=limit / len(g)).select(g, ref)
            yield name, "BruteForce-cost", prefix(g, exact, limit), ref
