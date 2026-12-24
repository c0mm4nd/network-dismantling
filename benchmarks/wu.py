"""Wu et al., Tables 2 and 5. Replay complete removal orders on empirical networks."""

from network_dismantling.selector import selector_id
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import networkx as nx

from . import email_cores, review, schneider
from .cache import load

REAL = {
    "Airports-Brazil": (131, 1003, 0.179, 0.170),
    "Fat200": (200, 1534, 0.161, 0.138),
    "Ce-Gt": (878, 3181, 0.073, 0.074),
    "Email-univ": (1133, 5451, 0.222, 0.210),
    "USAir97": (332, 2126, 0.094, 0.085),
}
SEEDS = range(3)
TOPOLOGY = {
    "Airports-Brazil": "fd66754649cadabfc8a29b937d15638d5b16e86ae84609b12abad4830227d1c1",
    "Fat200": "324a2245c7f82cd4896f9a05c8518b15049c8cbf7cc665634e34e5752c3b3892",
    "Ce-Gt": "8cf3282c91352439a68779fce2377e3b5c8b73d14fbd578a95030eba286bc090",
    "Email-univ": "6d2bd3f0ffb1bfd779ffcdfd1ae1f8e340e700903eaa93aa63cca6b8079ac9ae",
    "USAir97": "34e320afd3685cc499e77c70c32f2c1865c1a1b20a0d3ea478f8224f6d8e341e",
}


def empirical(cache):
    edges = load(
        cache,
        "brazil-airports.edgelist",
        "https://raw.githubusercontent.com/leoribeiro/struc2vec/77b4cc63e79a37b1496f340c7772d932038417ec/graph/brazil-airports.edgelist",
        "896b7bd460ad2da9160888d99bc9099ffe8ed7de3e410833889ea393831bcaa7",
    )
    g = nx.parse_edgelist(edges.decode().splitlines(), nodetype=int, data=False)
    g.remove_edges_from(list(nx.selfloop_edges(g)))
    yield "Airports-Brazil", g
    archive = load(
        cache,
        "c-fat200-1.zip",
        "https://nrvis.com/download/data/dimacs/c-fat200-1.zip",
        "85b52bf3a3e88e0ba540b3f98faf8b256d62340e184a03d1379a327c229df3ec",
    )
    with ZipFile(BytesIO(archive)) as z:
        lines = z.read("c-fat200-1.mtx").decode().splitlines()
    yield "Fat200", nx.parse_edgelist(lines[2:], nodetype=int, data=False)
    archive = load(
        cache,
        "bio-CE-GT.zip",
        "https://nrvis.com/download/data/bio/bio-CE-GT.zip",
        "04f363219534423e450f6c612bbc72b21316022385c71a2e8aaec146309b3e6e",
    )
    with ZipFile(BytesIO(archive)) as z:
        lines = z.read("bio-CE-GT.edges").decode().splitlines()
    g = nx.parse_edgelist(lines, nodetype=int, data=False)
    yield "Ce-Gt", g.subgraph(max(nx.connected_components(g), key=len)).copy()
    yield "Email-univ", email_cores.graph(cache)
    yield "USAir97", review.graph("inf-USAir97")


def jobs(cache):
    for name, g in empirical(cache):
        if (len(g), g.size()) != REAL[name][:2] or not nx.is_connected(g):
            raise ValueError(f"Invalid empirical graph {name}")
        for seed in SEEDS:
            yield name, seed, nx.convert_node_labels_to_integers(g)


def curve(g, order):
    h = g.copy()
    result = []
    for v in order:
        h.remove_node(v)
        result.append(max(map(len, nx.connected_components(h)), default=0))
    return result


def digest(g):
    edges = sorted((min(u, v), max(u, v)) for u, v in g.edges)
    return sha256(str(edges).encode()).hexdigest()


def score(row, n):
    order = list(map(int, row["order"].split()))
    sizes = list(map(int, row["lcc"].split()))
    if (
        len(order) != n
        or set(order) != set(range(n))
        or len(sizes) != n
        or sizes[-1] != 0
        or any(
            not 1 <= x <= n - i - 1 or x < sizes[i + 1]
            for i, x in enumerate(sizes[:-1])
        )
    ):
        raise ValueError("Invalid Wu removal trace")
    return sum(sizes) / n**2


def record(job, cls, iterations):
    name, seed, g = job
    order = cls(max_iterations=iterations, random_state=seed).select(g, len(g))
    return (
        name,
        seed,
        selector_id(cls),
        len(g),
        g.size(),
        digest(g),
        " ".join(map(str, order)),
        " ".join(map(str, curve(g, order))),
    )


def generate(cache, cls, iterations):
    from functools import partial

    print("graph,seed,method,n,m,sha256,order,lcc", flush=True)
    runner = partial(record, cls=cls, iterations=iterations)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(runner, jobs(cache)):
            print(*row, sep=",", flush=True)


def results(root, read, expect, filename, label):
    rows = read(root / filename, ["graph", "seed"])
    expect(rows, ((name, str(seed)) for name in REAL for seed in SEEDS))
    for name, (n, m, *_) in REAL.items():
        values = []
        for seed in SEEDS:
            row = rows[name, str(seed)]
            if (
                row["method"] != label
                or (int(row["n"]), int(row["m"])) != (n, m)
                or row["sha256"] != TOPOLOGY[name]
            ):
                raise ValueError("Invalid Wu graph or method")
            values.append(score(row, n))
        yield name, values


def comparisons(root, read, expect):
    for name, values in results(root, read, expect, "wu_mhrl.csv", "MHRL"):
        yield name, "MHRL-R", median(values), REAL[name][-1]
    for name, values in results(root, read, expect, "wu_amh.csv", "AMH"):
        yield name, "AMH-R", median(values), REAL[name][-2]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("method", choices=("MHRL", "AMH"), default="MHRL", nargs="?")
    args = parser.parse_args()
    generate(args.cache, getattr(schneider, args.method), 4000)
