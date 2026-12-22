"""Servedio et al., Fig. 5. Fixed fitness ranking on five real graphs."""

import csv
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import networkx as nx
import numpy as np
from scipy.integrate import trapezoid
from scipy.sparse.csgraph import shortest_path

from network_dismantling.node_selectors import FitnessCentrality
from .schneider import graphs
from .transport import load

# n, m, printed areas over the non-isolated fraction, LCC and efficiency.
REFERENCES = {
    "Karate": (34, 78, 0.809, 0.877, 0.922),
    "Train": (64, 243, 0.633, 0.822, 0.843),
    "Jazz": (198, 2742, 0.261, 0.592, 0.600),
    "Dolphins": (62, 159, 0.634, 0.782, 0.798),
    "C.elegans": (297, 2148, 0.509, 0.724, 0.776),
}

FIELDS = ("nonisolated", "lcc", "efficiency")


def networks(cache):
    source = graphs(cache)
    _, worm = next(source)
    _, jazz = next(source)
    yield "Karate", nx.karate_club_graph()
    yield "Jazz", jazz
    yield "C.elegans", worm
    for name, key, digest in [
        (
            "Train",
            "train_terrorists",
            "50d857c24149708584a715f1e5872c22011cdd453ca35ce1fd67a7c6e4235bb4",
        ),
        (
            "Dolphins",
            "dolphins",
            "087b9a5220a29be1335b44a088e90752d35fc917cd9f54038382883685b563e9",
        ),
    ]:
        data = load(
            cache,
            key + ".csv.zip",
            f"https://networks.skewed.de/net/{key}/files/{key}.csv.zip",
            digest,
        )
        with ZipFile(BytesIO(data)) as archive:
            links = csv.reader(archive.read("edges.csv").decode().splitlines())
            next(links)
            g = nx.Graph()
            g.add_nodes_from(range(REFERENCES[name][0]))
            g.add_edges_from((int(u), int(v)) for u, v, *_ in links)
            yield name, g


def efficiency(g):
    if g.size() == 0:
        return 0.0
    a = nx.to_scipy_sparse_array(g, weight=None, dtype=float, format="csr")
    a.indices = a.indices.astype(np.int32, copy=False)
    a.indptr = a.indptr.astype(np.int32, copy=False)
    distances = shortest_path(a, unweighted=True)
    np.fill_diagonal(distances, np.inf)
    return float((1 / distances).sum() / (len(g) * (len(g) - 1)))


def trace(g):
    h = g.copy()
    for node in FitnessCentrality().select(g, len(g)):
        h.remove_node(node)
        yield node, len(h) - sum(1 for _ in nx.isolates(h)), max(
            map(len, nx.connected_components(h)), default=0
        ), efficiency(h)


def comparisons(root, read, expect):
    rows = read(root / "fitness.csv", ["graph", "rank"])
    expect(
        rows,
        (
            (name, str(i))
            for name, (n, *_) in REFERENCES.items()
            for i in range(1, n + 1)
        ),
    )
    for name, (n, _, *refs) in REFERENCES.items():
        series = [rows[name, str(i)] for i in range(1, n + 1)]
        counts, lcc, eff = np.array(
            [[float(r[field]) for field in FIELDS] for r in series]
        ).T
        remain = np.arange(n - 1, -1, -1)
        if not (
            len({r["node"] for r in series}) == n
            and np.all(
                (counts >= 0) & (counts <= remain) & (counts == np.floor(counts))
            )
            and np.all((lcc >= 0) & (lcc <= remain) & (lcc == np.floor(lcc)))
            and np.all(np.diff(lcc) <= 0)
            and np.all(np.diff(counts) <= 0)
            and np.all((eff >= 0) & (eff <= 1))
            and eff[0] > 0
            and np.all((lcc <= 1) == (counts == 0))
            and np.all((eff == 0) == (counts == 0))
        ):
            raise ValueError("Invalid fitness trace")
        curves = (counts / np.maximum(1, remain), lcc / n, eff / eff[0])
        for field, curve, target in zip(FIELDS, curves, refs, strict=True):
            yield name, f"FitnessCentrality-{field}-AOC", float(
                1 - trapezoid(curve, dx=1 / n)
            ), target


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("graph", "rank", "node", *FIELDS))
    for name, g in networks(Path(sys.argv[1])):
        if (len(g), g.size()) != REFERENCES[name][:2]:
            raise ValueError("Unexpected fitness input")
        for i, row in enumerate(trace(g), 1):
            writer.writerow((name, i, *row))
