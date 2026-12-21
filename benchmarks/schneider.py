"""Wu et al., Table 5. Run independently with python -m benchmarks.schneider CACHE."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import median
from urllib.request import urlopen
from zipfile import ZipFile
import sys

import networkx as nx

from network_dismantling.node_selectors import AMH, MHRL, Betweenness, DomiRank
from .review import graph

REFERENCES = {
    "C.elegans": (0.347, 0.307, 0.243, 0.224),
    "Jazz": (0.393, 0.427, 0.340, 0.246),
    "David-Copperfield": (0.278, 0.244, 0.221, 0.210),
}
METHODS = (Betweenness, DomiRank, AMH, MHRL)


def load(cache, name, url, digest):
    path = cache / name
    if not path.exists():
        with urlopen(url, timeout=60) as stream:
            data = stream.read()
    else:
        data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {name}")
    if not path.exists():
        path.write_bytes(data)
    return ZipFile(BytesIO(data))


def graphs(cache):
    cache.mkdir(parents=True, exist_ok=True)
    yield "C.elegans", graph("dimacs10-celegansneural")
    with load(
        cache,
        "jazz.zip",
        "https://deim.urv.cat/~alexandre.arenas/data/xarxes/jazz.zip",
        "877f2989b3c96969fe60e281580b3a5746b8d605c5b32075f69dbde089ab92e2",
    ) as archive:
        edges = archive.read("jazz.net").decode().split("*Edges")[1]
        jazz = nx.Graph()
        jazz.add_nodes_from(range(1, 199))
        jazz.add_edges_from(
            tuple(map(int, line.split()[:2]))
            for line in edges.splitlines()
            if line.strip()
        )
        yield "Jazz", jazz
    with load(
        cache,
        "adj.zip",
        "https://websites.umich.edu/~mejn/netdata/adjnoun.zip",
        "8f7828728a8344d7e0e6580b7f0b3b244fe1ed76ef273b28f1514a4d89590099",
    ) as archive:
        yield "David-Copperfield", nx.parse_gml(
            archive.read("adjnoun.gml").decode().splitlines(), label="id"
        )


def robustness(g, order):
    if len(order) != len(g) or set(order) != set(g):
        raise ValueError("Expected a full ranking")
    h = g.copy()
    total = 0
    for v in order:
        h.remove_node(v)
        total += max(map(len, nx.connected_components(h)), default=0)
    return total / len(g) ** 2


if __name__ == "__main__":
    print("graph,method,values,median,reference")
    for name, g in graphs(Path(sys.argv[1])):
        assert (len(g), g.size()) == {
            "C.elegans": (297, 2148),
            "Jazz": (198, 2742),
            "David-Copperfield": (112, 425),
        }[name]
        for cls, target in zip(METHODS, REFERENCES[name], strict=True):
            search = cls in (AMH, MHRL)
            values = []
            for seed in range(3 if search else 1):
                model = cls(max_iterations=4000, random_state=seed) if search else cls()
                values.append(robustness(g, model.select(g, len(g))))
            print(
                name,
                cls.__name__,
                " ".join(map(str, values)),
                median(values),
                target,
                sep=",",
                flush=True,
            )
