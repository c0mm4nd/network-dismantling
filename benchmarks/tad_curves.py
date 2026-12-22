"""Replay TAD at every budget in the release, including its additional Crime graph."""

import csv
from hashlib import sha256
from pathlib import Path
import sys
from urllib.request import urlopen

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import connected_components

from . import tad

NETWORKS = {**tad.NETWORKS, "ia-crime-moreno": 829}
# SHA-256 of the canonical integer breakpoints in each pinned _back column.
DIGESTS = {
    "FoodWebs_little_rock": "f426697935154c22a09d72b69e60d68c42ddf3ab20382d8d423fbcd79a7be629",
    "FoodWebs_Weddel_sea": "88be042c755c895ed842510e01b704a245522bbe4ca073bb01d89796056f82dc",
    "subelj_cora.e": "8f4244427f1bfc38be0ca1e3ba46aaf04f83929f01fc6aac1944b57f5e696972",
    "p2p-Gnutella08": "97bb6c340f8e7c9c4eb621e06c38085fb60ee0a15447f9955aaf5bc548b95ebf",
    "Wiki-Vote": "e014847f1198de75966834305c849a0dd7483af31d2bf60e8bf9e19f960000a1",
    "p2p-Gnutella06": "38a754fbe906608b698ca07cd43902e2be255cdfda170e19cec01486842c0501",
    "FoodWebs_reef": "3042272dd20720c03fb9ed8cee85e81a10feefb928872e4f29371fa844fc9bbf",
    "out.moreno_blogs_blogs": "f1a7386e4f9fa34e812a0ec509306cd94e2cec47fa00087dc76fad1f027305eb",
    "Neural_net_celegans_neural": "8670ba790f1ac8dec26458ad8658df0af5b5b9f0dff3d8627a73d72234533e39",
    "net_green_eggs": "7e5dcb3134fe8c04d5a1f9bd3693382993552f31569ea61b263a951d09bc5118",
    "Social-leader2Inter": "18c0e4409e8e90698c46648b0839a08d7279cc07cb4dc26778e8585a39073b25",
    "Neural_rhesus_brain_1": "4c9cf6e9b1fd63a2e06fb82a203e3c14ce12c32f020790540ca7e659f621ddb4",
    "Trade_net_trade_basic": "fe2758027e9bd2238e65c8068112b90817e881df2361bdc26806d62e9b3e4846",
    "Trade_net_trade_food": "bbafe4b752e01097b22e0db31c43c86458acb030f0dcfbf375dc6ecae0e0837e",
    "ia-crime-moreno": "adc5edc5c0523f090ded5acc8f1a33b7ae2c811f3d62aab07695bc4398f945c1",
}


def trajectory(g, order):
    """GSCC size immediately before each cut, including the intact graph."""
    if len(order) != len(g) or set(order) != set(g) or not g:
        raise ValueError("Invalid TAD permutation")
    matrix = nx.to_scipy_sparse_array(g, nodelist=order, format="csr", weight=None)

    def size(i):
        _, labels = connected_components(matrix[i:, i:], connection="strong")
        return int(np.bincount(labels).max())

    n = len(g)
    sizes = [0] * n
    sizes[0], sizes[-1] = size(0), 1
    pending = [(0, n - 1)]
    while pending:
        start, end = pending.pop()
        if end - start <= 1:
            continue
        if sizes[start] == sizes[end]:
            # Deleting vertices cannot merge distinct strongly connected components.
            sizes[start + 1 : end] = [sizes[start]] * (end - start - 1)
            continue
        mid = (start + end) // 2
        sizes[mid] = size(mid)
        pending.extend(((start, mid), (mid, end)))
    return sizes


def encode(values):
    return " ".join(
        f"{i}:{v}" for i, v in enumerate(values) if not i or v != values[i - 1]
    )


def decode(text, n):
    values = []
    previous = n + 1
    for pair in text.split():
        index, value = map(int, pair.split(":"))
        if (
            not len(values) <= index < n
            or not 1 <= value < previous
            or value > n - index
        ):
            raise ValueError("Invalid TAD breakpoint")
        values.extend([previous] * (index - len(values)))
        values.append(value)
        previous = value
    if (
        not values
        or values[0] > n
        or previous != 1
        or any(v > n - i for i, v in enumerate(values))
    ):
        raise ValueError("Invalid TAD curve")
    return values + [1] * (n - len(values))


def load(root, name):
    tad.fetch(name, root)
    g = nx.read_graphml(root / (name + ".graphml"))
    g.remove_edges_from(list(nx.selfloop_edges(g)))
    path = root / (name + "_back.npy")
    if not path.exists():
        with urlopen(tad.BASE + "DNdata/NPY/Real/" + path.name, timeout=60) as response:
            path.write_bytes(response.read())
    with (root / (name + ".csv")).open() as f:
        values = np.array([float(r["_back"]) for r in csv.DictReader(f)])
    n = NETWORKS[name]
    sizes = np.rint(n * values).astype(int)
    if (
        len(g) != n
        or values.shape != (n,)
        or not np.array_equal(values, np.load(path, allow_pickle=False))
        or not np.allclose(sizes, n * values, atol=1e-7, rtol=0)
    ):
        raise ValueError(f"Invalid TAD reference on {name}")
    return g, sizes.tolist()


def compare(root, read, expect):
    rows = read(root / "tad_curves.csv", ["graph"])
    expect(rows, ((name,) for name in NETWORKS))
    samples = read(root / "tad.csv", ["graph", "budget_percent"])
    for name, n in NETWORKS.items():
        row = rows[name,]
        actual = decode(row["measured"], n)
        ref = decode(row["reference"], n)
        order = list(map(int, row["order"].split()))
        if (
            len(order) != n
            or set(order) != set(range(n))
            or actual[0] != ref[0]
            or sha256(encode(ref).encode()).hexdigest() != DIGESTS[name]
        ):
            raise ValueError("Invalid TAD trajectory")
        if name in tad.NETWORKS:
            for p in tad.BUDGETS:
                k = round(n * p / 100)
                point = samples[name, str(p)]
                if actual[k] != round(float(point["gscc"]) * n) or ref[k] != round(
                    float(point["reference"]) * n
                ):
                    raise ValueError("Invalid TAD budget on full curve")
        yield name, "TAD-AUC", sum(actual) / n**2, sum(ref) / n**2


if __name__ == "__main__":
    root = Path(sys.argv[1]) / tad.REVISION
    root.mkdir(exist_ok=True, parents=True)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("graph", "measured", "reference", "order"))
    for name, n in NETWORKS.items():
        g, ref = load(root, name)
        order = tad.TAD(reference_solver=True).select(g, n)
        index = {v: i for i, v in enumerate(g)}
        writer.writerow(
            (
                name,
                encode(trajectory(g, order)),
                encode(ref),
                " ".join(str(index[v]) for v in order),
            )
        )
        sys.stdout.flush()
