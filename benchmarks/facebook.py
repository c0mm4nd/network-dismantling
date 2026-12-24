"""Zhang et al., TKDE 2020, Figs. 6(a) and 8(a). Followers on Facebook."""

import gzip
import sys
from pathlib import Path

import networkx as nx

from network_dismantling.node_selectors import CollapsedCore, CollapsedTruss
from network_dismantling.selector import selector_id

from .cache import load


def graph(cache):
    data = load(
        cache,
        "facebook_combined.txt.gz",
        "https://snap.stanford.edu/data/facebook_combined.txt.gz",
        "125e84db872eeba443d270c70315c256b0af43a502fcfe51f50621166ad035d7",
    )
    g = nx.parse_edgelist(
        gzip.decompress(data).decode().splitlines(), nodetype=int, data=False
    )
    if (len(g), g.size()) != (4039, 88234):
        raise ValueError("Unexpected Facebook snapshot")
    return g


def evaluate(g, model):
    peel = nx.k_core if isinstance(model, CollapsedCore) else nx.k_truss
    base = peel(g, model.k)
    order = model.select(g, 20)
    h = g.copy()
    h.remove_nodes_from(order)
    return (
        selector_id(type(model)),
        model.k,
        len(base),
        len(peel(h, model.k)),
        " ".join(map(str, order)),
    )


if __name__ == "__main__":
    g = graph(Path(sys.argv[1]))
    print("method,k,before,after,cuts", flush=True)
    for model in (
        CollapsedCore(20, paper_order=True),
        CollapsedTruss(15, paper_order=True),
    ):
        print(*evaluate(g, model), sep=",", flush=True)


# k, initial size, estimated follower count excluding the 20 chosen vertices.
REFERENCES = {"CollapsedCore": (20, 1854, 320), "CollapsedTruss": (15, 1707, 295)}


def comparisons(root, read, expect):
    rows = read(root / "facebook.csv", ["method"])
    expect(rows, ((name,) for name in REFERENCES))
    for name, (k, before, followers) in REFERENCES.items():
        row = rows[name,]
        cuts = list(map(int, row["cuts"].split()))
        after = int(row["after"])
        if (
            int(row["k"]) != k
            or int(row["before"]) != before
            or not 0 <= after <= before - 20
            or len(cuts) != 20
            or len(set(cuts)) != 20
            or not all(0 <= i < 4039 for i in cuts)
        ):
            raise ValueError("Invalid Facebook trace")
        yield f"Facebook-k{k}", name + "-followers", (
            before - after - 20
        ) / before, followers / before
