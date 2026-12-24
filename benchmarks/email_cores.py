"""Peng et al., Tables 1 and 2. Cycle elimination and component splitting on Email."""

import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import networkx as nx

from network_dismantling.edge_selectors import BPDH, BPDHAccurate
from network_dismantling.selector import selector_id

from .cache import load


def graph(cache):
    data = load(
        cache,
        "email.zip",
        "https://deim.urv.cat/~alexandre.arenas/data/xarxes/email.zip",
        "2fc91d08bde40cd65013c76356822b57f01e85a1f3d36d5b017ba3c4061f3023",
    )
    with ZipFile(BytesIO(data)) as archive:
        g = nx.parse_edgelist(
            archive.read("email.txt").decode().splitlines(), nodetype=int, data=False
        )
    g.remove_edges_from(list(nx.selfloop_edges(g)))
    if (len(g), g.size()) != (1133, 5451):
        raise ValueError("Invalid Email network")
    return g


if __name__ == "__main__":
    g = graph(Path(sys.argv[1]))
    # Accurate is a separate local heuristic. Both use the same forest stage.
    model = (
        BPDHAccurate() if sys.argv[2] in {"BPDHAccurate", "BPDH_Accurate"} else BPDH(max_iterations=10)
    )
    cuts = model.select(g, g.size())
    h = g.copy()
    h.remove_edges_from(cuts)
    if not nx.is_forest(h):
        raise ValueError("A cycle remains")
    extra = BPDH(max_component=11).select(h, h.size())
    h.remove_edges_from(extra)
    print(
        selector_id(type(model)),
        len(cuts),
        max(map(len, nx.connected_components(h))),
        " ".join(f"{u}-{v}" for u, v in cuts + extra),
        sep=",",
    )


def comparisons(root, read, expect):
    rows = read(root / "email_cores.csv", ["method"])
    expect(rows, (("BPDH",), ("BPDH_Accurate",)))
    for (method,), row in rows.items():
        cuts = [
            tuple(sorted(map(int, pair.split("-")))) for pair in row["cuts"].split()
        ]
        forest = int(row["forest"])
        if not (
            5451 - 1133 + 1 <= forest <= len(cuts) <= 5451
            and len(set(cuts)) == len(cuts)
            and all(len(e) == 2 and 1 <= e[0] < e[1] <= 1133 for e in cuts)
            and 1 <= int(row["largest"]) <= 11
        ):
            raise ValueError("Invalid Email trace")
        yield "Email-forest", method + "-edges", forest / 5451, 0.82
        yield "Email-LCC11", method + "-edges", len(cuts) / 5451, 0.80
