"""Read relative GCC at fixed fractions from Tian Fig. 6 B-3 and Osat Fig. 2c."""

import networkx as nx

from network_dismantling.edge_selectors import LaplacianEdgeDismantling
from network_dismantling.node_selectors import APTA
from network_dismantling.selector import selector_id

from .review import graph

# At integer percentages of vertices (APTA) or edges (LE).
REFERENCES = {
    APTA: (0.80, 0.60, 0.49, 0.30, 0.09, 0.03, 0.02),
    LaplacianEdgeDismantling: (0.422, 0.191, 0.116, 0.086, 0.043),
}

if __name__ == "__main__":
    print("method,sizes", flush=True)
    for cls, refs in REFERENCES.items():
        g = graph("opsahl-powergrid")
        total = g.size() if cls is LaplacianEdgeDismantling else len(g)
        sizes = []
        for x in cls().select(g, round(total * len(refs) / 100)):
            if cls is APTA:
                g.remove_node(x)
            else:
                g.remove_edge(*x)
            sizes.append(max(map(len, nx.connected_components(g))))
        print(selector_id(cls), " ".join(map(str, sizes)), sep=",", flush=True)


def comparisons(root, read, expect):
    rows = read(root / "grid_curves.csv", ["method"])
    expect(rows, ((selector_id(cls),) for cls in REFERENCES))
    for cls, refs in REFERENCES.items():
        total = 6594 if cls is LaplacianEdgeDismantling else 4941
        sizes = list(map(int, rows[selector_id(cls),]["sizes"].split()))
        if (
            len(sizes) != round(total * len(refs) / 100)
            or sizes != sorted(sizes, reverse=True)
            or not all(
                0 < size <= 4941 - (i if cls is APTA else 0)
                for i, size in enumerate(sizes, 1)
            )
        ):
            raise ValueError("Invalid power grid trace")
        for percent, ref in enumerate(refs, 1):
            yield f"opsahl-powergrid-{percent}%", selector_id(cls) + "-LCC", sizes[
                round(total * percent / 100) - 1
            ] / 4941, ref
