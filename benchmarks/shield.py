"""Compare residual spectral radii against the independent TIGER NetShield release."""

from pathlib import Path
import sys
import networkx as nx
import numpy as np
from network_dismantling.node_selectors import NetShield
from .review import graph

BUDGETS = (1, 2, 5, 10)


def cases():
    yield "Karate", nx.Graph(nx.karate_club_graph().edges)
    yield "Florentine", nx.convert_node_labels_to_integers(
        nx.florentine_families_graph()
    )
    yield "LesMiserables", nx.convert_node_labels_to_integers(
        nx.Graph(nx.les_miserables_graph().edges)
    )
    for name in ("foodweb-baywet", "dimacs10-celegansneural"):
        g = nx.convert_node_labels_to_integers(graph(name))
        yield name, nx.Graph(g.edges)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    from graph_tiger.attacks import get_node_ns

    print("graph,cuts")
    for name, g in cases():
        order = get_node_ns(g, k=max(BUDGETS))
        print(name, " ".join(map(str, order)), sep=",")


def comparisons(root, read, expect):
    rows = read(root / "shield.csv", ["graph"])
    expect(rows, ((n,) for n, _ in cases()))
    for name, g in cases():
        ref = list(map(int, rows[name,]["cuts"].split()))
        local = NetShield().select(g, max(BUDGETS))
        for order in (ref, local):
            if not len(order) == len(set(order)) == max(BUDGETS) or not set(
                order
            ) <= set(g):
                raise ValueError("Invalid NetShield order")

        def radius(cuts):
            h = g.copy()
            h.remove_nodes_from(cuts)
            return round(float(np.linalg.eigvalsh(nx.to_numpy_array(h, weight=None))[-1]), 10)

        for b in BUDGETS:
            yield f"{name}-b{b}", "NetShield-radius", radius(local[:b]), radius(ref[:b])
