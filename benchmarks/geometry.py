"""Adler et al. Table 17, undirected projection of College Messages."""

import networkx as nx
from scipy.integrate import simpson

from network_dismantling.node_selectors import LGD_NA

from .review import graph

TARGETS = {"CND": 0.1426, "RA2": 0.1427, "RA2num": 0.1431}


def auc(sizes):
    n = 1899
    if (
        not sizes
        or not all(0 < x <= n - i - 1 for i, x in enumerate(sizes))
        or any(x < 0.1 * n for x in sizes[:-1])
        or sizes[-1] >= 0.1 * n
        or sizes != sorted(sizes, reverse=True)
    ):
        raise ValueError("Invalid College Messages trace")
    return float(simpson(sizes, dx=1) / n**2)


if __name__ == "__main__":
    g = graph("opsahl-ucsocial")
    if (len(g), g.size()) != (1899, 13838):
        raise ValueError("Unexpected graph")
    print("rule,sizes")
    for rule in TARGETS:
        h = g.copy()
        sizes = []
        for v in LGD_NA(rule).select(g, len(g)):
            h.remove_node(v)
            sizes.append(max(map(len, nx.connected_components(h)), default=0))
            if sizes[-1] < 0.1 * len(g):
                break
        auc(sizes)
        print(rule, " ".join(map(str, sizes)), sep=",", flush=True)
