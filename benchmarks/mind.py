"""Compare the published adaptive degree / MIND AUC ratio, Tian et al., Table 5."""

import networkx as nx
from scipy.integrate import simpson
from network_dismantling.node_selectors import MIND
from .review import graph

# Relative AUC in percent, arXiv:2508.00706, Table 5, AD column.
REFERENCE = {
    "foodweb-baydry": 108.4,
    "foodweb-baywet": 107.4,
    "maayan-foodweb": 120.2,
    "econ-wm1": 103.4,
    "dimacs10-celegansneural": 117.3,
    "arenas-meta": 100.6,
    "london_transport_multiplex_aggr": 129.2,
    "librec-filmtrust-trust": 122.8,
    "maayan-figeys": 103.7,
    "maayan-vidal": 107.2,
    "maayan-Stelzl": 104.9,
    "moreno_propro": 124.1,
    "dimacs10-polblogs": 111.5,
    "opsahl-ucsocial": 107.7,
}


def evaluate(name):
    g = graph(name)
    n = len(g)

    def auc(order):
        h = g.copy()
        curve = []
        for i in range(n):
            v = max(h, key=h.degree.__getitem__) if order is None else order[i]
            h.remove_node(v)
            size = max(map(len, nx.connected_components(h)), default=0) / n
            curve.append(size)
            if size < 0.1:
                break
        if curve[-1] >= 0.1 or order is not None and len(curve) != len(order):
            raise AssertionError("Incorrect MIND stopping point")
        return float(simpson(curve, dx=1))

    order = MIND(target_fraction=0.1, allow_self_loops=True).select(g, n)
    policy = auc(order)
    degree = auc(None)
    return n, g.size(), nx.number_of_selfloops(g), policy, degree, 100 * degree / policy


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    print("graph,n,m,loops,mind_auc,ad_auc,measured_ratio,paper_ratio")
    for name, value in REFERENCE.items():
        print(name, *evaluate(name), value, sep=",", flush=True)
