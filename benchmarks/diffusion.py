"""Ghavasieh Fig. 5 sensitivity check. Validate the intact graph before judging cuts."""

import networkx as nx
import numpy as np

from network_dismantling.node_selectors import (
    EntanglementCentrality,
    MultiscaleEntanglementCentrality,
)
from network_dismantling.selector import selector_id

from .review import graph

TIMES = (1, 3, 10, 30)


def measurements():
    g = graph("dimacs10-celegansneural")
    if (len(g), g.size()) != (297, 2148):
        raise ValueError("Wrong graph")
    multi = MultiscaleEntanglementCentrality(list(TIMES))
    combined = multi.select(g, 30)
    for tau in TIMES:
        model = EntanglementCentrality(tau)
        for method, cuts in ((multi, combined), (model, model.select(g, 30))):
            for count in (0, 15, 30):
                h = g.copy()
                h.remove_nodes_from(cuts[:count])
                ari = model.compute_ari(h)
                # Eq. (2), using conservation and the heat trace independently.
                values = np.linalg.eigvalsh(nx.laplacian_matrix(h).toarray())
                if not np.isclose(ari, 1 - np.exp(-tau * values).mean()):
                    raise ValueError("Heat trace mismatch")
                yield selector_id(type(method)), tau, count, ari, " ".join(
                    map(str, cuts[:count])
                )


if __name__ == "__main__":
    print("method,tau,removed,ari,cuts", flush=True)
    for row in measurements():
        print(*row, sep=",", flush=True)
