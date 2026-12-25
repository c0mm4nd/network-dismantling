"""Compare undirected LCC and directed GSCC changes in separate experiments.

Install the development checkout with python -m pip install -e ".[ml]"
"""

import networkx as nx

from network_dismantling import NetworkDismantler
from network_dismantling.directed import TAD
from network_dismantling.node_selectors import LGD_NA, MIND, AdaptiveDegree
from network_dismantling.operators import NodeRemovalOperator


def main() -> None:
    graph = nx.karate_club_graph()
    print("Karate club | five-node budget")
    for name, selector in [
        ("Adaptive degree", AdaptiveDegree()),
        ("LGD-NA / RA2", LGD_NA()),
        ("LGD-NA / CND", LGD_NA("CND")),
        ("LGD-NA / RA2num", LGD_NA("RA2num")),
        ("MIND", MIND()),
    ]:
        dismantler = NetworkDismantler(selector, NodeRemovalOperator())
        _, nodes = dismantler.dismantle(graph, budget=5)
        # The final LCC can be identical even when intermediate sizes differ.
        residual = graph.copy()
        sizes = [len(graph)]
        for node in nodes:
            residual.remove_node(node)
            sizes.append(max(map(len, nx.connected_components(residual)), default=0))
        print(f"{name:16} {nodes}  LCC sizes {sizes}")

    # Each branch leads from source to sink. One return edge closes all cycles.
    directed = nx.DiGraph()
    for branch in ("a", "b", "c"):
        nx.add_path(directed, ["source", branch, "sink"])
    directed.add_edge("sink", "source")
    dismantler = NetworkDismantler(TAD(), NodeRemovalOperator())
    after, nodes = dismantler.dismantle(directed, budget=1)
    gscc = max(map(len, nx.strongly_connected_components(after)), default=0)
    print(f"Directed TAD     {nodes}  GSCC {len(directed)} -> {gscc}")


if __name__ == "__main__":
    main()
