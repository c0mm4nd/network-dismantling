"""Evaluate removals with the objective used to select them.

Install the development checkout with python -m pip install -e ".[ml]"
"""

import networkx as nx

from network_dismantling import NetworkDismantler
from network_dismantling.edge_selectors import GreedyCoreCut, ShapleyCoreCut, TileDamage
from network_dismantling.node_selectors import (
    CollapsedCore,
    DistanceCriticalNodes,
    DomiRank,
    FitnessCentrality,
    SPR,
)
from network_dismantling.operators import EdgeRemovalOperator, NodeRemovalOperator


def main() -> None:
    graph = nx.barbell_graph(5, 2)
    print("Two nodes | largest component")
    for method in [DomiRank(), FitnessCentrality(), SPR(epochs=20)]:
        after, nodes = NetworkDismantler(method, NodeRemovalOperator()).dismantle(
            graph, 2
        )
        largest = max(map(len, nx.connected_components(after)))
        print(type(method).__name__, nodes, "LCC", largest)

    print("Two nodes | pairs within two hops")
    method = DistanceCriticalNodes(cutoff=2)
    after, nodes = NetworkDismantler(method, NodeRemovalOperator()).dismantle(graph, 2)
    distances = nx.all_pairs_shortest_path_length(after, cutoff=2)
    pairs = sum(len(row) - 1 for _, row in distances) // 2
    print(nodes, "surviving pairs", pairs)

    print("Residual 4-core | node and edge budgets are separate")
    for method, operator in [
        (CollapsedCore(k=4), NodeRemovalOperator()),
        (GreedyCoreCut(k=4), EdgeRemovalOperator()),
        (ShapleyCoreCut(k=4, samples=30), EdgeRemovalOperator()),
    ]:
        after, removed = NetworkDismantler(method, operator).dismantle(graph, 2)
        print(type(method).__name__, removed, "core size", len(nx.k_core(after, k=4)))

    print("One grid cell | all intersecting edges")
    spatial = nx.random_geometric_graph(18, 0.3, seed=3)
    affected = TileDamage(divisions=4).select_tiles(spatial, 1)
    print(len(affected), "edges in the selected cell")


if __name__ == "__main__":
    main()
