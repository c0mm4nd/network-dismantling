"""Compare node removal and edge cuts on two cliques joined by a short path."""

import networkx as nx

from network_dismantling import NetworkDismantler
from network_dismantling.edge_selectors import GirvanNewman
from network_dismantling.evaluators import (
    DismantlingEvaluator,
    LCCSizeMetric,
    RelativeChangeStrategy,
)
from network_dismantling.node_selectors import (
    APTA,
    AcquaintanceImmunization,
    AdaptiveBetweenness,
    AdaptiveDegree,
    Betweenness,
    Degree,
    NetShield,
)
from network_dismantling.operators import EdgeRemovalOperator, NodeRemovalOperator


def main() -> None:
    graph = nx.barbell_graph(5, 3)
    evaluator = DismantlingEvaluator(
        [LCCSizeMetric()], strategy=RelativeChangeStrategy()
    )
    selectors = [
        Degree(),
        AdaptiveDegree(),
        Betweenness(),
        AdaptiveBetweenness(),
        APTA(),
        NetShield(),
        AcquaintanceImmunization(seed=42),
    ]
    print("Node budget = 3")
    for selector in selectors:
        dismantler = NetworkDismantler(selector, NodeRemovalOperator())
        after, nodes = dismantler.dismantle(graph, num_elements=3)
        change = evaluator.evaluate(graph, after)["LCC Size"]
        print(
            f"{type(selector).__name__:26} removed {nodes!s:12} LCC change {change:+.2%}"
        )

    print("\nEdge budget = 1")
    dismantler = NetworkDismantler(GirvanNewman(), EdgeRemovalOperator())
    after, edges = dismantler.dismantle(graph, num_elements=1)
    change = evaluator.evaluate(graph, after)["LCC Size"]
    print(f"GirvanNewman removed {edges}, LCC change {change:+.2%}")


if __name__ == "__main__":
    main()
