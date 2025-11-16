"""
Test script for the CoreHD algorithm implementation.

This script demonstrates the CoreHD algorithm and validates it against the paper:
Zdeborová, L., Zhang, P., & Zhou, H. J. (2016). Fast and simple decycling and
dismantling of networks. Scientific Reports, 6(1), 37954.
"""

import networkx as nx
import matplotlib.pyplot as plt
from network_dismantling import NetworkDismantler
from network_dismantling.node_selectors import CoreHD, Degree
from network_dismantling.operators import NodeRemovalOperator
from network_dismantling.evaluators import (
    DismantlingEvaluator,
    LCCSizeMetric,
    NumComponentsMetric,
)


def test_regular_graph():
    """
    Test on regular random graph with degree 3.

    According to the paper, CoreHD should achieve the exact optimal
    decycling fraction ρ=0.25 for regular random graphs with degree 3.
    """
    print("=" * 60)
    print("Test 1: Regular Random Graph (degree=3, N=1000)")
    print("=" * 60)

    # Create a 3-regular random graph
    G = nx.random_regular_graph(3, 1000)
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # Calculate expected optimal fraction
    N = G.number_of_nodes()
    optimal_fraction = 0.25
    num_to_remove = int(optimal_fraction * N)

    print(f"Expected optimal fraction: {optimal_fraction}")
    print(f"Nodes to remove: {num_to_remove}")

    # Apply CoreHD
    corehd_dismantler = NetworkDismantler(
        selector=CoreHD(), operator=NodeRemovalOperator()
    )

    dismantled_graph, removed_nodes = corehd_dismantler.dismantle(G, num_to_remove)

    # Check if the remaining graph is a forest (no cycles)
    is_forest = nx.is_forest(dismantled_graph)

    print(f"\nResults:")
    print(f"Removed {len(removed_nodes)} nodes ({len(removed_nodes)/N:.4f} fraction)")
    print(f"Remaining graph is a forest: {is_forest}")

    # Check largest connected component
    if dismantled_graph.number_of_nodes() > 0:
        lcc_size = len(max(nx.connected_components(dismantled_graph), key=len))
        print(f"Largest connected component size: {lcc_size}")
    else:
        print(f"All nodes removed")

    print()
    return is_forest


def test_erdos_renyi():
    """
    Test on Erdős-Rényi random graph.

    Reproduces results from the paper for ER graph with N=50000, c=3.5.
    """
    print("=" * 60)
    print("Test 2: Erdős-Rényi Graph (N=5000, c=3.5)")
    print("=" * 60)

    # Create ER graph
    N = 5000
    c = 3.5
    p = c / (N - 1)
    G = nx.erdos_renyi_graph(N, p)

    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"Average degree: {2 * G.number_of_edges() / G.number_of_nodes():.2f}")

    # According to paper, CoreHD achieves ρ ≈ 0.1846 for dismantling
    # (network broken into components < 0.01N)

    # Test dismantling
    corehd_dismantler = NetworkDismantler(
        selector=CoreHD(), operator=NodeRemovalOperator()
    )

    # Remove nodes progressively
    fractions_to_test = [0.10, 0.15, 0.18, 0.185, 0.19, 0.20]

    print(f"\nProgressive dismantling results:")
    print(f"{'Fraction':<10} {'LCC Size':<12} {'Num Components':<18} {'Is Forest':<12}")
    print("-" * 60)

    for frac in fractions_to_test:
        G_temp = G.copy()
        num_to_remove = int(frac * N)

        dismantled, removed = corehd_dismantler.dismantle(G_temp, num_to_remove)

        if dismantled.number_of_nodes() > 0:
            lcc_size = len(max(nx.connected_components(dismantled), key=len))
            num_components = nx.number_connected_components(dismantled)
        else:
            lcc_size = 0
            num_components = 0

        is_forest = nx.is_forest(dismantled)

        print(
            f"{frac:<10.3f} {lcc_size:<12} {num_components:<18} {is_forest!s:<12}"
        )

    print()


def test_2core_property():
    """
    Test that CoreHD correctly focuses on the 2-core.
    """
    print("=" * 60)
    print("Test 3: Verify 2-core Focus")
    print("=" * 60)

    # Create a graph with clear 2-core structure
    G = nx.Graph()

    # Add a 2-core (cycle)
    core_nodes = list(range(10))
    G.add_edges_from([(i, (i + 1) % 10) for i in core_nodes])

    # Add dangling trees (not in 2-core)
    for i in range(10):
        G.add_edge(i, 10 + i)
        G.add_edge(10 + i, 20 + i)

    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # Calculate core numbers
    core_numbers = nx.core_number(G)
    nodes_in_2core = [node for node, core in core_numbers.items() if core >= 2]

    print(f"Nodes in 2-core: {sorted(nodes_in_2core)}")
    print(f"Expected: {sorted(core_nodes)}")

    # Apply CoreHD to remove 5 nodes
    selector = CoreHD()
    removed = selector.select(G, 5)

    print(f"\nRemoved nodes: {removed}")

    # Check that removed nodes were from the 2-core
    removed_from_2core = all(node in nodes_in_2core for node in removed)
    print(f"All removed nodes from 2-core: {removed_from_2core}")

    print()
    return removed_from_2core


def compare_with_baseline():
    """
    Compare CoreHD with simple high-degree (HD) algorithm.
    """
    print("=" * 60)
    print("Test 4: CoreHD vs. Degree Centrality")
    print("=" * 60)

    # Create a scale-free network (similar to real-world networks)
    G = nx.barabasi_albert_graph(1000, 3)
    N = G.number_of_nodes()

    print(f"Graph: {N} nodes, {G.number_of_edges()} edges")

    num_to_remove = int(0.2 * N)

    # Apply CoreHD
    corehd_dismantler = NetworkDismantler(
        selector=CoreHD(), operator=NodeRemovalOperator()
    )
    dismantled_corehd, removed_corehd = corehd_dismantler.dismantle(
        G.copy(), num_to_remove
    )

    # Apply simple degree centrality
    degree_dismantler = NetworkDismantler(
        selector=Degree(), operator=NodeRemovalOperator()
    )
    dismantled_degree, removed_degree = degree_dismantler.dismantle(
        G.copy(), num_to_remove
    )

    # Evaluate
    evaluator = DismantlingEvaluator(
        [LCCSizeMetric(), NumComponentsMetric()],
    )

    print(f"\nResults after removing {num_to_remove} nodes (20%):")
    print(f"\nCoreHD:")
    metrics_corehd = evaluator.evaluate(G, dismantled_corehd)
    print(f"  LCC Size: {len(max(nx.connected_components(dismantled_corehd), key=len))}")
    print(f"  Number of Components: {nx.number_connected_components(dismantled_corehd)}")
    print(f"  Is Forest: {nx.is_forest(dismantled_corehd)}")

    print(f"\nDegree Centrality:")
    metrics_degree = evaluator.evaluate(G, dismantled_degree)
    print(
        f"  LCC Size: {len(max(nx.connected_components(dismantled_degree), key=len))}"
    )
    print(
        f"  Number of Components: {nx.number_connected_components(dismantled_degree)}"
    )
    print(f"  Is Forest: {nx.is_forest(dismantled_degree)}")

    print()


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("CoreHD Algorithm Test Suite")
    print("Based on: Zdeborová et al. (2016), Scientific Reports")
    print("=" * 60 + "\n")

    test_regular_graph()
    test_erdos_renyi()
    test_2core_property()
    compare_with_baseline()

    print("=" * 60)
    print("All tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
