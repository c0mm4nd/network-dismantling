"""
Meta-Heuristic with Reinforcement Learning (MHRL) Examples
==========================================================

Demonstrates reinforcement learning-enhanced meta-heuristic optimization
for network dismantling using Q-learning and adaptive strategies.

Assumes: pip install network-dismantling
"""

import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.node_selectors import MHRL, AMH, Degree, CoreHD
from network_dismantling.operators import NodeRemovalOperator


def example_basic_mhrl():
    """Most basic usage: MHRL on Karate Club network."""
    print("\n" + "="*60)
    print("Example 1: Basic MHRL (Q-Learning)")
    print("="*60)

    # Create network
    G = nx.karate_club_graph()
    print(f"Network: Karate Club (N={G.number_of_nodes()}, E={G.number_of_edges()})")

    # Create dismantler with MHRL selector
    dismantler = NetworkDismantler(
        selector=MHRL(
            max_iterations=2000,
            alpha=0.1,      # Learning rate
            gamma=0.9,      # Discount factor
            epsilon=0.3     # Exploration rate
        ),
        operator=NodeRemovalOperator()
    )

    # Remove 5 nodes
    G_dismantled, removed_nodes = dismantler.dismantle(G, num_elements=5)

    # Results
    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    print(f"Removed nodes: {removed_nodes}")
    print(f"LCC: {original_lcc} → {dismantled_lcc} ({reduction:.1f}% reduction)")
    print(f"Components: 1 → {nx.number_connected_components(G_dismantled)}")


def example_amh_variant():
    """AMH (Adaptive Meta-Heuristic) - simpler variant."""
    print("\n" + "="*60)
    print("Example 2: AMH (Adaptive Meta-Heuristic)")
    print("="*60)

    # Create network
    G = nx.karate_club_graph()
    print(f"Network: Karate Club (N={G.number_of_nodes()}, E={G.number_of_edges()})")

    # Use AMH (simpler than MHRL)
    selector = AMH(max_iterations=2000)
    dismantler = NetworkDismantler(selector, NodeRemovalOperator())

    G_dismantled, removed_nodes = dismantler.dismantle(G, num_elements=5)

    # Results
    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))

    print(f"Removed nodes: {removed_nodes}")
    print(f"LCC: {original_lcc} → {dismantled_lcc}")

    print("\nNote: AMH uses adaptive operator probabilities instead of Q-learning")


def example_mhrl_vs_amh():
    """Compare MHRL and AMH performance."""
    print("\n" + "="*60)
    print("Example 3: MHRL vs AMH Comparison")
    print("="*60)

    # Create test network
    G = nx.barabasi_albert_graph(100, 3, seed=42)
    num_nodes = 10

    print(f"Network: BA Scale-free (N={G.number_of_nodes()}, E={G.number_of_edges()})")
    print(f"Removing {num_nodes} nodes\n")

    # Method 1: MHRL (Q-learning)
    print("1. MHRL (Q-Learning):")
    selector_mhrl = MHRL(max_iterations=1500)
    dismantler_mhrl = NetworkDismantler(selector_mhrl, NodeRemovalOperator())
    G_mhrl, removed_mhrl = dismantler_mhrl.dismantle(G, num_elements=num_nodes)
    lcc_mhrl = len(max(nx.connected_components(G_mhrl), key=len))
    print(f"   LCC size: {lcc_mhrl}")

    # Method 2: AMH (Adaptive)
    print("\n2. AMH (Adaptive):")
    selector_amh = AMH(max_iterations=1500)
    dismantler_amh = NetworkDismantler(selector_amh, NodeRemovalOperator())
    G_amh, removed_amh = dismantler_amh.dismantle(G, num_elements=num_nodes)
    lcc_amh = len(max(nx.connected_components(G_amh), key=len))
    print(f"   LCC size: {lcc_amh}")

    # Summary
    print("\n" + "-"*60)
    print("Performance Comparison:")
    print(f"  MHRL: {lcc_mhrl} (Q-learning with exploration)")
    print(f"  AMH:  {lcc_amh} (Adaptive probabilities)")


def example_comparison_with_baselines():
    """Compare MHRL with baseline methods."""
    print("\n" + "="*60)
    print("Example 4: MHRL vs Baseline Methods")
    print("="*60)

    # Create test network
    G = nx.karate_club_graph()
    num_nodes = 5

    print(f"Network: Karate Club (removing {num_nodes} nodes)")

    # Method 1: MHRL
    print("\n1. MHRL (RL-Enhanced Meta-Heuristic):")
    selector_mhrl = MHRL(max_iterations=1500)
    dismantler_mhrl = NetworkDismantler(selector_mhrl, NodeRemovalOperator())
    G_mhrl, _ = dismantler_mhrl.dismantle(G, num_elements=num_nodes)
    lcc_mhrl = len(max(nx.connected_components(G_mhrl), key=len))
    print(f"   LCC size: {lcc_mhrl}")

    # Method 2: Degree
    print("\n2. Degree Centrality:")
    selector_deg = Degree()
    dismantler_deg = NetworkDismantler(selector_deg, NodeRemovalOperator())
    G_deg, _ = dismantler_deg.dismantle(G, num_elements=num_nodes)
    lcc_deg = len(max(nx.connected_components(G_deg), key=len))
    print(f"   LCC size: {lcc_deg}")

    # Method 3: CoreHD
    print("\n3. CoreHD:")
    selector_core = CoreHD()
    dismantler_core = NetworkDismantler(selector_core, NodeRemovalOperator())
    G_core, _ = dismantler_core.dismantle(G, num_elements=num_nodes)
    lcc_core = len(max(nx.connected_components(G_core), key=len))
    print(f"   LCC size: {lcc_core}")

    # Summary
    print("\n" + "-"*60)
    print("Performance Ranking (Lower LCC = Better):")
    results = [("MHRL", lcc_mhrl), ("Degree", lcc_deg), ("CoreHD", lcc_core)]
    for rank, (method, lcc) in enumerate(sorted(results, key=lambda x: x[1]), 1):
        print(f"  {rank}. {method}: {lcc}")


def example_operator_learning():
    """Demonstrate how MHRL learns operator preferences."""
    print("\n" + "="*60)
    print("Example 5: MHRL Operator Learning")
    print("="*60)

    G = nx.karate_club_graph()
    print(f"Network: Karate Club (N={G.number_of_nodes()}, E={G.number_of_edges()})")

    # Create MHRL selector with verbose output
    selector = MHRL(
        max_iterations=2000,
        alpha=0.1,
        gamma=0.9,
        epsilon=0.3
    )

    # Run selection
    removed = selector.select(G, num_nodes=5)

    print(f"\nRemoved nodes: {removed}")
    print("\nNote: MHRL uses Q-learning to learn which operators (Swap, Shift, Reverse)")
    print("      work best for different network states during optimization.")
    print("\nOperators:")
    print("  - Swap: Exchange two nodes in the removal set")
    print("  - Shift: Move a node position within the set")
    print("  - Reverse: Reverse a subsequence of the removal set")


def example_different_networks():
    """Test MHRL on different network types."""
    print("\n" + "="*60)
    print("Example 6: MHRL on Different Network Types")
    print("="*60)

    networks = {
        "Karate Club": nx.karate_club_graph(),
        "BA (Scale-free)": nx.barabasi_albert_graph(80, 3, seed=42),
        "ER (Random)": nx.erdos_renyi_graph(80, 0.06, seed=42),
        "Watts-Strogatz": nx.watts_strogatz_graph(80, 4, 0.3, seed=42)
    }

    selector = MHRL(max_iterations=1000)

    for name, G in networks.items():
        dismantler = NetworkDismantler(selector, NodeRemovalOperator())

        num_remove = min(5, G.number_of_nodes() // 10)
        G_dismantled, removed = dismantler.dismantle(G, num_elements=num_remove)

        original_lcc = len(max(nx.connected_components(G), key=len))
        dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))

        print(f"\nMHRL on {name}:")
        print(f"  LCC: {original_lcc} → {dismantled_lcc}")
        print(f"  Reduction: {(1 - dismantled_lcc/original_lcc)*100:.1f}%")


if __name__ == "__main__":
    example_basic_mhrl()
    example_amh_variant()
    example_mhrl_vs_amh()
    example_comparison_with_baselines()
    example_operator_learning()
    example_different_networks()

    print("\n" + "="*60)
    print("✓ All MHRL examples completed!")
    print("="*60)
