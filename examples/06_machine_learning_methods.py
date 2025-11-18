"""
Machine Learning Dismantling Methods
=====================================

Deep learning approaches for network dismantling.
Assumes: pip install network-dismantling
"""

import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.node_selectors import GDM, GASC_BA, GASC_CM
from network_dismantling.operators import NodeRemovalOperator


def example_gdm():
    """GDM: Graph Dismantling with Machine learning (2021)."""
    print("\n" + "="*60)
    print("Example 1: GDM (Graph Attention Networks)")
    print("="*60)

    G = nx.karate_club_graph()
    print(f"Network: Karate Club (N={G.number_of_nodes()})")
    print("Algorithm: First ML approach using GAT")

    # GDM with pre-trained model
    dismantler = NetworkDismantler(
        selector=GDM(),  # Uses Graph Attention Networks
        operator=NodeRemovalOperator()
    )

    G_dismantled, removed = dismantler.dismantle(G, num_elements=5)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    print(f"Removed nodes: {removed}")
    print(f"LCC: {original_lcc} → {dismantled_lcc} ({reduction:.1f}% reduction)")
    print("Note: GDM learns higher-order topological patterns")


def example_gasc_ba():
    """GASC-BA: Fast deep learning with BA training (2025)."""
    print("\n" + "="*60)
    print("Example 2: GASC-BA (Fast, State-of-the-Art)")
    print("="*60)

    G = nx.barabasi_albert_graph(80, 3, seed=42)
    print(f"Network: BA (N={G.number_of_nodes()})")
    print("Algorithm: GAT + Shortcut Connections (2025)")

    # GASC-BA: Trained on BA networks (fast)
    dismantler = NetworkDismantler(
        selector=GASC_BA(),  # Pre-trained on BA networks
        operator=NodeRemovalOperator()
    )

    G_dismantled, removed = dismantler.dismantle(G, num_elements=8)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    print(f"Removed: {len(removed)} nodes")
    print(f"LCC reduction: {reduction:.1f}%")
    print("✓ Fast training, good for scale-free networks")


def example_gasc_cm():
    """GASC-CM: Tailored deep learning (best quality, 2025)."""
    print("\n" + "="*60)
    print("Example 3: GASC-CM (Best Quality, Tailored)")
    print("="*60)

    G = nx.karate_club_graph()
    print(f"Network: Karate Club (N={G.number_of_nodes()})")
    print("Algorithm: Network-tailored training")

    # GASC-CM: Tailored to target network's degree distribution
    dismantler = NetworkDismantler(
        selector=GASC_CM(target_graph=G),  # Learns from G's structure
        operator=NodeRemovalOperator()
    )

    G_dismantled, removed = dismantler.dismantle(G, num_elements=5)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    print(f"Removed nodes: {removed}")
    print(f"LCC reduction: {reduction:.1f}%")
    print("✓ Best quality, adapts to network characteristics")
    print("Note: Slower training but better results")


def example_comparison():
    """Compare ML methods on same network."""
    print("\n" + "="*60)
    print("Example 4: ML Methods Comparison")
    print("="*60)

    G = nx.barabasi_albert_graph(100, 4, seed=42)
    print(f"Network: BA (N={G.number_of_nodes()}, m=4)")
    print("\nComparing GDM vs GASC-BA on same network:")

    methods = {
        'GDM (2021)': GDM(),
        'GASC-BA (2025)': GASC_BA(),
    }

    for name, selector in methods.items():
        dismantler = NetworkDismantler(
            selector=selector,
            operator=NodeRemovalOperator()
        )

        G_dismantled, removed = dismantler.dismantle(G.copy(), num_elements=10)

        original_lcc = len(max(nx.connected_components(G), key=len))
        dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
        reduction = (1 - dismantled_lcc/original_lcc) * 100

        print(f"\n{name}:")
        print(f"  LCC reduction: {reduction:.1f}%")
        print(f"  Removed: {len(removed)} nodes")


if __name__ == "__main__":
    example_gdm()
    example_gasc_ba()
    example_gasc_cm()
    example_comparison()

    print("\n" + "="*60)
    print("✓ All machine learning examples completed!")
    print("="*60)
    print("\nNote: ML methods require PyTorch and may take time")
    print("for training on first use.")
