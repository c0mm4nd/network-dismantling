"""
Advanced Heuristic Methods
===========================

Advanced optimization and influence-based algorithms.
Assumes: pip install network-dismantling
"""

import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.node_selectors import (
    MinSum,
    CollectiveInfluence,
    ExplosiveImmunization
)
from network_dismantling.operators import NodeRemovalOperator


def example_collective_influence():
    """Collective Influence: Non-local influence measure."""
    print("\n" + "="*60)
    print("Example 1: Collective Influence (CI)")
    print("="*60)

    G = nx.barabasi_albert_graph(100, 3, seed=42)
    print(f"Network: BA (N={G.number_of_nodes()}, m=3)")
    print("Algorithm: Non-local influence at distance ℓ")

    # Collective Influence with ball radius ℓ=2
    dismantler = NetworkDismantler(
        selector=CollectiveInfluence(l=2),
        operator=NodeRemovalOperator()
    )

    G_dismantled, removed = dismantler.dismantle(G, num_elements=10)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    print(f"Removed: {len(removed)} nodes")
    print(f"LCC: {original_lcc} → {dismantled_lcc} ({reduction:.1f}% reduction)")
    print("Note: Considers influence at distance ℓ=2")


def example_explosive_immunization():
    """Explosive Immunization: Fast percolation-based method."""
    print("\n" + "="*60)
    print("Example 2: Explosive Immunization (EI)")
    print("="*60)

    G = nx.barabasi_albert_graph(100, 3, seed=42)
    print(f"Network: BA (N={G.number_of_nodes()})")

    # Explosive Immunization
    dismantler = NetworkDismantler(
        selector=ExplosiveImmunization(),
        operator=NodeRemovalOperator()
    )

    G_dismantled, removed = dismantler.dismantle(G, num_elements=10)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    print(f"Removed: {len(removed)} nodes")
    print(f"LCC reduction: {reduction:.1f}%")
    print("Based on percolation theory")


def example_minsum():
    """MinSum: Belief propagation optimization (slow but effective)."""
    print("\n" + "="*60)
    print("Example 3: MinSum (Belief Propagation)")
    print("="*60)

    G = nx.karate_club_graph()
    print(f"Network: Karate Club (N={G.number_of_nodes()})")
    print("Algorithm: 3-stage belief propagation")
    print("Warning: Computationally intensive!\n")

    # MinSum with limited iterations for demo
    dismantler = NetworkDismantler(
        selector=MinSum(
            max_iter=50,        # Reduced for demo (default: 100)
            tolerance=1e-4       # Convergence tolerance
        ),
        operator=NodeRemovalOperator()
    )

    G_dismantled, removed = dismantler.dismantle(G, num_elements=5)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    print(f"Removed nodes: {removed}")
    print(f"LCC reduction: {reduction:.1f}%")
    print("Note: High-quality but slow (use for small networks)")


def example_comparison():
    """Compare different heuristics."""
    print("\n" + "="*60)
    print("Example 4: Heuristics Comparison")
    print("="*60)

    G = nx.barabasi_albert_graph(80, 3, seed=42)
    print(f"Network: BA (N={G.number_of_nodes()}, m=3)\n")

    methods = {
        'Collective Influence': CollectiveInfluence(l=2),
        'Explosive Immunization': ExplosiveImmunization(),
    }

    for name, selector in methods.items():
        dismantler = NetworkDismantler(
            selector=selector,
            operator=NodeRemovalOperator()
        )

        G_dismantled, removed = dismantler.dismantle(G.copy(), num_elements=8)

        original_lcc = len(max(nx.connected_components(G), key=len))
        dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
        reduction = (1 - dismantled_lcc/original_lcc) * 100

        print(f"{name}:")
        print(f"  LCC reduction: {reduction:.1f}%")
        print()


if __name__ == "__main__":
    example_collective_influence()
    example_explosive_immunization()
    example_minsum()
    example_comparison()

    print("\n" + "="*60)
    print("✓ All advanced heuristic examples completed!")
    print("="*60)
