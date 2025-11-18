"""
Entanglement Centrality Examples
=================================

Physics-based functional dismantling using von Neumann entropy.
Assumes: pip install network-dismantling
"""

import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.node_selectors import EntanglementCentrality, MultiscaleEntanglementCentrality
from network_dismantling.operators import NodeRemovalOperator


def example_entanglement_basic():
    """Single-scale entanglement centrality."""
    print("\n" + "="*60)
    print("Example 1: Entanglement Centrality (τ=1.0)")
    print("="*60)

    G = nx.karate_club_graph()
    print(f"Network: Karate Club (N={G.number_of_nodes()})")
    print("Purpose: Disrupt information flow (functional dismantling)")

    # Entanglement with τ=1.0 (balanced exploration)
    dismantler = NetworkDismantler(
        selector=EntanglementCentrality(tau=1.0),
        operator=NodeRemovalOperator()
    )

    G_dismantled, removed = dismantler.dismantle(G, num_elements=5)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))

    print(f"Removed nodes: {removed}")
    print(f"LCC: {original_lcc} → {dismantled_lcc}")
    print("Note: Focuses on disrupting network information flow")


def example_entanglement_short_range():
    """Short-range entanglement (τ=0.5) - local effects."""
    print("\n" + "="*60)
    print("Example 2: Short-Range Entanglement (τ=0.5)")
    print("="*60)

    G = nx.karate_club_graph()

    # τ=0.5: Emphasizes local neighborhood effects
    dismantler = NetworkDismantler(
        selector=EntanglementCentrality(tau=0.5),
        operator=NodeRemovalOperator()
    )

    G_dismantled, removed = dismantler.dismantle(G, num_elements=5)

    print(f"Removed nodes: {removed}")
    print("Targets nodes with high local information impact")


def example_multiscale_entanglement():
    """Multiscale analysis across different τ values."""
    print("\n" + "="*60)
    print("Example 3: Multiscale Entanglement")
    print("="*60)

    G = nx.barabasi_albert_graph(80, 3, seed=42)
    print(f"Network: BA (N={G.number_of_nodes()})")

    # Multiscale: Combines multiple τ values
    dismantler = NetworkDismantler(
        selector=MultiscaleEntanglementCentrality(
            tau_values=[0.5, 1.0, 2.0]  # Short, medium, long range
        ),
        operator=NodeRemovalOperator()
    )

    G_dismantled, removed = dismantler.dismantle(G, num_elements=8)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    print(f"Removed: {len(removed)} nodes")
    print(f"LCC reduction: {reduction:.1f}%")
    print("Combines short, medium, and long-range effects")


if __name__ == "__main__":
    example_entanglement_basic()
    example_entanglement_short_range()
    example_multiscale_entanglement()

    print("\n" + "="*60)
    print("✓ All Entanglement Centrality examples completed!")
    print("="*60)
